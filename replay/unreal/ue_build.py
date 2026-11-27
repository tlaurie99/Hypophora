"""Build the US1549 render level and Level Sequences. Runs INSIDE the Unreal editor (not a commandlet: Cesium has to
stream tiles to sample heights):

    UnrealEditor.exe C:/UE/CanAI_Render/CanAI_Render.uproject -ExecCmds="py C:/UE/CanAI_Render/Scripts/run_build.py"  (python -m replay.unreal.launch build)

What it reads: C:/UE/CanAI_Render/build_request.json (optional), video_editor/us1549/render/manifest.json + flights/*.csv,
video_editor/plane_bodies/a320_rig.json, C:/UE/CanAI_Render/secrets.json (optional; without it the tiles are skipped).
What it writes: /Game/US1549/L_US1549 (level), /Game/US1549/Seq/LS_<flight> (sequences), and
C:/UE/CanAI_Render/Saved/canai_build.json (status, tile offsets, rig axes, roll-sign check), log lines "[CANAI] ...".

Steps (a small state machine on the editor tick, because tile height sampling is asynchronous):
 1. level + georeference (origin at the Hudson ditch area) + Google 3D tiles + CesiumSunSky (2009-01-15 15:27 EST)
 2. import the static bind-pose bakes (gear down / gear up, replay/bake_static_gltf.py) under an A320_Pivot actor;
    glTF->Unreal axis mapping from the bounding box; offset so the CG sits on the pivot; gear swapped by gear_pos
 3. sample the tile surface at one reference point per site -> offset_site = tile_h - sim_ground_msl (expect ~ -32 m)
 4. per flight: Level Sequence at the manifest fps; pivot transform keyed every frame from lon/lat/h + ESU rotator;
    chase camera keyed every frame (heading-stabilised, no roll); camera cut track
 5. self-check: at the frame with the largest right bank the right engine must be lower than the left (local up),
    otherwise the roll sign is flipped and the keys rebuilt
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import unreal

REPO = Path(__file__).resolve().parents[2]
PROJECT_DIR = Path("C:/UE/CanAI_Render")
RENDER = REPO / "video_editor" / "us1549" / "render"
RIG = json.loads((REPO / "video_editor" / "plane_bodies" / "a320_rig.json").read_text(encoding="utf-8"))
MODEL_FILE = REPO / "video_editor" / "plane_bodies" / RIG["model"]
STATUS = PROJECT_DIR / "Saved" / "canai_build.json"
LEVEL = "/Game/US1549/L_US1549"
MESH_DIR = "/Game/US1549/A320"
SEQ_DIR = "/Game/US1549/Seq"
GOOGLE_ION_ASSET = 2275207
ORIGIN_LLH = (-73.99, 40.80, 0.0)  # lon, lat, h: the Hudson ditch area; flights span ~25 km, fine with LWC
GEOID_EXPECTED = (-36.0, -28.0)
GEOID_FALLBACK = -32.6
# One surface reference per site (lon, lat, sim ground MSL m). Hudson: Sully's ditch point (water).
# LGA: rwy 13 touchdown of the lga_nodelay success. TEB: airport reference point (runway intersection).
SITES = {
    "hudson": (-73.9910, 40.7917, 0.0),
    "lga": (-73.8687, 40.7776, 3.82),
    "teb": (-74.0608, 40.8501, 2.23),
}
# preroll_s: the sequence starts this long before window_s so Cesium streams tiles along the real flight path while
# those frames render; ue_render drops them (canai_build.json sequences[].keep_from)
DEFAULT_REQUEST = {"flights": ["chip_hudson_delay35"], "window_s": None, "preroll_s": 20.0,
                   "chase": {"back_m": 60, "right_m": 18, "up_m": 12}}

_state: dict = {}


def log(msg: str):
    unreal.log(f"[CANAI] {msg}")
    _state.setdefault("log", []).append(msg)


def save_status(**kw):
    _state.update(kw)
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps({k: v for k, v in _state.items() if not k.startswith("_")}, indent=2, default=str),
                      encoding="utf-8")


def site_of(fid: str) -> str:
    return next((s for s in SITES if s in fid), "hudson")


def les():
    return unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)


def eas():
    return unreal.get_editor_subsystem(unreal.EditorActorSubsystem)


def find_actor(label: str):
    return next((a for a in eas().get_all_level_actors() if a.get_actor_label() == label), None)


def spawn(cls, label: str, loc=unreal.Vector(0, 0, 0)):
    a = find_actor(label)
    if a is None:
        a = eas().spawn_actor_from_class(cls, loc)
        a.set_actor_label(label)
    return a


# ---------------------------------------------------------------- 1. level, georeference, tiles, sun
def setup_georeference():
    """One georeference for everything: Cesium's own default one (tagged DEFAULT_GEOREFERENCE), which the tileset and
    the CesiumSunSky globe anchor resolve to on their own. A separately spawned georeference lost that race once: the
    tiles and sky sat at Cesium's default origin (Denver, 2250 m) while the aircraft used ours."""
    world = unreal.EditorLevelLibrary.get_editor_world()
    geo = unreal.CesiumGeoreference.get_default_georeference(world)
    for a in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.CesiumGeoreference):
        if a != geo:
            log(f"removing extra georeference {a.get_actor_label()}")
            eas().destroy_actor(a)
    geo.set_editor_property("origin_placement", unreal.OriginPlacement.CARTOGRAPHIC_ORIGIN)
    geo.set_origin_longitude_latitude_height(unreal.Vector(*ORIGIN_LLH))
    o = (geo.get_editor_property("origin_longitude"), geo.get_editor_property("origin_latitude"), geo.get_editor_property("origin_height"))
    if abs(o[0] - ORIGIN_LLH[0]) > 1e-6 or abs(o[1] - ORIGIN_LLH[1]) > 1e-6:
        raise RuntimeError(f"georeference origin did not take: {o}")
    log(f"georeference {geo.get_actor_label()} origin lon/lat/h {o}")
    return geo


def setup_level():
    if unreal.EditorAssetLibrary.does_asset_exist(LEVEL):
        les().load_level(LEVEL)
    else:
        les().new_level(LEVEL)
    try:  # Cesium: world bounds checks kill actors far from the origin
        unreal.EditorLevelLibrary.get_editor_world().get_world_settings().set_editor_property("enable_world_bounds_checks", False)
    except Exception as e:  # noqa: BLE001
        log(f"could not disable world bounds checks: {e!r}")
    geo = setup_georeference()
    secrets_p = PROJECT_DIR / "secrets.json"
    secrets = json.loads(secrets_p.read_text(encoding="utf-8")) if secrets_p.exists() else {}
    tiles = None
    if secrets.get("cesium_ion_token") or secrets.get("google_maps_key"):
        tiles = spawn(unreal.Cesium3DTileset, "Google3DTiles")
        if secrets.get("cesium_ion_token"):
            tiles.set_editor_property("tileset_source", unreal.TilesetSource.FROM_CESIUM_ION)
            tiles.set_editor_property("ion_asset_id", GOOGLE_ION_ASSET)
            tiles.set_editor_property("ion_access_token", secrets["cesium_ion_token"])
        else:
            tiles.set_editor_property("tileset_source", unreal.TilesetSource.FROM_URL)
            tiles.set_editor_property("url", f"https://tile.googleapis.com/v1/3dtiles/root.json?key={secrets['google_maps_key']}")
        tiles.set_editor_property("georeference", geo)
        tiles.set_editor_property("maximum_screen_space_error", 16.0)   # Cesium default: 4 and 8 asked ~3000 tiles for a river-level view and never refined
        for k, v in (("maximum_simultaneous_tile_loads", 64), ("loading_descendant_limit", 64), ("forbid_holes", False),
                     ("preload_siblings", False), ("maximum_cached_bytes", 1024 ** 3)):
            try:  # stream harder (offline render); forbid_holes held refined tiles back until every sibling loaded
                tiles.set_editor_property(k, v)
            except Exception as e:  # noqa: BLE001
                log(f"tileset {k}: {e!r}")
        tiles.set_editor_property("show_credits_on_screen", True)  # Google attribution in every frame
        log("tiles: Google Photorealistic 3D Tiles " + ("via Cesium ion" if secrets.get("cesium_ion_token") else "via Map Tiles API"))
    else:
        log("tiles: SKIPPED (no C:/UE/CanAI_Render/secrets.json) - building aircraft/sequence only")
    sun = spawn(unreal.CesiumSunSky, "CesiumSunSky")
    for k, v in (("year", 2009), ("month", 1), ("day", 15), ("solar_time", 15.0 + 27.0 / 60.0),
                 ("time_zone", -5.0), ("use_daylight_saving_time", False)):
        sun.set_editor_property(k, v)
    sun.update_sun()
    spawn(unreal.VolumetricCloud, "VolumetricCloud")
    fog = spawn(unreal.ExponentialHeightFog, "HeightFog")
    fc = fog.get_component_by_class(unreal.ExponentialHeightFogComponent)
    # 2009-01-15 ~15:30 EST: clear and cold, 10 SM visibility (KLGA METAR): a light haze, not the default 0.02 murk
    fc.set_editor_property("fog_density", 0.002)
    fc.set_editor_property("fog_height_falloff", 0.05)
    _state["_geo"], _state["_tiles"] = geo, tiles


# ---------------------------------------------------------------- 1b. water overlay
# Google's river surface is a mosaic of satellite imagery (teal/blue/grey seams in the first renders) with no
# reflections or waves. A reflective plane just above it hides that; land and piers rise above it and cut the
# shoreline naturally. Flat, so it is only valid near its centre (Earth curvature: 0.7 m drop at 3 km, 31 m at 20 km)
# -> one plane per site, levelled to local up there.
WATER_MAT = "/Game/US1549/M_RiverWater_v2"  # v2: radial dithered fade so the square's edges never show (strike shot)
WATER_FADE_M = (2000.0, 3900.0)  # full water inside, Google's own water outside; plane half-size is 4000 m
WATER_NORMAL = "/Water/Textures/Normals/T_Water_TilingNormal_Waves_02"
WATER = {"hudson": {"size_m": 8000.0, "above_tiles_m": 0.3}}


def water_material():
    if unreal.EditorAssetLibrary.does_asset_exist(WATER_MAT):
        return unreal.load_asset(WATER_MAT)
    mel = unreal.MaterialEditingLibrary
    folder, name = WATER_MAT.rsplit("/", 1)
    mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, folder, unreal.Material, unreal.MaterialFactoryNew())
    tex = unreal.load_asset(WATER_NORMAL)

    def node(cls, x, y, **props):
        e = mel.create_material_expression(mat, cls, x, y)
        for k, v in props.items():
            e.set_editor_property(k, v)
        return e

    wp = node(unreal.MaterialExpressionWorldPosition, -1600, 0)
    xy = node(unreal.MaterialExpressionComponentMask, -1400, 0, r=True, g=True, b=False, a=False)
    mel.connect_material_expressions(wp, "", xy, "")
    t = node(unreal.MaterialExpressionTime, -1400, 300)
    layers = []
    for i, (tile_cm, speed) in enumerate(((800.0, (0.020, 0.012)), (2300.0, (-0.008, 0.015)))):
        d = node(unreal.MaterialExpressionDivide, -1200, i * 250, const_b=tile_cm)
        mel.connect_material_expressions(xy, "", d, "A")
        v = node(unreal.MaterialExpressionConstant2Vector, -1200, 400 + i * 150, r=speed[0], g=speed[1])
        m = node(unreal.MaterialExpressionMultiply, -1000, 300 + i * 150)
        mel.connect_material_expressions(t, "", m, "A")
        mel.connect_material_expressions(v, "", m, "B")
        a = node(unreal.MaterialExpressionAdd, -900, i * 250)
        mel.connect_material_expressions(d, "", a, "A")
        mel.connect_material_expressions(m, "", a, "B")
        ts = node(unreal.MaterialExpressionTextureSample, -700, i * 250, texture=tex,
                  sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
        mel.connect_material_expressions(a, "", ts, "UVs")
        layers.append(ts)
    s2 = node(unreal.MaterialExpressionAdd, -450, 100)
    mel.connect_material_expressions(layers[0], "RGB", s2, "A")
    mel.connect_material_expressions(layers[1], "RGB", s2, "B")
    flat = node(unreal.MaterialExpressionConstant3Vector, -450, 300, constant=unreal.LinearColor(0, 0, 1, 1))
    lp = node(unreal.MaterialExpressionLinearInterpolate, -300, 150, const_alpha=0.45)  # soften: river chop, not sea
    mel.connect_material_expressions(flat, "", lp, "A")
    mel.connect_material_expressions(s2, "", lp, "B")
    nrm = node(unreal.MaterialExpressionNormalize, -150, 150)
    mel.connect_material_expressions(lp, "", nrm, "")
    mel.connect_material_property(nrm, "", unreal.MaterialProperty.MP_NORMAL)
    base = node(unreal.MaterialExpressionConstant3Vector, -300, -250, constant=unreal.LinearColor(0.018, 0.030, 0.030, 1))
    mel.connect_material_property(base, "", unreal.MaterialProperty.MP_BASE_COLOR)
    rough = node(unreal.MaterialExpressionConstant, -300, -120, r=0.05)
    mel.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
    spec = node(unreal.MaterialExpressionConstant, -300, -50, r=0.5)
    mel.connect_material_property(spec, "", unreal.MaterialProperty.MP_SPECULAR)
    # radial fade from the plane centre: opacity 1 inside WATER_FADE_M[0], 0 at [1]; masked + dithered, so the
    # temporal samples average it into a soft blend into the tiles' water (v1: hard square edges seen from altitude)
    mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED)
    mat.set_editor_property("dither_opacity_mask", True)
    op = node(unreal.MaterialExpressionObjectPositionWS, -1600, 600)
    dist = node(unreal.MaterialExpressionDistance, -1400, 600)
    mel.connect_material_expressions(wp, "", dist, "A")
    mel.connect_material_expressions(op, "", dist, "B")
    r0, r1 = (r * 100.0 for r in WATER_FADE_M)
    sub = node(unreal.MaterialExpressionSubtract, -1200, 600, const_b=r0)
    mel.connect_material_expressions(dist, "", sub, "A")
    div = node(unreal.MaterialExpressionDivide, -1050, 600, const_b=r1 - r0)
    mel.connect_material_expressions(sub, "", div, "A")
    om = node(unreal.MaterialExpressionOneMinus, -900, 600)
    mel.connect_material_expressions(div, "", om, "")
    sat = node(unreal.MaterialExpressionSaturate, -750, 600)
    mel.connect_material_expressions(om, "", sat, "")
    mel.connect_material_property(sat, "", unreal.MaterialProperty.MP_OPACITY_MASK)
    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    log(f"created {WATER_MAT}")
    return mat


def setup_water():
    geo, mat = _state["_geo"], water_material()
    plane = unreal.load_asset("/Engine/BasicShapes/Plane")  # 100 x 100 cm
    for site, cfg in WATER.items():
        lon, lat, g = SITES[site]
        h = g + _state["offsets"][site] + cfg["above_tiles_m"]  # ellipsoid height of the overlay
        loc = geo.transform_longitude_latitude_height_position_to_unreal(unreal.Vector(lon, lat, h))
        rot = geo.transform_east_south_up_rotator_to_unreal(unreal.Rotator(0, 0, 0), loc)
        a = spawn(unreal.StaticMeshActor, f"Water_{site}")
        c = a.static_mesh_component
        c.set_static_mesh(plane)
        c.set_material(0, mat)
        c.set_editor_property("cast_shadow", False)
        k = cfg["size_m"]  # metres -> plane scale (plane is 1 m)
        a.set_actor_location_and_rotation(loc, rot, False, False)
        a.set_actor_scale3d(unreal.Vector(k, k, 1))
        log(f"water overlay {site}: {cfg['size_m']/1000:.0f} km plane at ellipsoid h {h:.2f} m")


# ---------------------------------------------------------------- 2. aircraft
# Static bind-pose bakes (replay/bake_static_gltf.py): the skeletal import assembled the parts from the skeleton's
# rest pose, so the fuselage, fin and nose came apart. Two meshes, gear down and gear up, swapped by gear_pos.
STATIC = json.loads((REPO / "video_editor" / "plane_bodies" / "a320_static.json").read_text(encoding="utf-8"))
MESHES = {"GearDown": REPO / STATIC["gltf"], "GearUp": REPO / STATIC["gltf_gearup"]}


def import_static(tag: str, src: Path):
    dest = f"{MESH_DIR}/{tag}_{STATIC.get('version', 'v0')}"  # a new bake (textures, pose) imports fresh
    def find():
        if not unreal.EditorAssetLibrary.does_directory_exist(dest):
            return None
        found = [unreal.EditorAssetLibrary.load_asset(a) for a in unreal.EditorAssetLibrary.list_assets(dest, recursive=True)]
        found = [m for m in found if isinstance(m, unreal.StaticMesh)]
        return max(found, key=lambda m: m.get_bounding_box().max.x - m.get_bounding_box().min.x) if found else None
    mesh = find()
    if mesh is None:
        task = unreal.AssetImportTask()
        task.set_editor_property("filename", str(src))
        task.set_editor_property("destination_path", dest)
        task.set_editor_property("automated", True)
        task.set_editor_property("replace_existing", True)
        task.set_editor_property("save", True)
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        log(f"imported {src.name} -> {dest}: {len(list(task.get_editor_property('imported_object_paths')))} objects")
        mesh = find()
    if mesh is None:
        raise RuntimeError(f"no StaticMesh under {dest} after importing {src}")
    full_detail(mesh, dest)
    return mesh


def full_detail(mesh, folder: str):
    """The glTF import turns Nanite on, and the renders drew Nanite's fallback (3.2k of 75.8k vertices: octagonal
    engine intakes, faceted nose). 114k triangles is cheap as a plain mesh, so Nanite goes off. The 4K normal maps
    were resident at 32x32 when the editor started, so the aircraft's textures stay fully loaded instead of streaming."""
    sms = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    ns = mesh.get_editor_property("nanite_settings")
    if ns.get_editor_property("enabled"):
        ns.set_editor_property("enabled", False)
        sms.set_nanite_settings(mesh, ns, apply_changes=True)
        unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    for a in unreal.EditorAssetLibrary.list_assets(folder, recursive=True):
        t = unreal.EditorAssetLibrary.load_asset(a)
        if isinstance(t, unreal.Texture2D) and not t.get_editor_property("never_stream"):
            t.set_editor_property("never_stream", True)
            unreal.EditorAssetLibrary.save_loaded_asset(t)
    log(f"{mesh.get_name()}: nanite {mesh.get_editor_property('nanite_settings').get_editor_property('enabled')}, "
        f"LOD0 vertices {sms.get_number_verts(mesh, 0)}")


def axis_mapping(mesh, tag: str):
    """3x3 M (rows = Unreal mesh axes, cols = glTF axes) and units/m, from the bounding box alone: the extents
    (span 34.1, height 11.9, length 37.8 m) identify the axes; the asymmetric min/max identify the signs of up and
    forward; the span sign follows from handedness (glTF is right-handed, Unreal left-handed: det = -1)."""
    b = mesh.get_bounding_box()
    umin, umax = [b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.max.z]
    key = "bounds_gearup" if tag == "GearUp" else "bounds"
    glo, ghi = STATIC[f"{key}_min_m"], STATIC[f"{key}_max_m"]
    gext = [h - l for l, h in zip(glo, ghi)]
    uext = [h - l for l, h in zip(umin, umax)]
    unit = max(uext) / max(gext)
    M = [[0.0] * 3 for _ in range(3)]
    used, sym_rows = set(), []
    for u in range(3):
        a = min((k for k in range(3) if k not in used), key=lambda k: abs(uext[u] / unit - gext[k]))
        if abs(uext[u] / unit - gext[a]) > 0.1:
            raise RuntimeError(f"mesh extents {uext} do not match glTF extents {gext} (x{unit:.1f})")
        used.add(a)
        lo_u, hi_u = umin[u] / unit, umax[u] / unit
        plus = abs(lo_u - glo[a]) + abs(hi_u - ghi[a])
        minus = abs(lo_u + ghi[a]) + abs(hi_u + glo[a])
        if abs(glo[a] + ghi[a]) < 0.05:  # symmetric axis (span): sign from handedness below
            sym_rows.append((u, a))
            M[u][a] = 1.0
        elif min(plus, minus) > 0.1:
            raise RuntimeError(f"mesh axis {u} bounds {lo_u:.2f}..{hi_u:.2f} m do not match glTF axis {a} "
                               f"{glo[a]:.2f}..{ghi[a]:.2f} (translated on import?)")
        else:
            M[u][a] = 1.0 if plus <= minus else -1.0
    det = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
           + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
    if det > 0 and sym_rows:
        u, a = sym_rows[0]
        M[u][a] = -1.0
    return M, unit


def to_mesh(M, unit, v):
    return unreal.Vector(*[unit * sum(M[u][a] * v[a] for a in range(3)) for u in range(3)])


def setup_aircraft():
    for old in ("A320",):  # the skeletal version from earlier builds
        a = find_actor(old)
        if a is not None:
            eas().destroy_actor(a)
    pivot = spawn(unreal.StaticMeshActor, "A320_Pivot")
    pivot.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    bodies, rig = {}, None
    for tag, src in MESHES.items():
        mesh = import_static(tag, src)
        M, unit = axis_mapping(mesh, tag)
        fwd = to_mesh(M, 1.0, STATIC["axes_gltf"]["forward"])
        up = to_mesh(M, 1.0, STATIC["axes_gltf"]["up"])
        cg = to_mesh(M, unit, STATIC["cg_m"])
        q = unreal.MathLibrary.make_rot_from_xz(fwd, up)  # rotation taking +X->fwd, +Z->up
        rel_rot = unreal.MathLibrary.invert_transform(unreal.Transform(rotation=q))
        rel = unreal.Transform(location=vmul(rel_rot.transform_location(cg), -1.0), rotation=rel_rot.rotation.rotator())
        scale = 100.0 / unit
        if abs(scale - 1.0) > 0.02:
            rel.scale3d = unreal.Vector(scale, scale, scale)
            rel.translation = vmul(rel.translation, scale)
            log(f"{tag}: model scale corrected x{scale:.3f} (imported at {unit:.1f} uu/m)")
        body = spawn(unreal.StaticMeshActor, f"A320_{tag}")
        comp = body.static_mesh_component
        comp.set_mobility(unreal.ComponentMobility.MOVABLE)
        comp.set_static_mesh(mesh)
        body.detach_from_actor()
        body.attach_to_actor(pivot, "", unreal.AttachmentRule.KEEP_RELATIVE, unreal.AttachmentRule.KEEP_RELATIVE,
                             unreal.AttachmentRule.KEEP_RELATIVE, False)
        body.root_component.set_relative_transform(rel, False, False)
        bodies[tag] = {"actor": body, "M": M, "unit": unit, "rel": rel}
        rig = {"mapping_rows_ue_cols_gltf": M, "uu_per_m": unit, "fwd_mesh": [fwd.x, fwd.y, fwd.z],
               "up_mesh": [up.x, up.y, up.z], "rel_location": [rel.translation.x, rel.translation.y, rel.translation.z],
               "rel_rotation": str(rel.rotation.rotator())}
        log(f"{tag}: mesh {mesh.get_path_name()} mapping {M} {unit:.1f} uu/m fwd {fwd} up {up}")
    save_status(rig=rig)
    _state["_pivot"], _state["_bodies"] = pivot, bodies
    setup_fans(pivot, bodies["GearDown"])
    setup_surfaces(pivot, bodies["GearDown"])


def setup_fans(pivot, body):
    """Fans are separate meshes (bake_static_gltf: the Engine.L/R joints, origin at the fan centre) shared by both gear
    meshes. Each hangs from a hub actor at the fan centre in the aircraft frame (+X forward), whose roll is keyed."""
    _state["_fan_hubs"] = {}
    for side in ("L", "R"):
        info = STATIC.get(f"fan_{side}")
        if not info:
            log("no separate fan meshes in this bake: fans do not spin")
            return
        mesh = import_static(f"Fan{side}", REPO / info["gltf"])
        hub = spawn(unreal.StaticMeshActor, f"A320_FanHub_{side}")
        hub.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        hub.attach_to_actor(pivot, "", unreal.AttachmentRule.KEEP_RELATIVE, unreal.AttachmentRule.KEEP_RELATIVE,
                            unreal.AttachmentRule.KEEP_RELATIVE, False)
        hub_loc = body["rel"].transform_location(to_mesh(body["M"], body["unit"], info["centre_m"]))
        hub.root_component.set_relative_transform(unreal.Transform(location=hub_loc), False, False)
        fan = spawn(unreal.StaticMeshActor, f"A320_Fan_{side}")
        fan.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        fan.static_mesh_component.set_static_mesh(mesh)
        fan.attach_to_actor(hub, "", unreal.AttachmentRule.KEEP_RELATIVE, unreal.AttachmentRule.KEEP_RELATIVE,
                            unreal.AttachmentRule.KEEP_RELATIVE, False)
        fan.root_component.set_relative_transform(
            unreal.Transform(location=unreal.Vector(0, 0, 0), rotation=body["rel"].rotation.rotator(), scale=body["rel"].scale3d),
            False, False)
        _state["_fan_hubs"][side] = (hub, hub_loc)
        log(f"fan {side}: hub at {hub_loc} (aircraft frame, cm)")


FAN_STOP_TAU_S = 0.8  # after water contact the fans ingest water and stop (artistic, disclose)


def key_fans(seq, rows, fps):
    """Hub roll = cumulative fan angle from N1 fan rpm (render/fx/engines.csv, the FDR engine model on the strike time
    base; held past its end, so the sim flights get Sully's windmill speeds). Keys are linear and NOT unwrapped: at
    4000 rpm a frame is 800 deg, and the render's temporal sub-samples interpolate it into a motion-blurred disc.
    CFM56 fans turn clockwise seen from behind = +roll about the forward axis."""
    hubs = _state.get("_fan_hubs")
    if not hubs:
        return
    eng = read_csv_rows(FX_DIR_DATA / "engines.csv")
    et0, dt = eng[0]["t_s"], 1.0 / fps
    for side, (hub, hub_loc) in hubs.items():
        ang, rpm_prev, keys = 0.0, None, []
        for r in rows:
            k = int(round((r["t_s"] - et0) * fps))
            rpm = eng[min(max(k, 0), len(eng) - 1)][f"fan_rpm_{side.lower()}"]
            if r.get("slide") and rpm_prev is not None:
                rpm = rpm_prev * math.exp(-dt / FAN_STOP_TAU_S)
            rpm_prev = rpm
            keys.append(ang)
            ang += rpm / 60.0 * 360.0 * dt
        b = seq.add_possessable(hub)
        sec = b.add_track(unreal.MovieScene3DTransformTrack).add_section()
        sec.set_range(0, len(rows))
        by = {str(c.get_editor_property("channel_name")): c for c in sec.get_all_channels()}
        for name, v in (("Location.X", hub_loc.x), ("Location.Y", hub_loc.y), ("Location.Z", hub_loc.z),
                        ("Rotation.Y", 0.0), ("Rotation.Z", 0.0), ("Scale.X", 1.0), ("Scale.Y", 1.0), ("Scale.Z", 1.0)):
            if name in by:  # unkeyed channels of a new section can default to 0 (scale 0 hides the fan)
                by[name].add_key(unreal.FrameNumber(0), v)
        roll = by["Rotation.X"]
        for i, a in enumerate(keys):
            try:
                roll.add_key(unreal.FrameNumber(i), a, interpolation=unreal.MovieSceneKeyInterpolation.LINEAR)
            except TypeError:
                roll.add_key(unreal.FrameNumber(i), a)
        log(f"fan {side}: {keys[-1] / 360:.0f} revolutions over {len(rows)} frames")


# ---------------------------------------------------------------- 2b. moving control surfaces
# bake_static_gltf: flaps, slats, ailerons and elevators are separate meshes (one glTF, one node per part, origin at
# the part's pivot) with their motion in a320_static.json "surfaces" (glTF body space). Each hangs from a hub actor at
# its pivot in the aircraft frame, like the fans; the hub's location + rotation are keyed from the flight row.
# Sign: the bake's convention is + = trailing edge down (aileron: + = roll right). The sim flights already use it; the
# FDR's aileron and elevator are + = trailing edge UP (aileron_deg vs roll rate r = -0.21, elevator_deg vs pitch rate
# r = +0.37; the sims give +0.4..0.7 and -0.1..-0.4).
SURFACE_SIGN = {"sully_fdr": -1.0}
# The sim flights write slat_deg = 0 throughout; derive it from flap_deg with the A320 lever schedule
# (CONF 1+F 18/10, 2 22/15, 3 22/20, FULL 27/35) when a window has flaps but no slats. Disclose.
SLAT_FROM_FLAP = ((0.0, 0.0), (10.0, 18.0), (15.0, 22.0), (20.0, 22.0), (35.0, 27.0))


def _interp(x, pts):
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def _qrot(q, v):
    x, y, z, w = _qmul(_qmul(q, (v[0], v[1], v[2], 0.0)), (-q[0], -q[1], -q[2], q[3]))
    return (x, y, z)


def import_parts(tag: str, src: Path):
    """A multi-mesh bake (one node per part): one import, so the parts share one material/texture set.
    Returns {asset name: StaticMesh}."""
    dest = f"{MESH_DIR}/{tag}_{STATIC.get('version', 'v0')}"

    def find():
        if not unreal.EditorAssetLibrary.does_directory_exist(dest):
            return {}
        found = [unreal.EditorAssetLibrary.load_asset(a) for a in unreal.EditorAssetLibrary.list_assets(dest, recursive=True)]
        return {m.get_name(): m for m in found if isinstance(m, unreal.StaticMesh)}
    meshes = find()
    if not meshes:
        task = unreal.AssetImportTask()
        task.set_editor_property("filename", str(src))
        task.set_editor_property("destination_path", dest)
        task.set_editor_property("automated", True)
        task.set_editor_property("replace_existing", True)
        task.set_editor_property("save", True)
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        meshes = find()
        log(f"imported {src.name} -> {dest}: {len(meshes)} static meshes")
    for m in meshes.values():
        full_detail(m, dest)
    return meshes


def setup_surfaces(pivot, body):
    _state["_surfaces"] = []
    info = STATIC.get("surfaces")
    if not info:
        log("no separate control surfaces in this bake: flaps stay at the bind pose (FULL)")
        return
    meshes = import_parts("Surfaces", REPO / info["gltf"])
    M, unit, rel = body["M"], body["unit"], body["rel"]
    for p in info["parts"]:
        hits = [m for n, m in meshes.items() if n == p["name"] or n.endswith("_" + p["name"])]
        if len(hits) != 1:
            raise RuntimeError(f"surface {p['name']}: {len(hits)} meshes match in {sorted(meshes)}")
        hub = spawn(unreal.StaticMeshActor, f"A320_{p['name']}_Hub")
        hub.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        hub.attach_to_actor(pivot, "", unreal.AttachmentRule.KEEP_RELATIVE, unreal.AttachmentRule.KEEP_RELATIVE,
                            unreal.AttachmentRule.KEEP_RELATIVE, False)
        hub_loc = rel.transform_location(to_mesh(M, unit, p["pivot_m"]))
        hub.root_component.set_relative_transform(unreal.Transform(location=hub_loc), False, False)
        part = spawn(unreal.StaticMeshActor, f"A320_{p['name']}")
        part.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        part.static_mesh_component.set_static_mesh(hits[0])
        part.attach_to_actor(hub, "", unreal.AttachmentRule.KEEP_RELATIVE, unreal.AttachmentRule.KEEP_RELATIVE,
                             unreal.AttachmentRule.KEEP_RELATIVE, False)
        part.root_component.set_relative_transform(
            unreal.Transform(location=unreal.Vector(0, 0, 0), rotation=rel.rotation.rotator(), scale=rel.scale3d),
            False, False)
        _state["_surfaces"].append((p, hub))
    log(f"control surfaces: {len(_state['_surfaces'])} parts")


def surface_pose(p, r, sign, derive_slats):
    """(rotation quat xyzw, pivot m) in glTF body space for one part at one flight row."""
    if p["kind"] == "hinge":
        deg = sign * p["gain"] * r.get(p["input"], 0.0)
        h = math.radians(deg) / 2
        ax = p["axis_m"]
        return (ax[0] * math.sin(h), ax[1] * math.sin(h), ax[2] * math.sin(h), math.cos(h)), p["pivot_m"]
    val = r.get(p["input"], 0.0)
    if p["input"] == "slat_deg" and derive_slats:
        val = _interp(r.get("flap_deg", 0.0), SLAT_FROM_FLAP)
    tab = p["table"]
    k = min(max(val / p["full_deg"], 0.0), 1.0) * (len(tab) - 1)
    i = min(int(k), len(tab) - 2)
    f = k - i
    a, b = tab[i], tab[i + 1]
    qa, qb = a[1:5], b[1:5]
    if sum(x * y for x, y in zip(qa, qb)) < 0:
        qb = [-x for x in qb]
    q = [x + (y - x) * f for x, y in zip(qa, qb)]
    n = math.sqrt(sum(x * x for x in q))
    return tuple(x / n for x in q), [x + (y - x) * f for x, y in zip(a[5:8], b[5:8])]


def key_surfaces(seq, rows, fid):
    parts = _state.get("_surfaces")
    if not parts:
        return
    body = _state["_bodies"]["GearDown"]
    M, unit, rel = body["M"], body["unit"], body["rel"]
    relq = (rel.rotation.x, rel.rotation.y, rel.rotation.z, rel.rotation.w)
    sign = SURFACE_SIGN.get(fid, 1.0)
    derive = max(r.get("slat_deg", 0.0) for r in rows) == 0.0 and max(r.get("flap_deg", 0.0) for r in rows) > 0.0
    for p, hub in parts:
        locs, rots = [], []
        for r in rows:
            q, piv = surface_pose(p, r, sign, derive)
            # glTF -> mesh axes: M is a reflection (det -1), so a rotation about v by a becomes one about -Mv by a
            v = to_mesh(M, 1.0, q[:3])
            qm = (-v.x, -v.y, -v.z, q[3])
            v = _qrot(relq, qm[:3])  # mesh -> aircraft frame (the body's relative rotation)
            rots.append(unreal.Quat(v[0], v[1], v[2], qm[3]).rotator())
            locs.append(rel.transform_location(to_mesh(M, unit, piv)))
        key_part(seq.add_possessable(hub), locs, rots)
    flap = [r.get("flap_deg", 0.0) for r in rows]
    log(f"surfaces: {len(parts)} parts keyed over {len(rows)} frames, flaps {min(flap):.0f}..{max(flap):.0f} deg, "
        f"surface sign {sign:+.0f}, slats {'from the flap schedule' if derive else 'from slat_deg'}")


def key_part(binding, locs, rots, eps=0.02):
    """Transform keys, skipping frames where nothing moved more than eps (cm / deg) since the last key; scale keyed
    to 1 (unkeyed channels of a new section can default to 0)."""
    sec = binding.add_track(unreal.MovieScene3DTransformTrack).add_section()
    sec.set_range(0, len(locs))
    by = {str(c.get_editor_property("channel_name")): c for c in sec.get_all_channels()}
    for name in ("Scale.X", "Scale.Y", "Scale.Z"):
        if name in by:
            by[name].add_key(unreal.FrameNumber(0), 1.0)
    ch = [by[n] for n in ("Location.X", "Location.Y", "Location.Z", "Rotation.X", "Rotation.Y", "Rotation.Z")]
    vals = [(l.x, l.y, l.z, r.roll, r.pitch, r.yaw) for l, r in zip(locs, rots)]
    last = None
    for i, v in enumerate(vals):
        nxt = vals[i + 1] if i + 1 < len(vals) else None
        if last is not None and nxt is not None and max(abs(a - b) for a, b in zip(v, last)) < eps \
                and max(abs(a - b) for a, b in zip(nxt, last)) < eps:
            continue
        for c, x in zip(ch, v):
            c.add_key(unreal.FrameNumber(i), x)
        last = v


def engine_world(tag: str, side: str):
    b = _state["_bodies"][tag]
    p = to_mesh(b["M"], b["unit"], STATIC[f"engine_{side}_m"])
    return _state["_pivot"].get_actor_transform().transform_location(b["rel"].transform_location(p))


def vsub(a, b):
    return unreal.Vector(a.x - b.x, a.y - b.y, a.z - b.z)


def vadd(a, b):
    return unreal.Vector(a.x + b.x, a.y + b.y, a.z + b.z)


def vmul(a, k):
    return unreal.Vector(a.x * k, a.y * k, a.z * k)


def vnorm(a):
    n = math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z)
    return vmul(a, 1.0 / n), n


# ---------------------------------------------------------------- 3. tile offsets (async)
CROSS = ((0, 0), (15, 0), (-15, 0), (0, 15), (0, -15))  # a 5-point cross (+-15 m); the median ignores a boat or a sign
SITE_WAIT_S = (6.0, 120.0)  # min settle time, max wait per site


def start_sampling():
    """Ground height per site by line traces against the tile collision meshes (CesiumSampleHeightMostDetailed is
    Blueprint-internal, so not callable from Python). The editor camera is parked over each site so Cesium streams
    the full-detail tiles there before tracing."""
    rp = PROJECT_DIR / "build_request.json"
    skip = rp.exists() and json.loads(rp.read_text(encoding="utf-8")).get("skip_sampling")
    if _state["_tiles"] is None or skip:
        _state["offsets"] = {s: GEOID_FALLBACK for s in SITES}
        log(f"no tiles: using fallback offsets {_state['offsets']}")
        return False
    # Cesium streams for the editor viewport only while it renders: a launched editor sits in the background, where it
    # throttles and stops redrawing, so tiles never loaded (load 0% for 120 s). Keep it rendering.
    try:
        unreal.get_default_object(unreal.EditorPerformanceSettings).set_editor_property("throttle_cpu_when_not_foreground", False)
    except Exception as e:  # noqa: BLE001
        log(f"could not disable background throttling: {e!r}")
    for fn in ("editor_set_viewport_realtime",):
        for owner in (unreal.get_editor_subsystem(unreal.LevelEditorSubsystem), unreal.EditorLevelLibrary):
            if hasattr(owner, fn):
                try:
                    getattr(owner, fn)(True)
                    log(f"viewport realtime via {type(owner).__name__}.{fn}")
                    break
                except Exception as e:  # noqa: BLE001
                    log(f"{fn} failed: {e!r}")
    _state["_sites"], _state["_raw"], _state["offsets"] = list(SITES), {}, {}
    _state["_sample_started"] = time.time()
    begin_site()
    return True


def llh_to_ue(lon, lat, h):
    return _state["_geo"].transform_longitude_latitude_height_position_to_unreal(unreal.Vector(lon, lat, h))


def begin_site():
    s = _state["_sites"][0]
    lon, lat, _ = SITES[s]
    loc = llh_to_ue(lon, lat, GEOID_FALLBACK + 250.0)
    rot = _state["_geo"].transform_east_south_up_rotator_to_unreal(unreal.Rotator(roll=0.0, pitch=-89.0, yaw=0.0), loc)
    unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).set_level_viewport_camera_info(loc, rot)
    _state["_site_t0"], _state["_next_try"] = time.time(), time.time() + SITE_WAIT_S[0]
    log(f"sampling {s}: camera parked 250 m above, waiting for tiles")


def load_progress():
    try:
        return float(_state["_tiles"].get_editor_property("load_progress"))
    except Exception:  # noqa: BLE001
        return -1.0


def trace_site(s):
    lon, lat, _ = SITES[s]
    world = unreal.EditorLevelLibrary.get_editor_world()
    ignore = [a for a in [_state.get("_pivot")] + [b["actor"] for b in _state.get("_bodies", {}).values()] if a is not None]
    hs = []
    for dx, dy in CROSS:
        lo = lon + dx / (111320.0 * math.cos(math.radians(lat)))
        la = lat + dy / 110540.0
        hit = unreal.SystemLibrary.line_trace_single(world, llh_to_ue(lo, la, 300.0), llh_to_ue(lo, la, -150.0),
                                                     unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, True, ignore,
                                                     unreal.DrawDebugTrace.NONE, True)
        if hit is None:
            continue
        t = hit.to_tuple()
        if not t[0]:
            continue
        hs.append(_state["_geo"].transform_unreal_position_to_longitude_latitude_height(t[5]).z)
    return sorted(hs)


def sample_tick():
    s = _state["_sites"][0]
    now = time.time()
    if now < _state["_next_try"]:
        return
    waited = now - _state["_site_t0"]
    prog = load_progress()
    hs = trace_site(s) if (prog >= 99.9 or prog < 0 or waited > 30) else []
    if len(hs) >= 3 or waited > SITE_WAIT_S[1]:
        finish_site(s, hs, prog, waited)
        _state["_sites"].pop(0)
        if _state["_sites"]:
            begin_site()
        else:
            save_status(offsets=_state["offsets"], samples=_state["_raw"])
            log(f"tile offsets (ellipsoid - sim MSL, m): {_state['offsets']}")
            _state["_phase"] = "sequences"
    else:
        if int(waited) // 20 != int(waited - 2.0) // 20:
            log(f"  {s}: {waited:.0f} s, tileset load {prog:.0f}%, hits {len(hs)}")
        _state["_next_try"] = now + 2.0


def finish_site(s, hs, prog, waited):
    if not hs:
        o = GEOID_FALLBACK
        log(f"{s}: no tile hit after {waited:.0f} s (load {prog:.0f}%), fallback offset {o:.2f}")
    else:
        h = hs[len(hs) // 2]
        o = h - SITES[s][2]
        _state["_raw"][s] = hs
        log(f"{s}: {len(hs)} hits, median ellipsoid h {h:.2f} m after {waited:.0f} s (load {prog:.0f}%)")
        if not (GEOID_EXPECTED[0] <= o <= GEOID_EXPECTED[1]):
            log(f"{s}: offset {o:.2f} m outside {GEOID_EXPECTED} (hit a structure?) -> fallback {GEOID_FALLBACK:.2f}")
            o = GEOID_FALLBACK
    _state["offsets"][s] = o


# ---------------------------------------------------------------- 4. sequences
def read_flight(fid: str):
    man = json.loads((RENDER / "manifest.json").read_text(encoding="utf-8"))
    meta = next(f for f in man["flights"] if f["id"] == fid)
    with open(RENDER / meta["csv"], newline="", encoding="utf-8") as fh:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    return meta, rows, man["fps"]


def unwrap(vals):
    out, prev = [], None
    for v in vals:
        if prev is not None:
            while v - prev > 180:
                v -= 360
            while v - prev < -180:
                v += 360
        out.append(v)
        prev = v
    return out


def key_transform(binding, n0, frames, locs, rots):
    track = binding.add_track(unreal.MovieScene3DTransformTrack)
    sec = track.add_section()
    frames = list(frames)
    sec.set_range(frames[0], frames[-1] + 1)  # n0 kept for callers; the section spans the keyed frames
    chans = sec.get_all_channels()
    names = [str(c.get_editor_property("channel_name")) for c in chans]
    if not _state.get("_logged_channels"):
        log(f"transform channels: {names}")
        _state["_logged_channels"] = True
    by = dict(zip(names, chans))
    want = ("Location.X", "Location.Y", "Location.Z", "Rotation.X", "Rotation.Y", "Rotation.Z")
    missing = [w for w in want if w not in by]
    if missing:
        raise RuntimeError(f"transform channels {missing} not found in {names}")
    ch = [by[w] for w in want]  # Rotation.X = roll, .Y = pitch, .Z = yaw
    rolls, pitches, yaws = unwrap([r.roll for r in rots]), unwrap([r.pitch for r in rots]), unwrap([r.yaw for r in rots])
    for i, f in enumerate(frames):
        fn = unreal.FrameNumber(f)
        ch[0].add_key(fn, locs[i].x); ch[1].add_key(fn, locs[i].y); ch[2].add_key(fn, locs[i].z)
        ch[3].add_key(fn, rolls[i]); ch[4].add_key(fn, pitches[i]); ch[5].add_key(fn, yaws[i])
    k = len(frames) // 2  # read one key back through the sequencer's own evaluation
    got = [c.evaluate(unreal.FrameTime(unreal.FrameNumber(frames[k]))) if hasattr(c, "evaluate") else None for c in ch]
    exp = [locs[k].x, locs[k].y, locs[k].z, rolls[k], pitches[k], yaws[k]]
    if all(g is not None for g in got) and max(abs(g - e) for g, e in zip(got, exp)) > 1.0:
        raise RuntimeError(f"keys read back wrong at frame {frames[k]}: got {got} expected {exp}")


def key_gear(seq, rows):
    """Gear-down mesh visible while gear_pos > 0.5, gear-up mesh otherwise. The visibility track is bound to
    bHiddenInGame but its keys mean VISIBLE (Sequencer inverts them); keying "hidden" showed the wrong mesh."""
    down = [r["gear_pos"] > 0.5 for r in rows]
    changes = [0] + [i for i in range(1, len(down)) if down[i] != down[i - 1]]
    for tag, visible_when_down in (("GearDown", True), ("GearUp", False)):
        b = seq.add_possessable(_state["_bodies"][tag]["actor"])
        tr = b.add_track(unreal.MovieSceneVisibilityTrack)
        tr.set_property_name_and_path("bHiddenInGame", "bHiddenInGame")
        sec = tr.add_section()
        sec.set_range(0, len(rows))
        chan = sec.get_all_channels()[0]
        for i in changes:
            chan.add_key(unreal.FrameNumber(i), down[i] == visible_when_down)
    log(f"gear: {'down' if down[0] else 'up'} at start, {len(changes) - 1} changes")


# ---------------------------------------------------------------- 4b. after contact: the water slide (synthetic)
# The sim stops at first water contact. For the ditching shots the run-out is synthesised (ARTISTIC, disclose):
# speed decays exponentially (tau), the nose drops onto the water over pitch_drop_s, roll levels, the CG settles to a
# floating height above the water overlay, then a slow bob. Heading is held along the last ground track.
SLIDE = {"tau_s": 3.2, "pitch_drop_s": 2.2, "pitch_settle_deg": 1.5, "float_cg_m": 0.75, "bob_m": 0.04, "bob_s": 3.4}


def add_slide(rows, fps: float, secs: float, water_msl: float):
    last, prev = rows[-1], rows[-2]
    dt = 1.0 / fps
    lat0 = math.radians(last["lat_deg"])
    m_lat = 111132.95 - 559.82 * math.cos(2 * lat0)
    m_lon = 111412.84 * math.cos(lat0)
    ve = (last["lon_deg"] - prev["lon_deg"]) * m_lon / (last["t_s"] - prev["t_s"])
    vn = (last["lat_deg"] - prev["lat_deg"]) * m_lat / (last["t_s"] - prev["t_s"])
    v0 = math.hypot(ve, vn)
    ue_, un_ = ve / v0, vn / v0
    tau, out = SLIDE["tau_s"], []
    for k in range(1, int(secs * fps) + 1):
        t = k * dt
        s = v0 * tau * (1 - math.exp(-t / tau))
        v = v0 * math.exp(-t / tau)
        e = 0.5 - 0.5 * math.cos(math.pi * min(t / SLIDE["pitch_drop_s"], 1.0))
        r = dict(last)
        r["t_s"] = last["t_s"] + t
        r["lon_deg"] = last["lon_deg"] + s * ue_ / m_lon
        r["lat_deg"] = last["lat_deg"] + s * un_ / m_lat
        pitch = last["pitch_deg"] + (SLIDE["pitch_settle_deg"] - last["pitch_deg"]) * e
        r["pitch_deg"] = r["ue_pitch"] = pitch
        r["roll_deg"] = r["ue_roll"] = last["roll_deg"] * (1 - e)
        h_float = water_msl + SLIDE["float_cg_m"]
        r["h_msl_m"] = last["h_msl_m"] + (h_float - last["h_msl_m"]) * e + \
            SLIDE["bob_m"] * math.sin(2 * math.pi * t / SLIDE["bob_s"]) * min(t / 4.0, 1.0)
        r["agl_ft"] = (r["h_msl_m"] - water_msl) / 0.3048
        r["ias_kt"] = v / 0.514444
        r["vs_fpm"] = 0.0
        r["slide"] = 1.0
        r["speed_ms"] = v
        out.append(r)
    log(f"slide: {secs:.1f} s synthetic run-out from {v0:.1f} m/s, {v0 * tau * (1 - math.exp(-secs / tau)):.0f} m")
    return rows + out


# ---------------------------------------------------------------- 4c. birds and effects
GOOSE_DIR = REPO / "video_editor" / "plane_bodies" / "goose"
GOOSE_FACTS = json.loads((GOOSE_DIR / "goose.json").read_text(encoding="utf-8")) if (GOOSE_DIR / "goose.json").exists() else {}
FX_DIR_DATA = RENDER / "fx"
EXHAUST_M = {"L": (0.0, -5.9, -1.15), "R": (0.0, 5.9, -1.15)}  # body frame (fwd, right, up) from the CG
SMOKE_LEVELS = (("Smoke_Light", 0.08, 0.40), ("Smoke_Medium", 0.40, 0.75), ("Smoke_Heavy", 0.75, 9.0))


def import_goose():
    meshes = {}
    for part in ("body", "wing_L", "wing_R"):
        dest = f"/Game/US1549/Goose/{part}_v1"
        found = [unreal.EditorAssetLibrary.load_asset(a) for a in unreal.EditorAssetLibrary.list_assets(dest, recursive=True)] \
            if unreal.EditorAssetLibrary.does_directory_exist(dest) else []
        found = [m for m in found if isinstance(m, unreal.StaticMesh)]
        if not found:
            task = unreal.AssetImportTask()
            task.set_editor_property("filename", str(GOOSE_DIR / f"goose_{part}.gltf"))
            task.set_editor_property("destination_path", dest)
            task.set_editor_property("automated", True)
            task.set_editor_property("replace_existing", True)
            task.set_editor_property("save", True)
            unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
            found = [unreal.EditorAssetLibrary.load_asset(a) for a in unreal.EditorAssetLibrary.list_assets(dest, recursive=True)]
            found = [m for m in found if isinstance(m, unreal.StaticMesh)]
        if not found:
            raise RuntimeError(f"goose {part}: no StaticMesh after import")
        full_detail(found[0], dest)
        meshes[part] = found[0]
        b = found[0].get_bounding_box()
        log(f"goose {part}: bounds {b.min} .. {b.max}")
    # the body's bill tip is the forward extreme (+0.80 m in the glTF); the right wing spans +right
    bb = meshes["body"].get_bounding_box()
    yaw = 0.0 if bb.max.x > -bb.min.x else 180.0
    wr = meshes["wing_R"].get_bounding_box()
    swap = wr.max.y < -wr.min.y  # right wing landed on -Y: the mapping mirrored it
    if swap:
        meshes["wing_L"], meshes["wing_R"] = meshes["wing_R"], meshes["wing_L"]
    log(f"goose axes: body yaw fix {yaw}, wings swapped {swap}")
    return meshes, yaw


def read_csv_rows(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def frame_of(rows, fps, t):
    return int(round((t - rows[0]["t_s"]) * fps))


def key_visibility(seq, actor, n, visible_flags):
    b = seq.add_possessable(actor)
    tr = b.add_track(unreal.MovieSceneVisibilityTrack)
    tr.set_property_name_and_path("bHiddenInGame", "bHiddenInGame")
    sec = tr.add_section()
    sec.set_range(0, n)
    ch = sec.get_all_channels()[0]
    prev = None
    for i, v in enumerate(visible_flags):
        if v != prev:
            ch.add_key(unreal.FrameNumber(i), bool(v))  # keys mean VISIBLE (see key_gear)
            prev = v
    return b


def add_birds(seq, rows, fps, off):
    """Flock from render/fx/birds.csv (replay/strike_fx.py). Birds outside the data window are hidden."""
    n = len(rows)
    t0, t1 = rows[0]["t_s"], rows[-1]["t_s"]
    birds = {}
    for r in read_csv_rows(FX_DIR_DATA / "birds.csv"):
        if t0 - 0.02 <= r["t_s"] <= t1 + 0.02:
            birds.setdefault(int(r["bird"]), []).append(r)
    if not birds:
        return 0
    if "_goose" not in _state:
        _state["_goose"] = import_goose()
    meshes, yaw_fix = _state["_goose"]
    geo = _state["_geo"]
    sh = GOOSE_FACTS.get("shoulder_m_gltf", [0.08, 0.05, 0.11])
    hz, (lo, hi) = GOOSE_FACTS.get("wingbeat_hz", 2.8), GOOSE_FACTS.get("flap_amplitude_deg", [-25, 40])
    bias, amp = (hi + lo) / 2, (hi - lo) / 2
    for b, brs in sorted(birds.items()):
        body = spawn(unreal.StaticMeshActor, f"Goose_{b}")
        body.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        body.static_mesh_component.set_static_mesh(meshes["body"])
        body.static_mesh_component.set_editor_property("cast_shadow", True)
        body.set_actor_hidden_in_game(True)  # shown only by this sequence's visibility keys
        frames, locs, rots, vis = [], [], [], [False] * n
        for r in brs:
            f = frame_of(rows, fps, r["t_s"])
            if not 0 <= f < n or (frames and f <= frames[-1]):
                continue
            loc = geo.transform_longitude_latitude_height_position_to_unreal(
                unreal.Vector(r["lon_deg"], r["lat_deg"], r["h_msl_m"] + off))
            rot = geo.transform_east_south_up_rotator_to_unreal(unreal.Rotator(roll=0, pitch=0, yaw=r["ue_yaw"] + yaw_fix), loc)
            frames.append(f); locs.append(loc); rots.append(rot)
            vis[f] = r["visible"] > 0.5
        if not frames:
            continue
        key_transform(seq.add_possessable(body), 0, frames, locs, rots)
        key_visibility(seq, body, n, vis)
        phase = (b * 0.37) % 1.0  # birds flap out of step
        for side, sgn in (("wing_R", 1.0), ("wing_L", -1.0)):
            w = spawn(unreal.StaticMeshActor, f"Goose_{b}_{side}")
            w.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
            w.static_mesh_component.set_static_mesh(meshes[side])
            w.attach_to_actor(body, "", unreal.AttachmentRule.KEEP_RELATIVE, unreal.AttachmentRule.KEEP_RELATIVE,
                              unreal.AttachmentRule.KEEP_RELATIVE, False)
            w.set_actor_hidden_in_game(True)
            rel = unreal.Vector(sh[0] * 100, sgn * sh[2] * 100, sh[1] * 100)
            wl, wr_ = [], []
            for f in frames:
                t = rows[f]["t_s"]
                ang = bias + amp * math.sin(2 * math.pi * (hz * t + phase))  # + = tip up
                wl.append(rel)
                wr_.append(unreal.Rotator(roll=-sgn * ang, pitch=0, yaw=0))
            key_transform(seq.add_possessable(w), 0, frames, wl, wr_)
            key_visibility(seq, w, n, vis)
    log(f"birds: {len(birds)} geese keyed")
    return len(birds)


def add_fx(seq, rows, fps, off, site):
    import ue_fx
    if "_fx" not in _state:
        _state["_fx"] = ue_fx.build_systems()
    ns, pivot, geo = _state["_fx"], _state["_pivot"], _state["_geo"]
    n = len(rows)
    t0, t1 = rows[0]["t_s"], rows[-1]["t_s"]
    made = []
    def fx(label, system, ranges, attach=pivot, rel=(0, 0, 0)):
        ranges = [(max(0, a), min(n, b)) for a, b in ranges if b > 0 and a < n]
        if not ranges:
            return
        a = ue_fx.spawn_fx(spawn, label, ns[system], attach, rel)
        ue_fx.life_sections(seq, a, ranges)
        made.append(f"{label}x{len(ranges)}")
    # engine smoke trails, level from the FDR smoke model (render/fx/engines.csv), held per frame
    eng = read_csv_rows(FX_DIR_DATA / "engines.csv")
    et0 = eng[0]["t_s"]
    def smoke_at(i, side):
        k = int(round((rows[i]["t_s"] - et0) * fps))
        return eng[min(max(k, 0), len(eng) - 1)][f"smoke_{side.lower()}"] if rows[i]["t_s"] >= 0 else 0.0
    for side in ("L", "R"):
        s = [smoke_at(i, side) for i in range(n)]
        for name, lo, hi in SMOKE_LEVELS:
            fx(f"FX_{name}_{side}", name, ue_fx.runs([lo <= v < hi for v in s], min_len=8), rel=EXHAUST_M[side])
    strike = json.loads((FX_DIR_DATA / "strike_fx.json").read_text(encoding="utf-8"))
    for side, times in strike["assumptions"]["surge_puffs_s"].items():
        for j, t in enumerate(times):
            if t0 <= t <= t1:
                f = frame_of(rows, fps, t)
                fx(f"FX_Surge_{side}{j}", "Surge", [(f, f + int(3 * fps))], rel=EXHAUST_M[side])
    for b in strike["birds"]:
        if b["role"] == "hit" and t0 <= b["t_event"] <= t1:
            f = frame_of(rows, fps, b["t_event"])
            fx(f"FX_Impact_{b['bird']}", "Impact", [(f, f + int(2 * fps))], rel=tuple(b["body_offset"]))
    # water contact: spray + foam on an actor that follows the slide along the water surface
    slide = [i for i, r in enumerate(rows) if r.get("slide")]
    if slide:
        c0 = slide[0] - 1
        water_h = SITES[site][2] + off + WATER.get(site, {}).get("above_tiles_m", 0.0)
        wc = spawn(unreal.StaticMeshActor, "FX_WaterContact")  # no mesh: a movable anchor for spray and foam
        wc.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        frames, locs, rots = [], [], []
        for i in range(c0, n):
            r = rows[i]
            ts = r["t_s"] - rows[c0]["t_s"]
            back = 14.0 + (4.0 - 14.0) * min(ts / SLIDE["pitch_drop_s"], 1.0)  # tail first, then the belly
            p = geo.transform_longitude_latitude_height_position_to_unreal(unreal.Vector(r["lon_deg"], r["lat_deg"], water_h + 0.05))
            yaw_rot = geo.transform_east_south_up_rotator_to_unreal(unreal.Rotator(roll=0, pitch=0, yaw=r["ue_yaw"]), p)
            p = vadd(p, vmul(yaw_rot.get_forward_vector(), -back * 100))
            frames.append(i); locs.append(p); rots.append(yaw_rot)
        key_transform(seq.add_possessable(wc), 0, frames, locs, rots)
        speed = [r.get("speed_ms", 99.0) for r in rows]
        heavy_end = c0 + int(2.5 * fps)
        fx("FX_Spray_Heavy", "Spray_Heavy", [(c0, heavy_end)], attach=wc)
        fx("FX_Spray_Light", "Spray_Light", ue_fx.runs([heavy_end <= i and speed[i] > 6.0 for i in range(n)]), attach=wc)
        fx("FX_Foam", "Foam", ue_fx.runs([c0 <= i and speed[i] > 1.5 for i in range(n)]), attach=wc, rel=(0, 0, 0.15))
    log(f"fx: {', '.join(made) or 'none in this window'}")
    return made


def build_sequence(fid: str, req: dict, roll_sign: float):
    geo = _state["_geo"]
    meta, rows, fps = read_flight(fid)
    site = site_of(fid)
    off = _state["offsets"][site]
    if meta.get("has_contact") and site in WATER and STATIC.get("belly_profile_body_m"):
        # The sim's contact is a CG height (contact_agl_m ~2 m); the model's tail is ~2.9 m below the CG at 10 deg
        # pitch, so without this the tail is under water before contact. Lift the whole path so the lowest belly/tail
        # point touches the overlay exactly at the contact frame (~1.3 m; negligible at altitude). Logged.
        th = math.radians(rows[-1]["pitch_deg"])
        low = min(x * math.sin(th) + z * math.cos(th) for x, z in STATIC["belly_profile_body_m"])
        water_msl = SITES[site][2] + WATER[site]["above_tiles_m"]
        bias = min(max(water_msl - (rows[-1]["h_msl_m"] + low), 0.0), 3.0)
        for r in rows:
            r["h_msl_m"] += bias
        log(f"contact geometry: pitch {rows[-1]['pitch_deg']:.1f} deg, lowest point {low:.2f} m below CG -> path +{bias:.2f} m")
    if req.get("slide_s") and meta.get("has_contact") and site in WATER:
        rows = add_slide(rows, fps, float(req["slide_s"]), SITES[site][2] + WATER[site]["above_tiles_m"])
    w = req.get("window_s")
    keep_from = 0
    if w:
        t_lo = w[0] - float(req.get("preroll_s", 0.0))
        rows = [r for r in rows if t_lo <= r["t_s"] <= w[1]]
        keep_from = sum(1 for r in rows if r["t_s"] < w[0])
    locs, rots, cams, camrots = [], [], [], []
    # camera: "chase" (default; offset in the heading-smoothed yaw frame) or "fixed" (a world point at lon/lat/h_msl_m
    # that pans to follow the plane, like a camera operator on the shore; aim low-passed by smooth_s).
    # focal_mm / aperture override the lens; "tag" is appended to the sequence name so angles do not overwrite.
    cam_cfg = dict(req.get("camera") or {"mode": "chase", **req["chase"]})
    mode = cam_cfg.get("mode", "chase")
    ch = cam_cfg if mode == "chase" else {"back_m": 0.0, "right_m": 0.0, "up_m": 0.0}
    fixed = None
    if mode == "fixed":
        fixed = geo.transform_longitude_latitude_height_position_to_unreal(
            unreal.Vector(cam_cfg["lon"], cam_cfg["lat"], cam_cfg["h_msl_m"] + off))
    aim_s, a_s = None, 1.0 - math.exp(-1.0 / (fps * max(cam_cfg.get("smooth_s", 0.3), 1e-3)))
    yaw_s = None
    for r in rows:
        loc = geo.transform_longitude_latitude_height_position_to_unreal(
            unreal.Vector(r["lon_deg"], r["lat_deg"], r["h_msl_m"] + off))
        rot = geo.transform_east_south_up_rotator_to_unreal(
            unreal.Rotator(roll=r["ue_roll"] * roll_sign, pitch=r["ue_pitch"], yaw=r["ue_yaw"]), loc)
        locs.append(loc)
        rots.append(rot)
        yaw_s = r["ue_yaw"] if yaw_s is None else yaw_s + 0.08 * (r["ue_yaw"] - yaw_s)  # ~0.4 s smoothing at 30 fps
        frame = geo.transform_east_south_up_rotator_to_unreal(unreal.Rotator(roll=0, pitch=0, yaw=yaw_s), loc)
        f, rt, upv = frame.get_forward_vector(), frame.get_right_vector(), frame.get_up_vector()
        aim = vadd(loc, vmul(f, cam_cfg.get("look_ahead_m", 0.0) * 100))  # look_ahead_m: aim past the plane (e.g. the flock)
        if fixed is not None:
            cam = fixed
            aim_s = aim if aim_s is None else vadd(aim_s, vmul(vadd(aim, vmul(aim_s, -1.0)), a_s))
            aim = aim_s
        else:
            cam = vadd(vadd(vadd(loc, vmul(f, -ch["back_m"] * 100)), vmul(rt, ch["right_m"] * 100)), vmul(upv, ch["up_m"] * 100))
        cams.append(cam)
        camrots.append(unreal.MathLibrary.find_look_at_rotation(cam, aim))
    n = len(rows)
    name = f"LS_{fid}" + (f"_{int(w[0])}_{int(w[1])}".replace("-", "m") if w else "")  # no "-" in asset names
    if cam_cfg.get("tag"):
        name += "_" + "".join(c for c in str(cam_cfg["tag"]) if c.isalnum())
    path = f"{SEQ_DIR}/{name}"
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        unreal.EditorAssetLibrary.delete_asset(path)
    seq = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, SEQ_DIR, unreal.LevelSequence, unreal.LevelSequenceFactoryNew())
    seq.set_display_rate(unreal.FrameRate(int(fps), 1))
    seq.set_tick_resolution(unreal.FrameRate(int(fps) * 100, 1))
    seq.set_playback_start(0)
    seq.set_playback_end(n)
    key_transform(seq.add_possessable(_state["_pivot"]), 0, range(n), locs, rots)
    key_gear(seq, rows)
    key_fans(seq, rows, fps)
    key_surfaces(seq, rows, fid)
    if req.get("fx", True):
        add_birds(seq, rows, fps, off)
        add_fx(seq, rows, fps, off, site)
    cam = spawn(unreal.CineCameraActor, f"Cam_{name}")
    cc = cam.get_cine_camera_component()
    cc.set_editor_property("current_focal_length", float(cam_cfg.get("focal_mm", 40.0)))
    cc.set_editor_property("current_aperture", float(cam_cfg.get("aperture", 11.0)))
    fs = cc.get_editor_property("focus_settings")
    kf = min(keep_from, n - 1)  # focus on the plane at the first kept frame
    fdist = vadd(cams[kf], vmul(locs[kf], -1.0)).length() if fixed is not None else         math.sqrt(ch["back_m"] ** 2 + ch["right_m"] ** 2 + ch["up_m"] ** 2) * 100
    fs.set_editor_property("manual_focus_distance", fdist)
    cc.set_editor_property("focus_settings", fs)
    cam_b = seq.add_possessable(cam)
    key_transform(cam_b, 0, range(n), cams, camrots)
    cut = seq.add_track(unreal.MovieSceneCameraCutTrack).add_section()
    cut.set_range(0, n)
    cut.set_camera_binding_id(seq.get_binding_id(cam_b) if hasattr(seq, "get_binding_id") else
                              unreal.MovieSceneSequenceExtensions.get_portable_binding_id(seq, seq, cam_b))
    unreal.EditorAssetLibrary.save_loaded_asset(seq)
    log(f"sequence {path}: {n} frames @ {fps} fps, offset {off:.2f} m, camera {mode} {cam_cfg}")
    k = min(keep_from + 150, n - 1)  # numbers behind the diagnostic frame
    llh_c = geo.transform_unreal_position_to_longitude_latitude_height(cams[k])
    fv = rots[k].get_forward_vector()
    log(f"frame {k}: t={rows[k]['t_s']:.2f} h_msl={rows[k]['h_msl_m']:.2f} agl_ft={rows[k]['agl_ft']:.1f} "
        f"pitch={rows[k]['pitch_deg']:.1f} hdg={rows[k]['heading_true_deg']:.1f} -> plane ue {locs[k]} rot {rots[k]} fwd {fv}; "
        f"cam ue {cams[k]} llh {llh_c} rot {camrots[k]}")
    return {"path": path, "frames": n, "keep_from": keep_from, "t0": rows[keep_from]["t_s"], "t1": rows[-1]["t_s"],
            "focal_mm": float(cam_cfg.get("focal_mm", 40.0)), "rows": rows, "locs": locs, "rots": rots}


def roll_check(built: dict) -> float | None:
    """+1 if right bank lowers the right engine, -1 if it raises it, None if the window has no real bank."""
    rows = built["rows"]
    i = max(range(len(rows)), key=lambda k: abs(rows[k]["roll_deg"]))
    if abs(rows[i]["roll_deg"]) < 5:
        return None
    _state["_pivot"].set_actor_location_and_rotation(built["locs"][i], built["rots"][i], False, False)
    up = _state["_geo"].transform_east_south_up_rotator_to_unreal(unreal.Rotator(0, 0, 0), built["locs"][i]).get_up_vector()
    el, er = engine_world("GearUp", "L"), engine_world("GearUp", "R")
    d = (er.x - el.x) * up.x + (er.y - el.y) * up.y + (er.z - el.z) * up.z  # >0: right engine higher
    right_lower = d < 0
    ok = right_lower == (rows[i]["roll_deg"] > 0)
    log(f"roll check at t={rows[i]['t_s']:.1f}s roll={rows[i]['roll_deg']:.1f}: right engine {'lower' if right_lower else 'higher'} -> {'OK' if ok else 'FLIP'}")
    return 1.0 if ok else -1.0


def build_all():
    req = dict(DEFAULT_REQUEST)
    rp = PROJECT_DIR / "build_request.json"
    if rp.exists():
        req.update(json.loads(rp.read_text(encoding="utf-8")))
    setup_water()
    roll_sign, out = 1.0, []
    for fid in req["flights"]:
        b = build_sequence(fid, req, roll_sign)
        chk = roll_check(b)
        if chk is None:  # test windows near touchdown are wings-level: check on the whole flight instead
            full = build_sequence(fid, dict(req, window_s=None, fx=False, slide_s=0), roll_sign) if req.get("window_s") else b
            chk = roll_check(full) or 1.0
        if chk < 0:
            roll_sign = -1.0
            b = build_sequence(fid, req, roll_sign)
        out.append({k: b[k] for k in ("path", "frames", "keep_from", "t0", "t1", "focal_mm")})
    unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True)
    save_status(sequences=out, roll_sign=roll_sign, level=LEVEL, done=True, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"DONE: {out}")


# ---------------------------------------------------------------- driver
def tick(dt):
    try:
        ph = _state.get("_phase")
        if ph == "sampling":
            sample_tick()
        elif ph == "sequences":
            _state["_phase"] = "done"
            build_all()
            unreal.unregister_slate_post_tick_callback(_state["_tick"])
    except Exception as e:  # noqa: BLE001 - report everything to the status file, the editor swallows tracebacks
        import traceback
        save_status(error=repr(e), traceback=traceback.format_exc(), done=False)
        log(f"ERROR {e!r}")
        _state["_phase"] = "done"
        unreal.unregister_slate_post_tick_callback(_state["_tick"])


def main():
    _state.clear()
    save_status(started=time.strftime("%Y-%m-%d %H:%M:%S"), done=False)
    try:
        setup_level()
        setup_aircraft()
        _state["_phase"] = "sampling" if start_sampling() else "sequences"
        _state["_tick"] = unreal.register_slate_post_tick_callback(tick)
    except Exception as e:  # noqa: BLE001
        import traceback
        save_status(error=repr(e), traceback=traceback.format_exc(), done=False)
        log(f"ERROR {e!r}")
