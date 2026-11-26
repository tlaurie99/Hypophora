"""Particle effects for the US1549 renders, built from Python INSIDE the editor (imported by ue_build).

Niagara has no Python authoring API of its own; the Cascade-to-Niagara converter plugin (enabled in the .uproject)
exposes one: create a system conversion context, add empty emitters, add stock Niagara modules by asset path and set
their inputs. Everything below is stock modules + two procedural sprite materials (no third-party content).

Systems (all CPU, world space, so trails stay behind the moving aircraft; Sequencer activates them with Niagara
life-cycle sections, so nothing auto-activates):
    NS_Smoke_{Light,Medium,Heavy}  engine smoke trail, spawn rate by FDR smoke level (strike_fx.json smoke model)
    NS_Surge                       compressor-surge puff: dark burst + a 0.1-0.25 s orange flash (no sustained fire:
                                   NTSB 1.14)
    NS_Impact                      bird impact: feather/debris burst + grey puff at the fan face
    NS_Spray_{Heavy,Light}         ditching spray at the water contact point (white mist + droplets, gravity)
    NS_Foam                        flat foam sprites lying on the water along the slide (the wake)
Assets are versioned (FX_VERSION): changing a recipe makes new assets instead of editing ones the level uses.
"""
from __future__ import annotations

import unreal

FX_DIR = "/Game/US1549/FX"
FX_VERSION = "v7"  # v7: droplets are velocity-aligned streaks; v6: droplet spray, neutral-grey surge, denser smoke
NOISE_TEX = "/Engine/Functions/Engine_MaterialFunctions02/ExampleContent/Textures/LowResBlurredNoise"
U = unreal.FXConverterUtilitiesLibrary
MEL = unreal.MaterialEditingLibrary
FLOAT, VEC2, VEC3 = unreal.NiagaraScriptInputType.FLOAT, unreal.NiagaraScriptInputType.VEC2, unreal.NiagaraScriptInputType.VEC3
CAT = unreal.ScriptExecutionCategory

M_ = "/Niagara/Modules/"
DI_ = "/Niagara/DynamicInputs/"
MOD = {
    "state": M_ + "Emitter/EmitterState.EmitterState",
    "rate": M_ + "Emitter/SpawnRate.SpawnRate",
    "burst": M_ + "Emitter/SpawnBurst_Instantaneous.SpawnBurst_Instantaneous",
    "init": M_ + "Spawn/Initialization/V2/InitializeParticle.InitializeParticle",
    "shape": M_ + "Spawn/Location/V2/ShapeLocation.ShapeLocation",
    "vel": M_ + "Spawn/Velocity/AddVelocity.AddVelocity",
    "pstate": M_ + "Update/Lifetime/ParticleState.ParticleState",
    "accel": M_ + "Update/Forces/AccelerationForce.AccelerationForce",
    "drag": M_ + "Update/Forces/Drag.Drag",
    "size": M_ + "Update/Size/ScaleSpriteSize.ScaleSpriteSize",
    "color": M_ + "Update/Color/ScaleColor.ScaleColor",
    "solve": M_ + "Solvers/SolveForcesAndVelocity.SolveForcesAndVelocity",
}
DIS = {
    "rand": DI_ + "UniformRange/V2/RandomRangeFloat.RandomRangeFloat",
    "lerp": DI_ + "Lerp/Lerp_Float.Lerp_Float",
    "v2": DI_ + "TypeConversions/Vector2DFromFloat.Vector2DFromFloat",
}
ENUM = {
    "life": "/Niagara/Enums/ENiagaraEmitterLifeCycleMode.ENiagaraEmitterLifeCycleMode",
    "shape": "/Niagara/Enums/Location/ENiagara_LocationShapes.ENiagara_LocationShapes",
    "velmode": "/Niagara/Enums/Utility/ENiagara_VelocityMode.ENiagara_VelocityMode",
    "angle": "/Niagara/Enums/Angles/ENiagara_AngleInput.ENiagara_AngleInput",
    "size": "/Niagara/Enums/ENiagara_SizeScaleMode.ENiagara_SizeScaleMode",
    "rot": "/Niagara/Enums/ENiagara_SpriteRotationMode.ENiagara_SpriteRotationMode",
    "scale": "/Niagara/Enums/SpriteRenderer/ENiagara_ScaleSpriteSize.ENiagara_ScaleSpriteSize",
}

# Emitter recipes. Units: metres, seconds, m/s (converted to cm below). colour = linear RGBA.
# v6 look notes (user review of v5): spray read as puffy steam, surge puffs as brown smudges up close, smoke trails too
# subtle. Greys are now neutral (v5 had R > G > B = brown); "mat": "drop" = hard-edged sprite for water droplets.
SMOKE = dict(life=(3.5, 7.0), size=(1.2, 2.2), grow=5.0, speed=(0.5, 2.0), cone=1.0, axis=(0, 0, 1), radius=0.4,
             drag=0.6, gravity=0.15, color=(0.15, 0.15, 0.155, 0.40))
SYSTEMS = {
    "Smoke_Light":  [dict(SMOKE, rate=60, color=(0.20, 0.20, 0.205, 0.32))],
    "Smoke_Medium": [dict(SMOKE, rate=110, color=(0.15, 0.15, 0.155, 0.48))],
    "Smoke_Heavy":  [dict(SMOKE, rate=180, color=(0.10, 0.10, 0.105, 0.62))],
    "Surge": [dict(SMOKE, burst=90, life=(1.2, 2.6), size=(0.6, 1.4), grow=5.0, speed=(4, 12), radius=0.5,
                   color=(0.09, 0.09, 0.095, 0.42)),
              dict(burst=8, life=(0.08, 0.22), size=(1.2, 2.6), grow=1.6, speed=(2, 6), cone=0.5, axis=(-1, 0, 0),
                   radius=0.3, drag=0.0, gravity=0.0, color=(30.0, 9.0, 1.5, 1.0), flash=True)],
    "Impact": [dict(burst=70, life=(0.6, 1.6), size=(0.04, 0.16), grow=1.0, speed=(6, 22), cone=1.0, axis=(0, 0, 1),
                    radius=0.5, drag=1.5, gravity=1.0, color=(0.09, 0.08, 0.07, 1.0)),
               dict(SMOKE, burst=12, life=(0.8, 1.6), size=(1.0, 1.8), grow=3.0, speed=(2, 6), radius=0.4,
                    color=(0.35, 0.35, 0.36, 0.35))],
    # droplets: many, small, short-lived, falling fast (gravity x1.6 reads better than x1 at 30 fps); thin low mist
    "Spray_Heavy": [dict(rate=1800, life=(0.5, 1.3), size=(0.07, 0.22), grow=1.0, speed=(8, 24), cone=0.30, axis=(0, 0, 1),
                         radius=2.5, drag=0.4, gravity=1.6, color=(0.97, 0.98, 1.0, 0.95), mat="drop",
                         stretch=4.0),
                    dict(rate=35, life=(1.2, 2.8), size=(1.5, 3.5), grow=1.8, speed=(1, 4), cone=0.6, axis=(0, 0, 1),
                         radius=3.0, drag=0.9, gravity=0.05, color=(0.95, 0.96, 0.98, 0.28))],
    "Spray_Light": [dict(rate=500, life=(0.4, 1.0), size=(0.05, 0.16), grow=1.0, speed=(3, 11), cone=0.3, axis=(0, 0, 1),
                         radius=2.0, drag=0.4, gravity=1.6, color=(0.97, 0.98, 1.0, 0.9), mat="drop",
                         stretch=3.5)],
    "Foam": [dict(rate=70, life=(20.0, 30.0), size=(3.0, 6.0), grow=2.2, speed=(0.0, 0.3), cone=1.0, axis=(0, 0, 1),
                  radius=2.5, flat=True, drag=0.0, gravity=0.0, color=(0.85, 0.88, 0.88, 0.8))],
}


def _log(msg):
    unreal.log(f"[CANAI] fx: {msg}")


# ------------------------------------------------------------------ materials
def _material(name: str, flash: bool, exponent: float = 1.6, noise: tuple = (0.05, 1.6)):
    """Radial sprite: (1 - 2 * dist)^exponent x blurred noise in [noise]. Low exponent + narrow noise = hard-edged
    droplet; the default is a soft puff."""
    path = f"{FX_DIR}/{name}_{FX_VERSION}"
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        return unreal.load_asset(path)
    mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(f"{name}_{FX_VERSION}", FX_DIR, unreal.Material,
                                                                   unreal.MaterialFactoryNew())
    mat.set_editor_property("used_with_niagara_sprites", True)
    if flash:
        mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_ADDITIVE)
        mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
    else:
        mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
        mat.set_editor_property("translucency_lighting_mode", unreal.TranslucencyLightingMode.TLM_VOLUMETRIC_NON_DIRECTIONAL)
    E = lambda cls, x, y: MEL.create_material_expression(mat, cls, x, y)  # noqa: E731
    uv = E(unreal.MaterialExpressionTextureCoordinate, -1400, 0)
    c = E(unreal.MaterialExpressionConstant2Vector, -1400, 150)
    c.set_editor_property("r", 0.5); c.set_editor_property("g", 0.5)
    dist = E(unreal.MaterialExpressionDistance, -1200, 50)
    MEL.connect_material_expressions(uv, "", dist, "A"); MEL.connect_material_expressions(c, "", dist, "B")
    two = E(unreal.MaterialExpressionMultiply, -1050, 50); two.set_editor_property("const_b", 2.0)
    MEL.connect_material_expressions(dist, "", two, "A")
    om = E(unreal.MaterialExpressionOneMinus, -900, 50); MEL.connect_material_expressions(two, "", om, "")
    sat = E(unreal.MaterialExpressionSaturate, -780, 50); MEL.connect_material_expressions(om, "", sat, "")
    pw = E(unreal.MaterialExpressionPower, -660, 50); pw.set_editor_property("const_exponent", exponent)
    MEL.connect_material_expressions(sat, "", pw, "Base")
    # per-particle noise breakup: soft blurred noise at a random offset
    sc = E(unreal.MaterialExpressionMultiply, -1200, 300); sc.set_editor_property("const_b", 0.45)
    MEL.connect_material_expressions(uv, "", sc, "A")
    rnd = E(unreal.MaterialExpressionParticleRandom, -1200, 420)
    off = E(unreal.MaterialExpressionAdd, -1050, 330)
    MEL.connect_material_expressions(sc, "", off, "A"); MEL.connect_material_expressions(rnd, "", off, "B")
    tex = E(unreal.MaterialExpressionTextureSample, -900, 330)
    tex.set_editor_property("texture", unreal.load_asset(NOISE_TEX))
    MEL.connect_material_expressions(off, "", tex, "UVs")
    lrp = E(unreal.MaterialExpressionLinearInterpolate, -660, 330)
    lrp.set_editor_property("const_a", noise[0]); lrp.set_editor_property("const_b", noise[1])
    MEL.connect_material_expressions(tex, "R", lrp, "Alpha")
    shape = E(unreal.MaterialExpressionMultiply, -500, 150)
    MEL.connect_material_expressions(pw, "", shape, "A"); MEL.connect_material_expressions(lrp, "", shape, "B")
    pc = E(unreal.MaterialExpressionParticleColor, -500, -200)
    op = E(unreal.MaterialExpressionMultiply, -350, 150)
    MEL.connect_material_expressions(shape, "", op, "A"); MEL.connect_material_expressions(pc, "A", op, "B")
    if flash:  # additive: emissive = colour * shape * alpha
        emis = E(unreal.MaterialExpressionMultiply, -200, -100)
        MEL.connect_material_expressions(pc, "", emis, "A"); MEL.connect_material_expressions(op, "", emis, "B")
        MEL.connect_material_property(emis, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    else:
        fade = E(unreal.MaterialExpressionDepthFade, -200, 150)
        fade.set_editor_property("fade_distance_default", 25.0)  # 150 cm hid spray/foam lying on the water
        MEL.connect_material_expressions(op, "", fade, "Opacity")
        MEL.connect_material_property(pc, "", unreal.MaterialProperty.MP_BASE_COLOR)
        MEL.connect_material_property(fade, "", unreal.MaterialProperty.MP_OPACITY)
        rough = E(unreal.MaterialExpressionConstant, -200, 300); rough.set_editor_property("r", 1.0)
        MEL.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
        spec = E(unreal.MaterialExpressionConstant, -200, 380); spec.set_editor_property("r", 0.0)
        MEL.connect_material_property(spec, "", unreal.MaterialProperty.MP_SPECULAR)
    MEL.recompile_material(mat)
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    _log(f"material {path}")
    return mat


# ------------------------------------------------------------------ niagara helpers
def _args(path, version=None):
    a = U.create_asset_data(path)
    return unreal.CreateScriptContextArgs(a, version) if version else unreal.CreateScriptContextArgs(a)


def _f(v):
    return U.create_script_input_float(float(v))


def _dyn(path, typ, **params):
    ctx = U.create_script_context(_args(path))
    for k, v in params.items():
        ctx.set_parameter(k.replace("_", " "), v)
    return U.create_script_input_dynamic(ctx, typ)


def _rand(a, b):
    return _dyn(DIS["rand"], FLOAT, Minimum=_f(a), Maximum=_f(b))


def _by_age(a, b):
    return _dyn(DIS["lerp"], FLOAT, A=_f(a), B=_f(b),
                Alpha=U.create_script_input_linked_parameter("Particles.NormalizedAge", FLOAT))


def _v2(inp):
    return _dyn(DIS["v2"], VEC2, Value=inp)


def _vec(x, y, z):
    return U.create_script_input_vector(unreal.Vector(float(x), float(y), float(z)))


def _enum(key, value):
    return U.create_script_input_enum(ENUM[key], value)


# Module versions pinned to the ones Epic's converter scripts use: the latest versions renamed inputs, and an input
# name that does not exist is ignored silently (sprites stayed at the 10 cm default).
VERSIONS = {"init": [1, 0], "size": [1, 1], "pstate": [1, 1]}


def _module(em, key, cat):
    return em.find_or_add_module_script(key, _args(MOD[key], VERSIONS.get(key)), cat)


def _set(script, name, value, edit=False):
    ok = script.set_parameter(name, value, edit, edit) if edit else script.set_parameter(name, value)
    if ok is False:
        _log(f"WARNING input '{name}' not set")


def _emitter(sysctx, label: str, r: dict, mats: dict):
    em = sysctx.add_empty_emitter(label)
    em.set_local_space(False)
    em.set_sim_target(unreal.NiagaraSimTarget.CPU_SIM)
    st = _module(em, "state", CAT.EMITTER_UPDATE)
    _set(st, "Life Cycle Mode", _enum("life", "Self"))
    if "burst" in r:  # one burst per activation: a loop long enough that it never repeats within a shot
        _set(st, "Loop Duration", _f(600.0))
        b = _module(em, "burst", CAT.EMITTER_UPDATE)
        _set(b, "Spawn Count", U.create_script_input_int(int(r["burst"])))
        _set(b, "Spawn Time", _f(0.0))
    else:
        _set(_module(em, "rate", CAT.EMITTER_UPDATE), "SpawnRate", _f(r["rate"]))
    init = _module(em, "init", CAT.PARTICLE_SPAWN)
    _set(init, "Lifetime", _rand(*r["life"]))
    _set(init, "Color", U.create_script_input_linear_color(unreal.LinearColor(*r["color"])))
    # "Uniform"/"Uniform Sprite Size" was silently ignored (10 cm default sprites); the converter's own recipe works:
    # Non-Uniform mode + "Sprite Size" (vec2) with its edit condition on, both axes from one random float
    _set(init, "Sprite Size Mode", _enum("size", "Non-Uniform"))
    _set(init, "Sprite Size", _v2(_rand(r["size"][0] * 100, r["size"][1] * 100)), True)
    if not r.get("stretch"):  # streaks keep rotation 0 so their long axis stays on the velocity
        _set(init, "Sprite Rotation Mode", _enum("rot", "Direct Normalized Angle (0-1)"))
        _set(init, "Sprite Rotation Angle", _rand(0.0, 1.0))
    if r.get("direct_size"):  # diagnostic / fallback: write the attribute itself
        em.set_parameter_directly("Particles.SpriteSize", U.create_script_input_vec2(
            unreal.Vector2D(r["direct_size"] * 100, r["direct_size"] * 100)), CAT.PARTICLE_SPAWN)
    shape = _module(em, "shape", CAT.PARTICLE_SPAWN)
    _set(shape, "Shape Primitive", _enum("shape", "Sphere"))
    _set(shape, "Sphere Radius", _f(r["radius"] * 100))
    if r.get("flat"):
        _set(shape, "Non Uniform Scale", _vec(1, 1, 0.02), True)
        em.set_parameter_directly("Particles.SpriteFacing", _vec(0, 0, 1), CAT.PARTICLE_SPAWN)
        em.set_parameter_directly("Particles.SpriteAlignment", _vec(1, 0, 0), CAT.PARTICLE_SPAWN)
    vel = _module(em, "vel", CAT.PARTICLE_SPAWN)
    _set(vel, "Velocity Mode", _enum("velmode", "In Cone"))
    _set(vel, "Velocity Speed", _rand(r["speed"][0] * 100, r["speed"][1] * 100))
    _set(vel, "Cone Angle Mode", _enum("angle", "Normalized Angle (0-1)"))
    _set(vel, "Cone Angle", _f(r["cone"]))
    _set(vel, "Cone Axis", _vec(*r["axis"]))
    _module(em, "pstate", CAT.PARTICLE_UPDATE)
    if r.get("gravity"):
        _set(_module(em, "accel", CAT.PARTICLE_UPDATE), "Acceleration", _vec(0, 0, -980.0 * r["gravity"]))
    if r.get("drag"):
        _set(_module(em, "drag", CAT.PARTICLE_UPDATE), "Drag", _f(r["drag"]))
    if r.get("stretch"):  # streak: sprite Y (along velocity) x stretch, X x grow; constant over life
        sz = _module(em, "size", CAT.PARTICLE_UPDATE)
        _set(sz, "Scale Sprite Size Mode", U.create_script_input_enum(ENUM["scale"], "Non-Uniform"))
        _set(sz, "Scale Factor", U.create_script_input_vec2(unreal.Vector2D(r.get("grow", 1.0), r["stretch"])))
    elif r.get("grow", 1.0) != 1.0 and not r.get("no_grow"):
        sz = _module(em, "size", CAT.PARTICLE_UPDATE)
        _set(sz, "Scale Sprite Size Mode", U.create_script_input_enum(ENUM["scale"], "Uniform"))
        _set(sz, "Uniform Scale Factor", _by_age(1.0, r["grow"]))
    _set(_module(em, "color", CAT.PARTICLE_UPDATE), "Scale Alpha", _by_age(1.0, 0.0))
    _module(em, "solve", CAT.PARTICLE_UPDATE)
    sp = unreal.NiagaraSpriteRendererProperties()
    sp.set_editor_property("material", mats["flash" if r.get("flash") else r.get("mat", "puff")])
    if r.get("flat"):
        sp.set_editor_property("facing_mode", unreal.NiagaraSpriteFacingMode.CUSTOM_FACING_VECTOR)
        sp.set_editor_property("alignment", unreal.NiagaraSpriteAlignment.CUSTOM_ALIGNMENT)
    elif r.get("stretch"):
        sp.set_editor_property("alignment", unreal.NiagaraSpriteAlignment.VELOCITY_ALIGNED)
    em.add_renderer("SpriteRenderer", sp)
    # no em.finalize(): the system context finalize applies every emitter's staged modules (calling both added them twice)
    return em


def build_systems(systems: dict | None = None) -> dict:
    """Create (or reuse) every NS_* system; returns {name: NiagaraSystem}."""
    mats = {"puff": _material("M_FX_Puff", False), "flash": _material("M_FX_Flash", True),
            "drop": _material("M_FX_Drop", False, exponent=0.45, noise=(0.75, 1.15))}
    out = {}
    for name, recipes in (systems or SYSTEMS).items():
        path = f"{FX_DIR}/NS_{name}_{FX_VERSION}"
        if unreal.EditorAssetLibrary.does_asset_exist(path):
            out[name] = unreal.load_asset(path)
            continue
        ns = unreal.AssetToolsHelpers.get_asset_tools().create_asset(f"NS_{name}_{FX_VERSION}", FX_DIR, unreal.NiagaraSystem,
                                                                     unreal.NiagaraSystemFactoryNew())
        ctx = U.create_system_conversion_context(ns)
        for i, r in enumerate(recipes):
            _emitter(ctx, f"{name}_{i}", r, mats)
        ctx.finalize()
        unreal.EditorAssetLibrary.save_loaded_asset(ns)
        out[name] = ns
        _log(f"system {path}: {len(recipes)} emitter(s)")
    return out


# ------------------------------------------------------------------ sequencer
def spawn_fx(spawn, label: str, system, attach_to=None, rel_m=(0.0, 0.0, 0.0)):
    """A NiagaraActor that never auto-activates (Sequencer life-cycle sections drive it)."""
    a = spawn(unreal.NiagaraActor, label)
    nc = a.get_component_by_class(unreal.NiagaraComponent)
    nc.set_asset(system)
    nc.set_auto_activate(False)
    nc.set_editor_property("auto_activate", False)
    if attach_to is not None:
        a.attach_to_actor(attach_to, "", unreal.AttachmentRule.KEEP_RELATIVE, unreal.AttachmentRule.KEEP_RELATIVE,
                          unreal.AttachmentRule.KEEP_RELATIVE, False)
        a.root_component.set_relative_location(unreal.Vector(*[v * 100.0 for v in rel_m]), False, False)
    return a


_END = None


def life_sections(seq, actor, ranges):
    """Bind the actor's Niagara component and add one life-cycle section per (first, last) frame range.
    Section start activates (resetting the system, so a burst fires again); section end stops spawning and lets
    live particles finish."""
    global _END
    nc = actor.get_component_by_class(unreal.NiagaraComponent)
    ab = seq.add_possessable(actor)
    cb = seq.add_possessable(nc)
    try:
        if not cb.get_parent().is_valid():
            cb.set_parent(ab)
    except Exception:  # noqa: BLE001 - older API: parent already set by add_possessable
        pass
    tr = cb.add_track(unreal.MovieSceneNiagaraSystemTrack)
    for f0, f1 in ranges:
        s = tr.add_section()
        s.set_range(int(f0) if f0 > 0 else -1, int(max(f1, f0 + 1)))  # MRQ sub-samples evaluate frame -1
        s.set_age_update_mode(unreal.NiagaraAgeUpdateMode.TICK_DELTA_TIME)
        if _END is None:
            enum = next((getattr(unreal, n) for n in ("MovieSceneNiagaraSystemSpawnSectionEndBehavior",
                                                     "NiagaraSystemSpawnSectionEndBehavior") if hasattr(unreal, n)), None)
            _END = getattr(enum, "SET_SYSTEM_INACTIVE", None) if enum else None
            _log(f"section end behaviour enum: {enum} -> {_END}; default {s.get_section_end_behavior()}")
        if _END is not None:
            s.set_section_end_behavior(_END)
    return len(ranges)


def runs(flags, min_len=1):
    """[(first, last_exclusive)] of consecutive True frames."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out
