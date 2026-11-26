"""Bake the skinned A320 glTF into one static mesh in its bind pose.

    python -m replay.bake_static_gltf            # scene_plain.gltf -> scene_static.gltf (gear down, the bind pose)
                                                 #                  + scene_static_gearup.gltf (gear and doors at t=0
                                                 #                    of the model's takeoff animation: retracted)

Why: Unreal's glTF import builds the skeletal mesh from the skeleton's rest pose, not the bind pose the parts were
modelled in, so the fuselage sections, fin and nose came apart in the first renders. Here every vertex is skinned
on the CPU (sum of weight * jointWorld * inverseBind), normals/tangents with the same matrices, and all 26 primitives
go into ONE mesh on ONE node (Unreal imports one StaticMesh with 4 material sections instead of 26 assets).

Also writes the mesh-space facts Unreal needs to orient it without bones (video_editor/plane_bodies/a320_static.json):
bounds per glTF axis, and the bind-pose positions of nose wheel, main wheels, engine fans and the CG. ue_build
matches the imported StaticMesh bounds against these to find the glTF->Unreal axis mapping.
"""
from __future__ import annotations

import json
import re
import struct
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO / "video_editor" / "plane_bodies" / "airbus_a320_indonesian_presidential_livery"
SRC = MODEL_DIR / "scene_plain.gltf"
DST = MODEL_DIR / "scene_static.gltf"
FACTS = REPO / "video_editor" / "plane_bodies" / "a320_static.json"
RIG = REPO / "video_editor" / "plane_bodies" / "a320_rig.json"

CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_accessor(g, buf, i):
    a = g["accessors"][i]
    bv = g["bufferViews"][a["bufferView"]]
    dt = np.dtype(CTYPE[a["componentType"]])
    n, k = a["count"], NCOMP[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", 0) or dt.itemsize * k
    raw = np.frombuffer(buf, dtype=np.uint8, count=stride * (n - 1) + dt.itemsize * k, offset=off)
    arr = np.lib.stride_tricks.as_strided(raw, shape=(n, dt.itemsize * k), strides=(stride, 1)).copy()
    out = arr.view(dt).reshape(n, k)
    if a.get("normalized"):
        out = out.astype(np.float32) / np.iinfo(dt).max
    return out


def trs(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T  # glTF is column-major
    t = np.array(node.get("translation", [0, 0, 0]), dtype=np.float64)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


GEAR_UP_T = 0.0  # the model's animation is a takeoff: it starts gear-up and ends in the bind pose (gear down)


def is_gear(name: str) -> bool:
    return any(k in name for k in ("Wheel", "wheel", "Door", "door"))


def gear_pose(g, buf, t):
    """Node list with the gear/door animation channels evaluated at time t (fuselage and surfaces left at rest)."""
    return anim_pose(g, buf, t, is_gear)


def anim_pose(g, buf, t, select=lambda name: True):
    """Node list with the animation channels of the nodes whose name passes select() evaluated at time t."""
    nodes = [dict(n) for n in g["nodes"]]
    a = g["animations"][0]
    for c in a["channels"]:
        n = c["target"]["node"]
        if not select(g["nodes"][n].get("name", "")):
            continue
        smp = a["samplers"][c["sampler"]]
        T = read_accessor(g, buf, smp["input"]).ravel()
        V = read_accessor(g, buf, smp["output"]).astype(np.float64)
        i = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2))
        f = float(np.clip((t - T[i]) / max(T[i + 1] - T[i], 1e-9), 0, 1))
        v = V[i] * (1 - f) + V[i + 1] * f
        if c["target"]["path"] == "rotation":
            v = v / np.linalg.norm(v)
        nodes[n].pop("matrix", None)
        nodes[n][c["target"]["path"]] = v.tolist()
    return nodes


def world_matrices(g, nodes=None):
    nodes = nodes or g["nodes"]
    W = {}

    def walk(i, parent):
        W[i] = parent @ trs(nodes[i])
        for c in nodes[i].get("children", []):
            walk(c, W[i])

    for r in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    return W


def node_index(g, name):
    for i, n in enumerate(g["nodes"]):
        if n.get("name") in (name, name.replace(".", "_")):
            return i
    raise KeyError(name)


def main():
    g = json.loads(SRC.read_text(encoding="utf-8"))
    buf = (MODEL_DIR / g["buffers"][0]["uri"]).read_bytes()
    W = world_matrices(g)
    fans = set(FAN_JOINTS.values())
    surf = {j for j in surface_joints(g)}
    bake(g, buf, W, W, DST, write_facts=True, keep=lambda n: n not in fans and n not in surf)
    lo, hi = bake(g, buf, W, world_matrices(g, gear_pose(g, buf, GEAR_UP_T)), DST.with_name(DST.stem + "_gearup.gltf"),
                  write_facts=False, keep=lambda n: n not in fans and n not in surf and not MECH.search(n))
    facts = json.loads(FACTS.read_text(encoding="utf-8"))  # Unreal matches each mesh against its own bounds
    facts.update(bounds_gearup_min_m=lo.round(4).tolist(), bounds_gearup_max_m=hi.round(4).tolist())
    for side, joint in FAN_JOINTS.items():
        # pivot: centre of the fan's bounding box across the disc, from a bake with the fan alone at the origin
        dst = DST.with_name(f"fan_{side}.gltf")
        flo, fhi = bake(g, buf, W, W, dst, write_facts=False, keep=lambda n, j=joint: n == j)
        centre = (flo + fhi) / 2
        bake(g, buf, W, W, dst, write_facts=False, keep=lambda n, j=joint: n == j, origin=centre)
        facts[f"fan_{side}"] = {"gltf": str(dst.relative_to(REPO)).replace("\\", "/"), "centre_m": centre.round(4).tolist(),
                                "extent_m": (fhi - flo).round(3).tolist()}
        print(f"fan {side}: centre {centre.round(3)} extent {(fhi - flo).round(3)}")
    facts["belly_profile_body_m"] = belly_profile(DST.with_name(DST.stem + "_gearup.gltf"), facts["cg_m"])
    facts["surfaces"] = bake_surfaces(g, buf, W)
    FACTS.write_text(json.dumps(facts, indent=2), encoding="utf-8")


def belly_profile(path, cg):
    """[(station fwd m, fuselage bottom up m)] relative to the CG, 1 m stations, fuselage band |right| < 1.6 m.
    2nd percentile per station so a stray door panel does not count. Unreal uses it to put the lowest point of the
    belly/tail on the water at the sim's contact instant (the sim's contact is a CG height, not geometry)."""
    g = json.loads(path.read_text(encoding="utf-8"))
    buf = (path.parent / g["buffers"][0]["uri"]).read_bytes()
    pos = np.concatenate([read_accessor(g, buf, pr["attributes"]["POSITION"]) for m in g["meshes"] for pr in m["primitives"]])
    c = np.asarray(cg, float)
    b = np.stack([-(pos[:, 2] - c[2]), pos[:, 0] - c[0], pos[:, 1] - c[1]], 1)  # glTF -Z fwd, +X right, +Y up
    fus = b[np.abs(b[:, 1]) < 1.6]
    out = []
    for x in range(int(np.floor(fus[:, 0].min())), int(np.ceil(fus[:, 0].max())) + 1):
        s = fus[np.abs(fus[:, 0] - x) < 0.5]
        if len(s) > 20:
            out.append([float(x), round(float(np.percentile(s[:, 2], 2)), 3)])
    return out


# ---------------------------------------------------------------- moving control surfaces
# The model's joint names are not the A320's: FrontFlaps* are the slats, BackFlaps* the flaps, FrontAileron the
# aileron and BackAileron (on the tailplane, z = +18 m) the ELEVATOR. There is no rudder joint (the rudder is part of
# the fin; the flights use <= 6 deg, invisible) and the spoilers (AirBrake*) stay in the body (speedbrake_pos is 0 in
# every flight).
# Flaps and slats follow the model's own Fowler/slat path. The BIND pose is the landing configuration (flaps and
# slats FULL, like the gear); the animation holds them retracted until t = 4.5 s and runs them out to the bind pose
# by t ~ 7.2 s. (Every render before this split showed full flaps.) A setting maps onto that path by the reference
# joint's angle, s = setting / full (full = A320 FULL: flaps 35, slats 27 deg).
# Ailerons and elevators are hinged: rotation about the part's span axis through its joint (on the leading edge).
SURFACE_GROUPS = {  # group: (joint-name regex, input column, full deflection deg, reference joint for the path)
    "flap": (re.compile(r"^BackFlaps"), "flap_deg", 35.0, "BackFlapsA.L_070"),
    "slat": (re.compile(r"^FrontFlaps"), "slat_deg", 27.0, "FrontFlapsA.L_050"),
}
HINGES = {"FrontAileron.L_078": ("aileron", 1.0), "FrontAileron.R_079": ("aileron", -1.0),  # +aileron = roll right:
          "BackAileron.L_080": ("elevator", 1.0), "BackAileron.R_081": ("elevator", 1.0)}   # left TED, right TEU
PATH_T = (4.5, 7.4)  # animation window over which flaps and slats extend (clean -> full)
PATH_STEPS = 20


def surface_joints(g):
    """Joint names that become separate moving parts (only joints that own triangles; *_end joints own none)."""
    names = [g["nodes"][j].get("name", "") for j in g["skins"][0]["joints"]]
    out = [n for n in names if n in HINGES or any(rx.search(n) for rx, *_ in SURFACE_GROUPS.values())]
    return [n for n in out if "_end" not in n]


def part_name(joint: str) -> str:
    return "Surf_" + re.sub(r"_\d+$", "", joint).replace(".", "_")


def quat_xyzw(R):
    """Unit quaternion [x, y, z, w] of a proper rotation matrix."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def rot_angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R[:3, :3]) - 1) / 2, -1, 1))))


def bake_surfaces(g, buf, W):
    """Bake every moving surface into scene_static_surfaces.gltf (one node/mesh per part, origin at its pivot) and
    return the facts Unreal keys them from, all in glTF body space (metres):
      hinge: pivot_m, axis_m (unit; +deg about it = trailing edge down), input, gain (per side)
      path:  pivot_m, input, full_deg, table [[s, qx, qy, qz, qw, px, py, pz], ...] for s = 0..1: the part's rotation
             about its own pivot and where the pivot moves to (s = 0 clean, s = 1 full = the bind pose)."""
    fus = node_index(g, "Fuselage_02")
    joints = surface_joints(g)
    up = np.array([0.0, 1.0, 0.0])

    def body_rel(Wp, j):  # posed joint world matrix with the fuselage held at its bind pose
        return W[fus] @ np.linalg.inv(Wp[fus]) @ Wp[j]

    # path groups: sample the animation's extension once (clean at t = 4.5 -> bind = full), parameterise by the
    # reference joint's angle away from the bind pose
    ts = np.linspace(PATH_T[0], PATH_T[1], 300)
    poses = [world_matrices(g, anim_pose(g, buf, t)) for t in ts]
    tables = {}
    for grp, (rx, col, full, ref) in SURFACE_GROUPS.items():
        r = node_index(g, ref)
        ang = np.array([rot_angle(body_rel(P, r) @ np.linalg.inv(W[r])) for P in poses])
        ang = np.minimum.accumulate(ang)  # monotone clean -> full (drops small wobbles)
        r_of_t = (ang - ang[-1]) / (ang[0] - ang[-1])
        tables[grp] = (r_of_t, ang[0])
        print(f"{grp}: reference {ref} {ang[0]:.1f} deg from the bind pose when clean -> {ang[-1]:.2f} at full")

    out, parts, cache = [], [], {}
    for jn in joints:
        j = node_index(g, jn)
        pivot = W[j][:3, 3]
        name = part_name(jn)
        side = "L" if ".L" in jn else "R"
        parts.append((name, lambda n, jj=jn: n == jj, pivot))
        info = {"name": name, "joint": jn, "side": side, "pivot_m": pivot.round(5).tolist()}
        if jn in HINGES:
            inp, gain = HINGES[jn]
            # span axis = principal direction of the part's own vertices (computed after the bake below)
            info.update(kind="hinge", input=inp + "_deg", gain=gain)
        else:
            grp = next(k for k, (rx, *_) in SURFACE_GROUPS.items() if rx.search(jn))
            rx, col, full, ref = SURFACE_GROUPS[grp]
            r_of_t, _ = tables[grp]
            rows = []
            for s in np.linspace(0, 1, PATH_STEPS + 1):  # s = extension: 0 clean, 1 full (= the bind pose)
                if s == 1:
                    rows.append([1.0, 0, 0, 0, 1, *pivot.round(5).tolist()])
                    continue
                # retraction r_of_t falls from 1 (clean, t = 4.5) to 0 (bind) along ts; find where r = 1 - s
                t = float(np.interp(1 - s, r_of_t[::-1], ts[::-1]))
                if t not in cache:
                    cache[t] = world_matrices(g, anim_pose(g, buf, t))
                D = body_rel(cache[t], j) @ np.linalg.inv(W[j])
                rows.append([round(float(s), 4), *quat_xyzw(D[:3, :3]).round(6).tolist(),
                             *(D[:3, :3] @ pivot + D[:3, 3]).round(5).tolist()])
            info.update(kind="path", group=grp, input=col, full_deg=full, table=rows)
        out.append(info)

    dst = DST.with_name(DST.stem + "_surfaces.gltf")
    bounds = bake(g, buf, W, W, dst, write_facts=False, parts=parts)
    # hinge axes from the baked part geometry
    sg = json.loads(dst.read_text(encoding="utf-8"))
    sbuf = dst.with_suffix(".bin").read_bytes()
    for info in out:
        lo, hi = bounds[info["name"]]
        info["extent_m"] = (hi - lo).round(3).tolist()
        if info["kind"] != "hinge":
            continue
        mesh = next(m for m in sg["meshes"] if m["name"] == info["name"])
        P = np.vstack([read_accessor(sg, sbuf, pr["attributes"]["POSITION"]) for pr in mesh["primitives"]]).astype(float)
        c = P.mean(0)  # positions are relative to the pivot
        axis = np.linalg.svd(P - c, full_matrices=False)[2][0]
        if np.cross(axis, c) @ up > 0:  # +deg must move the part's centroid (aft of the hinge) down
            axis = -axis
        info["axis_m"] = axis.round(5).tolist()
        print(f"{info['name']}: hinge axis {axis.round(3)} through {np.round(info['pivot_m'], 2)}")
    for info in out:
        if info["kind"] == "path":
            first = info["table"][0]
            print(f"{info['name']}: clean -> full {rot_angle(_quat_mat(first[1:5])):.1f} deg, pivot travels "
                  f"{np.linalg.norm(np.subtract(first[5:8], info['pivot_m'])):.2f} m")
    rel = str(dst.relative_to(REPO)).replace("\\", "/")
    return {"gltf": rel, "parts": out,
            "note": "deflections: +deg = trailing edge down (ailerons: + = roll right); flap/slat s = deg / full_deg"}


def _quat_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


FAN_JOINTS = {"L": "Engine.L_082", "R": "Engine.R_083"}  # the model's takeoff animation spins these: fan + spinner
MECH = re.compile("Hinge|Hydraulic|Mechanism")  # gear legs, door arms, actuator rods: stowed inside the bays when the
                                                # gear is up, but the t=0 pose leaves the door rods hanging 1.4 m low


def bake(g, buf, W, Wpose, dst, write_facts, keep=None, origin=None, parts=None):
    """keep(joint_name) -> bool selects triangles by the joint that dominates them (2 of 3 vertices); origin (glTF m)
    is subtracted from positions so a part's pivot is its mesh origin. parts=[(name, keep, origin), ...] writes one
    node + mesh per part into the same file instead (one import, one shared material/texture set in Unreal); it
    returns {name: (lo, hi)}."""
    single = parts is None
    if single:
        parts = [("A320_static", keep, origin)]
    skin = g["skins"][0]
    jnames = [g["nodes"][j].get("name", "") for j in skin["joints"]]
    ibm = read_accessor(g, buf, skin["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
    J = np.stack([Wpose[j] @ ibm[k] for k, j in enumerate(skin["joints"])])  # (nJ, 4, 4)

    out_bin = bytearray()
    views, accs = [], []

    def add(arr, target=None, minmax=False, ctype=None):
        arr = np.ascontiguousarray(arr)
        while len(out_bin) % 4:
            out_bin.append(0)
        views.append({"buffer": 0, "byteOffset": len(out_bin), "byteLength": arr.nbytes, **({"target": target} if target else {})})
        out_bin.extend(arr.tobytes())
        k = 1 if arr.ndim == 1 else arr.shape[1]
        acc = {"bufferView": len(views) - 1, "componentType": ctype or {np.dtype(np.float32): 5126, np.dtype(np.uint32): 5125,
               np.dtype(np.uint16): 5123}[arr.dtype], "count": int(arr.shape[0]), "type": {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[k]}
        if minmax:
            acc["min"], acc["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accs.append(acc)
        return len(accs) - 1

    meshes, all_pos, part_bounds = [], [], {}
    for part_name, keep, origin in parts:
        prims, part_pos = _part_prims(g, buf, J, jnames, keep, origin, add)
        if not prims:
            raise RuntimeError(f"part {part_name}: no triangles selected")
        meshes.append({"name": part_name, "primitives": prims})
        part_bounds[part_name] = (part_pos.min(0), part_pos.max(0))
        all_pos.append(part_pos)
    P = np.vstack(all_pos)
    lo, hi = P.min(0), P.max(0)

    def bind_pos(name):
        return W[node_index(g, name)][:3, 3]

    nose, ml, mr = bind_pos("NoseWheel_027"), bind_pos("Wheelmain.L_03"), bind_pos("Wheelmain.R_09")
    el, er = bind_pos("Engine.L_082"), bind_pos("Engine.R_083")
    rig = json.loads(RIG.read_text(encoding="utf-8"))
    out = {k: g[k] for k in ("asset", "materials", "textures", "images", "samplers", "extensionsUsed") if k in g}
    out["asset"] = {**g.get("asset", {}), "generator": "replay/bake_static_gltf.py (bind-pose bake of scene_plain.gltf)"}
    out.update(scene=0, scenes=[{"nodes": list(range(len(meshes)))}],
               nodes=[{"name": m["name"], "mesh": i} for i, m in enumerate(meshes)],
               meshes=meshes, accessors=accs, bufferViews=views,
               buffers=[{"uri": dst.with_suffix(".bin").name, "byteLength": len(out_bin)}])
    dst.write_text(json.dumps(out), encoding="utf-8")
    dst.with_suffix(".bin").write_bytes(bytes(out_bin))
    print(f"{dst.name}: {len(meshes)} mesh(es), {sum(len(m['primitives']) for m in meshes)} primitives, "
          f"{P.shape[0]} vertices, bin {len(out_bin)/1e6:.1f} MB, bounds y {lo[1]:.2f}..{hi[1]:.2f}")
    if not single:
        return part_bounds
    if not write_facts:
        return lo, hi
    facts = {
        "gltf": str(DST.relative_to(REPO)).replace("\\", "/"),
        "gltf_gearup": str(DST.with_name(DST.stem + "_gearup.gltf").relative_to(REPO)).replace("\\", "/"),
        "axes_gltf": {"forward": [0, 0, -1], "right": [1, 0, 0], "up": [0, 1, 0]},
        "bounds_min_m": lo.round(4).tolist(), "bounds_max_m": hi.round(4).tolist(),
        "nose_wheel_m": nose.round(4).tolist(), "main_wheels_mid_m": ((ml + mr) / 2).round(4).tolist(),
        "engine_L_m": el.round(4).tolist(), "engine_R_m": er.round(4).tolist(),
        "cg_m": rig["cg_gltf_m"],
        "version": time.strftime("%Y%m%d_%H%M%S"),  # Unreal imports each bake into its own folder (no stale assets)
        "note": "positions are glTF scene space (metres, +Y up, -Z forward, +X right), bind pose",
    }
    FACTS.write_text(json.dumps(facts, indent=2), encoding="utf-8")
    print("bounds min", lo.round(2), "max", hi.round(2), "extent", (hi - lo).round(2))
    print("nose", nose.round(2), "mains", ((ml + mr) / 2).round(2), "engines", el.round(2), er.round(2))
    return lo, hi


def _part_prims(g, buf, J, jnames, keep, origin, add):
    prims, all_pos = [], []
    for n in (n for n in g["nodes"] if "mesh" in n):
        for p in g["meshes"][n["mesh"]]["primitives"]:
            at = p["attributes"]
            pos = read_accessor(g, buf, at["POSITION"]).astype(np.float64)
            nrm = read_accessor(g, buf, at["NORMAL"]).astype(np.float64)
            tan = read_accessor(g, buf, at["TANGENT"]).astype(np.float64)
            jo = read_accessor(g, buf, at["JOINTS_0"]).astype(np.int64)
            wt = read_accessor(g, buf, at["WEIGHTS_0"]).astype(np.float64)
            wt = wt / np.maximum(wt.sum(1, keepdims=True), 1e-12)
            idx = read_accessor(g, buf, p["indices"]).reshape(-1, 3).astype(np.int64)
            if keep is not None:
                vk = np.array([keep(jnames[d]) for d in jo[np.arange(len(jo)), wt.argmax(1)]])
                idx = idx[vk[idx].sum(1) >= 2]
                if not len(idx):
                    continue
                used = np.unique(idx)
                remap = np.full(len(pos), -1, np.int64); remap[used] = np.arange(len(used))
                pos, nrm, tan, jo, wt, idx = pos[used], nrm[used], tan[used], jo[used], wt[used], remap[idx]
            else:
                used = slice(None)
            M = np.einsum("vk,vkij->vij", wt, J[jo])  # per-vertex skin matrix
            P = np.einsum("vij,vj->vi", M[:, :3, :3], pos) + M[:, :3, 3]
            N = np.einsum("vij,vj->vi", M[:, :3, :3], nrm)
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            T3 = np.einsum("vij,vj->vi", M[:, :3, :3], tan[:, :3])
            T3 /= np.maximum(np.linalg.norm(T3, axis=1, keepdims=True), 1e-12)
            T = np.hstack([T3, tan[:, 3:4]])
            if origin is not None:
                P = P - np.asarray(origin, float)
            all_pos.append(P)
            attrs = {"POSITION": add(P.astype(np.float32), 34962, minmax=True),
                     "NORMAL": add(N.astype(np.float32), 34962), "TANGENT": add(T.astype(np.float32), 34962)}
            for t in ("TEXCOORD_0", "TEXCOORD_1", "TEXCOORD_2"):
                if t in at:
                    attrs[t] = add(read_accessor(g, buf, at[t]).astype(np.float32)[used], 34962)
            idx = idx.reshape(-1)
            idx = idx.astype(np.uint32) if idx.max() > 65535 else idx.astype(np.uint16)
            prim = {"attributes": attrs, "indices": add(idx, 34963), "mode": p.get("mode", 4)}
            if "material" in p:
                prim["material"] = p["material"]
            prims.append(prim)
    return prims, (np.vstack(all_pos) if all_pos else np.zeros((0, 3)))


if __name__ == "__main__":
    main()
