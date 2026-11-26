"""Procedural low-poly Canada goose for the bird-strike shots (no third-party asset, no licence to credit).

    python -m replay.make_goose

Writes video_editor/plane_bodies/goose/goose_{body,wing_L,wing_R}.gltf (+ .bin). Each wing is its own mesh with its
origin at the shoulder, so the renderer flaps it by rolling it about the bird's forward axis.

Axes are authored so the existing glTF -> UE mapping applies (rows UE = [[1,0,0],[0,0,1],[0,1,0]], 100 uu/m):
glTF +X = forward (UE +X), glTF +Z = right (UE +Y), glTF +Y = up (UE +Z). Metres.

Size: Canada goose (Branta canadensis, large races) ~0.9-1.0 m long, wingspan ~1.6-1.8 m, mass 3-6 kg.
Colours: brown-grey back/wings, pale breast, black neck and head with a white chinstrap, black tail.
"""
from __future__ import annotations

import base64
import json
import struct
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "video_editor" / "plane_bodies" / "goose"
SHOULDER = np.array([0.08, 0.05, 0.11])   # x fwd, y up, z right (right wing; left is mirrored)
COLORS = {"back": (0.20, 0.16, 0.12), "breast": (0.55, 0.50, 0.44), "black": (0.02, 0.02, 0.02),
          "white": (0.85, 0.85, 0.83), "wing": (0.17, 0.14, 0.11), "tip": (0.06, 0.05, 0.05)}


def ellipsoid(c, r, nu=16, nv=10):
    v, f = [], []
    for i in range(nv + 1):
        th = np.pi * i / nv
        for j in range(nu):
            ph = 2 * np.pi * j / nu
            v.append([c[0] + r[0] * np.cos(th), c[1] + r[1] * np.sin(th) * np.sin(ph), c[2] + r[2] * np.sin(th) * np.cos(ph)])
    for i in range(nv):
        for j in range(nu):
            a, b = i * nu + j, i * nu + (j + 1) % nu
            f += [[a, a + nu, b], [b, a + nu, b + nu]]
    return np.array(v, float), np.array(f, int)


def tube(p0, p1, r0, r1, n=10):
    """Tapered cylinder p0 -> p1 (capped ends not needed: it sits inside the body and head)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = (p1 - p0) / np.linalg.norm(p1 - p0)
    u = np.cross(ax, [0, 0, 1.0]); u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    v = []
    for p, r in ((p0, r0), (p1, r1)):
        for j in range(n):
            a = 2 * np.pi * j / n
            v.append(p + r * (np.cos(a) * u + np.sin(a) * w))
    f = []
    for j in range(n):
        a, b = j, (j + 1) % n
        f += [[a, b, a + n], [b, b + n, a + n]]
    return np.array(v), np.array(f)


def wing(side: float):
    """Thin cambered wing panel, origin at the shoulder. Planform: root chord 0.30 m, tip chord 0.12 m, half span
    0.82 m, leading edge swept 12 deg, primaries (outer 35%) a darker tip mesh."""
    span, sweep = 0.82, np.tan(np.radians(12))
    def panel(s0, s1):
        v, f = [], []
        st = np.linspace(s0, s1, 6)
        for s in st:
            chord = 0.30 + (0.12 - 0.30) * s
            le = -sweep * s * span
            for k, (x, t) in enumerate(((le, 0.0), (le - chord * 0.35, 0.012), (le - chord, 0.0), (le - chord * 0.35, -0.012))):
                v.append([x, t + 0.03 * np.sin(np.pi * s) * 0, side * s * span])
        m = 4
        for i in range(len(st) - 1):
            for k in range(m):
                a, b = i * m + k, i * m + (k + 1) % m
                f += [[a, b, a + m], [b, b + m, a + m]]
        f = np.array(f)
        if side < 0:
            f = f[:, ::-1]
        return np.array(v, float), f
    return [("wing", *panel(0.0, 0.65)), ("tip", *panel(0.65, 1.0))]


def normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def body_parts():
    parts = []
    v, f = ellipsoid([0, 0, 0], [0.38, 0.13, 0.14])                       # torso
    up = v[:, 1] > -0.02
    parts.append(("back", v, f[up[f].all(1)]))
    parts.append(("breast", v, f[~up[f].all(1)]))
    parts.append(("black", *tube([0.30, 0.03, 0], [0.62, 0.07, 0], 0.06, 0.035)))   # neck stretched forward in flight
    parts.append(("black", *ellipsoid([0.67, 0.08, 0], [0.075, 0.045, 0.04], 10, 6)))  # head
    parts.append(("black", *tube([0.73, 0.075, 0], [0.80, 0.07, 0], 0.018, 0.006, 6)))  # bill
    parts.append(("white", *ellipsoid([0.655, 0.065, 0], [0.04, 0.03, 0.043], 8, 6)))   # chinstrap
    parts.append(("black", *ellipsoid([-0.40, 0.02, 0], [0.10, 0.03, 0.07], 8, 6)))     # tail
    parts.append(("white", *ellipsoid([-0.33, -0.03, 0], [0.06, 0.04, 0.07], 8, 6)))    # white under-tail
    return parts


def write_gltf(name: str, parts):
    mats = sorted({p[0] for p in parts})
    blob, views, accs, prims = bytearray(), [], [], []
    for key, v, f in parts:
        v = np.asarray(v, np.float32); f = np.asarray(f, np.uint32); n = normals(v, f).astype(np.float32)
        for arr, target, typ, ctype in ((v, 34962, "VEC3", 5126), (n, 34962, "VEC3", 5126), (f.reshape(-1), 34963, "SCALAR", 5125)):
            while len(blob) % 4:
                blob += b"\0"
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": arr.nbytes, "target": target})
            acc = {"bufferView": len(views) - 1, "componentType": ctype, "count": len(arr), "type": typ}
            if typ == "VEC3" and arr is v:
                acc["min"], acc["max"] = v.min(0).tolist(), v.max(0).tolist()
            accs.append(acc)
            blob += arr.tobytes()
        k = len(accs)
        prims.append({"attributes": {"POSITION": k - 3, "NORMAL": k - 2}, "indices": k - 1, "material": mats.index(key)})
    g = {"asset": {"version": "2.0", "generator": "replay.make_goose"},
         "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
         "meshes": [{"name": name, "primitives": prims}],
         "materials": [{"name": f"Goose_{m}", "doubleSided": True,
                        "pbrMetallicRoughness": {"baseColorFactor": [*COLORS[m], 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.85}}
                       for m in mats],
         "buffers": [{"byteLength": len(blob), "uri": f"{name}.bin"}], "bufferViews": views, "accessors": accs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.bin").write_bytes(bytes(blob))
    (OUT / f"{name}.gltf").write_text(json.dumps(g), encoding="utf-8")
    return OUT / f"{name}.gltf"


def main():
    print(write_gltf("goose_body", body_parts()))
    for tag, side in (("wing_R", 1.0), ("wing_L", -1.0)):
        print(write_gltf(f"goose_{tag}", wing(side)))
    facts = {"shoulder_m_gltf": SHOULDER.tolist(), "note": "wing origin at shoulder; mirror z for the left wing",
             "wingbeat_hz": 2.8, "flap_amplitude_deg": [-25, 40]}
    (OUT / "goose.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
