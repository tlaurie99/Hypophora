"""Strip the Indonesian presidential livery off the drcrazzie A320 (CC-BY-4.0) -> plain white A320.

    python -m replay.plain_livery

Reads  video_editor/plane_bodies/airbus_a320_indonesian_presidential_livery/textures/100x_baseColor.png
Writes .../textures/plain/100x_{baseColor,metallicRoughness}.png and scene_plain.gltf (same mesh/bin; normal and
specular maps are the originals). The originals are not touched.

- Livery red and gold become paint white. Darker pixels inside them (panel lines, door outlines) become
  proportionally darker grey, so panel detail survives the way it looks on the white parts of the fuselage.
- Bright warning red (engine "STAND CLEAR" and caution markings, V > 0.75) is left alone: real A320s have it.
- Flags, Garuda emblems, tail stars and "A-001" serials are erased with hand-placed boxes (ERASE).
- The lettering ("REPUBLIK INDONESIA"), pinstripes and emblems are also in the metallicRoughness map, as smooth
  metal: the first renders showed them as grey chrome on the plain paint. Wherever the new base colour is paint
  white, metallic/roughness are set to the paint's own (most common) value; panel lines and windows are not paint
  white in the base colour, so they keep theirs. (Normal and specular maps carry no livery.)
Credit (required by CC-BY-4.0, put in the video description): see the model's license.txt.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "video_editor" / "plane_bodies" / "airbus_a320_indonesian_presidential_livery"
S = 4096 / 1932  # boxes below were read off a 1932-px preview
ERASE = {  # (x0, y0, x1, y1, mode) in preview pixels. full = flat paint; soft = only coloured/over-bright pixels
    "1001": [(1370, 830, 1470, 1000, "soft")],                                                    # flag
    "1002": [(0, 875, 95, 1050, "soft"), (485, 405, 580, 495, "full"), (825, 405, 915, 495, "full"),  # flag, Garudas
             (1665, 95, 1780, 175, "full"), (1685, 665, 1775, 750, "full"),                       # tail stars
             (1488, 1302, 1597, 1345, "full"), (1375, 1810, 1535, 1932, "soft")],                 # A-001 plate, flag strip
    "1003": [(1085, 95, 1350, 295, "soft"), (520, 945, 775, 1165, "soft"),                       # 2 flags
             (938, 832, 985, 932, "full"), (1573, 828, 1617, 922, "full")],                       # A-001 x2
    "1004": [(200, 480, 360, 530, "soft")],                                                       # flag
}


def hsv(rgb: np.ndarray):
    mx, mn = rgb.max(-1), rgb.min(-1)
    v, c = mx, mx - mn
    s = np.where(mx > 0, c / np.maximum(mx, 1e-6), 0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cc = np.maximum(c, 1e-6)
    h = np.where(mx == r, ((g - b) / cc) % 6, np.where(mx == g, (b - r) / cc + 2, (r - g) / cc + 4)) * 60
    return np.where(c > 0, h, 0), s, v


def paint_white(rgb: np.ndarray) -> np.ndarray:
    h, s, v = hsv(rgb)
    m = (s < 0.04) & (v > 0.78) & (v < 0.97)
    vals = np.round(rgb[m].mean(-1) * 255).astype(int)
    w = np.bincount(vals).argmax() / 255.0
    return np.array([w, w, w])


def strip(path: Path, out: Path, key: str) -> dict:
    rgba = np.asarray(Image.open(path).convert("RGBA")).astype(np.float32) / 255.0
    rgb = rgba[..., :3]
    W = paint_white(rgb)
    h, s, v = hsv(rgb)
    warn = (s > 0.5) & (v >= 0.75)                               # bright warning red: keep
    red = ((h < 25) | (h > 340)) & (s > 0.03) & ~warn
    gold = (h >= 25) & (h <= 60) & (s > 0.10) & (v > 0.35)
    for mask, v_ref, s_ref in ((red, 0.655, 0.80), (gold, 0.80, 0.75)):
        k = np.clip(s / s_ref, 0, 1)[mask]                       # how much of the pixel is livery paint
        grey = (1 - k) * np.minimum(v[mask], W[0]) + k * W[0] * np.clip(v[mask] / v_ref, 0, 1)
        rgb[mask] = np.repeat(grey[:, None], 3, axis=1)
    # Lettering and the white pinstripes were drawn brighter than the paint inside the livery: close the
    # livery mask (fills letter holes, ~40 px) and flatten anything brighter than paint white inside it.
    liv = Image.fromarray(((red | gold) & (s > 0.4)).astype(np.uint8) * 255).resize((1024, 1024), Image.BILINEAR)
    liv = liv.filter(ImageFilter.MaxFilter(21)).filter(ImageFilter.MinFilter(11)).resize(rgb.shape[1::-1], Image.BILINEAR)
    zone = np.asarray(liv) > 127
    hot = zone & (rgb.mean(-1) > W[0] * 0.93)        # letter edges/pinstripes; dark panel lines stay
    blend = zone & (red | gold) & (s < 0.65) & (s > 0.06) & (v > 0.70)  # livery/white edges: bright, part-saturated (windows are mid-grey)
    rgb[hot | blend] = W
    for x0, y0, x1, y1, mode in ERASE.get(key, []):
        sl = (slice(int(y0 * S), int(y1 * S)), slice(int(x0 * S), int(x1 * S)))
        if mode == "full":
            rgb[sl] = W
        else:  # flag: red/white blocks and their dark-red outline, keep grey shading underneath
            o_h, o_s, o_v = h[sl], s[sl], v[sl]
            m = (o_s > 0.12) | (rgb[sl].mean(-1) > W[0] + 0.03)
            m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(9))) > 0
            blk = rgb[sl]; blk[m] = W; rgb[sl] = blk
    rgba[..., :3] = rgb
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(rgba * 255).astype(np.uint8)).save(out, optimize=True)
    mr = flatten_metal_roughness(MODEL / "textures" / f"{key}_metallicRoughness.png",
                                 out.parent / f"{key}_metallicRoughness.png", rgb, W[0])
    return {"texture": key, "paint_white": round(float(W[0]) * 255), "red_px": int(red.sum()), "gold_px": int(gold.sum()),
            "mr_px_flattened": mr}


def flatten_metal_roughness(src: Path, out: Path, plain_rgb: np.ndarray, white: float) -> int:
    im = Image.open(src)
    mode = im.mode
    arr = np.asarray(im.convert("RGBA")).copy()
    paint = (np.abs(plain_rgb - white).max(-1) < 3.5 / 255)  # exactly paint white in the new base colour
    vals = arr[paint][:, :3]
    key = vals[:, 0].astype(np.int64) * 65536 + vals[:, 1].astype(np.int64) * 256 + vals[:, 2]
    mode_val = np.bincount(key).argmax()
    ref = np.array([mode_val // 65536, (mode_val // 256) % 256, mode_val % 256], dtype=np.uint8)
    # letters/stripes are smooth metal (metallic B well above the paint, roughness G well below); the paint's own
    # roughness grunge stays
    off = paint & ((arr[..., 2].astype(int) > int(ref[2]) + 40) | (arr[..., 1].astype(int) < int(ref[1]) - 40))
    arr[off, :3] = ref
    Image.fromarray(arr).convert(mode).save(out, optimize=True)
    return int(off.sum())


def main():
    stats = []
    for key in ("1001", "1002", "1003", "1004"):
        stats.append(strip(MODEL / "textures" / f"{key}_baseColor.png", MODEL / "textures" / "plain" / f"{key}_baseColor.png", key))
        print(stats[-1])
    g = json.loads((MODEL / "scene.gltf").read_text(encoding="utf-8"))
    for im in g["images"]:
        if im["uri"].split("/")[-1].split("_", 1)[-1] in ("baseColor.png", "metallicRoughness.png"):
            im["uri"] = "textures/plain/" + im["uri"].split("/")[-1]
    (MODEL / "scene_plain.gltf").write_text(json.dumps(g), encoding="utf-8")
    print(MODEL / "scene_plain.gltf")


if __name__ == "__main__":
    main()
