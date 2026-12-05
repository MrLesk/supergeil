"""Photorealistic <45s Single-Image-to-3D Wearable Garment Pipeline on Apple M5.

Given any uploaded clothing photo (RGBA studio cutout like hoodie.png, or raw phone photo):
1. Normalizes to a clean transparent front cutout via gpt-image-2.6-sunburst ONLY if background is opaque (~0.1s for RGBA cutouts, ~19s for raw photos).
2. Generates a sculpted volumetric 3D garment mesh (with real 3D hood, kangaroo pocket, cuffs, and fabric folds) via warm Hunyuan3D-2mini-Turbo on M5 MPS (~18.5s).
3. Locks canonical 1:1 front UV projection onto the high-res garment photo BEFORE pose adaptation so text ("OpenAI DevDay [2026]"), logos, drawstrings, and pocket tags stay 100% pixel-sharp, while synthesizing a clean logo-free woven fabric back atlas.
4. Registers torso, shoulders, and sleeves onto the realistic 3D mannequin, carves open the 3D neck/head collar cavity (leaving 3D hoods intact behind and beside the neck!), enforces body clearance, and exports a 4K PBR .glb!
"""

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import struct
import time

import cv2
from openai import OpenAI
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import torch
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


# The repo root: the folder above head_worker/. Found from this file's own place, so it works in every checkout.
ROOT = Path(__file__).resolve().parents[1]


def guess_garment_category(filename: str, rgba: np.ndarray) -> str:
    lower = filename.lower()
    if any(k in lower for k in ("pant", "trouser", "jean", "denim", "skirt", "short", "legging", "chino", "jogger")):
        return "bottoms"
    if any(k in lower for k in ("coat", "jacket", "blazer", "parka", "trench", "cardigan", "gilet", "vest")):
        return "outerwear"
    if any(k in lower for k in ("hoodie", "sweatshirt", "tee", "shirt", "top", "sweater", "knit", "crew", "polo")):
        return "tops"

    # Fallback geometry heuristic: true trousers or shorts split into exactly 2 leg columns
    # with an empty transparent center gap (unlike a long-sleeved shirt, which has 3 columns
    # and solid fabric filling the center torso).
    alpha = rgba[:, :, 3] > 100
    ys, xs = np.nonzero(alpha)
    if len(ys) > 500:
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        h = max(y1 - y0, 1)
        w = max(x1 - x0, 1)
        xc = (x0 + x1) // 2
        half_c = max(4, int(0.07 * w))
        two_leg_votes = 0
        for frac in (0.74, 0.78, 0.82):
            row = alpha[min(alpha.shape[0] - 1, int(y0 + frac * h)), :]
            padded = np.concatenate([[False], row, [False]])
            starts = np.flatnonzero((~padded[:-1]) & padded[1:])
            ends = np.flatnonzero(padded[:-1] & (~padded[1:]))
            # Ignore tiny 1-3px dust specks when counting solid horizontal columns
            runs = [e - s for s, e in zip(starts, ends) if (e - s) >= max(4, int(0.04 * w))]
            center_fill = float(row[max(0, xc - half_c) : min(len(row), xc + half_c)].mean())
            if len(runs) == 2 and center_fill < 0.15:
                two_leg_votes += 1
        if two_leg_votes >= 2 and (h / w) > 0.85:
            return "bottoms"
    return "tops"


GARMENT_CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": ["tops", "outerwear", "bottoms"]},
        "sub_type": {
            "type": "string",
            "enum": [
                "long_sleeve_top",
                "short_sleeve_top",
                "sleeveless_top",
                "jacket",
                "long_coat",
                "trousers",
                "shorts",
                "skirt",
            ],
        },
    },
    "required": ["category", "sub_type"],
    "additionalProperties": False,
}


def classify_garment_with_vision(rgba: np.ndarray, api_key: str) -> tuple[str, str] | None:
    """Classify garment category and cut using gpt-6-luna on a compact cutout preview (runs in parallel with Hunyuan3D)."""
    if not api_key:
        return None
    try:
        # Composite onto light neutral background and shrink to 512px for a fast ~1s vision response
        pil_rgba = Image.fromarray(rgba, mode="RGBA")
        pil_rgba.thumbnail((512, 512), Image.Resampling.LANCZOS)
        bg = Image.new("RGB", pil_rgba.size, (235, 235, 235))
        bg.paste(pil_rgba, mask=pil_rgba.split()[3])
        buf = io.BytesIO()
        bg.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        client = OpenAI(api_key=api_key, timeout=14.0)
        res = client.responses.create(
            model="gpt-6-luna",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Classify this single clothing item for 3D mannequin fitting. "
                                "Hoodies, sweaters, button-up shirts, polo shirts, T-shirts, and tank tops are 'tops'. "
                                "Coats, trench coats, parkas, jackets, blazers, and zip cardigans are 'outerwear'. "
                                "Trousers, jeans, chinos, leggings, shorts, and skirts are 'bottoms'. "
                                "Pick the closest matching category and sub_type."
                            ),
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{b64}",
                            "detail": "low",
                        },
                    ],
                }
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "garment_fit_class",
                    "strict": True,
                    "schema": GARMENT_CLASSIFY_SCHEMA,
                }
            },
        )
        data = json.loads(res.output_text)
        cat = str(data.get("category", ""))
        sub = str(data.get("sub_type", ""))
        if cat in ("tops", "outerwear", "bottoms") and sub in GARMENT_CLASSIFY_SCHEMA["properties"]["sub_type"]["enum"]:
            # Keep category and sub_type consistent if the model ever picks a mismatched pair
            if sub in ("trousers", "shorts", "skirt"):
                cat = "bottoms"
            elif sub in ("jacket", "long_coat"):
                cat = "outerwear"
            else:
                cat = "tops"
            return cat, sub
    except Exception as exc:
        print(f"[garment_pipeline] Vision classification fallback: {exc}", flush=True)
    return None


def has_clean_transparency(im: Image.Image) -> bool:
    if im.mode != "RGBA":
        return False
    alpha = np.asarray(im)[:, :, 3]
    border = np.concatenate([alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])
    return float(np.mean(border < 25)) > 0.85 and float(np.mean(alpha > 200)) > 0.12


def normalize_clothing_cutout_if_needed(src_path: Path, out_cutout_path: Path, api_key: str) -> tuple[np.ndarray, float]:
    """Return clean RGBA (H, W, 4) uint8 cutout and normalization time in seconds."""
    t0 = time.perf_counter()
    im = ImageOps.exif_transpose(Image.open(src_path))
    if has_clean_transparency(im):
        rgba = np.asarray(im.convert("RGBA"))
        Image.fromarray(rgba).save(out_cutout_path)
        return rgba, round(time.perf_counter() - t0, 2)

    # Check if image is already an isolated studio product shot on pure solid black or pure solid white background!
    rgb = np.asarray(im.convert("RGB"))
    h, w = rgb.shape[:2]
    corners = np.vstack([rgb[:12, :12].reshape(-1, 3), rgb[:12, -12:].reshape(-1, 3), rgb[-12:, :12].reshape(-1, 3), rgb[-12:, -12:].reshape(-1, 3)])
    bg_med = np.median(corners, axis=0)
    bg_std = float(np.std(corners))
    if bg_std < 6.0 and (np.all(bg_med < 12) or np.all(bg_med > 243)):
        diff = np.linalg.norm(rgb.astype(np.float32) - bg_med[None, None, :], axis=-1)
        raw_fg = (diff > 18.0).astype(np.uint8) * 255
        # Flood-fill background from corners so interior black/white prints stay 100% opaque!
        inv = 255 - raw_fg
        ff = inv.copy()
        mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        for seed in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            if ff[seed[1], seed[0]] > 0:
                cv2.floodFill(ff, mask, seed, 128)
        true_bg = ff == 128
        fg_mask = ~true_bg
        fg_frac = float(fg_mask.mean())
        top_edge_fg = float(fg_mask[:3, :].mean())
        bot_edge_fg = float(fg_mask[-3:, :].mean())
        side_edge_fg = float(max(fg_mask[:, :3].mean(), fg_mask[:, -3:].mean()))
        # Only use the fast studio shortcut when the garment sits cleanly framed with clear margins on all sides.
        # On-model white-background photos touch the top or bottom edges (neck, legs, hands) and must be isolated by OpenAI.
        if 0.10 < fg_frac < 0.72 and top_edge_fg < 0.04 and bot_edge_fg < 0.04 and side_edge_fg < 0.08:
            alpha = np.where(true_bg, 0, 255).astype(np.uint8)
            alpha = cv2.GaussianBlur(cv2.erode(alpha, np.ones((3, 3), np.uint8), iterations=1), (0, 0), 0.8)
            rgba = np.dstack([rgb, alpha])
            Image.fromarray(rgba).save(out_cutout_path)
            return rgba, round(time.perf_counter() - t0, 2)

    # General cluttered/worn photo -> canonicalize with OpenAI gpt-image-2.6-sunburst
    client = OpenAI(api_key=api_key, timeout=75.0, max_retries=2)
    prompt = (
        "Isolate this exact single garment as a clean front-facing ghost-mannequin studio product cutout on a 100% transparent background. "
        "Preserve 100% of all logos, printed text, graphics, drawstrings, pockets, buttons, zippers, ribbed cuffs, seams, and exact fabric weave and color. "
        "Present the garment upright, symmetric, unwrinkled macro silhouette with natural 3D volume. "
        "For tops or outerwear with sleeves, spread both sleeves cleanly outward in a natural 35 to 45 degree A-pose with clear empty transparent space "
        "separating the entire inner edge of each sleeve from the torso from armpit to cuff. "
        "For trousers, jeans, or shorts, keep both legs separated with clear empty transparent space between the inner thighs down to the hems. "
        "Lit with even neutral 5500K studio lighting and no human body parts or hanger visible."
    )
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    buf.name = "garment.png"
    res = client.images.edit(
        model="gpt-image-2.6-sunburst",
        image=buf,
        prompt=prompt,
        size="1024x1024",
        background="transparent",
    )
    raw_bytes = base64.b64decode(res.data[0].b64_json)
    out_cutout_path.write_bytes(raw_bytes)
    rgba = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGBA"))
    return rgba, round(time.perf_counter() - t0, 2)


def dominant_fabric_hex_and_swatch(rgba: np.ndarray, atlas_h: int = 2048, atlas_w: int = 2048) -> tuple[str, np.ndarray]:
    """Compute dominant fabric hex color and synthesize a clean, logo-free seamless woven back-fabric texture."""
    alpha = rgba[:, :, 3] > 180
    rgb = rgba[:, :, :3]
    fg_pixels = rgb[alpha]
    if len(fg_pixels) == 0:
        return "#3a4a6b", np.full((atlas_h, atlas_w, 3), [58, 74, 107], dtype=np.uint8)

    med_rgb = np.median(fg_pixels, axis=0)
    hex_col = "#{:02x}{:02x}{:02x}".format(*[int(np.clip(round(c), 0, 255)) for c in med_rgb])

    # Find largest clean interior patch matching median fabric color (excludes white text, green tags/cords, and dark holes!)
    h, w = alpha.shape
    eroded = cv2.erode(alpha.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    color_dist = np.linalg.norm(rgb.astype(np.float32) - med_rgb[None, None, :], axis=-1)
    clean_fabric = eroded & (color_dist < 38.0)

    # Sample a 180x180 clean fabric grain patch near the center-lower torso if available
    patch = None
    ps = max(64, min(h, w) // 7)
    best_score = -1
    for r0 in range(int(h * 0.25), int(h * 0.75), ps // 2):
        for c0 in range(int(w * 0.25), int(w * 0.75), ps // 2):
            sub_m = clean_fabric[r0 : r0 + ps, c0 : c0 + ps]
            if sub_m.shape == (ps, ps):
                score = int(sub_m.sum())
                if score > best_score and score == ps * ps:
                    best_score = score
                    patch = rgb[r0 : r0 + ps, c0 : c0 + ps].copy()

    if patch is None:
        # Fallback: fill non-clean pixels with median + subtle cotton grain
        rng = np.random.default_rng(7)
        grain = rng.normal(0.0, 2.2, size=(128, 128)).astype(np.float32)
        grain = cv2.GaussianBlur(grain, (0, 0), 0.7)[:, :, None]
        patch = np.clip(med_rgb[None, None, :] + grain, 0, 255).astype(np.uint8)

    # Mirror-tile patch seamlessly so back of garment has authentic woven fleece texture with zero tile seams!
    p_mx = np.concatenate([patch, patch[:, ::-1]], axis=1)
    p_m = np.concatenate([p_mx, p_mx[::-1, :]], axis=0)
    ry = int(np.ceil(atlas_h / p_m.shape[0]))
    rx = int(np.ceil(atlas_w / p_m.shape[1]))
    tiled = np.tile(p_m, (ry, rx, 1))[:atlas_h, :atlas_w]
    return hex_col, tiled


def canon_faces_from_split(ext_orig_idx: np.ndarray, split_faces: np.ndarray, n_orig: int) -> np.ndarray:
    return ext_orig_idx[split_faces]


def taubin_smooth_mesh(vertices: np.ndarray, faces: np.ndarray, steps: int = 8) -> np.ndarray:
    nv = len(vertices)
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 1], faces[:, 2], faces[:, 2], faces[:, 0]])
    cols = np.concatenate([faces[:, 1], faces[:, 0], faces[:, 2], faces[:, 1], faces[:, 0], faces[:, 2]])
    A = csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(nv, nv))
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    v = vertices.copy()
    for s in range(steps):
        factor = 0.48 if (s % 2 == 0) else -0.50
        v = v + factor * (((A @ v) / deg[:, None]) - v)
    return v


def pad_rgba_interior(rgba: np.ndarray) -> np.ndarray:
    """Dilate clean interior garment pixels outward into transparent border so silhouette edges never sample dark halo!"""
    alpha = rgba[:, :, 3]
    rgb = rgba[:, :, :3].copy()
    fg_raw = alpha > 235
    # Erode 14px inward so anti-aliased dark drop-shadow rims on black studio cutouts are completely excluded
    fg = cv2.erode(fg_raw.astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1) > 0
    if fg.sum() > 2000:
        luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        med_luma = float(np.median(luma[fg]))
        # Also exclude dark border shadow pixels near the outer rim while preserving interior graphics
        inner_core = cv2.erode(fg_raw.astype(np.uint8), np.ones((35, 35), np.uint8), iterations=1) > 0
        rim_zone = fg & (~inner_core)
        fg = fg & (~(rim_zone & (luma < med_luma * 0.42)))
    if fg.sum() < 500:
        fg = alpha > 140
    _, idx = distance_transform_edt(~fg, return_indices=True)
    outside = ~fg
    rgb[outside] = rgb[idx[0][outside], idx[1][outside]]
    rgb_smooth_out = cv2.GaussianBlur(rgb, (0, 0), 9.0)
    rgb[outside] = rgb_smooth_out[outside]
    return rgb


def build_4k_garment_pbr_atlas(
    canon_verts: np.ndarray,
    faces: np.ndarray,
    rgba: np.ndarray,
    atlas_w: int = 4096,
    atlas_h: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Unwrap into crisp Front [0..0.5] & Back [0.5..1.0] hemispheres locked 1:1 to the garment cutout before pose warp!"""
    img_h, img_w = rgba.shape[:2]
    ay, ax = np.nonzero(rgba[:, :, 3] > 128)
    px_x0, px_x1 = float(ax.min()), float(ax.max())
    px_y0, px_y1 = float(ay.min()), float(ay.max())

    vx0, vx1 = float(canon_verts[:, 0].min()), float(canon_verts[:, 0].max())
    vy0, vy1 = float(canon_verts[:, 1].min()), float(canon_verts[:, 1].max())

    # Map canonical 3D (x, y) directly to exact normalized [0..1] image coordinates (u_img, v_img_top_down)
    u_norm = (px_x0 + ((canon_verts[:, 0] - vx0) / max(vx1 - vx0, 1e-5)) * (px_x1 - px_x0)) / float(img_w)
    v_top = (px_y0 + ((vy1 - canon_verts[:, 1]) / max(vy1 - vy0, 1e-5)) * (px_y1 - px_y0)) / float(img_h)
    u_norm = np.clip(u_norm, 0.002, 0.998)
    v_gl = np.clip(1.0 - v_top, 0.002, 0.998)  # glTF UV v=1 at top, v=0 at bottom

    # Split triangles cleanly into contiguous Front (+Z) vs Back (-Z) hemispheres meeting ONLY along the side silhouette!
    tri_pts = canon_verts[faces]
    tri_centers = tri_pts.mean(axis=1)
    mesh_center = canon_verts.mean(axis=0)
    fn = np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0])
    if float(np.sum((tri_centers - mesh_center) * fn)) < 0.0:
        faces = faces[:, [0, 2, 1]]
        fn = -fn

    z_mid = 0.5 * (float(canon_verts[:, 2].min()) + float(canon_verts[:, 2].max()))
    z_span = max(float(np.ptp(canon_verts[:, 2])), 1e-4)
    fn_unit_z = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-9)
    score = ((tri_centers[:, 2] - z_mid) / (0.28 * z_span)) + 0.55 * fn_unit_z

    n_orig = len(canon_verts)
    v_deg = np.maximum(np.bincount(faces.ravel(), minlength=n_orig).astype(np.float64), 1.0)
    for _ in range(5):
        v_sum = (
            np.bincount(faces[:, 0], weights=score, minlength=n_orig)
            + np.bincount(faces[:, 1], weights=score, minlength=n_orig)
            + np.bincount(faces[:, 2], weights=score, minlength=n_orig)
        )
        v_avg = v_sum / v_deg
        score = (v_avg[faces[:, 0]] + v_avg[faces[:, 1]] + v_avg[faces[:, 2]]) / 3.0
    is_front_face = score >= 0.0

    # Duplicate only vertices shared along the side silhouette seam so every triangle stays 100% inside its island
    front_tris = faces[is_front_face]
    back_tris = faces[~is_front_face]
    used_front = np.zeros(n_orig, dtype=bool)
    used_back = np.zeros(n_orig, dtype=bool)
    used_front[front_tris.ravel()] = True
    used_back[back_tris.ravel()] = True
    shared = used_front & used_back

    remap_back = np.arange(n_orig, dtype=np.int64)
    shared_ids = np.flatnonzero(shared)
    remap_back[shared_ids] = np.arange(n_orig, n_orig + len(shared_ids), dtype=np.int64)

    ext_orig_idx = np.concatenate([np.arange(n_orig, dtype=np.int64), shared_ids])
    new_faces = np.vstack([front_tris, remap_back[back_tris]])

    uvs = np.zeros((len(ext_orig_idx), 2), dtype=np.float64)
    # Front island occupies u in [0.0, 0.5]
    uvs[:n_orig, 0] = u_norm * 0.5
    uvs[:n_orig, 1] = v_gl
    # Pure-back non-shared vertices + duplicated shared back vertices occupy u in [0.5, 1.0] (mirrored horizontally for seam continuity!)
    pure_back_idx = np.flatnonzero((~used_front) & used_back)
    uvs[pure_back_idx, 0] = 0.5 + (1.0 - u_norm[pure_back_idx]) * 0.5
    uvs[n_orig:, 0] = 0.5 + (1.0 - u_norm[shared_ids]) * 0.5
    uvs[n_orig:, 1] = v_gl[shared_ids]

    half_w = atlas_w // 2
    padded_front_rgb = pad_rgba_interior(rgba)
    front_half = cv2.resize(padded_front_rgb, (half_w, atlas_h), interpolation=cv2.INTER_LANCZOS4)

    hex_col, back_half = dominant_fabric_hex_and_swatch(rgba, atlas_h=atlas_h, atlas_w=half_w)

    # Add subtle realistic vertical drape & hood-shadow shading to back_half so rear looks three-dimensional
    yy = np.linspace(0.0, 1.0, atlas_h, dtype=np.float32)[:, None, None]
    xx = np.linspace(-1.0, 1.0, half_w, dtype=np.float32)[None, :, None]
    back_shade = (0.94 + 0.06 * np.cos(xx * 1.3) - 0.05 * (yy ** 1.6)).astype(np.float32)
    back_half = np.clip(back_half.astype(np.float32) * back_shade, 0, 255).astype(np.uint8)

    albedo = np.concatenate([front_half, back_half], axis=1)

    # Build 4K Fabric Normal + Matte Roughness/AO maps from luminance folds + fine woven micro-grain
    gray = cv2.cvtColor(albedo, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hp_folds = gray - cv2.GaussianBlur(gray, (0, 0), 3.5)
    hp_weave = gray - cv2.GaussianBlur(gray, (0, 0), 1.1)
    height_f = hp_folds * 0.65 + hp_weave * 0.35

    dx = cv2.Scharr(height_f, cv2.CV_32F, 1, 0) * 0.38
    dy = cv2.Scharr(height_f, cv2.CV_32F, 0, 1) * 0.38
    nx, ny, nz = -dx, dy, np.ones_like(dx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal_u8 = np.rint(np.clip(np.stack([(nx / nlen) * 0.5 + 0.5, (ny / nlen) * 0.5 + 0.5, (nz / nlen) * 0.5 + 0.5], axis=-1) * 255.0, 0, 255)).astype(np.uint8)

    ao = np.clip(0.82 + gray * 0.24, 0.55, 1.0)
    rough = np.clip(0.86 - hp_weave * 0.08, 0.68, 0.96)
    orm_u8 = np.rint(np.stack([ao, rough, np.zeros_like(rough)], axis=-1) * 255.0).astype(np.uint8)

    return ext_orig_idx, new_faces, uvs, albedo, normal_u8, orm_u8, hex_col


def compute_outward_vertex_normals(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = v[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if float(np.sum((tri.mean(axis=1) - v.mean(axis=0)) * fn)) < 0.0:
        fn = -fn
    vn = np.zeros_like(v)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    nlen = np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-8)
    return vn / nlen


def enforce_smooth_cloth_drape_clearance(
    v: np.ndarray,
    canon_faces: np.ndarray,
    b_verts: np.ndarray,
    b_nrms: np.ndarray,
    category: str,
    is_sleeveless: bool = False,
    is_short_or_skirt: bool = False,
) -> np.ndarray:
    """Ensure 3D garment sits strictly ON TOP OF the intact mannequin (>= 16-24mm clearance)
    with strict same-direction normal alignment and armpit/crotch crease protection so zero spikes ever form!"""
    nv = len(v)
    rows = np.concatenate([canon_faces[:, 0], canon_faces[:, 1], canon_faces[:, 1], canon_faces[:, 2], canon_faces[:, 2], canon_faces[:, 0]])
    cols = np.concatenate([canon_faces[:, 1], canon_faces[:, 0], canon_faces[:, 2], canon_faces[:, 1], canon_faces[:, 0], canon_faces[:, 2]])
    A = csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(nv, nv))
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)

    # Exclude opposing inner-armpit and inner-crotch skin creases from body donor set so ribcage/arm never fight!
    in_armpit_crease = (
        (np.abs(b_verts[:, 0]) > 0.135)
        & (np.abs(b_verts[:, 0]) < 0.235)
        & (b_verts[:, 1] > 1.15)
        & (b_verts[:, 1] < 1.42)
        & (np.abs(b_nrms[:, 0]) > 0.45)
    )
    in_crotch_crease = (
        (np.abs(b_verts[:, 0]) < 0.068)
        & (b_verts[:, 1] > 0.70)
        & (b_verts[:, 1] < 0.89)
        & (np.abs(b_nrms[:, 0]) > 0.45)
    )
    outer_b_mask = ~(in_armpit_crease | in_crotch_crease)
    b_pts_clean = b_verts[outer_b_mask]
    b_nrm_clean = b_nrms[outer_b_mask]

    b_tree = cKDTree(b_pts_clean)
    min_clear = 0.024 if category == "outerwear" else 0.017
    v_cur = v.copy()

    for pass_idx in range(2):
        g_nrms = compute_outward_vertex_normals(v_cur, canon_faces)
        dists, nearest_idx = b_tree.query(v_cur, k=1)
        nb = b_nrm_clean[nearest_idx]
        rel = v_cur - b_pts_clean[nearest_idx]
        signed_d = np.sum(rel * nb, axis=-1)
        same_dir = np.sum(g_nrms * nb, axis=-1) > 0.35

        if category in ("tops", "outerwear"):
            active = (v_cur[:, 1] < 1.518) & (v_cur[:, 1] > 0.55) & (dists < 0.055) & same_dir
        else:
            active = (v_cur[:, 1] < 1.02) & (v_cur[:, 1] > 0.065) & (dists < 0.055) & same_dir

        raw_need = np.zeros(nv, dtype=np.float64)
        nrm_accum = g_nrms.copy()

        need_mask = active & (signed_d < min_clear)
        if need_mask.any():
            raw_need[need_mask] = np.minimum(0.042, min_clear - signed_d[need_mask])
            nrm_accum[need_mask] = nb[need_mask]

        # Same-hemisphere Body -> Garment check (strictly dist < 50mm & dot(g_nrm, b_nrm) > 0.45!)
        g_tree = cKDTree(v_cur)
        if category in ("tops", "outerwear"):
            if is_sleeveless:
                b_cov_mask = (b_pts_clean[:, 1] > 0.90) & (b_pts_clean[:, 1] < 1.445) & (np.abs(b_pts_clean[:, 0]) < 0.165)
            else:
                b_cov_mask = (b_pts_clean[:, 1] > 0.89) & (b_pts_clean[:, 1] < 1.455) & ~(
                    (b_pts_clean[:, 1] >= 1.435) & ((b_pts_clean[:, 0] / 0.074) ** 2 + ((b_pts_clean[:, 2] - 0.018) / 0.062) ** 2 < 1.0)
                )
        else:
            y_lo = 0.52 if is_short_or_skirt else 0.115
            b_cov_mask = (b_pts_clean[:, 1] > y_lo) & (b_pts_clean[:, 1] < 0.965) & (np.abs(b_pts_clean[:, 0]) < 0.215)

        b_cov_pts = b_pts_clean[b_cov_mask]
        b_cov_nrm = b_nrm_clean[b_cov_mask]
        if len(b_cov_pts) > 0:
            g_dists, g_near = g_tree.query(b_cov_pts, k=5)
            for k_col in range(5):
                gi = g_near[:, k_col]
                gd = g_dists[:, k_col]
                align = np.sum(g_nrms[gi] * b_cov_nrm, axis=-1)
                proj = np.sum((v_cur[gi] - b_cov_pts) * b_cov_nrm, axis=-1)
                deficit = np.minimum(0.042, min_clear - proj)
                push_m = (gd < 0.050) & (align > 0.45) & (deficit > 0.0)
                if push_m.any():
                    gi_p = gi[push_m]
                    np.maximum.at(raw_need, gi_p, deficit[push_m])
                    nrm_accum[gi_p] = 0.5 * g_nrms[gi_p] + 0.5 * b_cov_nrm[push_m]

        if raw_need.max() < 1e-4:
            break

        # 1. Dilate across 18 hops so cloth bridges smoothly across anatomy
        lift = raw_need.copy()
        nrm_field = nrm_accum.copy()
        for _ in range(18):
            lift = np.maximum(raw_need, 0.95 * ((A @ lift) / deg))
            nrm_field = 0.4 * nrm_field + 0.6 * ((A @ nrm_field) / deg[:, None])

        # 2. Jacobi smooth lift envelope across 8 hops so neighboring vertices NEVER step sharply!
        for _ in range(8):
            lift = 0.35 * lift + 0.65 * ((A @ lift) / deg)
            nrm_field = 0.35 * nrm_field + 0.65 * ((A @ nrm_field) / deg[:, None])

        nrm_len = np.maximum(np.linalg.norm(nrm_field, axis=-1, keepdims=True), 1e-6)
        nrm_field /= nrm_len

        if category in ("tops", "outerwear"):
            r_neck = np.sqrt((v_cur[:, 0] / 0.062) ** 2 + ((v_cur[:, 2] - 0.022) / 0.056) ** 2)
            neck_lock = np.clip((r_neck - 0.85) / 0.30, 0.0, 1.0)
            lift = np.where(v_cur[:, 1] > 1.445, lift * neck_lock, lift)
        else:
            r_waist = np.sqrt((v_cur[:, 0] / 0.130) ** 2 + ((v_cur[:, 2] - 0.005) / 0.088) ** 2)
            waist_lock = np.clip((r_waist - 0.85) / 0.30, 0.0, 1.0)
            lift = np.where(v_cur[:, 1] > 0.965, lift * waist_lock, lift)

        v_lifted = v_cur + lift[:, None] * nrm_field
        v_cur = taubin_smooth_mesh(v_lifted, canon_faces, steps=6)

    return v_cur


def fit_and_carve_garment_onto_mannequin(
    canon_verts: np.ndarray,
    ext_orig_idx: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    category: str,
    gender: str = "male",
    filename_hint: str = "",
    sub_type: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align 3D garment onto the realistic mannequin, guide sleeves along relaxed arms, carve collar/neck opening, and enforce clearance!"""
    body_path = ROOT / "models/human_base_meshes" / f"{gender}_relaxed_body_ref.glb"
    b_scene = trimesh.load(body_path, process=False)
    b_mesh = next(iter(b_scene.geometry.values())) if isinstance(b_scene, trimesh.Scene) else b_scene
    b_verts = np.asarray(b_mesh.vertices, dtype=np.float64)
    b_nrms = np.asarray(b_mesh.vertex_normals, dtype=np.float64)

    v = canon_verts.copy()
    # Center X and Z initially
    v[:, 0] -= 0.5 * (v[:, 0].min() + v[:, 0].max())
    v[:, 2] -= 0.5 * (v[:, 2].min() + v[:, 2].max())

    lower_hint = filename_hint.lower()
    if category in ("tops", "outerwear"):
        g_width = float(np.ptp(v[:, 0]))
        g_height = float(np.ptp(v[:, 1]))
        if sub_type is not None:
            is_sleeveless = sub_type == "sleeveless_top"
        else:
            is_sleeveless = ("tank" in lower_hint or "vest" in lower_hint or "sleeveless" in lower_hint) or ((g_width / max(g_height, 1e-4)) < 0.66)

        if is_sleeveless:
            sh_band = (np.abs(v[:, 0]) > 0.24 * g_width) & (np.abs(v[:, 0]) < 0.42 * g_width)
        else:
            sh_band = (np.abs(v[:, 0]) > 0.14 * g_width) & (np.abs(v[:, 0]) < 0.20 * g_width)
        y_sh_garment = float(np.percentile(v[sh_band, 1], 98.5)) if sh_band.any() else float(v[:, 1].max() - 0.08 * g_height)
        y_bot_garment = float(np.percentile(v[:, 1], 0.8))
        torso_span_g = max(y_sh_garment - y_bot_garment, 1e-4)
        has_hood = (not is_sleeveless) and ((float(v[:, 1].max()) - y_sh_garment) > (0.09 * g_height))

        if category == "outerwear":
            if sub_type is not None:
                is_long_coat = sub_type == "long_coat"
            else:
                is_long_coat = ("coat" in lower_hint or "trench" in lower_hint or "parka" in lower_hint) or ((torso_span_g / max(g_width, 1e-4)) > 0.92)
            target_sh_y = 1.510
            target_bot_y = 0.620 if is_long_coat else 0.825
        else:
            target_sh_y = 1.500 if is_sleeveless else 1.504
            target_bot_y = 0.875 if is_sleeveless else 0.865

        scale_y = (target_sh_y - target_bot_y) / torso_span_g

        b_chest = b_verts[(np.abs(b_verts[:, 1] - 1.29) < 0.03) & (np.abs(b_verts[:, 0]) < 0.145)]
        b_min_z, b_max_z = float(np.percentile(b_chest[:, 2], 2)), float(np.percentile(b_chest[:, 2], 98))
        b_torso_d = b_max_z - b_min_z
        b_torso_w = float(np.ptp(b_verts[(np.abs(b_verts[:, 1] - 1.29) < 0.03) & (np.abs(b_verts[:, 0]) < 0.175), 0]))

        if is_sleeveless:
            y_chest_g = y_bot_garment + 0.58 * torso_span_g
            g_chest_all = v[np.abs(v[:, 1] - y_chest_g) < 0.05 * g_height]
            g_torso_w = float(np.ptp(g_chest_all[:, 0])) if len(g_chest_all) > 20 else g_width * 0.90
            scale_x = (b_torso_w * 1.07) / max(g_torso_w, 1e-4)
            g_chest = g_chest_all
        else:
            gender_width_mult = 0.94 if gender == "female" else 1.00
            outer_mult = 1.05 if category == "outerwear" else 1.00
            scale_x = scale_y * gender_width_mult * outer_mult
            y_chest_g = y_bot_garment + 0.62 * torso_span_g
            g_chest = v[(np.abs(v[:, 1] - y_chest_g) < 0.05 * g_height) & (np.abs(v[:, 0]) < 0.16 * g_width)]

        g_torso_d = float(np.percentile(g_chest[:, 2], 98) - np.percentile(g_chest[:, 2], 2)) if len(g_chest) > 20 else float(np.ptp(v[:, 2])) * 0.78
        depth_ease = 1.40 if category == "outerwear" else (1.34 if has_hood else 1.28)
        scale_z = max(scale_y * 0.88, (b_torso_d * depth_ease) / max(g_torso_d, 1e-4))

        v[:, 0] *= scale_x
        v[:, 1] = target_bot_y + (v[:, 1] - y_bot_garment) * scale_y
        v[:, 2] *= scale_z
        hem_ease = np.clip((0.96 - v[:, 1]) / 0.10, 0.0, 1.0) * np.clip((0.22 - np.abs(v[:, 0])) / 0.04, 0.0, 1.0)
        v[:, 0] *= (1.0 + (0.08 if category == "outerwear" else 0.06) * hem_ease)
        v[:, 2] *= (1.0 + (0.08 if category == "outerwear" else 0.06) * hem_ease)

        g_chest_after = v[(np.abs(v[:, 1] - 1.29) < 0.04) & (np.abs(v[:, 0]) < 0.13)]
        if len(g_chest_after) > 20:
            g_min_z = float(np.percentile(g_chest_after[:, 2], 2))
            g_max_z = float(np.percentile(g_chest_after[:, 2], 98))
            extra_z = 0.010 if category == "outerwear" else 0.004
            target_center_z = 0.5 * ((b_min_z - 0.014 - extra_z) + (b_max_z + 0.024 + extra_z))
            v[:, 2] += target_center_z - 0.5 * (g_min_z + g_max_z)
        else:
            v[:, 2] += 0.018

        if not is_sleeveless:
            for sgn in (-1.0, 1.0):
                arm_mask = (sgn * v[:, 0]) > 0.205
                if arm_mask.sum() < 30:
                    continue
                b_arm = b_verts[((sgn * b_verts[:, 0]) > 0.195) & (b_verts[:, 1] > 0.85) & (b_verts[:, 1] < 1.42)]
                if len(b_arm) < 30:
                    continue
                ys_grid = np.linspace(0.86, 1.40, 14)
                dx_grid, dz_grid = [], []
                for yg in ys_grid:
                    gb = v[arm_mask & (np.abs(v[:, 1] - yg) < 0.032)]
                    bb = b_arm[np.abs(b_arm[:, 1] - yg) < 0.032]
                    if len(gb) > 10 and len(bb) > 10:
                        dx_grid.append(float(np.clip(np.median(bb[:, 0]) - np.median(gb[:, 0]), -0.115, 0.115)))
                        dz_grid.append(float(np.clip(np.median(bb[:, 2]) - np.median(gb[:, 2]), -0.095, 0.095)))
                    else:
                        dx_grid.append(0.0)
                        dz_grid.append(0.0)
                dx_s = cv2.GaussianBlur(np.array(dx_grid, dtype=np.float32)[:, None], (0, 0), 1.8)[:, 0]
                dz_s = cv2.GaussianBlur(np.array(dz_grid, dtype=np.float32)[:, None], (0, 0), 1.8)[:, 0]

                w_lat = np.clip(((sgn * v[:, 0]) - 0.190) / 0.055, 0.0, 1.0) ** 1.5
                v[:, 0] += w_lat * np.interp(v[:, 1], ys_grid, dx_s)
                v[:, 2] += w_lat * np.interp(v[:, 1], ys_grid, dz_s)

        neck_cz = 0.022
        rx_c, rz_c = 0.065, 0.058
        r_ell = np.sqrt((v[:, 0] / rx_c) ** 2 + ((v[:, 2] - neck_cz) / rz_c) ** 2)

        in_funnel = (v[:, 1] > 1.455) & (v[:, 1] < 1.575) & (r_ell < 1.0)
        if in_funnel.any():
            w_f = np.clip(1.0 - r_ell[in_funnel], 0.0, 1.0) ** 1.25
            target_floor_y = 1.458
            v[in_funnel, 1] = v[in_funnel, 1] * (1.0 - w_f) + np.minimum(v[in_funnel, 1], target_floor_y) * w_f

        v_sm = taubin_smooth_mesh(v, canon_faces_from_split(ext_orig_idx, faces, len(v)), steps=4)
        collar_zone = (v[:, 1] > 1.450) & (r_ell < 1.20)
        v[collar_zone] = v_sm[collar_zone]

        keep_faces = faces
    else:
        # Bottoms (trousers / jeans / shorts / skirts)
        y_top_g = float(np.percentile(v[:, 1], 99.2))
        y_bot_g = float(np.percentile(v[:, 1], 0.8))
        g_span_y = max(y_top_g - y_bot_g, 1e-4)
        g_span_x = max(float(np.ptp(v[:, 0])), 1e-4)

        if sub_type is not None:
            is_skirt = sub_type == "skirt"
            is_short = sub_type == "shorts"
        else:
            is_explicit_pants = any(w in lower_hint for w in ("trouser", "pant", "jean", "denim", "chino", "jogger", "legging"))
            lower_band = v[np.abs(v[:, 1] - (y_bot_g + 0.22 * g_span_y)) < 0.04 * g_span_y]
            has_center_material = bool(len(lower_band) > 15 and np.min(np.abs(lower_band[:, 0])) < 0.025 * g_span_x)
            is_skirt = ("skirt" in lower_hint) or ((not is_explicit_pants) and has_center_material)
            is_short = (not is_skirt) and (("short" in lower_hint) or ((g_span_y / g_span_x) < 1.08))

        target_top_y = 1.005
        target_bot_y = 0.485 if is_skirt else (0.495 if is_short else 0.082)
        sy = (target_top_y - target_bot_y) / g_span_y

        b_hips = b_verts[(np.abs(b_verts[:, 1] - 0.93) < 0.025) & (np.abs(b_verts[:, 0]) < 0.21)]
        b_hip_w = float(np.ptp(b_hips[:, 0]))
        b_hip_min_z, b_hip_max_z = float(np.percentile(b_hips[:, 2], 2)), float(np.percentile(b_hips[:, 2], 98))
        b_hip_d = b_hip_max_z - b_hip_min_z

        g_hips = v[np.abs(v[:, 1] - (y_bot_g + 0.78 * g_span_y)) < 0.05 * g_span_y]
        g_hip_w = float(np.ptp(g_hips[:, 0])) if len(g_hips) > 20 else g_span_x * 0.85
        g_hip_d = float(np.percentile(g_hips[:, 2], 98) - np.percentile(g_hips[:, 2], 2)) if len(g_hips) > 20 else float(np.ptp(v[:, 2])) * 0.85

        hip_ease = 1.15 if "wide" in lower_hint else 1.09
        sx = (b_hip_w * hip_ease) / max(g_hip_w, 1e-4)
        sz = max(sx * 0.84, (b_hip_d * 1.24) / max(g_hip_d, 1e-4))

        v[:, 0] *= sx
        v[:, 1] = target_bot_y + (v[:, 1] - y_bot_g) * sy
        v[:, 2] *= sz

        g_hips_after = v[np.abs(v[:, 1] - 0.93) < 0.035]
        if len(g_hips_after) > 20:
            gz0, gz1 = float(np.percentile(g_hips_after[:, 2], 2)), float(np.percentile(g_hips_after[:, 2], 98))
            v[:, 2] += 0.5 * (b_hip_min_z + b_hip_max_z) - 0.5 * (gz0 + gz1)

        # Coaxially align split trouser legs below hip/crotch onto MannequinBody's left & right legs!
        if not is_skirt:
            for sgn in (-1.0, 1.0):
                leg_mask = ((sgn * v[:, 0]) > 0.012) & (v[:, 1] < 0.80)
                b_leg = b_verts[((sgn * b_verts[:, 0]) > 0.015) & (np.abs(b_verts[:, 0]) < 0.20) & (b_verts[:, 1] > target_bot_y) & (b_verts[:, 1] < 0.80)]
                if leg_mask.sum() < 30 or len(b_leg) < 30:
                    continue
                ys_grid = np.linspace(target_bot_y + 0.02, 0.78, 12)
                dx_g, dz_g = [], []
                for yg in ys_grid:
                    gb = v[leg_mask & (np.abs(v[:, 1] - yg) < 0.035)]
                    bb = b_leg[np.abs(b_leg[:, 1] - yg) < 0.035]
                    if len(gb) > 8 and len(bb) > 8:
                        dx_g.append(float(np.clip(np.median(bb[:, 0]) - np.median(gb[:, 0]), -0.145, 0.145)))
                        dz_g.append(float(np.clip(np.median(bb[:, 2]) - np.median(gb[:, 2]), -0.095, 0.095)))
                    else:
                        dx_g.append(0.0)
                        dz_g.append(0.0)
                dx_s = cv2.GaussianBlur(np.array(dx_g, dtype=np.float32)[:, None], (0, 0), 1.6)[:, 0]
                dz_s = cv2.GaussianBlur(np.array(dz_g, dtype=np.float32)[:, None], (0, 0), 1.6)[:, 0]
                w_leg = np.clip((0.80 - v[:, 1]) / 0.12, 0.0, 1.0) * (1.0 if sgn > 0 else 1.0)
                side_m = (sgn * v[:, 0]) > 0.005
                v[side_m, 0] += w_leg[side_m] * np.interp(v[side_m, 1], ys_grid, dx_s)
                v[side_m, 2] += w_leg[side_m] * np.interp(v[side_m, 1], ys_grid, dz_s)

        # Triangle-preserving smooth waistband interior depression (zero deleted triangles!)
        r_waist = np.sqrt((v[:, 0] / 0.135) ** 2 + ((v[:, 2] - 0.005) / 0.092) ** 2)
        in_waist_cap = (v[:, 1] > target_top_y - 0.035) & (r_waist < 1.0)
        if in_waist_cap.any():
            w_w = np.clip(1.0 - r_waist[in_waist_cap], 0.0, 1.0) ** 1.2
            v[in_waist_cap, 1] -= w_w * 0.045
        v_sm = taubin_smooth_mesh(v, canon_faces_from_split(ext_orig_idx, faces, len(v)), steps=3)
        waist_zone = (v[:, 1] > target_top_y - 0.045) & (r_waist < 1.15)
        v[waist_zone] = v_sm[waist_zone]
        keep_faces = faces

    # Enforce smooth bidirectional cloth-drape outward clearance so every 3D garment sits strictly ON TOP OF the intact mannequin!
    c_faces = canon_faces_from_split(ext_orig_idx, faces, len(v))
    slv_flag = bool(category in ("tops", "outerwear") and is_sleeveless)
    shrt_flag = bool(category == "bottoms" and (is_skirt or is_short))
    v = enforce_smooth_cloth_drape_clearance(
        v, c_faces, b_verts, b_nrms, category=category, is_sleeveless=slv_flag, is_short_or_skirt=shrt_flag
    )

    v_final_ext = v[ext_orig_idx]
    return v_final_ext, keep_faces, uvs


def repack_glb_png_to_jpeg(glb_bytes: bytes, quality: int = 88) -> bytes:
    """Losslessly preserve all geometry/normals/UVs while transcoding embedded PNG textures to 4:4:4 JPEG (~10x smaller GLBs!)."""
    magic, version, _ = struct.unpack_from("<III", glb_bytes, 0)
    if magic != 0x46546C67 or version != 2:
        return glb_bytes
    c0_len, c0_type = struct.unpack_from("<II", glb_bytes, 12)
    if c0_type != 0x4E4F534A:
        return glb_bytes
    gltf = json.loads(glb_bytes[20 : 20 + c0_len].decode("utf-8"))
    c1_off = 20 + c0_len
    if c1_off + 8 > len(glb_bytes):
        return glb_bytes
    c1_len, c1_type = struct.unpack_from("<II", glb_bytes, c1_off)
    if c1_type != 0x004E4942:
        return glb_bytes
    old_bin = memoryview(glb_bytes)[c1_off + 8 : c1_off + 8 + c1_len]

    bv_to_imgs: dict[int, list[dict]] = {}
    for img in gltf.get("images", []):
        bvi = img.get("bufferView")
        if bvi is not None and img.get("mimeType") == "image/png":
            bv_to_imgs.setdefault(bvi, []).append(img)
    if not bv_to_imgs:
        return glb_bytes

    new_bin = bytearray()
    for bvi, bv in enumerate(gltf.get("bufferViews", [])):
        off = int(bv.get("byteOffset", 0))
        ln = int(bv["byteLength"])
        raw_slice = bytes(old_bin[off : off + ln])
        if bvi in bv_to_imgs:
            pil_img = Image.open(io.BytesIO(raw_slice)).convert("RGB")
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
            raw_slice = buf.getvalue()
            for img in bv_to_imgs[bvi]:
                img["mimeType"] = "image/jpeg"
        while len(new_bin) % 4 != 0:
            new_bin.append(0)
        bv["byteOffset"] = len(new_bin)
        bv["byteLength"] = len(raw_slice)
        new_bin.extend(raw_slice)

    while len(new_bin) % 4 != 0:
        new_bin.append(0)
    gltf["buffers"][0]["byteLength"] = len(new_bin)

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad_json = (4 - (len(json_bytes) % 4)) % 4
    if pad_json:
        json_bytes += b" " * pad_json

    total_new = 12 + 8 + len(json_bytes) + 8 + len(new_bin)
    out = bytearray()
    out.extend(struct.pack("<III", 0x46546C67, 2, total_new))
    out.extend(struct.pack("<II", len(json_bytes), 0x4E4F534A))
    out.extend(json_bytes)
    out.extend(struct.pack("<II", len(new_bin), 0x004E4942))
    out.extend(new_bin)
    return bytes(out)


def generate_3d_garment_glb(
    src_image_path: Path,
    work_dir: Path,
    hy3d_pipe,
    api_key: str,
    filename_hint: str = "",
    atlas_w: int = 4096,
    atlas_h: int = 2048,
    octree_res: int = 168,
    on_cutout_ready=None,
    gpu_lock=None,
) -> dict:
    """Full pipeline: Photo -> RGBA Cutout -> Warm Hunyuan3D -> 4K Front-Locked PBR -> Male & Female Fitted .GLBs!

    on_cutout_ready: a function without arguments, or None. It is called once, as soon as cutout.png is complete.
    That is long before the 3D garment is done, so the caller can show the cutout early (execute_garment_job in service.py).
    """
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    cutout_path = work_dir / "cutout.png"

    rgba, norm_s = normalize_clothing_cutout_if_needed(src_image_path, cutout_path, api_key)
    if on_cutout_ready is not None:
        on_cutout_ready()
    fallback_category = guess_garment_category(filename_hint or src_image_path.name, rgba)

    # Classify category and cut via gpt-6-luna in parallel while Hunyuan3D runs on GPU (0s added wall time)
    classify_pool = ThreadPoolExecutor(max_workers=1)
    classify_fut = classify_pool.submit(classify_garment_with_vision, rgba, api_key)

    # Pad square RGBA with clean 6% transparent margin so Hunyuan3D never clips cuffs or hood!
    h, w = rgba.shape[:2]
    side = int(max(h, w) * 1.12)
    sq = np.zeros((side, side, 4), dtype=np.uint8)
    oy = (side - h) // 2
    ox = (side - w) // 2
    sq[oy : oy + h, ox : ox + w] = rgba
    pil_sq = Image.fromarray(sq)

    raw_cache = work_dir / "raw_hy3d_garment.glb"
    t_hy0 = time.perf_counter()
    if raw_cache.is_file() and hy3d_pipe == "USE_CACHED":
        s_raw = trimesh.load(raw_cache, process=False)
        raw_mesh = next(iter(s_raw.geometry.values())) if isinstance(s_raw, trimesh.Scene) else s_raw
        hy3d_s = 0.0
    else:
        def _run_hy3d():
            pipe_obj = hy3d_pipe() if callable(hy3d_pipe) and not hasattr(hy3d_pipe, "enable_flashvdm") else hy3d_pipe
            attempts = [
                (42, octree_res, 8, False),
                (123, 192, 10, False),
                (777, 128, 12, True),
            ]
            last_exc = None
            for seed, res_oct, n_steps, smooth_in in attempts:
                try:
                    img_in = pil_sq
                    if smooth_in:
                        arr_s = np.asarray(pil_sq).copy()
                        arr_s[:, :, 3] = cv2.dilate(arr_s[:, :, 3], np.ones((5, 5), np.uint8), iterations=1)
                        arr_s[:, :, :3] = cv2.GaussianBlur(arr_s[:, :, :3], (0, 0), 1.5)
                        img_in = Image.fromarray(arr_s)
                    mesh_out = pipe_obj(
                        image=img_in,
                        num_inference_steps=n_steps,
                        octree_resolution=res_oct,
                        num_chunks=20000,
                        generator=torch.Generator("cpu").manual_seed(seed),
                        output_type="trimesh",
                    )[0]
                    torch.mps.empty_cache()
                    if len(mesh_out.faces) > 200:
                        return mesh_out
                except Exception as exc:
                    last_exc = exc
                    print(f"[garment_pipeline] Hunyuan3D attempt (seed={seed}, res={res_oct}) failed: {exc}", flush=True)
                    torch.mps.empty_cache()
            raise RuntimeError(f"Hunyuan3D failed after all retries: {last_exc}")

        if gpu_lock is not None:
            with gpu_lock:
                raw_mesh = _run_hy3d()
        else:
            raw_mesh = _run_hy3d()
        raw_mesh.export(str(raw_cache))
        hy3d_s = round(time.perf_counter() - t_hy0, 2)

    # Decimate if dense (>75k faces) for snappy browser loading & smooth Taubin polish
    t_bake0 = time.perf_counter()
    if len(raw_mesh.faces) > 65000:
        try:
            raw_mesh = raw_mesh.simplify_quadric_decimation(face_count=55000)
        except Exception:
            pass

    # Remove any tiny disconnected marching-cubes dust specks (keep only the main garment body!)
    try:
        parts = raw_mesh.split(only_watertight=False)
        if len(parts) > 1:
            raw_mesh = max(parts, key=lambda m: len(m.faces))
    except Exception:
        pass

    canon_verts = np.asarray(raw_mesh.vertices, dtype=np.float64)
    canon_faces = np.asarray(raw_mesh.faces, dtype=np.int64)
    tri_pts0 = canon_verts[canon_faces]
    fn0 = np.cross(tri_pts0[:, 1] - tri_pts0[:, 0], tri_pts0[:, 2] - tri_pts0[:, 0])
    if float(np.sum((tri_pts0.mean(axis=1) - canon_verts.mean(axis=0)) * fn0)) < 0.0:
        canon_faces = canon_faces[:, [0, 2, 1]]
    canon_verts = taubin_smooth_mesh(canon_verts, canon_faces, steps=8)

    ext_orig_idx, split_faces, uvs, albedo_u8, normal_u8, orm_u8, hex_col = build_4k_garment_pbr_atlas(
        canon_verts, canon_faces, sq, atlas_w=atlas_w, atlas_h=atlas_h
    )

    mat = PBRMaterial(
        name="SupergeilGarment4KPBR",
        baseColorTexture=Image.fromarray(albedo_u8),
        normalTexture=Image.fromarray(normal_u8),
        metallicRoughnessTexture=Image.fromarray(orm_u8),
        occlusionTexture=Image.fromarray(orm_u8),
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )

    vision_cls = classify_fut.result()
    classify_pool.shutdown(wait=False)
    if vision_cls is not None:
        category, sub_type = vision_cls
    else:
        category, sub_type = fallback_category, None
    print(f"[garment_pipeline] Fitted category={category} sub_type={sub_type} (fallback={fallback_category})", flush=True)

    glb_paths = {}
    for gender in ("male", "female"):
        v_fit, f_fit, uv_fit = fit_and_carve_garment_onto_mannequin(
            canon_verts,
            ext_orig_idx,
            split_faces,
            uvs,
            category=category,
            gender=gender,
            filename_hint=filename_hint or src_image_path.name,
            sub_type=sub_type,
        )
        g_mesh = trimesh.Trimesh(
            vertices=v_fit,
            faces=f_fit,
            process=False,
            visual=TextureVisuals(uv=uv_fit, material=mat),
        )
        scene = trimesh.Scene()
        scene.add_geometry(g_mesh, geom_name=f"SupergeilGarment_{gender}")
        out_p = work_dir / f"garment_{gender}.glb"
        raw_glb = trimesh.exchange.gltf.export_glb(scene, include_normals=True)
        out_p.write_bytes(repack_glb_png_to_jpeg(raw_glb, quality=88))
        glb_paths[gender] = str(out_p)

    if raw_cache.is_file() and hy3d_pipe != "USE_CACHED":
        raw_cache.unlink(missing_ok=True)

    bake_s = round(time.perf_counter() - t_bake0, 2)
    total_s = round(time.perf_counter() - t0, 2)
    meta = {
        "category": category,
        "color": hex_col,
        "cutoutPath": str(cutout_path),
        "maleGlbPath": glb_paths["male"],
        "femaleGlbPath": glb_paths["female"],
        "timings": {
            "cutoutSeconds": norm_s,
            "hy3dSeconds": hy3d_s,
            "pbrAndFitSeconds": bake_s,
            "totalSeconds": total_s,
        },
    }
    # The caller gets these values as the answer. Do not also write them into a file in work_dir: for the demo
    # wardrobe that folder is inside web/public/, and the website would serve the file paths of this computer.
    return meta
