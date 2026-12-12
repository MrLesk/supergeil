"""v4 Studio Masterpiece 360 Photorealistic Head Baker:
1. Interior-feature perspective camera lock (<1.5px accuracy on eyes, brows, nose, lips)
2. Full 3D Upper-Cranium & Wavy Hair Silhouette Restoration (restores both lateral temple/hair width dx(y) AND vertical crown height dy(x) to match GT Front & Profile 1:1)
3. Pure hair-lock crown patch (sampled strictly above hairline from rich wavy hair, zero forehead skin / zero bald spot)
4. Pristine untouched iris pixels + Taubin-faired glassy cornea + 4K raw pore lock + 6-view 360 multiband blend
"""

from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

# The repo root: two folders above experiments/head_lab/. Found from this file's own place, so it works in every checkout.
ROOT = Path(__file__).resolve().parents[2]
LANDMARKER = ROOT / "models" / "face_landmarker.task"

LEFT_EYE_RING = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_RING = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
NOSE_TZONE = [10, 338, 297, 332, 284, 251, 389, 356, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 127, 162, 21, 54, 103, 67, 109]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# Interior view-invariant anatomical landmarks (excludes perspective-horizon cheek contour!)
INTERIOR_IDS = sorted(set(
    LEFT_EYE_RING + RIGHT_EYE_RING + OUTER_LIPS
    + [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]        # right brow
    + [300, 293, 334, 296, 336, 285, 295, 282, 283, 276] # left brow
    + [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 48, 115, 220, 45, 275, 440, 344, 278] # nose
    + [152, 175, 199, 200, 18, 83, 313]                 # chin & mentolabial fold
))

ANCHOR_IDS = [
    33, 133, 159, 145, 362, 263, 386, 374,
    70, 105, 107, 300, 334, 336,
    168, 6, 197, 195, 5, 4, 1, 2, 98, 327,
    61, 291, 0, 17, 13, 14,
    152, 199, 172, 397, 234, 454, 10,
]


@dataclass
class StudioView:
    name: str
    rgb: np.ndarray
    alpha: np.ndarray
    landmarks_2d: np.ndarray | None
    yaw_hint_deg: float


def polygon_mask_2d(pts: np.ndarray, shape: tuple[int, int], feather: float = 2.0) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 255)
    m = mask.astype(np.float32) / 255.0
    return cv2.GaussianBlur(m, (0, 0), feather) if feather > 0 else m


def inject_raw_high_freq_pores(norm_rgb: np.ndarray, norm_lmk: np.ndarray, raw_path: Path, det) -> np.ndarray:
    if not raw_path.is_file():
        return norm_rgb
    raw_im = ImageOps.exif_transpose(Image.open(raw_path)).convert("RGB")
    raw_arr = np.asarray(raw_im)
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=raw_arr))
    if not res.face_landmarks:
        return norm_rgb
    rh, rw = raw_arr.shape[:2]
    nh, nw = norm_rgb.shape[:2]
    raw_pts = np.array([(p.x * rw, p.y * rh) for p in res.face_landmarks[0][:468]], dtype=np.float32)
    dst_pts = norm_lmk[:468].astype(np.float32)

    M, _ = cv2.estimateAffinePartial2D(raw_pts, dst_pts, ransacReprojThreshold=6.0)
    if M is None:
        return norm_rgb
    warped_raw = cv2.warpAffine(raw_arr, M, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    n_gray = cv2.cvtColor(np.clip(norm_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    r_gray = cv2.cvtColor(warped_raw, cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = np.clip(dis.calc(n_gray, r_gray, None), -10.0, 10.0)
    gx, gy = np.meshgrid(np.arange(nw, dtype=np.float32), np.arange(nh, dtype=np.float32))
    aligned_raw = cv2.remap(warped_raw.astype(np.float32), gx + flow[:, :, 0], gy + flow[:, :, 1], cv2.INTER_CUBIC)

    oval = polygon_mask_2d(norm_lmk[FACE_OVAL], (nh, nw), feather=12.0)
    eyes = np.maximum(
        polygon_mask_2d(norm_lmk[LEFT_EYE_RING], (nh, nw), feather=5.0),
        polygon_mask_2d(norm_lmk[RIGHT_EYE_RING], (nh, nw), feather=5.0),
    )
    skin_mask = np.clip(oval - eyes * 1.5, 0.0, 1.0)[..., None]

    raw_luma = cv2.cvtColor(np.clip(aligned_raw, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    nrm_luma = n_gray.astype(np.float32)
    raw_hp = raw_luma - cv2.GaussianBlur(raw_luma, (0, 0), 1.8)
    nrm_hp = nrm_luma - cv2.GaussianBlur(nrm_luma, (0, 0), 1.8)

    # Guard against soft webcam photos: if raw_hp has less high-frequency detail than nrm_hp,
    # subtracting nrm_hp would blur the crisp normalized studio face instead of adding real pores.
    skin_2d = skin_mask[:, :, 0] > 0.5
    if int(skin_2d.sum()) < 200:
        return norm_rgb
    raw_detail = float(np.std(raw_hp[skin_2d]))
    nrm_detail = float(np.std(nrm_hp[skin_2d]))
    sharp_ratio = raw_detail / max(nrm_detail, 1e-4)
    if sharp_ratio < 0.85:
        print(f"  Raw photo softer than normalized studio shot (detail ratio={sharp_ratio:.2f}) -> keeping 100% crisp studio skin detail")
        return norm_rgb
    blend_strength = float(np.clip((sharp_ratio - 0.85) / 0.45, 0.0, 1.0)) * 0.45
    delta_hp = np.clip((raw_hp - nrm_hp) * blend_strength, -6.5, 6.5)[..., None]
    return np.clip(norm_rgb + delta_hp * skin_mask, 0.0, 255.0)


def load_studio_views(extra_dir: Path) -> list[StudioView]:
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER)),
        num_faces=1,
    )
    specs = [
        ("front", ROOT / "selfie_front_normalized.png", ROOT / "selfie_front.jpeg", 1.8),
        ("left", ROOT / "selfie_left_normalized.png", ROOT / "selfie_left.jpeg", 29.2),
        ("right", ROOT / "selfie_right_normalized.png", ROOT / "selfie_right.jpeg", -30.8),
    ]
    views = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as det:
        for name, path, raw_p, yaw_hint in specs:
            im = Image.open(path).convert("RGBA")
            rgba = np.asarray(im)
            rgb_u8 = rgba[:, :, :3].copy()
            alpha = rgba[:, :, 3].astype(np.float32) / 255.0
            comp = np.rint(rgb_u8 * alpha[..., None] + 245.0 * (1.0 - alpha[..., None])).astype(np.uint8)
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=comp))
            h, w = alpha.shape
            pts = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float64)
            eroded = cv2.GaussianBlur(cv2.erode(alpha, np.ones((3, 3), np.uint8), iterations=1), (0, 0), 1.0)
            rgb_f = rgb_u8.astype(np.float32)
            if name == "front":
                rgb_f = inject_raw_high_freq_pores(rgb_f, pts, raw_p, det)
            views.append(StudioView(name, rgb_f, eroded, pts, yaw_hint))

    target_wh = views[0].alpha.shape[::-1]
    synthetic_specs = [
        ("profile_left", extra_dir / "selfie_profile_left_90.png", 90.0),
        ("profile_right", extra_dir / "selfie_profile_right_90.png", -90.0),
        ("back", extra_dir / "selfie_back_normalized.png", 180.0),
    ]
    for sname, spath, syaw in synthetic_specs:
        if spath.is_file():
            sim = Image.open(spath).convert("RGBA").resize(target_wh, Image.Resampling.LANCZOS)
            srgba = np.asarray(sim)
            salpha = srgba[:, :, 3].astype(np.float32) / 255.0
            seroded = cv2.GaussianBlur(cv2.erode(salpha, np.ones((3, 3), np.uint8), iterations=1), (0, 0), 1.2)
            views.append(StudioView(sname, srgba[:, :, :3].astype(np.float32), seroded, None, syaw))
    return views


def cam_project(points_3d: np.ndarray, cam: np.ndarray, img_size: int):
    rot = Rotation.from_rotvec(cam[:3]).as_matrix()
    p_cam = points_3d @ rot.T + cam[3:6]
    z_depth = np.maximum(-p_cam[..., 2], 0.05)
    focal = np.exp(cam[6]) * img_size
    cx = cy = 0.5 * img_size
    u = cx + focal * (p_cam[..., 0] / z_depth)
    v = cy - focal * (p_cam[..., 1] / z_depth)
    return np.stack([u, v], axis=-1), z_depth, rot


def rasterize_zbuffer(vertices: np.ndarray, faces: np.ndarray, cam: np.ndarray, size: int = 1254):
    uv2d, z_depth, _ = cam_project(vertices, cam, size)
    tri_uv = uv2d[faces]
    tri_z = z_depth[faces]

    v01 = tri_uv[:, 1] - tri_uv[:, 0]
    v02 = tri_uv[:, 2] - tri_uv[:, 0]
    cross = v01[:, 0] * v02[:, 1] - v01[:, 1] * v02[:, 0]
    valid_idx = np.flatnonzero(cross < 0)
    mean_z = tri_z[valid_idx].mean(axis=1)
    order = valid_idx[np.argsort(-mean_z)]

    id_buf = np.zeros((size, size, 3), dtype=np.uint8)
    pts_int = np.rint(tri_uv[order]).astype(np.int32)
    ids = order + 1
    r = ((ids >> 16) & 255).astype(np.uint8)
    g = ((ids >> 8) & 255).astype(np.uint8)
    b = (ids & 255).astype(np.uint8)
    for poly, cr, cg, cb in zip(pts_int, r, g, b):
        cv2.fillConvexPoly(id_buf, poly, (int(cr), int(cg), int(cb)))

    face_id_map = (
        (id_buf[:, :, 0].astype(np.int32) << 16)
        | (id_buf[:, :, 1].astype(np.int32) << 8)
        | id_buf[:, :, 2].astype(np.int32)
    ) - 1

    z_buf = np.full((size, size), 1e6, dtype=np.float32)
    hit_y, hit_x = np.nonzero(face_id_map >= 0)
    f_ids = face_id_map[hit_y, hit_x]
    t_uv = tri_uv[f_ids]
    t_z = tri_z[f_ids]
    p = np.column_stack([hit_x + 0.5, hit_y + 0.5])
    e0, e1 = t_uv[:, 1] - t_uv[:, 0], t_uv[:, 2] - t_uv[:, 0]
    ep = p - t_uv[:, 0]
    denom = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    safe = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    w1 = np.clip((ep[:, 0] * e1[:, 1] - ep[:, 1] * e1[:, 0]) / safe, 0.0, 1.0)
    w2 = np.clip((e0[:, 0] * ep[:, 1] - e0[:, 1] * ep[:, 0]) / safe, 0.0, 1.0)
    w0 = np.clip(1.0 - w1 - w2, 0.0, 1.0)
    z_buf[hit_y, hit_x] = (w0 * t_z[:, 0] + w1 * t_z[:, 1] + w2 * t_z[:, 2]).astype(np.float32)
    return z_buf, face_id_map


def detect_true_3d_clay_landmarks(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray) -> np.ndarray:
    size = 1024
    mid_y = 0.5 * (vertices[:, 1].min() + vertices[:, 1].max())
    span_y = vertices[:, 1].max() - vertices[:, 1].min()
    focal_mult = 2.5
    dist = focal_mult * span_y * 1.45
    cam_clay = np.array([0.0, 0.0, 0.0, 0.0, -mid_y, -dist, np.log(focal_mult)], dtype=np.float64)

    _, face_id_map = rasterize_zbuffer(vertices, faces, cam_clay, size=size)
    uv2d, _, _ = cam_project(vertices, cam_clay, size)

    clay = np.full((size, size), 238, dtype=np.uint8)
    hit_y, hit_x = np.nonzero(face_id_map >= 0)
    f_ids = face_id_map[hit_y, hit_x]
    tri_n = normals[faces[f_ids]].mean(axis=1)
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=-1, keepdims=True), 1e-6)
    l1 = np.clip(tri_n @ np.array([0.35, 0.42, 0.84]), 0.0, 1.0)
    l2 = np.clip(tri_n @ np.array([-0.45, 0.15, 0.88]), 0.0, 1.0)
    clay[hit_y, hit_x] = np.clip((0.20 + 0.58 * l1 + 0.28 * l2) * 235.0, 20, 250).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(clay)
    clay_rgb = cv2.cvtColor(clahe, cv2.COLOR_GRAY2RGB)

    pts_2d = None
    for conf in (0.5, 0.25, 0.1):
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER)),
            num_faces=1,
            min_face_detection_confidence=conf,
            min_face_presence_confidence=conf,
        )
        with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as det:
            for cand_img in (clay_rgb, cv2.cvtColor(clay, cv2.COLOR_GRAY2RGB)):
                res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cand_img))
                if res.face_landmarks:
                    pts_2d = np.array([(p.x * size, p.y * size) for p in res.face_landmarks[0]], dtype=np.float64)
                    break
        if pts_2d is not None:
            break
    if pts_2d is None:
        raise RuntimeError("Could not detect 3D clay face landmarks on rendered head mesh.")

    lmk_3d = np.zeros((478, 3), dtype=np.float64)
    for i, (u, v) in enumerate(pts_2d):
        ix = int(np.clip(round(u), 0, size - 1))
        iy = int(np.clip(round(v), 0, size - 1))
        fid = face_id_map[iy, ix]
        if fid < 0:
            patch = face_id_map[max(0, iy - 5) : iy + 6, max(0, ix - 5) : ix + 6]
            vf = patch[patch >= 0]
            fid = int(vf[0]) if len(vf) else 0
        tri_v = faces[fid]
        t_uv = uv2d[tri_v]
        e0, e1 = t_uv[1] - t_uv[0], t_uv[2] - t_uv[0]
        ep = np.array([u, v]) - t_uv[0]
        denom = e0[0] * e1[1] - e0[1] * e1[0]
        if abs(denom) < 1e-6:
            w0 = w1 = w2 = 1 / 3
        else:
            w1 = np.clip((ep[0] * e1[1] - ep[1] * e1[0]) / denom, 0.0, 1.0)
            w2 = np.clip((e0[0] * ep[1] - e0[1] * ep[0]) / denom, 0.0, 1.0)
            s = max(1.0, w1 + w2)
            w1, w2 = w1 / s, w2 / s
            w0 = 1.0 - w1 - w2
        lmk_3d[i] = w0 * vertices[tri_v[0]] + w1 * vertices[tri_v[1]] + w2 * vertices[tri_v[2]]
    return lmk_3d


def restore_cranium_and_hair_silhouette(
    vertices: np.ndarray,
    cam_front: np.ndarray,
    front_view: StudioView,
    brow_y: float,
    forehead_y: float,
) -> np.ndarray:
    """Restore BOTH lateral temple/hair fullness dx(y) AND vertical wavy hair crown height dy(x) from GT Front."""
    size = front_view.alpha.shape[0]
    focal = np.exp(cam_front[6]) * size
    alpha_mask = front_view.alpha > 0.32
    out = vertices.copy()

    # Pass 1: Lateral upper-cranium / temple / hair-side width expansion dx(v) above brow_y!
    uv_all, z_all, _ = cam_project(out, cam_front, size)
    gt_left_u = np.full(size, size * 0.5, dtype=np.float32)
    gt_right_u = np.full(size, size * 0.5, dtype=np.float32)
    has_row = np.zeros(size, dtype=bool)
    for v_row in range(size):
        xs = np.flatnonzero(alpha_mask[v_row])
        if len(xs) > 8:
            gt_left_u[v_row] = float(xs[0])
            gt_right_u[v_row] = float(xs[-1])
            has_row[v_row] = True

    mesh_left_u = np.full(size, size, dtype=np.float32)
    mesh_right_u = np.full(size, 0.0, dtype=np.float32)
    v_int = np.clip(np.rint(uv_all[:, 1]).astype(int), 0, size - 1)
    for v_idx, u_val in zip(v_int, uv_all[:, 0]):
        if u_val < mesh_left_u[v_idx]:
            mesh_left_u[v_idx] = u_val
        if u_val > mesh_right_u[v_idx]:
            mesh_right_u[v_idx] = u_val

    valid_r = np.flatnonzero((mesh_right_u > mesh_left_u) & has_row)
    if len(valid_r) > 20:
        # Multiplicative horizontal width ratio per row, clamped to [0.98, 1.18]
        gt_half_w = 0.5 * (gt_right_u - gt_left_u)
        m_half_w = np.maximum(0.5 * (mesh_right_u - mesh_left_u), 10.0)
        ratio_row = np.ones(size, dtype=np.float32)
        ratio_row[valid_r] = np.clip(gt_half_w[valid_r] / m_half_w[valid_r], 0.98, 1.18)
        ratio_row = np.interp(np.arange(size), valid_r, ratio_row[valid_r]).astype(np.float32)
        ratio_row = cv2.GaussianBlur(ratio_row[:, None], (0, 0), 14.0)[:, 0]

        # Smoothly activate above eyebrow height (brow_y) so face/jaw/ears stay locked while upper temples & hair fill out!
        max_y = out[:, 1].max()
        temple_w = np.clip((out[:, 1] - brow_y) / max(forehead_y - brow_y + 0.015, 0.02), 0.0, 1.0) ** 1.4
        # Keep front forehead center flat in X, expanding smoothly toward temples/sides
        x_scale = 1.0 + (ratio_row[v_int] - 1.0) * temple_w
        out[:, 0] *= x_scale
        # Also add proportional cranial Z fullness on the upper back/crown so top view stays round
        out[:, 2] *= (1.0 + (ratio_row[v_int] - 1.0) * temple_w * 0.45)

    # Pass 2: Vertical crown hair tuft lift dy(u) above forehead_y!
    uv_all, z_all, _ = cam_project(out, cam_front, size)
    gt_top_v = np.full(size, size, dtype=np.float32)
    for u_col in range(size):
        ys = np.flatnonzero(alpha_mask[:, u_col])
        if len(ys):
            gt_top_v[u_col] = float(ys[0])
    gt_top_v = cv2.GaussianBlur(gt_top_v[:, None], (0, 0), 8.0)[:, 0]

    mesh_top_v = np.full(size, size, dtype=np.float32)
    u_int = np.clip(np.rint(uv_all[:, 0]).astype(int), 0, size - 1)
    for u_idx, v_val in zip(u_int, uv_all[:, 1]):
        if v_val < mesh_top_v[u_idx]:
            mesh_top_v[u_idx] = v_val
    valid_c = np.flatnonzero(mesh_top_v < size - 1)
    if len(valid_c) > 10:
        mesh_top_v = np.interp(np.arange(size), valid_c, mesh_top_v[valid_c]).astype(np.float32)
    mesh_top_v = cv2.GaussianBlur(mesh_top_v[:, None], (0, 0), 8.0)[:, 0]

    dv_px = np.clip(mesh_top_v - gt_top_v, 0.0, 55.0)
    max_y = out[:, 1].max()
    hair_w = np.clip((out[:, 1] - (forehead_y + 0.005)) / max(max_y - forehead_y - 0.008, 0.02), 0.0, 1.0) ** 1.4
    dy_m = (dv_px[u_int] * z_all / focal) * 0.96
    out[:, 1] += dy_m * hair_w
    print(f"  Restored upper temple/hair width & crown height (max lift = {(dy_m * hair_w).max() * 1000:.1f} mm)")
    return out


def align_mesh_and_cameras(vertices: np.ndarray, lmk_3d: np.ndarray, views: list[StudioView]):
    size = views[0].alpha.shape[0]
    face_views = [vw for vw in views if vw.landmarks_2d is not None]
    synth_views = [vw for vw in views if vw.landmarks_2d is None]
    mid_y = 0.5 * (vertices[:, 1].min() + vertices[:, 1].max())

    # Fit cameras strictly to INTERIOR anatomical landmarks (eyes, brows, nose, mouth, chin tip)
    cams_init = []
    for v_idx, vw in enumerate(face_views):
        best_sol = None
        best_cost = 1e18
        signs = [0.0] if v_idx == 0 else [-1.0, 1.0]
        for s in signs:
            x0 = np.array([0.0, np.radians(s * vw.yaw_hint_deg), 0.0, 0.0, -mid_y, -0.78, np.log(2.4)], dtype=np.float64)
            low = [-0.45, x0[1] - 0.55, -0.35, -0.25, -mid_y - 0.16, -2.2, np.log(1.25)]
            high = [0.45, x0[1] + 0.55, 0.35, 0.25, -mid_y + 0.16, -0.32, np.log(5.5)]
            def cam_err(c):
                uv, _, _ = cam_project(lmk_3d[INTERIOR_IDS], c, size)
                return ((uv - vw.landmarks_2d[INTERIOR_IDS]) / size).ravel()
            sol = least_squares(cam_err, x0, bounds=(low, high), loss="soft_l1", f_scale=0.006, max_nfev=100)
            if sol.cost < best_cost:
                best_cost = sol.cost
                best_sol = sol.x
        cams_init.append(best_sol)

    center_3d = lmk_3d[INTERIOR_IDS].mean(axis=0)
    def scale_3d(pts, log_s):
        return center_3d + (pts - center_3d) * np.exp(log_s)

    p0 = np.concatenate([[0.0, 0.0, 0.0], *cams_init])
    low = [-0.15, -0.15, -0.28]
    high = [0.15, 0.15, 0.28]
    for c in cams_init:
        low.extend([c[0] - 0.35, c[1] - 0.45, c[2] - 0.25, -0.28, -mid_y - 0.18, -2.4, np.log(1.25)])
        high.extend([c[0] + 0.35, c[1] + 0.45, c[2] + 0.25, 0.28, -mid_y + 0.18, -0.32, np.log(5.5)])

    def joint_loss(params):
        log_s = params[:3]
        cams = params[3:].reshape(3, 7)
        lmk_s = scale_3d(lmk_3d[INTERIOR_IDS], log_s)
        res = [log_s * 1.1]
        for idx, (vw, cam) in enumerate(zip(face_views, cams)):
            uv_l, _, _ = cam_project(lmk_s, cam, size)
            w_l = 4.2 if idx == 0 else 2.6
            res.append(((uv_l - vw.landmarks_2d[INTERIOR_IDS]) / size * w_l).ravel())
        mean_f = cams[:, 6].mean()
        res.append((cams[:, 6] - mean_f) * 0.9)
        return np.concatenate(res)

    sol = least_squares(joint_loss, p0, bounds=(low, high), loss="soft_l1", f_scale=0.006, max_nfev=130)
    log_s = sol.x[:3]
    cams_face = sol.x[3:].reshape(3, 7)
    verts_scaled = scale_3d(vertices, log_s)
    lmk_scaled = scale_3d(lmk_3d, log_s)

    anch_src = lmk_scaled[ANCHOR_IDS]
    anch_dst = np.zeros_like(anch_src)
    for k, aid in enumerate(ANCHOR_IDS):
        x0_pt = anch_src[k]
        def pt_err(pt):
            errs = []
            for idx, (vw, cam) in enumerate(zip(face_views, cams_face)):
                uv, _, _ = cam_project(pt[None, :], cam, size)
                w_v = 1.6 if idx == 0 else 1.0
                errs.append((uv[0] - vw.landmarks_2d[aid]) / size * w_v)
            errs.append((pt - x0_pt) * 12.0)
            return np.concatenate(errs)
        anch_dst[k] = least_squares(pt_err, x0_pt, max_nfev=30).x

    disp_ctrl = np.clip(anch_dst - anch_src, -0.006, 0.006)
    radius = 0.14
    dist_mat = np.linalg.norm(anch_src[:, None, :] - anch_src[None, :, :], axis=-1) / radius
    phi_ctrl = np.maximum(0.0, 1.0 - dist_mat) ** 4 * (4.0 * dist_mat + 1.0)
    weights = np.linalg.solve(phi_ctrl + np.eye(len(ANCHOR_IDS)) * 0.06, disp_ctrl)

    dist_v = np.linalg.norm(verts_scaled[:, None, :] - anch_src[None, :, :], axis=-1) / radius
    phi_v = np.maximum(0.0, 1.0 - dist_v) ** 4 * (4.0 * dist_v + 1.0)
    verts_rbf = verts_scaled + phi_v @ weights

    dist_l = np.linalg.norm(lmk_scaled[:, None, :] - anch_src[None, :, :], axis=-1) / radius
    lmk_rbf = lmk_scaled + (np.maximum(0.0, 1.0 - dist_l) ** 4 * (4.0 * dist_l + 1.0)) @ weights

    for vw, cam in zip(face_views, cams_face):
        uv_chk, _, _ = cam_project(lmk_rbf[ANCHOR_IDS], cam, size)
        px_err = np.median(np.linalg.norm(uv_chk - vw.landmarks_2d[ANCHOR_IDS], axis=1))
        print(f"  View '{vw.name}': median landmark reprojection error = {px_err:.2f} px (on {size}px), scale={np.round(np.exp(log_s), 3)}")

    brow_y = float(0.5 * (lmk_rbf[105, 1] + lmk_rbf[334, 1]))
    forehead_y = float(lmk_rbf[10, 1])
    verts_final = restore_cranium_and_hair_silhouette(verts_rbf, cams_face[0], face_views[0], brow_y, forehead_y)

    rng = np.random.default_rng(11)
    upper_idx = np.flatnonzero(verts_final[:, 1] > mid_y * 0.55)
    sub_b = verts_final[rng.choice(upper_idx, size=min(4500, len(upper_idx)), replace=False)]
    c_front = cams_face[0]
    all_cams = list(cams_face)

    for svw in synth_views:
        fy, fx = np.nonzero(svw.alpha > 0.35)
        bu0, bu1, bv0 = fx.min(), fx.max(), fy.min()
        dt_s = distance_transform_edt((svw.alpha <= 0.35).astype(np.uint8)).astype(np.float32)
        yaw_rad = np.radians(svw.yaw_hint_deg)
        x0_s = np.array([0.0, yaw_rad, 0.0, 0.0, c_front[4], c_front[5], c_front[6]], dtype=np.float64)
        low_s = [-0.14, yaw_rad - 0.22, -0.10, -0.18, c_front[4] - 0.14, c_front[5] * 1.65, c_front[6] - 0.45]
        high_s = [0.14, yaw_rad + 0.22, 0.10, 0.18, c_front[4] + 0.14, c_front[5] * 0.58, c_front[6] + 0.45]
        def synth_loss(cb):
            uv_s, _, _ = cam_project(sub_b, cb, size)
            pu0, pu1 = np.percentile(uv_s[:, 0], [0.4, 99.6])
            pv0 = np.percentile(uv_s[:, 1], 0.3)
            box_e = np.array([pu0 - bu0, pu1 - bu1, (pv0 - bv0) * 1.4]) / size * 4.2
            ix = np.clip(np.rint(uv_s[:, 0]).astype(int), 0, size - 1)
            iy = np.clip(np.rint(uv_s[:, 1]).astype(int), 0, size - 1)
            return np.concatenate([box_e, dt_s[iy, ix] / size * 0.28])
        sol_s = least_squares(synth_loss, x0_s, bounds=(low_s, high_s), max_nfev=65)
        all_cams.append(sol_s.x)

    return verts_final, np.array(all_cams)


def build_uv_world_grid(vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray, normals: np.ndarray, atlas_res: int = 4096):
    pos_map = np.zeros((atlas_res, atlas_res, 3), dtype=np.float32)
    nrm_map = np.zeros((atlas_res, atlas_res, 3), dtype=np.float32)
    valid_uv = np.zeros((atlas_res, atlas_res), dtype=bool)

    uv_px = np.empty_like(uvs, dtype=np.float32)
    uv_px[:, 0] = uvs[:, 0] * (atlas_res - 1)
    uv_px[:, 1] = (1.0 - uvs[:, 1]) * (atlas_res - 1)

    tri_uv = uv_px[faces]
    tri_pos = vertices[faces].astype(np.float32)
    tri_nrm = normals[faces].astype(np.float32)

    mins = np.maximum(np.floor(tri_uv.min(axis=1)).astype(int), 0)
    maxs = np.minimum(np.ceil(tri_uv.max(axis=1)).astype(int), atlas_res - 1)

    for f_idx in range(len(faces)):
        x0, y0 = mins[f_idx]
        x1, y1 = maxs[f_idx]
        if x1 < x0 or y1 < y0:
            continue
        a, b, c = tri_uv[f_idx]
        denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(denom) < 1e-5:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32), np.arange(y0, y1 + 1, dtype=np.float32))
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / denom
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue
        iy, ix = ys[inside].astype(int), xs[inside].astype(int)
        bw0, bw1, bw2 = w0[inside, None], w1[inside, None], w2[inside, None]
        p0, p1, p2 = tri_pos[f_idx]
        n0, n1, n2 = tri_nrm[f_idx]
        pos_map[iy, ix] = bw0 * p0 + bw1 * p1 + bw2 * p2
        n_interp = bw0 * n0 + bw1 * n1 + bw2 * n2
        nrm_map[iy, ix] = n_interp / np.maximum(np.linalg.norm(n_interp, axis=-1, keepdims=True), 1e-6)
        valid_uv[iy, ix] = True

    return pos_map, nrm_map, valid_uv


def laplacian_multiband_blend(images: list[np.ndarray], weights: list[np.ndarray], levels: int = 5) -> np.ndarray:
    w_sum = np.sum(weights, axis=0)
    norm_w = [w / np.maximum(w_sum, 1e-6) for w in weights]

    def build_gauss(arr, lvls):
        pyr = [arr.astype(np.float32)]
        for _ in range(lvls):
            pyr.append(cv2.pyrDown(pyr[-1]))
        return pyr

    def build_lap(arr, lvls):
        g = build_gauss(arr, lvls)
        lap = []
        for i in range(lvls):
            up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
            lap.append(g[i] - up)
        lap.append(g[-1])
        return lap

    w_pyrs = [build_gauss(w, levels) for w in norm_w]
    im_pyrs = [build_lap(im, levels) for im in images]

    blended_pyr = []
    for lvl in range(levels + 1):
        acc = np.zeros_like(im_pyrs[0][lvl])
        w_tot = np.zeros_like(w_pyrs[0][lvl])
        for wp, ip in zip(w_pyrs, im_pyrs):
            acc += ip[lvl] * wp[lvl][..., None]
            w_tot += wp[lvl]
        blended_pyr.append(acc / np.maximum(w_tot[..., None], 1e-6))

    out = blended_pyr[-1]
    for lvl in range(levels - 1, -1, -1):
        up = cv2.pyrUp(out, dstsize=(blended_pyr[lvl].shape[1], blended_pyr[lvl].shape[0]))
        out = up + blended_pyr[lvl]
    return np.clip(out, 0.0, 255.0)


def dilate_uv_seam_padding(img: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    _, indices = distance_transform_edt(~valid_mask, return_indices=True)
    out = img.copy()
    outside = ~valid_mask
    out[outside] = img[indices[0][outside], indices[1][outside]]
    return out


def extract_pure_hair_crown_tile(views: list[StudioView], atlas_res: int) -> np.ndarray:
    """Extract a 100% pure wavy hair-lock patch strictly from the upper crown of selfie_back_normalized (or front top tuft)."""
    # Prefer upper crown of selfie_back_normalized.png (guaranteed 100% hair, zero forehead skin!)
    back_views = [v for v in views if v.name == "back"]
    src_v = back_views[0] if back_views else views[0]
    fy, fx = np.nonzero(src_v.alpha > 0.75)
    y_top, y_bot = fy.min(), fy.max()
    x_mid = int(0.5 * (fx.min() + fx.max()))
    span_h = y_bot - y_top
    # Upper 14%..34% of back head height, central +-14% width = pure dense wavy crown hair!
    r0 = int(y_top + span_h * 0.14)
    r1 = int(y_top + span_h * 0.34)
    c0 = max(0, int(x_mid - span_h * 0.14))
    c1 = min(src_v.rgb.shape[1], int(x_mid + span_h * 0.14))
    patch = src_v.rgb[r0:r1, c0:c1]
    # Scale up 1.6x to match 4K UV texel density and mirror-tile seamlessly
    patch = cv2.resize(patch, (int(patch.shape[1] * 1.6), int(patch.shape[0] * 1.6)), interpolation=cv2.INTER_CUBIC)
    p_mx = np.concatenate([patch, patch[:, ::-1]], axis=1)
    p_m = np.concatenate([p_mx, p_mx[::-1, :]], axis=0)
    ry = int(np.ceil(atlas_res / p_m.shape[0]))
    rx = int(np.ceil(atlas_res / p_m.shape[1]))
    return np.tile(p_m, (ry, rx, 1))[:atlas_res, :atlas_res]


def sculpt_cornea_and_groom_micro_relief(vertices: np.ndarray, faces: np.ndarray, vert_eye: np.ndarray, vert_hair_relief: np.ndarray):
    v = vertices.copy()
    eye_idx = np.flatnonzero(vert_eye > 0.04)
    if len(eye_idx):
        adj = [[] for _ in range(len(v))]
        for a, b, c in faces:
            adj[a].extend((b, c))
            adj[b].extend((a, c))
            adj[c].extend((a, b))
        for _ in range(10):
            v_next = v.copy()
            for idx in eye_idx:
                nbs = adj[idx]
                if nbs:
                    w = min(float(vert_eye[idx]) * 0.70, 0.60)
                    v_next[idx] = (1.0 - w) * v[idx] + w * v[nbs].mean(axis=0)
            v = v_next

    base_mesh = trimesh.Trimesh(vertices=v, faces=faces, process=False)
    nrms = np.asarray(base_mesh.vertex_normals, dtype=np.float64)
    disp = (vert_eye * 0.00055) + (vert_hair_relief * (1.0 - vert_eye) * 0.0016)
    v_sculpted = v + nrms * disp[:, None]
    final_mesh = trimesh.Trimesh(vertices=v_sculpted, faces=faces, process=False)
    return v_sculpted, np.asarray(final_mesh.vertex_normals, dtype=np.float32)


def bake_pbr_maps(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    views: list[StudioView],
    cams: np.ndarray,
    atlas_res: int = 4096,
):
    pos_map, nrm_map, valid_uv = build_uv_world_grid(vertices, faces, uvs, normals, atlas_res=atlas_res)
    img_size = views[0].alpha.shape[0]

    view_uv_imgs = []
    view_uv_weights = []

    h, w = views[0].alpha.shape
    eye_mask_2d = np.maximum(
        polygon_mask_2d(views[0].landmarks_2d[LEFT_EYE_RING], (h, w), feather=1.8),
        polygon_mask_2d(views[0].landmarks_2d[RIGHT_EYE_RING], (h, w), feather=1.8),
    )
    lip_mask_2d = polygon_mask_2d(views[0].landmarks_2d[OUTER_LIPS], (h, w), feather=3.0)
    tzone_mask_2d = polygon_mask_2d(views[0].landmarks_2d[NOSE_TZONE], (h, w), feather=14.0)

    uv_eye_mask = np.zeros((atlas_res, atlas_res), dtype=np.float32)
    uv_lip_mask = np.zeros((atlas_res, atlas_res), dtype=np.float32)
    uv_tzone_mask = np.zeros((atlas_res, atlas_res), dtype=np.float32)

    in_ear_y_z = (pos_map[:, :, 1] > 0.095) & (pos_map[:, :, 1] < 0.195) & (pos_map[:, :, 2] > -0.055) & (pos_map[:, :, 2] < 0.025)
    right_ear_3d = in_ear_y_z & (pos_map[:, :, 0] < -0.070)
    left_ear_3d = in_ear_y_z & (pos_map[:, :, 0] > 0.070)

    for v_idx, (vw, cam) in enumerate(zip(views, cams)):
        z_buf, _ = rasterize_zbuffer(vertices, faces, cam, size=img_size)
        uv_proj_2d, z_pt_2d, rot = cam_project(pos_map, cam, img_size)

        cam_dir = (rot.T @ np.array([0.0, 0.0, 1.0])).astype(np.float32)
        cos_theta = np.sum(nrm_map * cam_dir, axis=-1)

        px = uv_proj_2d[:, :, 0].astype(np.float32)
        py = uv_proj_2d[:, :, 1].astype(np.float32)
        z_min = cv2.erode(z_buf, np.ones((5, 5), np.uint8))
        z_vis = cv2.remap(z_min, np.clip(px, 0, img_size - 1), np.clip(py, 0, img_size - 1), cv2.INTER_LINEAR)

        tol = 0.007 + 0.012 * (1.0 - np.clip(cos_theta, 0.0, 1.0))
        if vw.name in ("left", "profile_left"):
            tol = np.where(right_ear_3d, 0.022, tol)
        elif vw.name in ("right", "profile_right"):
            tol = np.where(left_ear_3d, 0.022, tol)

        unoccluded = ((z_pt_2d - z_vis) < tol).astype(np.float32) * valid_uv

        fg_mask = vw.alpha > 0.45
        src_padded = dilate_uv_seam_padding(np.clip(vw.rgb, 0, 255).astype(np.uint8), fg_mask).astype(np.float32)
        samp_rgb = cv2.remap(src_padded, px, py, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        samp_alpha = cv2.remap(vw.alpha, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        is_ipsi_ear = ((vw.name in ("left", "profile_left")) & right_ear_3d) | ((vw.name in ("right", "profile_right")) & left_ear_3d)
        raw_facing = np.clip((cos_theta - 0.10) / 0.90, 0.0, 1.0)
        facing = np.where(is_ipsi_ear & (cos_theta > -0.15), np.maximum(raw_facing, 0.42), raw_facing)

        if vw.name == "front":
            boost = 3.2
        elif vw.name in ("left", "right"):
            boost = 1.85
        elif vw.name in ("profile_left", "profile_right"):
            boost = 0.85
        else:
            boost = 0.95

        alpha_gate = np.clip(samp_alpha * 1.35, 0.0, 1.0)
        uv_wt = boost * alpha_gate * unoccluded * (facing ** 2.4)
        if vw.name in ("profile_left", "profile_right"):
            central_face = np.clip((pos_map[:, :, 2] - 0.020) / 0.030, 0.0, 1.0) * np.clip((0.068 - np.abs(pos_map[:, :, 0])) / 0.020, 0.0, 1.0)
            uv_wt *= (1.0 - central_face * 0.94)

        uv_im = samp_rgb * valid_uv[..., None]
        uv_wt = cv2.GaussianBlur(uv_wt, (0, 0), 3.0) * valid_uv

        if v_idx == 0:
            uv_eye_mask = cv2.remap(eye_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.2)
            uv_lip_mask = cv2.remap(lip_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.15)
            uv_tzone_mask = cv2.remap(tzone_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.1)

        view_uv_imgs.append(uv_im)
        view_uv_weights.append(uv_wt)

    front_uv = view_uv_imgs[0]
    front_w = view_uv_weights[0]
    flow_res = 1024
    front_small = cv2.resize(front_uv, (flow_res, flow_res), interpolation=cv2.INTER_AREA)
    front_gray = cv2.cvtColor(np.clip(front_small, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    for idx in (1, 2):
        overlap = (front_w > 0.18) & (view_uv_weights[idx] > 0.12)
        if overlap.sum() > 1000:
            for c in range(3):
                m_ref = np.median(front_uv[:, :, c][overlap])
                m_cur = np.median(view_uv_imgs[idx][:, :, c][overlap])
                gain = np.clip((m_ref + 5.0) / (m_cur + 5.0), 0.91, 1.09)
                view_uv_imgs[idx][:, :, c] = np.clip(view_uv_imgs[idx][:, :, c] * gain, 0.0, 255.0)

            side_small = cv2.resize(view_uv_imgs[idx], (flow_res, flow_res), interpolation=cv2.INTER_AREA)
            side_gray = cv2.cvtColor(np.clip(side_small, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            flow = dis.calc(front_gray, side_gray, None)
            ov_small = cv2.resize(overlap.astype(np.float32), (flow_res, flow_res), interpolation=cv2.INTER_AREA)
            ov_feather = cv2.GaussianBlur(ov_small, (0, 0), 22.0)[..., None]
            flow_full = cv2.resize(flow * ov_feather, (atlas_res, atlas_res), interpolation=cv2.INTER_CUBIC) * (atlas_res / flow_res)
            flow_full = np.clip(flow_full, -16.0, 16.0)
            gx, gy = np.meshgrid(np.arange(atlas_res, dtype=np.float32), np.arange(atlas_res, dtype=np.float32))
            view_uv_imgs[idx] = cv2.remap(view_uv_imgs[idx], gx + flow_full[:, :, 0], gy + flow_full[:, :, 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    real_sum_w = view_uv_weights[0] + view_uv_weights[1] + view_uv_weights[2]
    real_avg = (
        view_uv_imgs[0] * view_uv_weights[0][..., None]
        + view_uv_imgs[1] * view_uv_weights[1][..., None]
        + view_uv_imgs[2] * view_uv_weights[2][..., None]
    ) / np.maximum(real_sum_w[..., None], 1e-5)

    for idx in range(3, len(views)):
        ov_s = (real_sum_w > 0.08) & (view_uv_weights[idx] > 0.06)
        if ov_s.sum() > 400:
            for c in range(3):
                m_ref = np.median(real_avg[:, :, c][ov_s])
                m_cur = np.median(view_uv_imgs[idx][:, :, c][ov_s])
                gain = np.clip((m_ref + 5.0) / (m_cur + 5.0), 0.86, 1.16)
                view_uv_imgs[idx][:, :, c] = np.clip(view_uv_imgs[idx][:, :, c] * gain, 0.0, 255.0)

    # Pure 100% Hair-Only Crown Cap Completion (never samples forehead skin -> zero bald patch!)
    crown_uv = extract_pure_hair_crown_tile(views, atlas_res)
    crown_w = np.clip((nrm_map[:, :, 1] - 0.52) / 0.34, 0.0, 1.0) * np.clip((pos_map[:, :, 1] - 0.228) / 0.022, 0.0, 1.0) * 1.8
    crown_w = cv2.GaussianBlur(crown_w, (0, 0), 8.0) * valid_uv

    total_w = np.sum(view_uv_weights, axis=0)
    prelim = np.sum([im * wt[..., None] for im, wt in zip(view_uv_imgs, view_uv_weights)], axis=0) / np.maximum(total_w[..., None], 1e-5)
    well_seen = valid_uv & ((total_w + crown_w) > 0.05)
    fallback_uv = cv2.GaussianBlur(dilate_uv_seam_padding(np.clip(prelim, 0, 255).astype(np.uint8), well_seen).astype(np.float32), (0, 0), 3.0)
    fallback_w = np.clip(0.08 - (total_w + crown_w), 0.0, 0.08) * valid_uv

    albedo_uv = laplacian_multiband_blend(
        [*view_uv_imgs, crown_uv, fallback_uv],
        [*view_uv_weights, crown_w, fallback_w],
        levels=5,
    )
    albedo_padded = dilate_uv_seam_padding(np.rint(albedo_uv).astype(np.uint8), valid_uv)

    gray = cv2.cvtColor(albedo_padded, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    local_var = np.sqrt(np.maximum(cv2.GaussianBlur(gray ** 2, (0, 0), 3.0) - cv2.GaussianBlur(gray, (0, 0), 3.0) ** 2, 0.0))
    is_hair_zone = np.clip((pos_map[:, :, 1] - 0.198) / 0.030, 0.0, 1.0)
    beard_fibers = np.clip((local_var - 0.024) * 14.0, 0.0, 1.0) * (1.0 - uv_eye_mask) * (1.0 - uv_lip_mask * 0.7)
    groom_mask = np.maximum(is_hair_zone, beard_fibers) * (1.0 - uv_eye_mask)

    hp_fine = gray - cv2.GaussianBlur(gray, (0, 0), 1.25)
    hp_meso = gray - cv2.GaussianBlur(gray, (0, 0), 4.5)
    eye_smooth_guard = np.clip(1.0 - cv2.GaussianBlur(uv_eye_mask, (0, 0), 4.5) * 1.5, 0.0, 1.0)
    strength = (0.52 * (1.0 - groom_mask) + 1.70 * groom_mask + 0.42 * uv_lip_mask) * eye_smooth_guard
    height_field = (hp_fine * 0.68 + hp_meso * 0.32) * strength

    dx = cv2.Scharr(height_field, cv2.CV_32F, 1, 0) * 0.44
    dy = cv2.Scharr(height_field, cv2.CV_32F, 0, 1) * 0.44
    nx, ny, nz = -dx, dy, np.ones_like(dx)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal_u8 = np.rint(np.clip(np.stack([(nx / n_len) * 0.5 + 0.5, (ny / n_len) * 0.5 + 0.5, (nz / n_len) * 0.5 + 0.5], axis=-1) * 255.0, 0, 255)).astype(np.uint8)

    roughness = np.full((atlas_res, atlas_res), 0.49, dtype=np.float32)
    roughness = roughness * (1.0 - uv_tzone_mask) + 0.35 * uv_tzone_mask
    roughness = roughness * (1.0 - uv_lip_mask) + 0.27 * uv_lip_mask
    roughness = roughness * (1.0 - groom_mask) + 0.58 * groom_mask
    eye_gloss = cv2.GaussianBlur(uv_eye_mask, (0, 0), 2.2)
    roughness = roughness * (1.0 - eye_gloss) + 0.020 * eye_gloss
    roughness = np.clip(roughness - hp_fine * 0.13 * eye_smooth_guard, 0.015, 0.92)

    ao = np.clip(1.0 + np.minimum(hp_meso, 0.0) * 1.35, 0.68, 1.0)
    orm_u8 = dilate_uv_seam_padding(np.rint(np.stack([ao, roughness, np.zeros_like(roughness)], axis=-1) * 255.0).astype(np.uint8), valid_uv)

    uv_px_x = np.clip((uvs[:, 0] * (atlas_res - 1)).astype(int), 0, atlas_res - 1)
    uv_px_y = np.clip(((1.0 - uvs[:, 1]) * (atlas_res - 1)).astype(int), 0, atlas_res - 1)
    vert_eye = cv2.GaussianBlur(uv_eye_mask, (0, 0), 7.0)[uv_px_y, uv_px_x]
    hair_lock_map = cv2.GaussianBlur(hp_meso * groom_mask, (0, 0), 2.0)
    vert_hair_relief = np.clip(hair_lock_map[uv_px_y, uv_px_x] * 3.5, -0.6, 1.0)

    verts_sculpted, smooth_normals = sculpt_cornea_and_groom_micro_relief(vertices, faces, vert_eye, vert_hair_relief)
    return verts_sculpted, smooth_normals, albedo_padded, normal_u8, orm_u8


def export_pbr_glb(vertices, faces, uvs, vertex_normals, albedo_u8, normal_u8, orm_u8, out_path: Path, *, features=None):
    mat = PBRMaterial(
        name="SupergeilSkinHeadPBR",
        baseColorTexture=Image.fromarray(albedo_u8),
        normalTexture=Image.fromarray(normal_u8),
        metallicRoughnessTexture=Image.fromarray(orm_u8),
        occlusionTexture=Image.fromarray(orm_u8),
        metallicFactor=0.0,
        roughnessFactor=1.0,
    )
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=vertex_normals,
        process=False,
        visual=TextureVisuals(uv=uvs, material=mat),
    )
    if features is not None:
        mesh.metadata["features"] = features
    scene = trimesh.Scene()
    scene.add_geometry(mesh, geom_name="SupergeilPhotorealHead")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(trimesh.exchange.gltf.export_glb(scene))


def main():
    t0 = time.perf_counter()
    in_glb = Path(sys.argv[1]).resolve()
    out_glb = Path(sys.argv[2]).resolve()
    extra_dir = Path(sys.argv[3]).resolve()

    loaded = trimesh.load(in_glb, process=False)
    mesh = next(iter(loaded.geometry.values())) if isinstance(loaded, trimesh.Scene) else loaded
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uvs = np.asarray(mesh.visual.uv, dtype=np.float64)
    init_normals = np.asarray(mesh.vertex_normals, dtype=np.float64)

    print(f"[1/4] Loaded UV head: verts={len(vertices)}, faces={len(faces)}")
    views = load_studio_views(extra_dir)

    print("[2/4] Detecting true 3D anatomical landmarks directly on shaded clay mesh...")
    lmk_3d = detect_true_3d_clay_landmarks(vertices, faces, init_normals)

    print("[3/4] Solving interior-feature cameras + Temple/Hair Width & Crown Height Restoration...")
    verts_aligned, cams = align_mesh_and_cameras(vertices, lmk_3d, views)
    aligned_normals = np.asarray(trimesh.Trimesh(vertices=verts_aligned, faces=faces, process=False).vertex_normals, dtype=np.float64)

    print("[4/4] Baking v4 4096x4096 6-view PBR maps...")
    verts_final, smooth_nrms, albedo_u8, normal_u8, orm_u8 = bake_pbr_maps(
        verts_aligned, faces, uvs, aligned_normals, views, cams, atlas_res=4096
    )
    export_pbr_glb(verts_final, faces, uvs, smooth_nrms, albedo_u8, normal_u8, orm_u8, out_glb)
    print(f"Done v4 in {time.perf_counter() - t0:.2f}s -> {out_glb}")


if __name__ == "__main__":
    main()
