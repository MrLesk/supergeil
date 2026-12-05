"""Align sculpted 3D head to 3 normalized studio selfies and bake a 4K MetaHuman-style PBR GLB."""

from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

ROOT = Path("/Users/alex/projects/supergeil")
LANDMARKER = ROOT / "models" / "face_landmarker.task"

LEFT_EYE_RING = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_RING = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
NOSE_TZONE = [10, 338, 297, 332, 284, 251, 389, 356, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 127, 162, 21, 54, 103, 67, 109]

# Stable 3D-consistent facial anchors (eyes, brows, nose bridge/tip/nostrils, lips, chin, jaw)
ANCHOR_IDS = [
    33, 133, 159, 145, 362, 263, 386, 374,  # eye corners & lids
    70, 105, 107, 300, 334, 336,            # eyebrows
    168, 6, 197, 195, 5, 4, 1, 2, 98, 327,  # nose bridge, tip, alar
    61, 291, 0, 17, 13, 14,                 # mouth corners & vermilion
    152, 148, 377, 172, 397, 234, 454, 10,  # chin, jaw angles, cheekbones, forehead
]


@dataclass
class StudioView:
    name: str
    rgba: np.ndarray          # H x W x 4 uint8
    rgb: np.ndarray           # H x W x 3 float32 (0..255)
    alpha: np.ndarray         # H x W float32 (0..1)
    landmarks_2d: np.ndarray  # 478 x 2 float64
    yaw_hint_deg: float


def load_studio_views() -> list[StudioView]:
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER)),
        num_faces=1,
    )
    specs = [
        ("front", ROOT / "selfie_front_normalized.png", 1.8),
        ("left", ROOT / "selfie_left_normalized.png", 29.2),
        ("right", ROOT / "selfie_right_normalized.png", -30.8),
    ]
    views = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as det:
        for name, path, yaw_hint in specs:
            im = Image.open(path).convert("RGBA")
            rgba = np.asarray(im)
            rgb_u8 = rgba[:, :, :3].copy()
            alpha = rgba[:, :, 3].astype(np.float32) / 255.0
            # Composite onto neutral white for clean MediaPipe detection
            comp = np.rint(rgb_u8 * alpha[..., None] + 245.0 * (1.0 - alpha[..., None])).astype(np.uint8)
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=comp))
            if not res.face_landmarks:
                raise RuntimeError(f"No face landmarks detected in {path}")
            h, w = alpha.shape
            pts = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float64)
            # Erode alpha by 1.5px to avoid white halo fringe on hair/ear silhouettes
            eroded = cv2.GaussianBlur(cv2.erode(alpha, np.ones((3, 3), np.uint8), iterations=1), (0, 0), 1.0)
            views.append(StudioView(name, rgba, rgb_u8.astype(np.float32), eroded, pts, yaw_hint))
    return views


def cam_project(points_3d: np.ndarray, cam: np.ndarray, img_size: int):
    """Project 3D points (+X right, +Y up, +Z forward) with perspective camera [rx, ry, rz, tx, ty, tz, log_f]."""
    rot = Rotation.from_rotvec(cam[:3]).as_matrix()
    p_cam = points_3d @ rot.T + cam[3:6]
    # Camera looks down -Z in camera space? Let's make camera at (0,0,0) looking down +Z_cam so p_cam = R*X + t with tz > 0:
    # With R = Ry(-yaw): if head faces +Z, wait: if camera looks toward -Z (OpenGL) vs OpenCV (+X right, +Y down, +Z into scene):
    # In OpenCV: X_cam = +X_world (at yaw=0? Wait: in photo, person's left cheek is on right side of image!).
    # Wait: when looking AT a person facing +Z, the camera sits at +Z looking toward -Z:
    # So camera right (+u in image) is -X_world? Let's check: person's right ear is at -X_world or +X_world?
    # Let's avoid sign confusion: standard OpenGL look-from +Z toward origin:
    # P_rel = R @ X + t, where at identity R=I, t=[0, -0.14, -dist] -> z_depth = -P_rel.z > 0, u = cx + f * P_rel.x / z_depth, v = cy - f * P_rel.y / z_depth!
    z_depth = np.maximum(-p_cam[..., 2], 0.05)
    focal = np.exp(cam[6]) * img_size
    cx = cy = 0.5 * img_size
    u = cx + focal * (p_cam[..., 0] / z_depth)
    v = cy - focal * (p_cam[..., 1] / z_depth)
    return np.stack([u, v], axis=-1), z_depth, rot


def rasterize_zbuffer(vertices: np.ndarray, faces: np.ndarray, cam: np.ndarray, size: int = 627):
    """Fast scanline Z-buffer via OpenCV/NumPy at half-res (627x627) for exact occlusion testing."""
    uv2d, z_depth, _ = cam_project(vertices, cam, size)
    tri_uv = uv2d[faces]          # F x 3 x 2
    tri_z = z_depth[faces]        # F x 3

    # Backface culling in screen space (CCW in OpenGL -> CW when v goes down)
    v01 = tri_uv[:, 1] - tri_uv[:, 0]
    v02 = tri_uv[:, 2] - tri_uv[:, 0]
    cross = v01[:, 0] * v02[:, 1] - v01[:, 1] * v02[:, 0]
    front_mask = cross < 0  # facing camera

    valid_idx = np.flatnonzero(front_mask)
    # Sort front-facing triangles back-to-front (painter's algorithm with OpenCV fillConvexPoly!)
    mean_z = tri_z[valid_idx].mean(axis=1)
    order = valid_idx[np.argsort(-mean_z)]  # farthest first, nearest overwrites!

    # Encode 1-based face index into RGB24 image for ultra-fast C++ OpenCV rasterization!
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

    # Compute exact z_buffer at pixel centers from hit face plane
    z_buf = np.full((size, size), 1e6, dtype=np.float32)
    hit_y, hit_x = np.nonzero(face_id_map >= 0)
    f_ids = face_id_map[hit_y, hit_x]
    t_uv = tri_uv[f_ids]   # N x 3 x 2
    t_z = tri_z[f_ids]     # N x 3
    p = np.column_stack([hit_x + 0.5, hit_y + 0.5])
    e0 = t_uv[:, 1] - t_uv[:, 0]
    e1 = t_uv[:, 2] - t_uv[:, 0]
    ep = p - t_uv[:, 0]
    denom = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    safe = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    w1 = np.clip((ep[:, 0] * e1[:, 1] - ep[:, 1] * e1[:, 0]) / safe, 0.0, 1.0)
    w2 = np.clip((e0[:, 0] * ep[:, 1] - e0[:, 1] * ep[:, 0]) / safe, 0.0, 1.0)
    w0 = np.clip(1.0 - w1 - w2, 0.0, 1.0)
    z_buf[hit_y, hit_x] = (w0 * t_z[:, 0] + w1 * t_z[:, 1] + w2 * t_z[:, 2]).astype(np.float32)
    return z_buf, face_id_map


def fit_front_silhouette(vertices: np.ndarray, front_alpha: np.ndarray) -> np.ndarray:
    """Fit initial front camera [0, 0, 0, tx, ty, tz, log_f] by matching 2D bounding box + silhouette DT."""
    h, w = front_alpha.shape
    fg_y, fg_x = np.nonzero(front_alpha > 0.35)
    u_min, u_max = fg_x.min(), fg_x.max()
    v_min, v_max = fg_y.min(), fg_y.max()

    # Subsample mesh vertices for fast silhouette fitting
    rng = np.random.default_rng(42)
    sub = vertices[rng.choice(len(vertices), size=min(6000, len(vertices)), replace=False)]

    # Distance transform to inside/outside of ground-truth silhouette boundary
    mask_u8 = (front_alpha > 0.35).astype(np.uint8)
    edge = cv2.Canny(mask_u8 * 255, 50, 150) > 0
    dt_outside = distance_transform_edt(mask_u8 == 0).astype(np.float32)

    # Initialize: focal ~ 2.4 * img_size (studio portrait ~55-65mm lens), distance so height spans v_max - v_min
    span_y = vertices[:, 1].max() - vertices[:, 1].min()
    mid_y = 0.5 * (vertices[:, 1].max() + vertices[:, 1].min())
    init_f = 2.4
    init_dist = init_f * h * span_y / max(v_max - v_min, 100)
    x0 = np.array([0.0, 0.0, 0.0, 0.0, -mid_y, -init_dist, np.log(init_f)], dtype=np.float64)

    def loss(params):
        uv, _, _ = cam_project(sub, params, w)
        pu_min, pu_max = np.percentile(uv[:, 0], [0.5, 99.5])
        pv_min, pv_max = np.percentile(uv[:, 1], [0.5, 99.5])
        box_err = np.array([pu_min - u_min, pu_max - u_max, pv_min - v_min, pv_max - v_max]) / w * 8.0
        ix = np.clip(np.rint(uv[:, 0]).astype(int), 0, w - 1)
        iy = np.clip(np.rint(uv[:, 1]).astype(int), 0, h - 1)
        out_err = dt_outside[iy, ix] / w
        reg = np.array([(params[6] - np.log(2.4)) * 0.25, params[0] * 2.0, params[1] * 2.0, params[2] * 2.0])
        return np.concatenate([box_err, out_err * 0.35, reg])

    lower = [-0.25, -0.25, -0.15, -0.06, -mid_y - 0.08, -init_dist * 2.2, np.log(1.3)]
    upper = [0.25, 0.25, 0.15, 0.06, -mid_y + 0.08, -init_dist * 0.45, np.log(4.5)]
    sol = least_squares(loss, x0, bounds=(lower, upper), max_nfev=90)
    return sol.x


def extract_3d_landmarks_from_front(vertices: np.ndarray, faces: np.ndarray, cam_front: np.ndarray, front_view: StudioView) -> np.ndarray:
    """Ray-cast front MediaPipe 2D landmarks onto the Z-buffered front surface of the sculpted 3D mesh."""
    size = front_view.alpha.shape[0]
    _, face_id_map = rasterize_zbuffer(vertices, faces, cam_front, size=size)
    uv2d, _, _ = cam_project(vertices, cam_front, size)

    lmk_3d = np.zeros((478, 3), dtype=np.float64)
    valid_mask = np.zeros(478, dtype=bool)

    for i, (u, v) in enumerate(front_view.landmarks_2d):
        ix = int(np.clip(round(u), 0, size - 1))
        iy = int(np.clip(round(v), 0, size - 1))
        fid = face_id_map[iy, ix]
        if fid < 0:
            # Search small 9x9 neighborhood if right on silhouette edge
            patch = face_id_map[max(0, iy - 4) : iy + 5, max(0, ix - 4) : ix + 5]
            valid_fids = patch[patch >= 0]
            if len(valid_fids) == 0:
                continue
            fid = int(valid_fids[0])
        tri_v = faces[fid]
        t_uv = uv2d[tri_v]
        e0 = t_uv[1] - t_uv[0]
        e1 = t_uv[2] - t_uv[0]
        ep = np.array([u, v]) - t_uv[0]
        denom = e0[0] * e1[1] - e0[1] * e1[0]
        if abs(denom) < 1e-6:
            w0, w1, w2 = 1 / 3, 1 / 3, 1 / 3
        else:
            w1 = np.clip((ep[0] * e1[1] - ep[1] * e1[0]) / denom, 0.0, 1.0)
            w2 = np.clip((e0[0] * ep[1] - e0[1] * ep[0]) / denom, 0.0, 1.0)
            s = max(1.0, w1 + w2)
            w1, w2 = w1 / s, w2 / s
            w0 = 1.0 - w1 - w2
        lmk_3d[i] = w0 * vertices[tri_v[0]] + w1 * vertices[tri_v[1]] + w2 * vertices[tri_v[2]]
        valid_mask[i] = True

    if valid_mask.sum() < 400:
        raise RuntimeError(f"Only {valid_mask.sum()}/478 landmarks hit the mesh; check mesh orientation.")
    return lmk_3d


def align_mesh_and_cameras(vertices: np.ndarray, lmk_3d: np.ndarray, views: list[StudioView], cam_front_init: np.ndarray):
    """Jointly solve 3 perspective cameras + 3D depth scale (s_z) + smooth 3D RBF landmark deformation."""
    size = views[0].alpha.shape[0]
    rng = np.random.default_rng(7)
    sub_idx = rng.choice(len(vertices), size=min(4500, len(vertices)), replace=False)

    dts = []
    boxes = []
    for vw in views:
        mask_u8 = (vw.alpha > 0.35).astype(np.uint8)
        dts.append(distance_transform_edt(mask_u8 == 0).astype(np.float32))
        fy, fx = np.nonzero(mask_u8)
        boxes.append((fx.min(), fx.max(), fy.min(), fy.max()))

    # Determine sign of yaw in our OpenGL camera convention by testing +yaw_hint vs -yaw_hint on view 1
    cams_init = [cam_front_init.copy()]
    for vw in views[1:]:
        best_c = None
        best_e = 1e18
        for sign in (-1.0, 1.0):
            c = cam_front_init.copy()
            c[:3] = [0.0, np.radians(sign * vw.yaw_hint_deg), 0.0]
            uv, _, _ = cam_project(lmk_3d[ANCHOR_IDS], c, size)
            err = np.mean(np.linalg.norm(uv - vw.landmarks_2d[ANCHOR_IDS], axis=1))
            if err < best_e:
                best_e = err
                best_c = c
        cams_init.append(best_c)

    # Optimize [log_sz, shear_yz] + 3 x 7 camera parameters
    p0 = np.concatenate([[0.0, 0.0], *cams_init])
    low = [-0.35, -0.20]
    high = [0.35, 0.20]
    for c in cams_init:
        low.extend([c[0] - 0.40, c[1] - 0.55, c[2] - 0.30, -0.22, c[4] - 0.14, c[5] * 2.0, np.log(1.2)])
        high.extend([c[0] + 0.40, c[1] + 0.55, c[2] + 0.30, 0.22, c[4] + 0.14, c[5] * 0.45, np.log(5.2)])

    z_center = np.median(lmk_3d[:, 2])
    y_center = np.median(lmk_3d[:, 1])

    def apply_global(pts, log_sz, shear_yz):
        out = pts.copy()
        dz = (pts[:, 2] - z_center) * np.exp(log_sz)
        out[:, 2] = z_center + dz + shear_yz * (pts[:, 1] - y_center)
        return out

    def joint_loss(params):
        log_sz, shear_yz = params[0], params[1]
        cams = params[2:].reshape(3, 7)
        lmk_def = apply_global(lmk_3d[ANCHOR_IDS], log_sz, shear_yz)
        sub_def = apply_global(vertices[sub_idx], log_sz, shear_yz)
        res = [np.array([log_sz * 1.2, shear_yz * 1.5])]
        for idx, (vw, cam, dt, bx) in enumerate(zip(views, cams, dts, boxes)):
            uv_l, _, _ = cam_project(lmk_def, cam, size)
            w_lmk = 3.5 if idx == 0 else 2.6
            res.append(((uv_l - vw.landmarks_2d[ANCHOR_IDS]) / size * w_lmk).ravel())

            uv_s, _, _ = cam_project(sub_def, cam, size)
            pu0, pu1 = np.percentile(uv_s[:, 0], [0.5, 99.5])
            pv0, pv1 = np.percentile(uv_s[:, 1], [0.5, 99.5])
            res.append(np.array([pu0 - bx[0], pu1 - bx[1], pv0 - bx[2], pv1 - bx[3]]) / size * 2.5)
            ix = np.clip(np.rint(uv_s[:, 0]).astype(int), 0, size - 1)
            iy = np.clip(np.rint(uv_s[:, 1]).astype(int), 0, size - 1)
            res.append(dt[iy, ix] / size * 0.18)
        # Encourage consistent focal lengths across the 3 studio normalized portraits
        mean_f = cams[:, 6].mean()
        res.append((cams[:, 6] - mean_f) * 1.5)
        return np.concatenate(res)

    sol = least_squares(joint_loss, p0, bounds=(low, high), loss="soft_l1", f_scale=0.015, max_nfev=120)
    log_sz, shear_yz = sol.x[0], sol.x[1]
    cams = sol.x[2:].reshape(3, 7)
    verts_aligned = apply_global(vertices, log_sz, shear_yz)
    lmk_aligned = apply_global(lmk_3d, log_sz, shear_yz)

    # Triangulate true 3D positions of ANCHOR_IDS across the 3 views for smooth RBF micro-refinement
    anch_src = lmk_aligned[ANCHOR_IDS]
    anch_dst = np.zeros_like(anch_src)
    for k, aid in enumerate(ANCHOR_IDS):
        x0_pt = anch_src[k]
        def pt_err(pt):
            errs = []
            for vw, cam in zip(views, cams):
                uv, _, _ = cam_project(pt[None, :], cam, size)
                errs.append((uv[0] - vw.landmarks_2d[aid]) / size)
            errs.append((pt - x0_pt) * 5.5)  # smooth elastic regularization
            return np.concatenate(errs)
        anch_dst[k] = least_squares(pt_err, x0_pt, max_nfev=35).x

    disp_ctrl = anch_dst - anch_src
    # Compactly supported Wendland C2 RBF warp
    radius = 0.115
    dist_mat = np.linalg.norm(anch_src[:, None, :] - anch_src[None, :, :], axis=-1) / radius
    phi_ctrl = np.maximum(0.0, 1.0 - dist_mat) ** 4 * (4.0 * dist_mat + 1.0)
    weights = np.linalg.solve(phi_ctrl + np.eye(len(ANCHOR_IDS)) * 0.025, disp_ctrl)

    dist_v = np.linalg.norm(vertices[:, None, :] - anch_src[None, :, :], axis=-1) / radius
    phi_v = np.maximum(0.0, 1.0 - dist_v) ** 4 * (4.0 * dist_v + 1.0)
    verts_final = verts_aligned + phi_v @ weights

    for vw, cam in zip(views, cams):
        uv_chk, _, _ = cam_project((lmk_aligned[ANCHOR_IDS] + phi_ctrl @ weights), cam, size)
        px_err = np.median(np.linalg.norm(uv_chk - vw.landmarks_2d[ANCHOR_IDS], axis=1))
        print(f"  View '{vw.name}': median landmark reprojection error = {px_err:.2f} px (on {size}px), sz={np.exp(log_sz):.3f}")

    return verts_final, cams


def build_uv_world_grid(vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray, normals: np.ndarray, atlas_res: int = 2048):
    """Rasterize 3D world positions and smooth normals into UV space cleanly."""
    pos_map = np.zeros((atlas_res, atlas_res, 3), dtype=np.float32)
    nrm_map = np.zeros((atlas_res, atlas_res, 3), dtype=np.float32)
    valid_uv = np.zeros((atlas_res, atlas_res), dtype=bool)

    # Convert glTF UVs (v=0 bottom or top: in trimesh glTF load, uv[:,1] has 0 at bottom, Image has y=0 at top!)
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
        iy = ys[inside].astype(int)
        ix = xs[inside].astype(int)
        bw0, bw1, bw2 = w0[inside, None], w1[inside, None], w2[inside, None]
        p0, p1, p2 = tri_pos[f_idx]
        n0, n1, n2 = tri_nrm[f_idx]
        pos_map[iy, ix] = bw0 * p0 + bw1 * p1 + bw2 * p2
        n_interp = bw0 * n0 + bw1 * n1 + bw2 * n2
        n_len = np.maximum(np.linalg.norm(n_interp, axis=-1, keepdims=True), 1e-6)
        nrm_map[iy, ix] = n_interp / n_len
        valid_uv[iy, ix] = True

    return pos_map, nrm_map, valid_uv


def laplacian_multiband_blend(images: list[np.ndarray], weights: list[np.ndarray], levels: int = 5) -> np.ndarray:
    """Blend N images in UV space using normalized multi-band Laplacian pyramids."""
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


def dilate_uv_seam_padding(img: np.ndarray, valid_mask: np.ndarray, pad_px: int = 16) -> np.ndarray:
    """Extend valid UV island edge colors outward by pad_px so bilinear mipmaps have zero dark seams."""
    _, indices = distance_transform_edt(~valid_mask, return_indices=True)
    out = img.copy()
    outside = ~valid_mask
    out[outside] = img[indices[0][outside], indices[1][outside]]
    return out


def polygon_mask_2d(pts: np.ndarray, shape: tuple[int, int], feather: float = 2.0) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 255)
    m = mask.astype(np.float32) / 255.0
    return cv2.GaussianBlur(m, (0, 0), feather) if feather > 0 else m


def clean_front_eye_pinpoints(front_view: StudioView) -> np.ndarray:
    """Gently inpaint only tiny baked white LED reflection dots inside the iris/pupil so real 3D clearcoat takes over."""
    rgb = front_view.rgb.copy().astype(np.uint8)
    h, w = rgb.shape[:2]
    eye_m = np.maximum(
        polygon_mask_2d(front_view.landmarks_2d[LEFT_EYE_RING], (h, w), feather=0),
        polygon_mask_2d(front_view.landmarks_2d[RIGHT_EYE_RING], (h, w), feather=0),
    ) > 0.5
    # Only target bright white specular dots (>205 luma, low saturation) inside the central 55% of the eye (iris/pupil, not sclera!)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    glint = np.zeros((h, w), dtype=np.uint8)
    for ring in (LEFT_EYE_RING, RIGHT_EYE_RING):
        pts = front_view.landmarks_2d[ring]
        cx, cy = pts.mean(axis=0)
        rx = (pts[:, 0].max() - pts[:, 0].min()) * 0.27
        ry = (pts[:, 1].max() - pts[:, 1].min()) * 0.42
        yy, xx = np.ogrid[:h, :w]
        in_iris = (((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2) <= 1.0
        dots = in_iris & eye_m & (hsv[:, :, 2] > 195) & (hsv[:, :, 1] < 55)
        glint[dots] = 255
    if glint.any():
        glint = cv2.dilate(glint, np.ones((3, 3), np.uint8), iterations=1)
        rgb = cv2.inpaint(rgb, glint, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return rgb.astype(np.float32)


def bake_pbr_maps(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    views: list[StudioView],
    cams: np.ndarray,
    atlas_res: int = 3072,
):
    pos_map, nrm_map, valid_uv = build_uv_world_grid(vertices, faces, uvs, normals, atlas_res=atlas_res)
    pts_valid = pos_map[valid_uv]
    nrm_valid = nrm_map[valid_uv]

    img_size = views[0].alpha.shape[0]
    zbuf_size = 627
    z_scale = zbuf_size / img_size

    view_uv_imgs = []
    view_uv_weights = []

    # Prepare semantic masks on front view (eyes, lips, nose/T-zone) to project into UV space!
    h, w = views[0].alpha.shape
    eye_mask_2d = np.maximum(
        polygon_mask_2d(views[0].landmarks_2d[LEFT_EYE_RING], (h, w), feather=1.5),
        polygon_mask_2d(views[0].landmarks_2d[RIGHT_EYE_RING], (h, w), feather=1.5),
    )
    lip_mask_2d = polygon_mask_2d(views[0].landmarks_2d[OUTER_LIPS], (h, w), feather=3.0)
    tzone_mask_2d = polygon_mask_2d(views[0].landmarks_2d[NOSE_TZONE], (h, w), feather=14.0)

    uv_eye_mask = np.zeros((atlas_res, atlas_res), dtype=np.float32)
    uv_lip_mask = np.zeros((atlas_res, atlas_res), dtype=np.float32)
    uv_tzone_mask = np.zeros((atlas_res, atlas_res), dtype=np.float32)

    front_rgb_clean = clean_front_eye_pinpoints(views[0])

    for v_idx, (vw, cam) in enumerate(zip(views, cams)):
        z_buf, _ = rasterize_zbuffer(vertices, faces, cam, size=zbuf_size)
        uv_proj_2d, z_pt_2d, rot = cam_project(pos_map, cam, img_size)

        cam_dir = (rot.T @ np.array([0.0, 0.0, 1.0])).astype(np.float32)
        cos_theta = np.sum(nrm_map * cam_dir, axis=-1)

        zx = np.clip(uv_proj_2d[:, :, 0] * z_scale - 0.5, 0, zbuf_size - 1).astype(np.float32)
        zy = np.clip(uv_proj_2d[:, :, 1] * z_scale - 0.5, 0, zbuf_size - 1).astype(np.float32)
        z_min = cv2.erode(z_buf, np.ones((3, 3), np.uint8))
        z_vis = cv2.remap(z_min, zx, zy, cv2.INTER_LINEAR)
        unoccluded = ((z_pt_2d - z_vis) < 0.008).astype(np.float32) * valid_uv

        px = uv_proj_2d[:, :, 0].astype(np.float32)
        py = uv_proj_2d[:, :, 1].astype(np.float32)
        src_rgb = front_rgb_clean if v_idx == 0 else vw.rgb
        samp_rgb = cv2.remap(src_rgb, px, py, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        samp_alpha = cv2.remap(vw.alpha, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        facing = np.clip((cos_theta - 0.14) / 0.86, 0.0, 1.0)
        boost = 2.1 if v_idx == 0 else 1.0
        uv_wt = boost * samp_alpha * unoccluded * (facing ** 2.4)
        uv_im = samp_rgb * valid_uv[..., None]
        uv_wt = cv2.GaussianBlur(uv_wt, (0, 0), 2.5) * valid_uv

        if v_idx == 0:
            uv_eye_mask = cv2.remap(eye_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.2)
            uv_lip_mask = cv2.remap(lip_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.15)
            uv_tzone_mask = cv2.remap(tzone_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.1)

        view_uv_imgs.append(uv_im)
        view_uv_weights.append(uv_wt)

    # Color-match left & right slightly to front in their overlap zones + UV-space DIS optical flow micro-deghosting!
    front_uv = view_uv_imgs[0]
    front_w = view_uv_weights[0]
    flow_res = 1024
    front_small = cv2.resize(front_uv, (flow_res, flow_res), interpolation=cv2.INTER_AREA)
    front_gray = cv2.cvtColor(np.clip(front_small, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    for idx in (1, 2):
        overlap = (front_w > 0.15) & (view_uv_weights[idx] > 0.10)
        if overlap.sum() > 1000:
            # Subtle RGB gain match in overlap region
            for c in range(3):
                m_ref = np.median(front_uv[:, :, c][overlap])
                m_cur = np.median(view_uv_imgs[idx][:, :, c][overlap])
                gain = np.clip((m_ref + 5.0) / (m_cur + 5.0), 0.90, 1.10)
                view_uv_imgs[idx][:, :, c] = np.clip(view_uv_imgs[idx][:, :, c] * gain, 0.0, 255.0)

            # Sub-pixel optical flow registration in UV overlap zone to eliminate any 2-6px feature ghosting
            side_small = cv2.resize(view_uv_imgs[idx], (flow_res, flow_res), interpolation=cv2.INTER_AREA)
            side_gray = cv2.cvtColor(np.clip(side_small, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            flow = dis.calc(front_gray, side_gray, None)  # maps front coords -> side coords
            ov_small = cv2.resize(overlap.astype(np.float32), (flow_res, flow_res), interpolation=cv2.INTER_AREA)
            ov_feather = cv2.GaussianBlur(ov_small, (0, 0), 18.0)[..., None]
            scale_up = atlas_res / flow_res
            flow_full = cv2.resize(flow * ov_feather, (atlas_res, atlas_res), interpolation=cv2.INTER_CUBIC) * scale_up
            flow_full = np.clip(flow_full, -16.0, 16.0)
            grid_x, grid_y = np.meshgrid(np.arange(atlas_res, dtype=np.float32), np.arange(atlas_res, dtype=np.float32))
            view_uv_imgs[idx] = cv2.remap(
                view_uv_imgs[idx],
                grid_x + flow_full[:, :, 0],
                grid_y + flow_full[:, :, 1],
                cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )

    # Build anatomical height-matched rear texture completion for unseen back of hair/fade/neck!
    total_vis_w = view_uv_weights[0] + view_uv_weights[1] + view_uv_weights[2]
    # Donor pixels: visible side-back regions (z < 0.02 and side weight > 0.08)
    donor_mask = valid_uv & (total_vis_w > 0.08) & (pos_map[:, :, 2] < 0.025)
    if donor_mask.sum() < 500:
        donor_mask = valid_uv & (total_vis_w > 0.12)

    prelim_blend = (
        view_uv_imgs[0] * view_uv_weights[0][..., None]
        + view_uv_imgs[1] * view_uv_weights[1][..., None]
        + view_uv_imgs[2] * view_uv_weights[2][..., None]
    ) / np.maximum(total_vis_w[..., None], 1e-5)

    # Match each unseen rear texel to donor texels at the SAME 3D height (y) and symmetric |x| with coherent patch jitter!
    donor_pts = pos_map[donor_mask]
    donor_rgb = prelim_blend[donor_mask]
    # Query key: [y * 3.5 (strict height band: neck skin vs buzzed fade vs top hair!), abs(x) * 0.6]
    donor_key = np.column_stack([donor_pts[:, 1] * 3.5, np.abs(donor_pts[:, 0]) * 0.6])
    tree = cKDTree(donor_key)

    # Add spatial coherent Perlin-like jitter to y/x query so rear hair grain looks organic, never banded!
    rng = np.random.default_rng(99)
    noise_low = cv2.resize(rng.standard_normal((256, 256, 2)).astype(np.float32), (atlas_res, atlas_res), interpolation=cv2.INTER_CUBIC)
    query_pts = pos_map[valid_uv]
    jitter = noise_low[valid_uv] * [0.004, 0.012]
    query_key = np.column_stack([query_pts[:, 1] * 3.5 + jitter[:, 0], np.abs(query_pts[:, 0]) * 0.6 + jitter[:, 1]])
    _, nn_idx = tree.query(query_key, k=1)

    rear_fill_uv = np.zeros((atlas_res, atlas_res, 3), dtype=np.float32)
    rear_fill_uv[valid_uv] = donor_rgb[nn_idx]
    rear_weight = np.clip(0.22 - total_vis_w, 0.0, 0.22) * valid_uv
    rear_weight = cv2.GaussianBlur(rear_weight, (0, 0), 6.0) * valid_uv

    # 6-level Multiband Laplacian Blend across Front, Left, Right, and Rear Studio Completion!
    albedo_uv = laplacian_multiband_blend(
        [*view_uv_imgs, rear_fill_uv],
        [*view_uv_weights, rear_weight],
        levels=5,
    )
    albedo_padded = dilate_uv_seam_padding(np.rint(albedo_uv).astype(np.uint8), valid_uv)

    # Build 4K PBR Normal Map + Zonal ORM (Occlusion, Roughness, Metallic) Map!
    gray = cv2.cvtColor(albedo_padded, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Detect dark fibrous hair/beard/brow strands vs smooth skin
    local_var = np.sqrt(np.maximum(cv2.GaussianBlur(gray ** 2, (0, 0), 3.0) - cv2.GaussianBlur(gray, (0, 0), 3.0) ** 2, 0.0))
    is_hair_zone = np.clip((pos_map[:, :, 1] - 0.205) / 0.035, 0.0, 1.0)  # upper scalp
    beard_fibers = np.clip((local_var - 0.025) * 14.0, 0.0, 1.0) * (1.0 - uv_eye_mask) * (1.0 - uv_lip_mask * 0.7)
    groom_mask = np.maximum(is_hair_zone, beard_fibers) * (1.0 - uv_eye_mask)

    # Multi-scale high-pass heightmap: fine pores on skin, stronger strand relief on hair/beard, zero bump on glassy cornea!
    hp_fine = gray - cv2.GaussianBlur(gray, (0, 0), 1.4)
    hp_meso = gray - cv2.GaussianBlur(gray, (0, 0), 4.5)
    skin_strength = 0.55 * (1.0 - groom_mask) * (1.0 - uv_eye_mask)
    groom_strength = 1.65 * groom_mask
    lip_strength = 0.45 * uv_lip_mask * (1.0 - uv_eye_mask)
    height_field = (hp_fine * 0.65 + hp_meso * 0.35) * (skin_strength + groom_strength + lip_strength)

    dx = cv2.Scharr(height_field, cv2.CV_32F, 1, 0) * 0.45
    dy = cv2.Scharr(height_field, cv2.CV_32F, 0, 1) * 0.45
    # glTF normal map convention: +X right, +Y up (OpenGL style: R = nx, G = -ny since image y goes down, B = nz)
    nx = -dx
    ny = dy
    nz = np.ones_like(nx)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal_rgb = np.stack([(nx / n_len) * 0.5 + 0.5, (ny / n_len) * 0.5 + 0.5, (nz / n_len) * 0.5 + 0.5], axis=-1)
    normal_u8 = np.rint(np.clip(normal_rgb * 255.0, 0, 255)).astype(np.uint8)

    # Zonal Roughness + Micro-Cavity Ambient Occlusion (glTF metallicRoughnessTexture: R=AO, G=Roughness, B=Metallic)
    roughness = np.full((atlas_res, atlas_res), 0.50, dtype=np.float32)  # base cheek/neck skin
    roughness = roughness * (1.0 - uv_tzone_mask) + 0.36 * uv_tzone_mask  # natural T-zone sheen
    roughness = roughness * (1.0 - uv_lip_mask) + 0.28 * uv_lip_mask      # hydrated lips
    roughness = roughness * (1.0 - groom_mask) + 0.64 * groom_mask        # hair & beard fibers
    roughness = roughness * (1.0 - uv_eye_mask) + 0.025 * uv_eye_mask     # wet glassy sclera/cornea!
    # Add subtle pore roughness micro-variation
    roughness = np.clip(roughness - hp_fine * 0.15 * (1.0 - uv_eye_mask), 0.02, 0.92)

    ao = np.clip(1.0 + np.minimum(hp_meso, 0.0) * 1.4, 0.65, 1.0)
    metallic = np.zeros_like(roughness)
    orm_u8 = np.rint(np.stack([ao, roughness, metallic], axis=-1) * 255.0).astype(np.uint8)
    orm_padded = dilate_uv_seam_padding(orm_u8, valid_uv)

    # Bulge subtle +0.8mm smooth corneal dome over the eye vertices so studio reflections glide across curved eyes!
    vert_eye = np.zeros(len(vertices), dtype=np.float32)
    uv_px_x = np.clip((uvs[:, 0] * (atlas_res - 1)).astype(int), 0, atlas_res - 1)
    uv_px_y = np.clip(((1.0 - uvs[:, 1]) * (atlas_res - 1)).astype(int), 0, atlas_res - 1)
    vert_eye = cv2.GaussianBlur(uv_eye_mask, (0, 0), 8.0)[uv_px_y, uv_px_x]
    vertices_cornea = vertices + normals * (vert_eye[:, None] * 0.00085)

    return vertices_cornea, albedo_padded, normal_u8, orm_padded


def export_pbr_glb(vertices, faces, uvs, albedo_u8, normal_u8, orm_u8, out_path: Path):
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
        process=False,
        visual=TextureVisuals(uv=uvs, material=mat),
    )
    scene = trimesh.Scene()
    scene.add_geometry(mesh, geom_name="SupergeilPhotorealHead")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(trimesh.exchange.gltf.export_glb(scene))


def main():
    t0 = time.perf_counter()
    in_glb = Path(sys.argv[1]).resolve()
    out_glb = Path(sys.argv[2]).resolve()

    loaded = trimesh.load(in_glb, process=False)
    mesh = next(iter(loaded.geometry.values())) if isinstance(loaded, trimesh.Scene) else loaded
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uvs = np.asarray(mesh.visual.uv, dtype=np.float64)

    print(f"[1/4] Loaded UV head: verts={len(vertices)}, faces={len(faces)}")
    views = load_studio_views()

    print("[2/4] Fitting front silhouette and extracting 478 3D surface landmarks...")
    cam_front = fit_front_silhouette(vertices, views[0].alpha)
    lmk_3d = extract_3d_landmarks_from_front(vertices, faces, cam_front, views[0])

    print("[3/4] Solving 3-view perspective cameras + 3D depth scale + Wendland RBF alignment...")
    verts_aligned, cams = align_mesh_and_cameras(vertices, lmk_3d, views, cam_front)
    aligned_mesh = trimesh.Trimesh(vertices=verts_aligned, faces=faces, process=False)
    normals = np.asarray(aligned_mesh.vertex_normals, dtype=np.float64)

    print("[4/4] Baking 3K/4K optical-flow-deghosted multiband Albedo, Pore/Strand Normal, ORM & Cornea GLB...")
    verts_final, albedo_u8, normal_u8, orm_u8 = bake_pbr_maps(
        verts_aligned, faces, uvs, normals, views, cams, atlas_res=3072
    )
    export_pbr_glb(verts_final, faces, uvs, albedo_u8, normal_u8, orm_u8, out_glb)
    # Also save texture maps for inspection
    tex_dir = out_glb.parent / (out_glb.stem + "_textures")
    tex_dir.mkdir(exist_ok=True)
    Image.fromarray(albedo_u8).save(tex_dir / "albedo.jpg", quality=94)
    Image.fromarray(normal_u8).save(tex_dir / "normal.jpg", quality=94)
    Image.fromarray(orm_u8).save(tex_dir / "orm.jpg", quality=94)
    print(f"Done in {time.perf_counter() - t0:.2f}s -> {out_glb}")


if __name__ == "__main__":
    main()
