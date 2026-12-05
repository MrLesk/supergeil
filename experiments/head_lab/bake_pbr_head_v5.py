"""v5 Zero-Double-Ear 360 Photorealistic Head Baker:
1. Posterior Cranial Depth & 3D Ear Silhouette Calibration (fixes single-view Hunyuan3D z<0 compression by ~1.35x so 3D ears sit dead-on the real +-30 deg photo ears!)
2. Exclusive Single-Photo Ear Ownership:
   - Right 3D ear textured exclusively from real 'left' (+29 deg) photo (+ 'back' on rear surface only)
   - Left 3D ear textured exclusively from real 'right' (-31 deg) photo (+ 'back' on rear surface only)
   - Synthetic +-90 deg profile ears masked out (weight=0) so zero second ear can ever stamp onto temples
   - Non-ear temple/scalp vertices guarded against sampling rosy ear-tip pixels
3. Full 4K PBR (Albedo + Raw Pore Lock, Meso/Micro Normal, Zonal ORM, Glass-Smooth Cornea)
"""

from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bake_pbr_head_v4 as v4


def fit_posterior_cranium_and_ears(verts_al: np.ndarray, cams_face: np.ndarray, face_views: list[v4.StudioView]):
    """Expand posterior skull depth (z < +0.032) and align 3D ears across front, left (+29), and right (-31) silhouettes."""
    r_pinna = (verts_al[:, 1] > 0.100) & (verts_al[:, 1] < 0.180) & (verts_al[:, 2] > -0.050) & (verts_al[:, 2] < 0.012) & (verts_al[:, 0] < -0.075)
    l_pinna = (verts_al[:, 1] > 0.100) & (verts_al[:, 1] < 0.180) & (verts_al[:, 2] > -0.050) & (verts_al[:, 2] < 0.012) & (verts_al[:, 0] > 0.075)

    rows = np.arange(380, 760, 12)
    gt_bounds = []
    for vw in face_views[:3]:
        mask = vw.alpha > 0.45
        umin, umax = [], []
        for r in rows:
            xs = np.flatnonzero(mask[r])
            umin.append(float(xs[0]) if len(xs) else 627.0)
            umax.append(float(xs[-1]) if len(xs) else 627.0)
        gt_bounds.append((np.array(umin), np.array(umax)))

    z_hinge = 0.032

    def deform(v_in, params):
        k_back_z, k_ear_x, dz_ear, dy_ear = params
        v_out = v_in.copy()
        behind = np.maximum(0.0, z_hinge - v_out[:, 2])
        v_out[:, 2] = np.where(v_out[:, 2] < z_hinge, z_hinge - behind * k_back_z, v_out[:, 2])

        lat_w = np.clip((0.025 - v_in[:, 2]) / 0.045, 0.0, 1.0) * np.clip((np.abs(v_in[:, 0]) - 0.048) / 0.028, 0.0, 1.0)
        v_out[:, 0] *= (1.0 + k_ear_x * lat_w)

        for mask in (r_pinna, l_pinna):
            c_ear = v_in[mask].mean(axis=0)
            d = np.linalg.norm((v_in - c_ear) / np.array([0.026, 0.055, 0.044]), axis=-1)
            w_e = np.maximum(0.0, 1.0 - d) ** 2 * (2.0 * np.minimum(d, 1.0) + 1.0)
            w_e *= np.clip((0.025 - v_in[:, 2]) / 0.020, 0.0, 1.0)
            v_out[:, 2] += w_e * dz_ear
            v_out[:, 1] += w_e * dy_ear
        return v_out

    def sil_loss(p):
        vd = deform(verts_al, p)
        errs = []
        for v_idx in range(3):
            uv, _, _ = v4.cam_project(vd, cams_face[v_idx], 1254)
            g_min, g_max = gt_bounds[v_idx]
            for k, r in enumerate(rows):
                band = np.abs(uv[:, 1] - r) < 8.0
                if band.sum() < 5:
                    continue
                m_min = np.percentile(uv[band, 0], 0.5)
                m_max = np.percentile(uv[band, 0], 99.5)
                if v_idx == 0:
                    errs.extend([(m_min - g_min[k]) * 1.6, (m_max - g_max[k]) * 1.6])
                elif v_idx == 1:
                    errs.append((m_min - g_min[k]) * 2.3)
                else:
                    errs.append((m_max - g_max[k]) * 2.3)
        errs.extend([p[2] * 120.0, p[3] * 220.0])
        return np.array(errs) / 1254.0

    sol = least_squares(
        sil_loss,
        [1.35, 0.10, -0.005, -0.003],
        bounds=([1.0, -0.05, -0.045, -0.015], [1.85, 0.24, 0.025, 0.020]),
        max_nfev=80,
    )
    print(f"  Restored posterior cranial depth & 3D ear lock: k_back_z={sol.x[0]:.3f}, k_ear_x={sol.x[1]:.3f}, dz_ear={sol.x[2]*1000:.1f}mm, dy_ear={sol.x[3]*1000:.1f}mm")
    return deform(verts_al, sol.x), r_pinna, l_pinna


def refit_turnaround_cameras(verts_final: np.ndarray, cam_front: np.ndarray, synth_views: list[v4.StudioView]) -> list[np.ndarray]:
    """Re-fit +-90 profile and 180 back cameras onto the depth-corrected 3D cranium!"""
    size = synth_views[0].alpha.shape[0]
    mid_y = 0.5 * (verts_final[:, 1].min() + verts_final[:, 1].max())
    rng = np.random.default_rng(11)
    upper_idx = np.flatnonzero(verts_final[:, 1] > mid_y * 0.55)
    sub_b = verts_final[rng.choice(upper_idx, size=min(4500, len(upper_idx)), replace=False)]

    out_cams = []
    for svw in synth_views:
        fy, fx = np.nonzero(svw.alpha > 0.35)
        bu0, bu1, bv0 = fx.min(), fx.max(), fy.min()
        dt_s = distance_transform_edt((svw.alpha <= 0.35).astype(np.uint8)).astype(np.float32)
        yaw_rad = np.radians(svw.yaw_hint_deg)
        x0_s = np.array([0.0, yaw_rad, 0.0, 0.0, cam_front[4], cam_front[5], cam_front[6]], dtype=np.float64)
        low_s = [-0.14, yaw_rad - 0.22, -0.10, -0.18, cam_front[4] - 0.14, cam_front[5] * 1.65, cam_front[6] - 0.45]
        high_s = [0.14, yaw_rad + 0.22, 0.10, 0.18, cam_front[4] + 0.14, cam_front[5] * 0.58, cam_front[6] + 0.45]
        def synth_loss(cb):
            uv_s, _, _ = v4.cam_project(sub_b, cb, size)
            pu0, pu1 = np.percentile(uv_s[:, 0], [0.4, 99.6])
            pv0 = np.percentile(uv_s[:, 1], 0.3)
            box_e = np.array([pu0 - bu0, pu1 - bu1, (pv0 - bv0) * 1.4]) / size * 4.2
            ix = np.clip(np.rint(uv_s[:, 0]).astype(int), 0, size - 1)
            iy = np.clip(np.rint(uv_s[:, 1]).astype(int), 0, size - 1)
            return np.concatenate([box_e, dt_s[iy, ix] / size * 0.28])
        sol_s = least_squares(synth_loss, x0_s, bounds=(low_s, high_s), max_nfev=65)
        out_cams.append(sol_s.x)
    return out_cams


def build_synthetic_profile_ear_exclusion(vw: v4.StudioView) -> np.ndarray:
    """Return 2D weight multiplier (1.0 everywhere EXCEPT 0.0 over the synthetic ear in +-90 deg profiles)."""
    rgb = np.clip(vw.rgb, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    h, w = vw.alpha.shape
    yy, xx = np.ogrid[:h, :w]
    # In +-90 profiles, the ear sits in central X [0.28..0.68] and middle Y [0.38..0.68]
    if vw.name == "profile_left":   # nose points right (+u), ear sits at x in [0.28..0.55]
        x_box = (xx > int(w * 0.26)) & (xx < int(w * 0.56))
    else:                            # nose points left (-u), ear sits at x in [0.44..0.74]
        x_box = (xx > int(w * 0.44)) & (xx < int(w * 0.74))
    y_box = (yy > int(h * 0.38)) & (yy < int(h * 0.67))
    ear_skin = (vw.alpha > 0.5) & x_box & y_box & (lab[:, :, 1] > 134)
    dilated = cv2.dilate(ear_skin.astype(np.uint8) * 255, np.ones((27, 27), np.uint8), iterations=1)
    keep = 1.0 - (cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (0, 0), 10.0))
    return np.clip(keep, 0.0, 1.0)


def bake_pbr_maps_v5(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    views: list[v4.StudioView],
    cams: np.ndarray,
    r_pinna_v: np.ndarray,
    l_pinna_v: np.ndarray,
    atlas_res: int = 4096,
):
    pos_map, nrm_map, valid_uv = v4.build_uv_world_grid(vertices, faces, uvs, normals, atlas_res=atlas_res)
    img_size = views[0].alpha.shape[0]

    # Rasterize true 3D ear pinna membership directly into UV space (protruding ear pinna ONLY, never flat temple skull!)
    # Compare lateral |x| protrusion against smooth temple wall: true pinna vertices have r_pinna_v / l_pinna_v
    # Map vertex pinna boolean to UV space by checking 3D proximity to r_pinna / l_pinna vertices!
    from scipy.spatial import cKDTree
    r_tree = cKDTree(vertices[r_pinna_v])
    l_tree = cKDTree(vertices[l_pinna_v])
    uv_right_ear = np.zeros((atlas_res, atlas_res), dtype=bool)
    uv_left_ear = np.zeros((atlas_res, atlas_res), dtype=bool)
    pts_val = pos_map[valid_uv]
    d_r, _ = r_tree.query(pts_val, k=1)
    d_l, _ = l_tree.query(pts_val, k=1)
    uv_right_ear[valid_uv] = d_r < 0.0045
    uv_left_ear[valid_uv] = d_l < 0.0045
    uv_any_ear = uv_right_ear | uv_left_ear

    # Smooth transition masks in UV space
    uv_right_ear_f = cv2.GaussianBlur(uv_right_ear.astype(np.float32), (0, 0), 3.0)
    uv_left_ear_f = cv2.GaussianBlur(uv_left_ear.astype(np.float32), (0, 0), 3.0)
    uv_non_ear_temple = valid_uv & (~uv_any_ear) & (pos_map[:, :, 1] > 0.135) & (pos_map[:, :, 2] < 0.015)

    h, w = views[0].alpha.shape
    eye_mask_2d = np.maximum(
        v4.polygon_mask_2d(views[0].landmarks_2d[v4.LEFT_EYE_RING], (h, w), feather=1.8),
        v4.polygon_mask_2d(views[0].landmarks_2d[v4.RIGHT_EYE_RING], (h, w), feather=1.8),
    )
    lip_mask_2d = v4.polygon_mask_2d(views[0].landmarks_2d[v4.OUTER_LIPS], (h, w), feather=3.0)
    tzone_mask_2d = v4.polygon_mask_2d(views[0].landmarks_2d[v4.NOSE_TZONE], (h, w), feather=14.0)

    uv_eye_mask = np.zeros((atlas_res, atlas_res), dtype=np.float32)
    uv_lip_mask = np.zeros((atlas_res, atlas_res), dtype=np.float32)
    uv_tzone_mask = np.zeros((atlas_res, atlas_res), dtype=np.float32)

    view_uv_imgs = []
    view_uv_weights = []

    for v_idx, (vw, cam) in enumerate(zip(views, cams)):
        z_buf, _ = v4.rasterize_zbuffer(vertices, faces, cam, size=img_size)
        uv_proj_2d, z_pt_2d, rot = v4.cam_project(pos_map, cam, img_size)

        cam_dir = (rot.T @ np.array([0.0, 0.0, 1.0])).astype(np.float32)
        cos_theta = np.sum(nrm_map * cam_dir, axis=-1)

        px = uv_proj_2d[:, :, 0].astype(np.float32)
        py = uv_proj_2d[:, :, 1].astype(np.float32)
        z_min = cv2.erode(z_buf, np.ones((5, 5), np.uint8))
        z_vis = cv2.remap(z_min, np.clip(px, 0, img_size - 1), np.clip(py, 0, img_size - 1), cv2.INTER_LINEAR)

        # Tight Z-buffer occlusion everywhere on the skull/temple (5.5mm), relaxed (18mm) ONLY on true protruding 3D ear pinna!
        base_tol = 0.0055 + 0.009 * (1.0 - np.clip(cos_theta, 0.0, 1.0))
        if vw.name == "left":
            tol = np.where(uv_right_ear, 0.018, base_tol)
        elif vw.name == "right":
            tol = np.where(uv_left_ear, 0.018, base_tol)
        else:
            tol = base_tol

        unoccluded = ((z_pt_2d - z_vis) < tol).astype(np.float32) * valid_uv

        fg_mask = vw.alpha > 0.45
        src_u8 = np.clip(vw.rgb, 0, 255).astype(np.uint8)
        src_padded = v4.dilate_uv_seam_padding(src_u8, fg_mask).astype(np.float32)
        samp_rgb = cv2.remap(src_padded, px, py, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        samp_alpha = cv2.remap(vw.alpha, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        is_owner_ear = ((vw.name == "left") & uv_right_ear) | ((vw.name == "right") & uv_left_ear)
        raw_facing = np.clip((cos_theta - 0.10) / 0.90, 0.0, 1.0)
        facing = np.where(is_owner_ear & (cos_theta > -0.20), np.maximum(raw_facing, 0.50), raw_facing)

        if vw.name == "front":
            boost = 3.2
        elif vw.name in ("left", "right"):
            boost = 1.95
        elif vw.name in ("profile_left", "profile_right"):
            boost = 0.85
        else:
            boost = 0.95

        alpha_gate = np.clip(samp_alpha * 1.35, 0.0, 1.0)
        uv_wt = boost * alpha_gate * unoccluded * (facing ** 2.4)

        # EXCLUSIVE SINGLE-PHOTO EAR TERRITORY RULES:
        if vw.name == "front":
            # Front view must NEVER graze onto the 3D ear pinnae!
            uv_wt *= (1.0 - np.clip((uv_right_ear_f + uv_left_ear_f) * 1.2, 0.0, 1.0))
        elif vw.name in ("profile_left", "profile_right"):
            # Synthetic +-90 profiles supply temple/side-back hair & neck ONLY, zero synthetic ear!
            ear_excl_2d = build_synthetic_profile_ear_exclusion(vw)
            samp_excl = cv2.remap(ear_excl_2d, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
            uv_wt *= samp_excl
            uv_wt *= (1.0 - np.clip((uv_right_ear_f + uv_left_ear_f) * 1.2, 0.0, 1.0))
            central_face = np.clip((pos_map[:, :, 2] - 0.020) / 0.030, 0.0, 1.0) * np.clip((0.068 - np.abs(pos_map[:, :, 0])) / 0.020, 0.0, 1.0)
            uv_wt *= (1.0 - central_face * 0.94)
        elif vw.name in ("left", "right"):
            # Guard non-ear temple hair above/behind the 3D ear against any residual rosy ear-tip pixel bleed!
            samp_lab = cv2.cvtColor(np.clip(samp_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
            rosy_ear_bleed = uv_non_ear_temple & (np.abs(pos_map[:, :, 0]) > 0.062) & (samp_lab[:, :, 1] > 139)
            if rosy_ear_bleed.any():
                bleed_f = cv2.GaussianBlur(rosy_ear_bleed.astype(np.float32), (0, 0), 3.5)
                uv_wt *= np.clip(1.0 - bleed_f * 1.5, 0.0, 1.0)
        elif vw.name == "back":
            # Back 180 view only textures rear-facing ear/head surfaces (nrm_z < -0.05), never front/side of ear or temple!
            rear_only = np.clip((-nrm_map[:, :, 2] - 0.02) / 0.35, 0.0, 1.0)
            uv_wt *= np.where(uv_any_ear, rear_only, 1.0)
            # Also block rosy back-view ear rim tips from landing on non-ear temple hair
            samp_lab = cv2.cvtColor(np.clip(samp_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
            rosy_back_bleed = uv_non_ear_temple & (pos_map[:, :, 1] > 0.145) & (samp_lab[:, :, 1] > 139)
            if rosy_back_bleed.any():
                uv_wt *= np.clip(1.0 - cv2.GaussianBlur(rosy_back_bleed.astype(np.float32), (0, 0), 3.5) * 1.5, 0.0, 1.0)

        uv_im = samp_rgb * valid_uv[..., None]
        uv_wt = cv2.GaussianBlur(uv_wt, (0, 0), 2.5) * valid_uv

        if v_idx == 0:
            uv_eye_mask = cv2.remap(eye_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.2)
            uv_lip_mask = cv2.remap(lip_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.15)
            uv_tzone_mask = cv2.remap(tzone_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.1)

        view_uv_imgs.append(uv_im)
        view_uv_weights.append(uv_wt)

    # Color harmonize + optical flow de-ghost left & right against front (excluding ears from flow!)
    front_uv = view_uv_imgs[0]
    front_w = view_uv_weights[0]
    flow_res = 1024
    front_small = cv2.resize(front_uv, (flow_res, flow_res), interpolation=cv2.INTER_AREA)
    front_gray = cv2.cvtColor(np.clip(front_small, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    for idx in (1, 2):
        overlap = (front_w > 0.18) & (view_uv_weights[idx] > 0.12) & (~uv_any_ear)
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

    crown_uv = v4.extract_pure_hair_crown_tile(views, atlas_res)
    crown_w = np.clip((nrm_map[:, :, 1] - 0.52) / 0.34, 0.0, 1.0) * np.clip((pos_map[:, :, 1] - 0.228) / 0.022, 0.0, 1.0) * 1.8
    crown_w = cv2.GaussianBlur(crown_w, (0, 0), 8.0) * valid_uv

    total_w = np.sum(view_uv_weights, axis=0)
    prelim = np.sum([im * wt[..., None] for im, wt in zip(view_uv_imgs, view_uv_weights)], axis=0) / np.maximum(total_w[..., None], 1e-5)
    well_seen = valid_uv & ((total_w + crown_w) > 0.05)
    fallback_uv = cv2.GaussianBlur(v4.dilate_uv_seam_padding(np.clip(prelim, 0, 255).astype(np.uint8), well_seen).astype(np.float32), (0, 0), 3.0)
    fallback_w = np.clip(0.08 - (total_w + crown_w), 0.0, 0.08) * valid_uv

    albedo_uv = v4.laplacian_multiband_blend(
        [*view_uv_imgs, crown_uv, fallback_uv],
        [*view_uv_weights, crown_w, fallback_w],
        levels=5,
    )
    albedo_padded = v4.dilate_uv_seam_padding(np.rint(albedo_uv).astype(np.uint8), valid_uv)

    gray = cv2.cvtColor(albedo_padded, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    local_var = np.sqrt(np.maximum(cv2.GaussianBlur(gray ** 2, (0, 0), 3.0) - cv2.GaussianBlur(gray, (0, 0), 3.0) ** 2, 0.0))
    is_hair_zone = np.clip((pos_map[:, :, 1] - 0.198) / 0.030, 0.0, 1.0)
    beard_fibers = np.clip((local_var - 0.024) * 14.0, 0.0, 1.0) * (1.0 - uv_eye_mask) * (1.0 - uv_lip_mask * 0.7)
    groom_mask = np.maximum(is_hair_zone, beard_fibers) * (1.0 - uv_eye_mask) * (1.0 - (uv_right_ear_f + uv_left_ear_f))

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
    orm_u8 = v4.dilate_uv_seam_padding(np.rint(np.stack([ao, roughness, np.zeros_like(roughness)], axis=-1) * 255.0).astype(np.uint8), valid_uv)

    uv_px_x = np.clip((uvs[:, 0] * (atlas_res - 1)).astype(int), 0, atlas_res - 1)
    uv_px_y = np.clip(((1.0 - uvs[:, 1]) * (atlas_res - 1)).astype(int), 0, atlas_res - 1)
    vert_eye = cv2.GaussianBlur(uv_eye_mask, (0, 0), 7.0)[uv_px_y, uv_px_x]
    hair_lock_map = cv2.GaussianBlur(hp_meso * groom_mask, (0, 0), 2.0)
    vert_hair_relief = np.clip(hair_lock_map[uv_px_y, uv_px_x] * 3.5, -0.6, 1.0)

    verts_sculpted, smooth_normals = v4.sculpt_cornea_and_groom_micro_relief(vertices, faces, vert_eye, vert_hair_relief)
    return verts_sculpted, smooth_normals, albedo_padded, normal_u8, orm_u8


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

    print(f"[1/5] Loaded UV head: verts={len(vertices)}, faces={len(faces)}")
    views = v4.load_studio_views(extra_dir)

    print("[2/5] Detecting true 3D clay landmarks & solving interior-feature cameras...")
    lmk_3d = v4.detect_true_3d_clay_landmarks(vertices, faces, init_normals)
    verts_al, cams_v4 = v4.align_mesh_and_cameras(vertices, lmk_3d, views)

    print("[3/5] Restoring posterior cranial depth (z<0.032) & locking 3D ears to +-30 deg silhouettes...")
    verts_ear_locked, r_pinna_v, l_pinna_v = fit_posterior_cranium_and_ears(verts_al, cams_v4[:3], views[:3])
    synth_cams = refit_turnaround_cameras(verts_ear_locked, cams_v4[0], views[3:])
    cams_final = np.vstack([cams_v4[:3], synth_cams])

    print("[4/5] Baking v5 4096x4096 6-view PBR maps with exclusive single-photo ear ownership...")
    aligned_normals = np.asarray(trimesh.Trimesh(vertices=verts_ear_locked, faces=faces, process=False).vertex_normals, dtype=np.float64)
    verts_final, smooth_nrms, albedo_u8, normal_u8, orm_u8 = bake_pbr_maps_v5(
        verts_ear_locked, faces, uvs, aligned_normals, views, cams_final, r_pinna_v, l_pinna_v, atlas_res=4096
    )

    print("[5/5] Exporting head_v5_pbr.glb...")
    v4.export_pbr_glb(verts_final, faces, uvs, smooth_nrms, albedo_u8, normal_u8, orm_u8, out_glb)
    print(f"Done v5 in {time.perf_counter() - t0:.2f}s -> {out_glb}")


if __name__ == "__main__":
    main()
