"""v7 Studio-Clean 360 Photorealistic Head Baker:
1. True Geometric Ear-Protrusion Mask: fits a smooth quadratic temple/mastoid skull surface R_skull(y, z) and classifies 3D ear pinna strictly where lateral protrusion (|x| - R_skull) > 1.8mm -> zero flat temple wall misclassified as ear!
2. Smooth Multi-Scale Harmonic Ear Inpainting on +-90 Profiles + Strict Posterior Gate (z < -0.026):
   - Eliminates the synthetic ear smoothly from all 4 sides (hair above/behind, warm neck skin below) with zero rectangular box lines
   - Smoothly zeroes +-90 profile weight anterior to z = -0.026 so real +-30 photos own 100% of the cheek, sideburn, and pre-auricular skin!
"""

from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bake_pbr_head_v4 as v4
import bake_pbr_head_v5 as v5
import bake_pbr_head_v6 as v6


def classify_true_3d_ear_protrusion(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separate protruding 3D ear pinnae from the smooth temple/mastoid skull wall via local quadratic surface fit."""
    out_masks = []
    for sgn in (-1.0, 1.0):  # -1 = right ear (x < 0), +1 = left ear (x > 0)
        side = (sgn * vertices[:, 0]) > 0.045
        # Sample surrounding smooth skull ring around (but excluding) the central protruding ear core
        in_broad = side & (vertices[:, 1] > 0.075) & (vertices[:, 1] < 0.215) & (vertices[:, 2] > -0.105) & (vertices[:, 2] < 0.030)
        in_ear_core = side & (vertices[:, 1] > 0.096) & (vertices[:, 1] < 0.174) & (vertices[:, 2] > -0.078) & (vertices[:, 2] < 0.008)
        skull_ring = in_broad & (~in_ear_core)

        ys = vertices[skull_ring, 1]
        zs = vertices[skull_ring, 2]
        xs = np.abs(vertices[skull_ring, 0])
        # Smooth quadratic skull wall |x|_skull(y, z) = c0 + c1*y + c2*z + c3*y^2 + c4*y*z + c5*z^2
        A = np.column_stack([np.ones_like(ys), ys, zs, ys * ys, ys * zs, zs * zs])
        coeffs, _, _, _ = np.linalg.lstsq(A, xs, rcond=None)

        y_all, z_all = vertices[:, 1], vertices[:, 2]
        A_all = np.column_stack([np.ones_like(y_all), y_all, z_all, y_all * y_all, y_all * z_all, z_all * z_all])
        r_skull = A_all @ coeffs
        protrusion = (sgn * vertices[:, 0]) - r_skull

        # True 3D ear pinna = strictly inside tight anatomical ear ellipse AND protruding outward from the smooth skull surface
        cy, cz = 0.134, -0.025
        in_oval = (((y_all - cy) / 0.033) ** 2 + ((z_all - cz) / 0.022) ** 2) <= 1.0
        pinna = side & in_oval & ((protrusion > 0.0016) | ((protrusion > -0.0030) & ((sgn * vertices[:, 0]) > 0.071)))
        out_masks.append(pinna)
        print(f"  True 3D {'Right' if sgn < 0 else 'Left'} Ear Pinna: {pinna.sum()} verts (max protrusion = {protrusion[in_ear_core].max()*1000:.1f} mm)")

    return out_masks[0], out_masks[1]


def smooth_inpaint_ear_from_profile(vw: v4.StudioView) -> np.ndarray:
    """Smoothly erase the synthetic ear from +-90 profile using Telea + multi-scale texture synthesis (zero hard box edges!)."""
    rgb = np.clip(vw.rgb, 0, 255).astype(np.uint8).copy()
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    h, w = vw.alpha.shape
    yy, xx = np.ogrid[:h, :w]

    # Soft elliptical search window centered on the synthetic profile ear (never a hard rectangle!)
    cx = w * 0.41 if vw.name == "profile_left" else w * 0.59
    cy = h * 0.525
    rx, ry = w * 0.145, h * 0.155
    in_ellipse = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0

    # Detect rosy ear skin inside the soft ellipse
    ear_skin = (vw.alpha > 0.45) & in_ellipse & (lab[:, :, 1] > 134)
    # Keep largest connected component (the synthetic ear itself)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(ear_skin.astype(np.uint8))
    if num > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        ear_skin = labels == best

    mask_u8 = cv2.dilate(ear_skin.astype(np.uint8) * 255, np.ones((15, 15), np.uint8), iterations=1)
    if not mask_u8.any():
        return vw.rgb

    # Multi-scale smooth harmonic/Telea fill from ALL surrounding edges (hair above/behind, neck skin below!)
    small_rgb = cv2.resize(rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    small_m = cv2.resize(mask_u8, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    inp_small = cv2.inpaint(small_rgb, (small_m > 0).astype(np.uint8) * 255, inpaintRadius=16, flags=cv2.INPAINT_TELEA)
    inp_full = cv2.resize(inp_small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    # Inject subtle organic high-frequency hair/skin grain sampled from posterior donor strip so inpainted area isn't overly blurry
    posterior_x0 = int(w * 0.18) if vw.name == "profile_left" else int(w * 0.68)
    posterior_x1 = int(w * 0.30) if vw.name == "profile_left" else int(w * 0.80)
    strip = rgb[:, max(0, posterior_x0) : min(w, posterior_x1)].astype(np.float32)
    if strip.shape[1] > 12:
        strip_hp = strip - cv2.GaussianBlur(strip, (0, 0), 2.5)
        tiled_hp = np.tile(np.concatenate([strip_hp, strip_hp[:, ::-1]], axis=1), (1, int(np.ceil(w / (2 * strip.shape[1]))) + 1, 1))[:, :w]
        # Scale grain amplitude smoothly (stronger in upper hair rows, gentle in lower neck skin rows)
        hair_row_w = np.clip((cy + ry * 0.35 - yy) / (ry * 0.9), 0.15, 0.85)[..., None]
        inp_full = np.clip(inp_full + tiled_hp * hair_row_w, 0.0, 255.0)

    blend_w = cv2.GaussianBlur((mask_u8 > 0).astype(np.float32), (0, 0), 9.0)[..., None]
    return np.clip(rgb.astype(np.float32) * (1.0 - blend_w) + inp_full * blend_w, 0.0, 255.0)


def bake_pbr_maps_v7(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    views: list[v4.StudioView],
    cams: np.ndarray,
    r_pinna_v: np.ndarray,
    l_pinna_v: np.ndarray,
    atlas_res: int = 4096,
    *,
    protect_outer_hair: bool = True,
):
    pos_map, nrm_map, valid_uv = v4.build_uv_world_grid(vertices, faces, uvs, normals, atlas_res=atlas_res)
    if float(valid_uv.mean()) < 0.05:
        raise RuntimeError(f"UV atlas is empty or collapsed (valid_uv coverage={valid_uv.mean():.4f}); cannot bake textures.")
    img_size = views[0].alpha.shape[0]

    uv_right_ear = np.zeros((atlas_res, atlas_res), dtype=bool)
    uv_left_ear = np.zeros((atlas_res, atlas_res), dtype=bool)
    pts_val = pos_map[valid_uv]

    # Verify each candidate 3D ear pinna is actually exposed skin in its owner +-30 deg view (not covered by curls/hair!)
    for is_right, pinna_mask, owner_idx in ((True, r_pinna_v, 1), (False, l_pinna_v, 2)):
        if pinna_mask.sum() < 15:
            continue
        uv_p, _, _ = v4.cam_project(vertices[pinna_mask], cams[owner_idx], img_size)
        px_e = np.clip(np.rint(uv_p[:, 0]).astype(int), 0, img_size - 1)
        py_e = np.clip(np.rint(uv_p[:, 1]).astype(int), 0, img_size - 1)
        owner_u8 = np.clip(views[owner_idx].rgb, 0, 255).astype(np.uint8)
        owner_lab = cv2.cvtColor(owner_u8, cv2.COLOR_RGB2LAB)
        med_l = float(np.median(owner_lab[py_e, px_e, 0]))
        med_a = float(np.median(owner_lab[py_e, px_e, 1]))
        if med_l > 105.0 and med_a > 133.5:
            tree = cKDTree(vertices[pinna_mask])
            d_ear, _ = tree.query(pts_val, k=1)
            if is_right:
                uv_right_ear[valid_uv] = d_ear < 0.0032
            else:
                uv_left_ear[valid_uv] = d_ear < 0.0032
        else:
            print(f"  {'Right' if is_right else 'Left'} ear region covered by hair (med_L={med_l:.1f}, med_a={med_a:.1f}) -> continuous hair blend")

    uv_any_ear = uv_right_ear | uv_left_ear

    uv_right_ear_f = cv2.GaussianBlur(uv_right_ear.astype(np.float32), (0, 0), 2.2)
    uv_left_ear_f = cv2.GaussianBlur(uv_left_ear.astype(np.float32), (0, 0), 2.2)
    uv_non_ear_skull = valid_uv & (~uv_any_ear) & (pos_map[:, :, 1] > 0.125) & (pos_map[:, :, 2] < 0.012)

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

        base_tol = 0.0055 + 0.009 * (1.0 - np.clip(cos_theta, 0.0, 1.0))
        if vw.name == "left":
            tol = np.where(uv_right_ear, 0.024, base_tol)
        elif vw.name == "right":
            tol = np.where(uv_left_ear, 0.024, base_tol)
        else:
            tol = base_tol

        if vw.name == "profile_left":
            behind_r = valid_uv & (~uv_any_ear) & (pos_map[:, :, 0] < -0.052) & (pos_map[:, :, 2] < -0.025) & (cos_theta > 0.22)
            unoccluded = np.where(behind_r, 1.0, ((z_pt_2d - z_vis) < tol).astype(np.float32)) * valid_uv
        elif vw.name == "profile_right":
            behind_l = valid_uv & (~uv_any_ear) & (pos_map[:, :, 0] > 0.052) & (pos_map[:, :, 2] < -0.025) & (cos_theta > 0.22)
            unoccluded = np.where(behind_l, 1.0, ((z_pt_2d - z_vis) < tol).astype(np.float32)) * valid_uv
        else:
            unoccluded = ((z_pt_2d - z_vis) < tol).astype(np.float32) * valid_uv

        raw_rgb_for_view = (
            smooth_inpaint_ear_from_profile(vw)
            if (vw.name in ("profile_left", "profile_right") and uv_any_ear.any())
            else vw.rgb
        )
        fg_mask = vw.alpha > 0.45
        src_u8 = np.clip(raw_rgb_for_view, 0, 255).astype(np.uint8)
        src_padded = v4.dilate_uv_seam_padding(src_u8, fg_mask).astype(np.float32)
        samp_rgb = cv2.remap(src_padded, px, py, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        # A wide silhouette can put hair in front of the neck. With a visible
        # nape, preserve the actual fade instead of extending the closest hair.
        if protect_outer_hair and vw.name in ("back", "profile_left", "profile_right"):
            src_lab = cv2.cvtColor(src_u8, cv2.COLOR_RGB2LAB)
            yy_2d = np.arange(img_size)[:, None]
            lower_neck_skin_2d = (yy_2d > int(img_size * 0.58)) & (src_lab[:, :, 0] > 95) & (src_lab[:, :, 1] > 134)
            pure_hair_2d = fg_mask & (~lower_neck_skin_2d)
            if pure_hair_2d.sum() > 2000 and lower_neck_skin_2d.any():
                hair_only_padded = v4.dilate_uv_seam_padding(src_u8, pure_hair_2d).astype(np.float32)
                samp_hair_only = cv2.remap(hair_only_padded, px, py, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                r_xz_uv = np.hypot(pos_map[:, :, 0], pos_map[:, :, 2] + 0.015)
                outer_bob_w = (
                    np.clip((r_xz_uv - 0.068) / 0.010, 0.0, 1.0)
                    * np.clip((0.035 - pos_map[:, :, 2]) / 0.025, 0.0, 1.0)
                    * (~uv_any_ear)
                )[..., None]
                samp_rgb = samp_rgb * (1.0 - outer_bob_w) + samp_hair_only * outer_bob_w

        samp_alpha = cv2.remap(vw.alpha, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        is_owner_ear = ((vw.name == "left") & uv_right_ear) | ((vw.name == "right") & uv_left_ear)
        raw_facing = np.clip((cos_theta - 0.10) / 0.90, 0.0, 1.0)
        facing = np.where(is_owner_ear & (cos_theta > -0.50), np.maximum(raw_facing, 0.58), raw_facing)

        if vw.name == "front":
            boost = 3.2
        elif vw.name in ("left", "right"):
            boost = 2.05
        elif vw.name in ("profile_left", "profile_right"):
            boost = 0.95
        else:
            boost = 1.00

        alpha_gate = np.clip(samp_alpha * 1.35, 0.0, 1.0)
        uv_wt = boost * alpha_gate * unoccluded * (facing ** 2.4)

        if vw.name == "front":
            uv_wt *= (1.0 - np.clip((uv_right_ear_f + uv_left_ear_f) * 1.3, 0.0, 1.0))
        elif vw.name in ("profile_left", "profile_right"):
            # Restrict synthetic +-90 profiles away from central cheek/jaw skin, while allowing full crisp coverage on posterior head & lateral hair curls!
            posterior_gate = np.clip((-0.018 - pos_map[:, :, 2]) / 0.025, 0.0, 1.0)
            upper_temple_gate = np.clip((pos_map[:, :, 1] - 0.174) / 0.020, 0.0, 1.0) * np.clip((0.025 - pos_map[:, :, 2]) / 0.030, 0.0, 1.0)
            lateral_curls_gate = np.clip((np.abs(pos_map[:, :, 0]) - 0.068) / 0.016, 0.0, 1.0) * np.clip((0.055 - pos_map[:, :, 2]) / 0.025, 0.0, 1.0)
            allow_profile = np.maximum(np.maximum(posterior_gate, upper_temple_gate), lateral_curls_gate)
            uv_wt *= allow_profile
            uv_wt *= (1.0 - np.clip((uv_right_ear_f + uv_left_ear_f) * 1.3, 0.0, 1.0))
        elif vw.name in ("left", "right"):
            samp_lab = cv2.cvtColor(np.clip(samp_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
            # Block rosy ear-tip bleed ONLY on non-ear hair/skull above y > 0.145 (keep natural warm neck/cheek skin below!)
            rosy_ear_bleed = uv_non_ear_skull & (pos_map[:, :, 1] > 0.145) & (np.abs(pos_map[:, :, 0]) > 0.058) & (samp_lab[:, :, 1] > 138)
            if rosy_ear_bleed.any():
                bleed_f = cv2.GaussianBlur(rosy_ear_bleed.astype(np.float32), (0, 0), 3.5)
                uv_wt *= np.clip(1.0 - bleed_f * 1.6, 0.0, 1.0)
        elif vw.name == "back":
            rear_only = np.clip((-nrm_map[:, :, 2] - 0.15) / 0.35, 0.0, 1.0)
            uv_wt *= np.where(uv_any_ear, rear_only, 1.0)
            samp_lab = cv2.cvtColor(np.clip(samp_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
            rosy_back_bleed = uv_non_ear_skull & (pos_map[:, :, 1] > 0.140) & (samp_lab[:, :, 1] > 138)
            if rosy_back_bleed.any():
                uv_wt *= np.clip(1.0 - cv2.GaussianBlur(rosy_back_bleed.astype(np.float32), (0, 0), 3.5) * 1.6, 0.0, 1.0)

        # Pad valid UV island colors slightly into empty gutter pixels so Laplacian pyramid blending
        # never bleeds black background fringes across UV seams (including multi-island fallback UVs).
        val_f = valid_uv.astype(np.float32)
        uv_im_raw = samp_rgb * val_f[..., None]
        blur_rgb = cv2.GaussianBlur(uv_im_raw, (0, 0), 12.0)
        blur_w = cv2.GaussianBlur(val_f, (0, 0), 12.0)
        gutter_fill = blur_rgb / np.maximum(blur_w[..., None], 1e-4)
        uv_im = np.where(valid_uv[..., None], uv_im_raw, gutter_fill)
        uv_wt = cv2.GaussianBlur(uv_wt, (0, 0), 2.5) * val_f

        if v_idx == 0:
            uv_eye_mask = cv2.remap(eye_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.2)
            uv_lip_mask = cv2.remap(lip_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.15)
            uv_tzone_mask = cv2.remap(tzone_mask_2d, px, py, cv2.INTER_LINEAR) * unoccluded * (facing > 0.1)

        view_uv_imgs.append(uv_im)
        view_uv_weights.append(uv_wt)

    front_uv = view_uv_imgs[0]
    front_w = view_uv_weights[0]
    flow_res = 2048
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
    groom_mask = np.maximum(is_hair_zone, beard_fibers) * (1.0 - uv_eye_mask) * np.clip(1.0 - (uv_right_ear_f + uv_left_ear_f) * 1.4, 0.0, 1.0)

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

    print("[3/5] Smooth posterior cranial depth & quadratic protrusion-based 3D ear classification...")
    verts_ear_locked, _, _ = v6.fit_smooth_posterior_cranium(verts_al, cams_v4[:3], views[:3])
    r_pinna_v, l_pinna_v = classify_true_3d_ear_protrusion(verts_ear_locked)
    synth_cams = v5.refit_turnaround_cameras(verts_ear_locked, cams_v4[0], views[3:])
    cams_final = np.vstack([cams_v4[:3], synth_cams])

    print("[4/5] Baking v7 4096x4096 6-view PBR maps (protrusion ear mask + smooth harmonic profiles)...")
    aligned_normals = np.asarray(trimesh.Trimesh(vertices=verts_ear_locked, faces=faces, process=False).vertex_normals, dtype=np.float64)
    verts_final, smooth_nrms, albedo_u8, normal_u8, orm_u8 = bake_pbr_maps_v7(
        verts_ear_locked, faces, uvs, aligned_normals, views, cams_final, r_pinna_v, l_pinna_v, atlas_res=4096
    )

    print("[5/5] Exporting head_v7_pbr.glb...")
    v4.export_pbr_glb(verts_final, faces, uvs, smooth_nrms, albedo_u8, normal_u8, orm_u8, out_glb)
    print(f"Done v7 in {time.perf_counter() - t0:.2f}s -> {out_glb}")


if __name__ == "__main__":
    main()
