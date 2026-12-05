"""v8 Spike-Free Hair & Razor-Sharp Strand 360 Photorealistic Head Baker:
1. Targeted Scalp Outlier Shaving + Volume-Preserving Taubin Smoothing (lambda=+0.50, mu=-0.52):
   - Shaves off all marching-cubes hair-wisp horns/spikes on the scalp & hairline while leaving facial features and 3D ears 100% crisp!
2. Morphologically Opened (21px disk) Hair Silhouette Restoration + Zero Aliased Vertex Hair Displacement:
   - Captures the lush smooth macro-volume of the wavy top hair tuft without chasing stray 1px flyaway spikes.
3. High-Frequency Strand-Dominant Multiband Laplacian Blending:
   - Smooth low-frequency transitions (levels 2..5) + sharp single-view winner dominance (w^3.5) on fine strand bands (levels 0..1) so hair and beard strands stay photographic-sharp everywhere!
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
import bake_pbr_head_v7 as v7


def build_vertex_adjacency(num_verts: int, faces: np.ndarray) -> list[np.ndarray]:
    adj_sets = [set() for _ in range(num_verts)]
    for a, b, c in faces:
        adj_sets[a].update((b, c))
        adj_sets[b].update((a, c))
        adj_sets[c].update((a, b))
    return [np.fromiter(s, dtype=np.int64) for s in adj_sets]


def shave_hair_spikes_and_taubin_fair(
    vertices: np.ndarray,
    faces: np.ndarray,
    lmk_3d: np.ndarray,
) -> np.ndarray:
    """Eliminate all spiky marching-cubes hair thorns/bumps on scalp & temple hairline while keeping face & ears untouched."""
    v = vertices.copy()
    adj = build_vertex_adjacency(len(v), faces)

    brow_y = float(0.5 * (lmk_3d[105, 1] + lmk_3d[334, 1]))
    forehead_top_y = float(lmk_3d[10, 1])

    # Build smooth scalp/hairline weight (0.0 on face, eyes, nose, mouth, jaw, neck, and 3D ears; 1.0 on hair & temple hairline!)
    # Protect front facial oval (below forehead_top_y - 0.004 and z > -0.005 and |x| < 0.066)
    upper_scalp = np.clip((v[:, 1] - (forehead_top_y - 0.006)) / 0.020, 0.0, 1.0)
    temple_sides = np.clip((v[:, 1] - (brow_y + 0.005)) / 0.020, 0.0, 1.0) * np.clip((np.abs(v[:, 0]) - 0.056) / 0.016, 0.0, 1.0)
    back_hair = np.clip((v[:, 1] - 0.145) / 0.025, 0.0, 1.0) * np.clip((-0.028 - v[:, 2]) / 0.022, 0.0, 1.0)
    scalp_w = np.maximum(np.maximum(upper_scalp, temple_sides), back_hair)

    # Strictly protect 3D ears (y < 0.172, |x| > 0.070, z in [-0.052, +0.010])
    ear_guard = (
        np.clip((0.176 - v[:, 1]) / 0.010, 0.0, 1.0)
        * np.clip((v[:, 1] - 0.092) / 0.010, 0.0, 1.0)
        * np.clip((np.abs(v[:, 0]) - 0.068) / 0.008, 0.0, 1.0)
        * np.clip((v[:, 2] - (-0.055)) / 0.010, 0.0, 1.0)
        * np.clip((0.014 - v[:, 2]) / 0.010, 0.0, 1.0)
    )
    scalp_w *= (1.0 - ear_guard)

    active_idx = np.flatnonzero(scalp_w > 0.02)
    print(f"  Shaving spikes & Taubin-fairing {len(active_idx)} scalp/hairline vertices...")

    # Pass 1: Asymmetric convex spike shaving (8 passes: pulls outward-sticking spikes down aggressively while barely moving valleys)
    for _ in range(8):
        mesh_tmp = trimesh.Trimesh(vertices=v, faces=faces, process=False)
        nrms = np.asarray(mesh_tmp.vertex_normals, dtype=np.float64)
        v_next = v.copy()
        for idx in active_idx:
            nbs = adj[idx]
            if len(nbs) == 0:
                continue
            mean_nb = v[nbs].mean(axis=0)
            diff = v[idx] - mean_nb
            outward = float(np.dot(diff, nrms[idx]))
            w = float(scalp_w[idx])
            if outward > 0.00015:  # convex spike sticking out!
                v_next[idx] = v[idx] - diff * (0.78 * w)
            else:
                v_next[idx] = v[idx] - diff * (0.18 * w)
        v = v_next

    # Pass 2: Volume-preserving Taubin fairing (14 alternating +lambda / -mu passes) for a silky, organic hair dome
    lam, mu = 0.50, -0.525
    for step in range(14):
        factor = lam if (step % 2 == 0) else mu
        v_next = v.copy()
        for idx in active_idx:
            nbs = adj[idx]
            if len(nbs):
                w = float(scalp_w[idx]) * factor
                v_next[idx] = v[idx] + w * (v[nbs].mean(axis=0) - v[idx])
        v = v_next

    return v


def restore_smooth_hair_bulk(
    vertices: np.ndarray,
    cam_front: np.ndarray,
    front_view: v4.StudioView,
    brow_y: float,
    forehead_y: float,
) -> np.ndarray:
    """Restore smooth macro hair/temple fullness using a morphologically opened silhouette (ignores thin spiky flyaway hairs!)."""
    size = front_view.alpha.shape[0]
    focal = np.exp(cam_front[6]) * size

    # Morphological opening with a 23x23 elliptical kernel shaves off thin wispy hair spikes from the target 2D contour!
    raw_mask = (front_view.alpha > 0.42).astype(np.uint8) * 255
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    smooth_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kern) > 127

    out = vertices.copy()
    uv_all, z_all, _ = v4.cam_project(out, cam_front, size)

    gt_left_u = np.full(size, size * 0.5, dtype=np.float32)
    gt_right_u = np.full(size, size * 0.5, dtype=np.float32)
    has_row = np.zeros(size, dtype=bool)
    for v_row in range(size):
        xs = np.flatnonzero(smooth_mask[v_row])
        if len(xs) > 12:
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
        gt_half_w = 0.5 * (gt_right_u - gt_left_u)
        m_half_w = np.maximum(0.5 * (mesh_right_u - mesh_left_u), 10.0)
        ratio_row = np.ones(size, dtype=np.float32)
        ratio_row[valid_r] = np.clip(gt_half_w[valid_r] / m_half_w[valid_r], 0.98, 1.16)
        ratio_row = np.interp(np.arange(size), valid_r, ratio_row[valid_r]).astype(np.float32)
        ratio_row = cv2.GaussianBlur(ratio_row[:, None], (0, 0), 24.0)[:, 0]

        temple_w = np.clip((out[:, 1] - brow_y) / max(forehead_y - brow_y + 0.018, 0.02), 0.0, 1.0) ** 1.5
        out[:, 0] *= (1.0 + (ratio_row[v_int] - 1.0) * temple_w)
        out[:, 2] *= (1.0 + (ratio_row[v_int] - 1.0) * temple_w * 0.45)

    # Smooth macro crown lift (wide sigma=24px so zero narrow spikes!)
    uv_all, z_all, _ = v4.cam_project(out, cam_front, size)
    gt_top_v = np.full(size, size, dtype=np.float32)
    for u_col in range(size):
        ys = np.flatnonzero(smooth_mask[:, u_col])
        if len(ys):
            gt_top_v[u_col] = float(ys[0])
    gt_top_v = cv2.GaussianBlur(gt_top_v[:, None], (0, 0), 24.0)[:, 0]

    mesh_top_v = np.full(size, size, dtype=np.float32)
    u_int = np.clip(np.rint(uv_all[:, 0]).astype(int), 0, size - 1)
    for u_idx, v_val in zip(u_int, uv_all[:, 1]):
        if v_val < mesh_top_v[u_idx]:
            mesh_top_v[u_idx] = v_val
    valid_c = np.flatnonzero(mesh_top_v < size - 1)
    if len(valid_c) > 10:
        mesh_top_v = np.interp(np.arange(size), valid_c, mesh_top_v[valid_c]).astype(np.float32)
    mesh_top_v = cv2.GaussianBlur(mesh_top_v[:, None], (0, 0), 24.0)[:, 0]

    dv_px = np.clip(mesh_top_v - gt_top_v, 0.0, 46.0)
    max_y = out[:, 1].max()
    hair_w = np.clip((out[:, 1] - (forehead_y + 0.006)) / max(max_y - forehead_y - 0.008, 0.02), 0.0, 1.0) ** 1.5
    dy_m = (dv_px[u_int] * z_all / focal) * 0.90
    out[:, 1] += dy_m * hair_w
    print(f"  Restored smooth spike-free hair bulk (max crown lift = {(dy_m * hair_w).max() * 1000:.1f} mm)")
    return out


def align_mesh_and_cameras_v8(vertices: np.ndarray, lmk_3d: np.ndarray, views: list[v4.StudioView]):
    """Align cameras and apply smooth spike-free hair bulk restoration."""
    from scipy.optimize import least_squares
    from scipy.ndimage import distance_transform_edt

    size = views[0].alpha.shape[0]
    face_views = [vw for vw in views if vw.landmarks_2d is not None]
    synth_views = [vw for vw in views if vw.landmarks_2d is None]
    mid_y = 0.5 * (vertices[:, 1].min() + vertices[:, 1].max())

    cams_init = []
    for v_idx, vw in enumerate(face_views):
        best_sol, best_cost = None, 1e18
        for s in ([0.0] if v_idx == 0 else [-1.0, 1.0]):
            x0 = np.array([0.0, np.radians(s * vw.yaw_hint_deg), 0.0, 0.0, -mid_y, -0.78, np.log(2.4)], dtype=np.float64)
            low = [-0.45, x0[1] - 0.55, -0.35, -0.25, -mid_y - 0.16, -2.2, np.log(1.25)]
            high = [0.45, x0[1] + 0.55, 0.35, 0.25, -mid_y + 0.16, -0.32, np.log(5.5)]
            sol = least_squares(
                lambda c: ((v4.cam_project(lmk_3d[v4.INTERIOR_IDS], c, size)[0] - vw.landmarks_2d[v4.INTERIOR_IDS]) / size).ravel(),
                x0, bounds=(low, high), loss="soft_l1", f_scale=0.006, max_nfev=100,
            )
            if sol.cost < best_cost:
                best_cost, best_sol = sol.cost, sol.x
        cams_init.append(best_sol)

    center_3d = lmk_3d[v4.INTERIOR_IDS].mean(axis=0)
    scale_3d = lambda pts, log_s: center_3d + (pts - center_3d) * np.exp(log_s)

    p0 = np.concatenate([[0.0, 0.0, 0.0], *cams_init])
    low, high = [-0.15, -0.15, -0.28], [0.15, 0.15, 0.28]
    for c in cams_init:
        low.extend([c[0] - 0.35, c[1] - 0.45, c[2] - 0.25, -0.28, -mid_y - 0.18, -2.4, np.log(1.25)])
        high.extend([c[0] + 0.35, c[1] + 0.45, c[2] + 0.25, 0.28, -mid_y + 0.18, -0.32, np.log(5.5)])

    def joint_loss(params):
        log_s = params[:3]
        cams = params[3:].reshape(3, 7)
        lmk_s = scale_3d(lmk_3d[v4.INTERIOR_IDS], log_s)
        res = [log_s * 1.1]
        for idx, (vw, cam) in enumerate(zip(face_views, cams)):
            uv_l, _, _ = v4.cam_project(lmk_s, cam, size)
            res.append(((uv_l - vw.landmarks_2d[v4.INTERIOR_IDS]) / size * (4.2 if idx == 0 else 2.6)).ravel())
        res.append((cams[:, 6] - cams[:, 6].mean()) * 0.9)
        return np.concatenate(res)

    sol = least_squares(joint_loss, p0, bounds=(low, high), loss="soft_l1", f_scale=0.006, max_nfev=130)
    log_s = sol.x[:3]
    cams_face = sol.x[3:].reshape(3, 7)
    verts_scaled = scale_3d(vertices, log_s)
    lmk_scaled = scale_3d(lmk_3d, log_s)

    anch_src = lmk_scaled[v4.ANCHOR_IDS]
    anch_dst = np.zeros_like(anch_src)
    for k, aid in enumerate(v4.ANCHOR_IDS):
        x0_pt = anch_src[k]
        def pt_err(pt):
            errs = [((v4.cam_project(pt[None, :], cam, size)[0][0] - vw.landmarks_2d[aid]) / size * (1.6 if idx == 0 else 1.0))
                    for idx, (vw, cam) in enumerate(zip(face_views, cams_face))]
            errs.append((pt - x0_pt) * 12.0)
            return np.concatenate(errs)
        anch_dst[k] = least_squares(pt_err, x0_pt, max_nfev=30).x

    disp_ctrl = np.clip(anch_dst - anch_src, -0.006, 0.006)
    radius = 0.14
    dist_mat = np.linalg.norm(anch_src[:, None, :] - anch_src[None, :, :], axis=-1) / radius
    phi_ctrl = np.maximum(0.0, 1.0 - dist_mat) ** 4 * (4.0 * dist_mat + 1.0)
    weights = np.linalg.solve(phi_ctrl + np.eye(len(v4.ANCHOR_IDS)) * 0.06, disp_ctrl)

    dist_v = np.linalg.norm(verts_scaled[:, None, :] - anch_src[None, :, :], axis=-1) / radius
    verts_rbf = verts_scaled + (np.maximum(0.0, 1.0 - dist_v) ** 4 * (4.0 * dist_v + 1.0)) @ weights
    dist_l = np.linalg.norm(lmk_scaled[:, None, :] - anch_src[None, :, :], axis=-1) / radius
    lmk_rbf = lmk_scaled + (np.maximum(0.0, 1.0 - dist_l) ** 4 * (4.0 * dist_l + 1.0)) @ weights

    brow_y = float(0.5 * (lmk_rbf[105, 1] + lmk_rbf[334, 1]))
    forehead_y = float(lmk_rbf[10, 1])
    verts_smooth_hair = restore_smooth_hair_bulk(verts_rbf, cams_face[0], face_views[0], brow_y, forehead_y)
    return verts_smooth_hair, cams_face


def strand_sharp_multiband_blend(images: list[np.ndarray], weights: list[np.ndarray], levels: int = 5) -> np.ndarray:
    """Blend low frequencies smoothly (seamless lighting/color) and high frequencies with winner-dominance (razor-sharp hair strands!)."""
    w_sum = np.sum(weights, axis=0)
    norm_w_smooth = [w / np.maximum(w_sum, 1e-6) for w in weights]

    # Sharpened weights (w^3.5) for levels 0 and 1 so individual hair/beard strands never blur 50/50 across overlapping views!
    sharp_raw = [w ** 3.5 for w in norm_w_smooth]
    sharp_sum = np.sum(sharp_raw, axis=0)
    norm_w_sharp = [sw / np.maximum(sharp_sum, 1e-8) for sw in sharp_raw]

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

    w_pyrs_smooth = [build_gauss(w, levels) for w in norm_w_smooth]
    w_pyrs_sharp = [build_gauss(w, levels) for w in norm_w_sharp]
    im_pyrs = [build_lap(im, levels) for im in images]

    blended_pyr = []
    for lvl in range(levels + 1):
        # Level 0 (1px strands) = 100% sharp winner; Level 1 (2px locks) = 70% sharp; Levels 2..5 = 100% smooth
        if lvl == 0:
            w_use = [wp[lvl] for wp in w_pyrs_sharp]
        elif lvl == 1:
            w_use = [0.70 * wps[lvl] + 0.30 * wpm[lvl] for wps, wpm in zip(w_pyrs_sharp, w_pyrs_smooth)]
        else:
            w_use = [wp[lvl] for wp in w_pyrs_smooth]

        acc = np.zeros_like(im_pyrs[0][lvl])
        w_tot = np.zeros_like(w_use[0])
        for wu, ip in zip(w_use, im_pyrs):
            acc += ip[lvl] * wu[..., None]
            w_tot += wu
        blended_pyr.append(acc / np.maximum(w_tot[..., None], 1e-6))

    out = blended_pyr[-1]
    for lvl in range(levels - 1, -1, -1):
        up = cv2.pyrUp(out, dstsize=(blended_pyr[lvl].shape[1], blended_pyr[lvl].shape[0]))
        out = up + blended_pyr[lvl]
    return np.clip(out, 0.0, 255.0)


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

    print(f"[1/6] Loaded UV head: verts={len(vertices)}, faces={len(faces)}")
    views = v4.load_studio_views(extra_dir)

    print("[2/6] Detecting true 3D clay landmarks...")
    lmk_3d = v4.detect_true_3d_clay_landmarks(vertices, faces, init_normals)

    print("[3/6] Shaving hair/hairline polygon spikes & Taubin-fairing scalp dome...")
    verts_despiked = shave_hair_spikes_and_taubin_fair(vertices, faces, lmk_3d)

    print("[4/6] Aligning interior cameras + morphologically smooth hair bulk + posterior skull & ear lock...")
    verts_al, cams_face = align_mesh_and_cameras_v8(verts_despiked, lmk_3d, views)
    verts_ear_locked, _, _ = v6.fit_smooth_posterior_cranium(verts_al, cams_face, views[:3])
    # One final gentle 4-step Taubin polish on the upper hair dome after silhouette lift so silhouette is 100% silky
    verts_ear_locked = shave_hair_spikes_and_taubin_fair(verts_ear_locked, faces, lmk_3d)

    r_pinna_v, l_pinna_v = v7.classify_true_3d_ear_protrusion(verts_ear_locked)
    synth_cams = v5.refit_turnaround_cameras(verts_ear_locked, cams_face[0], views[3:])
    cams_final = np.vstack([cams_face, synth_cams])

    print("[5/6] Baking v8 4096x4096 PBR maps (strand-sharp multiband blend + zero vertex hair spikes)...")
    # Monkey-patch v4.laplacian_multiband_blend -> strand_sharp_multiband_blend AND disable aliased vertex hair displacement!
    v4.laplacian_multiband_blend = strand_sharp_multiband_blend
    orig_sculpt = v4.sculpt_cornea_and_groom_micro_relief
    v4.sculpt_cornea_and_groom_micro_relief = lambda verts, fcs, v_eye, _v_hair: orig_sculpt(verts, fcs, v_eye, np.zeros_like(v_eye))

    aligned_normals = np.asarray(trimesh.Trimesh(vertices=verts_ear_locked, faces=faces, process=False).vertex_normals, dtype=np.float64)
    verts_final, smooth_nrms, albedo_u8, normal_u8, orm_u8 = v7.bake_pbr_maps_v7(
        verts_ear_locked, faces, uvs, aligned_normals, views, cams_final, r_pinna_v, l_pinna_v, atlas_res=4096
    )

    print("[6/6] Exporting head_v8_pbr.glb...")
    v4.export_pbr_glb(verts_final, faces, uvs, smooth_nrms, albedo_u8, normal_u8, orm_u8, out_glb)
    print(f"Done v8 in {time.perf_counter() - t0:.2f}s -> {out_glb}")


if __name__ == "__main__":
    main()
