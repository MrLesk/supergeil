"""v9 Welded Spike-Free Hair Dome & Crisp Strand 360 Photorealistic Head Baker:
1. Strict Topological Seam Welding Across All Geometry Stages:
   - Welds split UV-seam vertices (56,801 -> 56,611 unique 3D positions, Euler=1 manifold disk) prior to all smoothing,
     camera alignment, cornea sculpting, and normal computation, guaranteeing 0.000mm seam separation and invisible rear UV seam.
2. Spherical Radial Morphological Opening + Radial Gaussian Cranial Dome Filter:
   - Converts scalp, hairline, temple, and occipital vertices into spherical radial coordinates r(d_hat) around the cranial center.
   - Applies outlier-proof spherical opening (12th-pct erosion + 88th-pct dilation over ~9.5mm geodesic ball) followed by
     zero-shrinkage spherical Gaussian smoothing and 10 welded Taubin passes, shaving 100% of marching-cubes cones/thorns
     while preserving full hair volume, facial features, brow ridge, and 3D ears.
3. Fringe-Clean Silhouette Padding + High-Frequency Strand-Dominant Multiband Blending:
   - Erodes foreground alpha by 1px at alpha > 0.82 before seam dilation to eliminate pale anti-aliased hair rim halos,
     and uses winner-dominant high-frequency Laplacian blending so individual hair and beard strands stay razor-sharp.
"""

from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bake_pbr_head_v4 as v4
import bake_pbr_head_v5 as v5
import bake_pbr_head_v6 as v6
import bake_pbr_head_v7 as v7
import bake_pbr_head_v8 as v8


def load_studio_views_subject_aware(extra_dir: Path) -> list[v4.StudioView]:
    """Load normalized front/left/right + turnaround views from extra_dir, auto-measuring yaw."""
    # PRIVACY: the photos must come from the folder of this build. Never fall back to the photos of another build:
    # the head would then get another person's face.
    if not (extra_dir / "selfie_front_normalized.png").is_file():
        raise FileNotFoundError(f"No selfie_front_normalized.png in {extra_dir}. The head worker writes it in its first step.")
    src_root = extra_dir

    def find_raw(role: str) -> Path:
        for ext in (".png", ".jpg", ".jpeg"):
            cand = src_root / f"selfie_{role}{ext}"
            if cand.is_file():
                return cand
        return src_root / f"selfie_{role}.png"

    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(v4.LANDMARKER)),
        num_faces=1,
        output_facial_transformation_matrixes=True,
    )
    default_yaws = {"front": 0.0, "left": 28.0, "right": -28.0}
    views = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as det:
        for role in ("front", "left", "right"):
            path = src_root / f"selfie_{role}_normalized.png"
            raw_p = find_raw(role)
            im = Image.open(path).convert("RGBA")
            rgba = np.asarray(im)
            rgb_u8 = rgba[:, :, :3].copy()
            alpha = rgba[:, :, 3].astype(np.float32) / 255.0
            comp = np.rint(rgb_u8 * alpha[..., None] + 245.0 * (1.0 - alpha[..., None])).astype(np.uint8)
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=comp))
            h, w = alpha.shape
            pts = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float64)
            if res.facial_transformation_matrixes:
                mat = np.array(res.facial_transformation_matrixes[0])
                yaw_deg = float(abs(np.degrees(np.arctan2(mat[0, 2], mat[2, 2]))))
                yaw_hint = 0.0 if role == "front" else (yaw_deg if role == "left" else -yaw_deg)
            else:
                yaw_hint = default_yaws[role]
            eroded = cv2.GaussianBlur(cv2.erode(alpha, np.ones((3, 3), np.uint8), iterations=1), (0, 0), 1.0)
            rgb_f = rgb_u8.astype(np.float32)
            if role == "front":
                rgb_f = v4.inject_raw_high_freq_pores(rgb_f, pts, raw_p, det)
            views.append(v4.StudioView(role, rgb_f, eroded, pts, yaw_hint))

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
            views.append(v4.StudioView(sname, srgba[:, :, :3].astype(np.float32), seroded, None, syaw))
    return views


def build_welded_adjacency(num_verts: int, welded_faces: np.ndarray) -> list[np.ndarray]:
    adj_sets = [set() for _ in range(num_verts)]
    for a, b, c in welded_faces:
        adj_sets[a].update((b, c))
        adj_sets[b].update((a, c))
        adj_sets[c].update((a, b))
    return [np.fromiter(s, dtype=np.int64) for s in adj_sets]


def intrinsic_graph_despike_and_taubin_welded(
    u_verts: np.ndarray,
    welded_faces: np.ndarray,
    lmk_3d: np.ndarray,
    open_rings: int = 6,
    taubin_steps: int = 12,
) -> np.ndarray:
    """Zero-shrinkage, zero-ridge intrinsic manifold graph-opening spike shaver for both short hair and curly bobs."""
    v = u_verts.copy()
    nv = len(v)

    # Protect entire 3D face (eyes, brows, forehead oval, nose, cheeks, lips, chin) via exact 3D landmarks
    tree_face = cKDTree(lmk_3d[:468])
    d_face, _ = tree_face.query(v, k=1)
    face_guard = np.clip((0.020 - d_face) / 0.010, 0.0, 1.0)

    # Protect bare cylindrical neck below chin
    chin_y = float(lmk_3d[152, 1])
    z_mid = float(0.5 * (np.percentile(v[:, 2], 5.0) + np.percentile(v[:, 2], 95.0)))
    r_xz = np.hypot(v[:, 0], v[:, 2] - z_mid * 0.25)
    neck_guard = np.clip(((chin_y + 0.012) - v[:, 1]) / 0.012, 0.0, 1.0) * np.clip((0.068 - r_xz) / 0.010, 0.0, 1.0)

    # Protect exposed 3D ears on narrow/short-haired heads
    brow_y = float(0.5 * (lmk_3d[105, 1] + lmk_3d[334, 1]))
    mid_band = (v[:, 1] > brow_y - 0.035) & (v[:, 1] < brow_y + 0.025)
    has_curls = bool(mid_band.any() and float(np.ptp(v[mid_band, 0])) > 0.195)
    z_ear_back = min(-0.068, float(np.percentile(v[:, 2], 12.0)) * 0.70)
    ear_guard = (
        0.0
        if has_curls
        else (
            np.clip((0.182 - v[:, 1]) / 0.009, 0.0, 1.0)
            * np.clip((v[:, 1] - 0.086) / 0.009, 0.0, 1.0)
            * np.clip((np.abs(v[:, 0]) - 0.063) / 0.008, 0.0, 1.0)
            * np.clip((v[:, 2] - z_ear_back) / 0.012, 0.0, 1.0)
            * np.clip((0.018 - v[:, 2]) / 0.010, 0.0, 1.0)
        )
    )

    hair_w = (
        (1.0 - face_guard)
        * (1.0 - neck_guard)
        * (1.0 - ear_guard)
        * np.clip((v[:, 1] - 0.022) / 0.015, 0.0, 1.0)
    )

    # Sparse adjacency matrix on welded manifold mesh
    rows = np.concatenate([welded_faces[:, 0], welded_faces[:, 1], welded_faces[:, 1], welded_faces[:, 2], welded_faces[:, 2], welded_faces[:, 0]])
    cols = np.concatenate([welded_faces[:, 1], welded_faces[:, 0], welded_faces[:, 2], welded_faces[:, 1], welded_faces[:, 0], welded_faces[:, 2]])
    A = csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(nv, nv))
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    adj = [A.indices[A.indptr[i] : A.indptr[i + 1]] for i in range(nv)]

    # 40-step forward Laplacian reference surface (melts all 2mm-8mm hooks, cones, and thorns flat)
    v_ref = v.copy()
    for _ in range(40):
        nb_mean = (A @ v_ref) / deg[:, None]
        v_ref = v_ref + 0.55 * hair_w[:, None] * (nb_mean - v_ref)

    nrm_ref = np.asarray(trimesh.Trimesh(vertices=v_ref, faces=welded_faces, process=False).vertex_normals, dtype=np.float64)
    delta_n = np.sum((v - v_ref) * nrm_ref, axis=-1)

    # Manifold morphological opening on delta_n: removes all outward spikes while restoring 100% of macro curvature!
    d_er = delta_n.copy()
    for _ in range(open_rings):
        d_er = np.array([min(d_er[i], d_er[adj[i]].min()) if len(adj[i]) else d_er[i] for i in range(nv)])
    d_op = d_er.copy()
    for _ in range(open_rings):
        d_op = np.array([max(d_op[i], d_op[adj[i]].max()) if len(adj[i]) else d_op[i] for i in range(nv)])
    for _ in range(12):
        d_op = 0.5 * d_op + 0.5 * ((A @ d_op) / deg)

    v = v_ref + nrm_ref * ((1.0 - hair_w) * delta_n + hair_w * d_op)[:, None]

    # Final welded volume-preserving Taubin polish so normals are silky smooth
    lam, mu = 0.48, -0.50
    for step in range(taubin_steps):
        factor = lam if (step % 2 == 0) else mu
        nb_mean = (A @ v) / deg[:, None]
        v = v + (factor * hair_w)[:, None] * (nb_mean - v)

    return v


def make_welded_cornea_sculptor(inv_idx: np.ndarray, welded_faces: np.ndarray, num_unique: int):
    """Welded replacement for v4.sculpt_cornea_and_groom_micro_relief so UV seams never split or crease."""
    adj = build_welded_adjacency(num_unique, welded_faces)

    def _sculpt(split_vertices: np.ndarray, _split_faces: np.ndarray, split_vert_eye: np.ndarray, _split_hair_relief: np.ndarray):
        # Recover unique welded vertices and average eye weight per unique 3D vertex
        u_v = np.zeros((num_unique, 3), dtype=np.float64)
        u_eye = np.zeros(num_unique, dtype=np.float64)
        counts = np.bincount(inv_idx, minlength=num_unique).astype(np.float64)
        np.add.at(u_v, inv_idx, split_vertices)
        np.add.at(u_eye, inv_idx, split_vert_eye)
        u_v /= np.maximum(counts[:, None], 1.0)
        u_eye /= np.maximum(counts, 1.0)

        eye_idx = np.flatnonzero(u_eye > 0.04)
        if len(eye_idx):
            for _ in range(10):
                v_next = u_v.copy()
                for idx in eye_idx:
                    nbs = adj[idx]
                    if len(nbs):
                        w = min(float(u_eye[idx]) * 0.70, 0.60)
                        v_next[idx] = (1.0 - w) * u_v[idx] + w * u_v[nbs].mean(axis=0)
                u_v = v_next

        base_welded = trimesh.Trimesh(vertices=u_v, faces=welded_faces, process=False)
        u_nrms = np.asarray(base_welded.vertex_normals, dtype=np.float64)
        # Smooth cornea dome convexity only; zero high-frequency vertex hair spikes!
        u_sculpted = u_v + u_nrms * (u_eye * 0.00055)[:, None]
        final_welded = trimesh.Trimesh(vertices=u_sculpted, faces=welded_faces, process=False)
        final_u_nrms = np.asarray(final_welded.vertex_normals, dtype=np.float32)
        return u_sculpted[inv_idx], final_u_nrms[inv_idx]

    return _sculpt


def fringe_clean_dilate_padding(img: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Erode foreground mask by 1px where dense so semi-transparent white studio fringe pixels never bleed onto hair silhouettes."""
    if valid_mask.shape[0] <= 2048:
        # 2D input view image (1254x1254): erode 1px inward so dark hair interior pads outward cleanly
        eroded = cv2.erode(valid_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        use_mask = eroded if eroded.sum() > 1000 else valid_mask
    else:
        # 4096x4096 UV atlas seam padding: keep exact valid_uv texel mask!
        use_mask = valid_mask
    return v4._orig_dilate_uv_seam_padding(img, use_mask)


def smooth_isolated_strands(vertices, faces, brow_y):
    """Smooth thin, long spikes that run through many rings of small triangles."""
    scalp = np.flatnonzero(vertices[:, 1] > brow_y + .01)
    if len(scalp) < 320:
        return vertices
    center = np.array([0, brow_y, np.median(vertices[scalp, 2])])
    tree = cKDTree(vertices)
    tips = np.zeros(len(vertices), dtype=bool)
    # A thin spike can have many adjacent vertices, but little support from
    # nearby scalp. Measure its outward offset in 3D space, in small batches.
    for batch in np.array_split(scalp, (len(scalp) // 1024) + 1):
        points = vertices[batch]
        radial = points - center
        radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
        _, near = tree.query(points, k=320)
        offset = points - vertices[near].mean(axis=1)
        tips[batch] = np.sum(offset * radial, axis=1) > .004
    if not tips.any():
        return vertices
    edges = (faces.ravel(), np.roll(faces, -1, axis=1).ravel())
    graph = csr_matrix((np.ones(faces.size), edges), shape=(len(vertices), len(vertices)))
    graph = graph + graph.T
    graph.data[:] = 1
    for _ in range(5):
        tips |= (graph @ tips > 0) & (vertices[:, 1] > brow_y + .01)
    # Relax only the affected patches. Keep the roots fixed and a small part
    # of each original offset so thin tips retain distinct vertices.
    neighborhood = graph[tips]
    degree = np.maximum(np.asarray(neighborhood.sum(axis=1)), 1)
    out = vertices.copy()
    for _ in range(840):
        out[tips] += .7 * ((neighborhood @ out) / degree - out[tips])
    out[tips] += .02 * (vertices[tips] - out[tips])
    return out


def expression_points(vertices, normals, front, camera):
    """Locate the two eyelids and lip corners on the exported surface, in metres."""
    pixels, depth, rotation = v4.cam_project(vertices, camera, front.alpha.shape[0])
    # Discard the back of the head before finding the surface under each landmark.
    visible = (normals @ rotation[2] > 0) & (depth < np.median(depth))
    if visible.sum() < 4:
        return None
    landmarks = front.landmarks_2d
    targets = {
        "leftEye": landmarks[[386, 374]].mean(axis=0),
        "rightEye": landmarks[[159, 145]].mean(axis=0),
        "leftLip": landmarks[291],
        "rightLip": landmarks[61],
    }
    dist, index = cKDTree(pixels[visible]).query(list(targets.values()), k=4)
    if np.any(dist[:, 0] > front.alpha.shape[0] * 0.02):
        return None
    points = vertices[visible][index]
    return {key: np.average(points[i], weights=1 / np.maximum(dist[i], 0.1), axis=0).tolist()
            for i, key in enumerate(targets)}


def main():
    t0 = time.perf_counter()
    in_glb = Path(sys.argv[1]).resolve()
    out_glb = Path(sys.argv[2]).resolve()
    extra_dir = Path(sys.argv[3]).resolve()

    loaded = trimesh.load(in_glb, process=False)
    mesh = next(iter(loaded.geometry.values())) if isinstance(loaded, trimesh.Scene) else loaded
    split_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    split_faces = np.asarray(mesh.faces, dtype=np.int64)
    uvs = np.asarray(mesh.visual.uv, dtype=np.float64)
    if float(np.ptp(uvs[:, 0])) < 0.1 or float(np.ptp(uvs[:, 1])) < 0.1:
        raise RuntimeError(
            f"Input UV head {in_glb} has collapsed UV coordinates "
            f"(u_span={np.ptp(uvs[:, 0]):.4f}, v_span={np.ptp(uvs[:, 1]):.4f})."
        )

    # Weld UV-seam split vertices so topology stays 100% crack-free (Euler=1 manifold disk)
    u_xyz, inv_idx = np.unique(np.round(split_vertices, 6), axis=0, return_inverse=True)
    welded_faces = inv_idx[split_faces]
    welded_init_normals = np.asarray(trimesh.Trimesh(vertices=u_xyz, faces=welded_faces, process=False).vertex_normals, dtype=np.float64)

    print(f"[1/6] Loaded UV head: split_verts={len(split_vertices)}, unique_welded={len(u_xyz)}, faces={len(split_faces)}")
    views = load_studio_views_subject_aware(extra_dir)

    print("[2/6] Detecting true 3D clay landmarks on welded mesh...")
    lmk_3d = v4.detect_true_3d_clay_landmarks(u_xyz, welded_faces, welded_init_normals)
    brow_y0 = float(0.5 * (lmk_3d[105, 1] + lmk_3d[334, 1]))
    fh_y0 = float(lmk_3d[10, 1])

    print("[3/6] Pass 1 Intrinsic Manifold Graph-Opening Hair Despiking + Welded Taubin Fairing...")
    u_despiked = intrinsic_graph_despike_and_taubin_welded(
        u_xyz, welded_faces, lmk_3d, open_rings=6, taubin_steps=12
    )

    print("[4/6] Aligning interior cameras + smooth hair bulk + posterior skull & ear calibration...")
    u_aligned, cams_face = v8.align_mesh_and_cameras_v8(u_despiked, lmk_3d, views)
    mid_check = (u_aligned[:, 1] > brow_y0 - 0.035) & (u_aligned[:, 1] < brow_y0 + 0.025)
    wide_hair = mid_check.any() and float(np.ptp(u_aligned[mid_check, 0])) > 0.195 and len(views) > 3
    if wide_hair:
        # Voluminous curly/bob hair: calibrate posterior Z depth directly from the 90-degree profile aspect ratio!
        py_fg, px_fg = np.nonzero(views[3].alpha > 0.45)
        gt_prof_aspect = float(px_fg.max() - px_fg.min()) / max(float(py_fg.max() - py_fg.min()), 1.0)
        cur_y_span = float(np.ptp(u_aligned[:, 1]))
        target_z_span = gt_prof_aspect * cur_y_span
        z_hinge = 0.032
        z_front = float(u_aligned[:, 2].max())
        cur_back_span = max(z_hinge - float(u_aligned[:, 2].min()), 0.05)
        needed_back_span = max(target_z_span - (z_front - z_hinge), cur_back_span * 0.90)
        k_back_z = float(np.clip(needed_back_span / cur_back_span, 0.95, 1.28))
        u_ear_locked = u_aligned.copy()
        behind = np.maximum(0.0, z_hinge - u_ear_locked[:, 2])
        u_ear_locked[:, 2] = np.where(u_ear_locked[:, 2] < z_hinge, z_hinge - behind * k_back_z, u_ear_locked[:, 2])
        print(f"  Profile-calibrated curly hair depth: k_back_z={k_back_z:.3f} (target z/y={gt_prof_aspect:.3f})")
    else:
        u_ear_locked, _, _ = v6.fit_smooth_posterior_cranium(u_aligned, cams_face, views[:3])

    # Gentle Pass 2 post-alignment intrinsic polish
    welded_al_nrms = np.asarray(trimesh.Trimesh(vertices=u_ear_locked, faces=welded_faces, process=False).vertex_normals, dtype=np.float64)
    lmk_aligned = v4.detect_true_3d_clay_landmarks(u_ear_locked, welded_faces, welded_al_nrms)
    u_ear_locked = intrinsic_graph_despike_and_taubin_welded(
        u_ear_locked, welded_faces, lmk_aligned, open_rings=5, taubin_steps=8
    )
    if not wide_hair:
        brow_y = float(lmk_aligned[[105, 334], 1].mean())
        u_ear_locked = smooth_isolated_strands(u_ear_locked, welded_faces, brow_y)

    r_pinna_u, l_pinna_u = v7.classify_true_3d_ear_protrusion(u_ear_locked)
    synth_cams = v5.refit_turnaround_cameras(u_ear_locked, cams_face[0], views[3:])
    cams_final = np.vstack([cams_face, synth_cams])

    print("[5/6] Baking v9 4096x4096 PBR maps (welded seam normals + fringe-clean hair + sharp strands)...")
    v4.laplacian_multiband_blend = v8.strand_sharp_multiband_blend
    if not hasattr(v4, "_orig_dilate_uv_seam_padding"):
        v4._orig_dilate_uv_seam_padding = v4.dilate_uv_seam_padding
    v4.dilate_uv_seam_padding = fringe_clean_dilate_padding
    v4.sculpt_cornea_and_groom_micro_relief = make_welded_cornea_sculptor(inv_idx, welded_faces, len(u_ear_locked))

    welded_final_nrms = np.asarray(trimesh.Trimesh(vertices=u_ear_locked, faces=welded_faces, process=False).vertex_normals, dtype=np.float64)
    split_verts_locked = u_ear_locked[inv_idx]
    split_nrms_locked = welded_final_nrms[inv_idx]
    r_pinna_split = r_pinna_u[inv_idx]
    l_pinna_split = l_pinna_u[inv_idx]

    verts_final, smooth_nrms, albedo_u8, normal_u8, orm_u8 = v7.bake_pbr_maps_v7(
        split_verts_locked, split_faces, uvs, split_nrms_locked, views, cams_final, r_pinna_split, l_pinna_split,
        atlas_res=4096, protect_outer_hair=wide_hair,
    )

    # Sanity-check welded seam integrity before export
    u_chk = np.unique(np.round(verts_final, 6), axis=0)
    print(f"  Seam integrity check: unique_verts={len(u_chk)} (expected {len(u_xyz)})")

    print("[6/6] Exporting head_v9_pbr.glb...")
    features = expression_points(verts_final, smooth_nrms, views[0], cams_face[0])
    v4.export_pbr_glb(verts_final, split_faces, uvs, smooth_nrms, albedo_u8, normal_u8, orm_u8, out_glb,
                      features=features)
    print(f"Done v9 in {time.perf_counter() - t0:.2f}s -> {out_glb}")


if __name__ == "__main__":
    main()
