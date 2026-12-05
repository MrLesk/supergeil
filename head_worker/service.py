"""Warm local Python v9 3D Head Worker Service (called by the Node.js backend on 127.0.0.1:7788).

Setup, what is sent to OpenAI, and the values that must stay equal with the server: see README.md in this folder.

Responsibilities:
1. Accepts 1 to 3 raw user face photos (front, left, right) staged by the Node server.
2. Runs parallel studio normalization (plus synthesis of any missing 30-deg angle) via OpenAI gpt-image-2.6-sunburst.
3. Overlaps parallel 360 turnaround synthesis (+-90 deg profiles + 180 deg back) with local M5 MPS Hunyuan3D-2mini-Turbo
   (kept warm in memory across requests!) and headless Blender 5.3 genus-0 UV unwrapping.
4. Runs the v9 intrinsic manifold hair-despiked 4K PBR bake, extracts the lit delit neck skin hex color for seamless
   mannequin skin matching, and reports real-time step progress to the Node server.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import types

from flask import Flask, jsonify, request
from openai import OpenAI
import numpy as np
from PIL import Image, ImageOps
import torch
import trimesh

# Stub optional pymeshlab before importing Hunyuan3D shapegen
if "pymeshlab" not in sys.modules:
    stub = types.ModuleType("pymeshlab")
    stub.MeshSet = object
    sys.modules["pymeshlab"] = stub

# The repo root: the folder above head_worker/. Found from this file's own place, so it works in every checkout.
ROOT = Path(__file__).resolve().parents[1]
LAB_DIR = ROOT / "experiments" / "head_lab"
sys.path.insert(0, str(ROOT / "models" / "src" / "Hunyuan3D-2-main"))
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
from garment_pipeline import generate_3d_garment_glb

app = Flask(__name__)

GPU_LOCK = threading.Lock()
HY3D_PIPE = None
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


UNIVERSAL_STUDIO_STYLE = (
    "Photorealistic 85mm studio headshot cutout for a 3D avatar head asset of this exact same person, "
    "preserving 100% of their exact facial identity, bone structure, nose, lips, eyebrows, eye color, "
    "facial hair if present, natural skin pores, moles or freckles, and exact hair color, texture, and part. "
    "Apply flat, even, shadowless 5500K neutral white diffused studio lighting (neutralizing indoor color casts, "
    "overhead highlights, and directional shadows). "
    "Output an isolated head-and-neck-only cutout cropped cleanly at the base of the neck above the collarbone "
    "(head, hair, and cylindrical neck stem only; no shoulders, torso, or room background in the frame). "
    "Completely remove all earrings, hoop earrings, studs, necklaces, glasses, and clothing collars so the ears, "
    "hair, and neck have zero accessories or hollow loops. "
    "If the hair is medium or long, keep the natural hair framing the head and cheeks, neatly gathered and ending cleanly "
    "around jawline level so the clean cylindrical neck stem extends clearly below to a horizontal neck-base cut "
    "on a 100% transparent background."
)


def load_openai_key() -> str:
    env_path = ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() in ("OPENAI_KEY", "OPENAI_API_KEY"):
                    return v.strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_KEY not found in .env")


def get_warm_hy3d_pipeline():
    global HY3D_PIPE
    if HY3D_PIPE is None:
        t0 = time.perf_counter()
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            str(ROOT / "models" / "Hunyuan3D-2mini"),
            subfolder="hunyuan3d-dit-v2-mini-turbo",
            use_safetensors=True,
            device="mps",
            dtype=torch.float16,
        )
        pipe.enable_flashvdm(mc_algo="mc")
        HY3D_PIPE = pipe
        print(f"[head_worker] Warmed Hunyuan3D-2mini-Turbo on MPS in {time.perf_counter() - t0:.2f}s", flush=True)
    return HY3D_PIPE


def set_job_state(job_id: str, **updates):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(updates)
            JOBS[job_id]["updatedAt"] = time.time()


def sample_delit_neck_hex(glb_path: Path) -> str:
    """Sample true illuminated cheek & forehead skin RGB (avoiding beard stubble, eyebrows, eyes, and jaw shadow)."""
    loaded = trimesh.load(glb_path, process=False)
    mesh = next(iter(loaded.geometry.values())) if isinstance(loaded, trimesh.Scene) else loaded
    v = np.asarray(mesh.vertices)
    uv = np.asarray(mesh.visual.uv)
    tex = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))
    h, w = tex.shape[:2]
    px = np.clip((uv[:, 0] * (w - 1)).astype(int), 0, w - 1)
    py = np.clip(((1.0 - uv[:, 1]) * (h - 1)).astype(int), 0, h - 1)
    v_rgb = tex[py, px]

    min_y = float(v[:, 1].min())
    span_y = max(float(np.ptp(v[:, 1])), 0.1)
    max_z = float(v[:, 2].max())
    # Sample upper malar cheeks + central forehead (pure beard-free, shadow-free facial skin!)
    cheeks = (
        (v[:, 1] > (min_y + 0.36 * span_y))
        & (v[:, 1] < (min_y + 0.52 * span_y))
        & (np.abs(v[:, 0]) > 0.022)
        & (np.abs(v[:, 0]) < 0.056)
        & (v[:, 2] > (max_z - 0.055))
    )
    forehead = (
        (v[:, 1] > (min_y + 0.64 * span_y))
        & (v[:, 1] < (min_y + 0.76 * span_y))
        & (np.abs(v[:, 0]) < 0.042)
        & (v[:, 2] > (max_z - 0.048))
    )
    skin_mask = cheeks | forehead
    if skin_mask.sum() < 25:
        skin_mask = (v[:, 1] > (min_y + 0.35 * span_y)) & (v[:, 2] > (max_z - 0.055))
    # 82nd percentile of forehead + cheeks, compensated for body vertex AO (0.94) & slight body desaturation
    rgb_pct = np.percentile(v_rgb[skin_mask], 82.0, axis=0)
    mean_c = float(np.mean(rgb_pct))
    adj = [
        (rgb_pct[0] * 0.90 + mean_c * 0.10) / 0.94,
        (rgb_pct[1] * 0.92 + mean_c * 0.08) / 0.94,
        (rgb_pct[2] * 0.92 + mean_c * 0.08) / 0.94,
    ]
    r, g, b = [int(np.clip(round(x), 50, 246)) for x in adj]
    return f"#{r:02x}{g:02x}{b:02x}"


def normalize_three_angles(work_dir: Path, input_faces: dict[str, str], api_key: str) -> dict:
    """Normalize provided face selfies (and synthesize any missing angle from primary photo) in parallel."""
    staged_raw: dict[str, Path] = {}
    for role in ("front", "left", "right"):
        src_str = input_faces.get(role)
        if src_str and Path(src_str).is_file():
            dst = work_dir / f"selfie_{role}.png"
            # Save lossless PNG to avoid double-JPEG compression before OpenAI normalization and pore analysis.
            ImageOps.exif_transpose(Image.open(src_str)).convert("RGB").save(dst, format="PNG")
            stale_jpg = work_dir / f"selfie_{role}.jpg"
            if stale_jpg.is_file():
                stale_jpg.unlink()
            staged_raw[role] = dst

    if not staged_raw:
        raise RuntimeError("At least one face photo is required.")

    primary_raw = staged_raw.get("front") or next(iter(staged_raw.values()))

    angle_prompts = {
        "front": f"Canonical 0-degree straight-on front view at level 0-degree eye pitch, looking directly into the camera. {UNIVERSAL_STUDIO_STYLE}",
        "left": f"Canonical 30-degree three-quarter view with head turned slightly toward the RIGHT side of the frame (showing their right cheek and right side of face) at level 0-degree eye pitch. {UNIVERSAL_STUDIO_STYLE}",
        "right": f"Canonical 30-degree three-quarter view with head turned slightly toward the LEFT side of the frame (showing their left cheek and left side of face) at level 0-degree eye pitch. {UNIVERSAL_STUDIO_STYLE}",
    }

    specs = []
    for role in ("front", "left", "right"):
        src_p = staged_raw.get(role, primary_raw)
        dst_p = work_dir / f"selfie_{role}_normalized.png"
        specs.append((role, src_p, dst_p, angle_prompts[role]))

    def run_one(spec):
        role, src_p, dst_p, prompt = spec
        client = OpenAI(api_key=api_key, timeout=120.0, max_retries=2)
        t0 = time.perf_counter()
        with src_p.open("rb") as fh:
            res = client.images.edit(
                model="gpt-image-2.6-sunburst",
                image=fh,
                prompt=prompt,
                size="1024x1024",
                quality="xhigh",
                background="transparent",
            )
        dst_p.write_bytes(base64.b64decode(res.data[0].b64_json))
        return role, round(time.perf_counter() - t0, 2)

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        per_img = dict(pool.map(run_one, specs))
    return {"wall_seconds": round(time.perf_counter() - t_start, 2), "per_image": per_img}


def generate_turnaround_three_views(work_dir: Path, api_key: str, resume: bool = False) -> dict:
    front_p = work_dir / "selfie_front_normalized.png"
    left_p = work_dir / "selfie_left_normalized.png"
    right_p = work_dir / "selfie_right_normalized.png"
    front_mtime = front_p.stat().st_mtime if front_p.is_file() else 0.0

    specs = [
        (
            "profile_left_90",
            [front_p, left_p],
            work_dir / "selfie_profile_left_90.png",
            "Generate an exact 90-degree pure side profile 3D avatar studio headshot cutout of this exact same person facing toward the RIGHT edge of the frame "
            "(showing their right profile, exact hair texture/length, right ear if uncovered, and clean cylindrical neck section below). "
            "Match the exact flat neutral 5500K studio lighting, skin tone, hair cutoff, head scale, and clean horizontal neck-base cutoff of the reference cutouts "
            "(3D mannequin head asset cutout: head, hair, and neck cylinder only, with zero earrings or jewelry, on a 100% transparent background).",
        ),
        (
            "profile_right_90",
            [front_p, right_p],
            work_dir / "selfie_profile_right_90.png",
            "Generate an exact 90-degree pure side profile 3D avatar studio headshot cutout of this exact same person facing toward the LEFT edge of the frame "
            "(showing their left profile, exact hair texture/length, left ear if uncovered, and clean cylindrical neck section below). "
            "Match the exact flat neutral 5500K studio lighting, skin tone, hair cutoff, head scale, and clean horizontal neck-base cutoff of the reference cutouts "
            "(3D mannequin head asset cutout: head, hair, and neck cylinder only, with zero earrings or jewelry, on a 100% transparent background).",
        ),
        (
            "back_180",
            [left_p, right_p],
            work_dir / "selfie_back_normalized.png",
            "Generate an exact 180-degree direct rear 3D avatar studio headshot cutout (back of the head and cylindrical neck section) of this exact same person, "
            "matching the exact hair color, texture, fade or jawline length, flat neutral 5500K studio lighting, head scale, and cylindrical neck section "
            "ending in a horizontal neck-base cut (zero earrings or jewelry) on a 100% transparent background.",
        ),
    ]

    def run_one(spec):
        name, refs, dst, prompt = spec
        if resume and dst.is_file() and dst.stat().st_size > 1024 and dst.stat().st_mtime >= front_mtime:
            return name, 0.0
        client = OpenAI(api_key=api_key, timeout=120.0, max_retries=2)
        t0 = time.perf_counter()
        dir_hint = {
            "profile_left_90": "90-degree side profile facing toward the RIGHT edge of the frame",
            "profile_right_90": "90-degree side profile facing toward the LEFT edge of the frame",
            "back_180": "180-degree rear view showing the back of the head and hair",
        }.get(name, name)
        attempts = [
            ("xhigh", prompt),
            (
                "high",
                f"3D computer graphics mannequin head texture reference, {dir_hint} "
                "of this exact same person's head and hair only on a 100% transparent background, "
                "flat 5500K studio lighting, matching reference hair texture, head scale, and skin color, zero earrings or jewelry.",
            ),
        ]
        last_exc = None
        for q, p_text in attempts:
            try:
                with refs[0].open("rb") as f1, refs[1].open("rb") as f2:
                    res = client.images.edit(
                        model="gpt-image-2.6-sunburst",
                        image=[f1, f2],
                        prompt=p_text,
                        size="1024x1024",
                        quality=q,
                        background="transparent",
                    )
                dst.write_bytes(base64.b64decode(res.data[0].b64_json))
                return name, round(time.perf_counter() - t0, 2)
            except Exception as exc:
                last_exc = exc
                print(f"[head_worker] Turnaround '{name}' attempt (quality={q}) failed: {exc}", flush=True)
        raise last_exc

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        per_view = dict(pool.map(run_one, specs))
    return {"wall_seconds": round(time.perf_counter() - t_start, 2), "per_view": per_view}


def execute_head_job(job_id: str, work_dir: Path, input_faces: dict[str, str], resume: bool = False):
    t_total0 = time.perf_counter()
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        api_key = load_openai_key()

        set_job_state(job_id, status="running", step=0, message="Normalizing studio lighting")
        norm_files = [work_dir / f"selfie_{r}_normalized.png" for r in ("front", "left", "right")]
        if resume and all(p.is_file() and p.stat().st_size > 1024 for p in norm_files):
            norm_stats = {"wall_seconds": 0.0, "per_image": {}}
        else:
            norm_stats = normalize_three_angles(work_dir, input_faces, api_key)

        set_job_state(job_id, step=1, message="Sculpting 3D head & turnaround views")

        def local_shape_and_uv():
            clean_glb = work_dir / "clean_uv_head.glb"
            if resume and clean_glb.is_file() and clean_glb.stat().st_size > 1024:
                set_job_state(job_id, step=2, message="Unwrapping genus-0 UV topology")
                return {"hy3d_seconds": 0.0, "uv_seconds": 0.0}

            raw_glb = work_dir / "raw_hy3d_head.glb"
            t_m0 = time.perf_counter()
            with GPU_LOCK:
                pipe = get_warm_hy3d_pipeline()
                front_im = Image.open(work_dir / "selfie_front_normalized.png").convert("RGBA")
                mesh = pipe(
                    image=front_im,
                    num_inference_steps=16,
                    octree_resolution=512,
                    num_chunks=20000,
                    generator=torch.Generator("cpu").manual_seed(42),
                    output_type="trimesh",
                )[0]
                mesh.export(str(raw_glb))
                torch.mps.empty_cache()
            hy3d_s = round(time.perf_counter() - t_m0, 2)

            set_job_state(job_id, step=2, message="Unwrapping genus-0 UV topology")
            t_u0 = time.perf_counter()
            uv_proc = subprocess.run(
                [
                    "/opt/homebrew/bin/blender",
                    "-b",
                    "-P",
                    str(LAB_DIR / "prepare_uv_head.py"),
                    "--",
                    str(raw_glb),
                    str(clean_glb),
                ],
                capture_output=True,
                text=True,
            )
            if uv_proc.returncode != 0:
                print(uv_proc.stdout[-2000:], flush=True)
                print(uv_proc.stderr[-2000:], file=sys.stderr, flush=True)
                uv_proc.check_returncode()
            uv_s = round(time.perf_counter() - t_u0, 2)
            return {"hy3d_seconds": hy3d_s, "uv_seconds": uv_s}

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_turn = pool.submit(generate_turnaround_three_views, work_dir, api_key, resume)
            fut_geom = pool.submit(local_shape_and_uv)
            turn_stats = fut_turn.result()
            geom_stats = fut_geom.result()

        set_job_state(job_id, step=3, message="Baking 4K skin pores & hair PBR")
        out_glb = work_dir / "head_v9_pbr.glb"
        t_b0 = time.perf_counter()
        subprocess.run(
            [
                sys.executable,
                str(LAB_DIR / "bake_pbr_head_v9.py"),
                str(work_dir / "clean_uv_head.glb"),
                str(out_glb),
                str(work_dir),
            ],
            check=True,
        )
        bake_s = round(time.perf_counter() - t_b0, 2)
        neck_hex = sample_delit_neck_hex(out_glb)
        total_s = round(time.perf_counter() - t_total0, 2)

        result = {
            "headGlbPath": str(out_glb),
            "frontCutoutPath": str(work_dir / "selfie_front_normalized.png"),
            "neckSkinHex": neck_hex,
            "timings": {
                "normalizationParallelSeconds": norm_stats["wall_seconds"],
                "turnaroundParallelSeconds": turn_stats["wall_seconds"],
                "hy3dSeconds": geom_stats["hy3d_seconds"],
                "uvUnwrapSeconds": geom_stats["uv_seconds"],
                "pbrBakeSeconds": bake_s,
                "totalSeconds": total_s,
            },
        }
        (work_dir / "avatar_meta.json").write_text(json.dumps(result, indent=2))
        set_job_state(job_id, status="ready", step=3, message="Avatar ready", result=result)
        print(f"[head_worker] Completed job {job_id} in {total_s:.2f}s (skin={neck_hex})", flush=True)
    except Exception as exc:
        traceback.print_exc()
        set_job_state(job_id, status="failed", error=str(exc), message="Avatar build failed")


def execute_garment_job(job_id: str, work_dir: Path, image_path: Path, filename_hint: str):
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        api_key = load_openai_key()
        # Step 1: the photo becomes the normalized clothing, a clean cutout (cutout.png).
        set_job_state(job_id, status="running", step=1, message="Normalizing the clothing photo")

        def report_cutout_ready():
            # Step 2: cutout.png is complete, and the 3D garment is built from it. The website does not wait for
            # the 3D garment: it shows the cutout at once and names the garment from it. The server reads
            # "cutoutReady" for that (WorkerGarmentJob in server/src/garment3dRoutes.ts).
            set_job_state(job_id, step=2, cutoutReady=True, message="Sculpting 3D PBR garment")

        meta = generate_3d_garment_glb(
            src_image_path=image_path,
            work_dir=work_dir,
            hy3d_pipe=get_warm_hy3d_pipeline,
            api_key=api_key,
            filename_hint=filename_hint,
            on_cutout_ready=report_cutout_ready,
            gpu_lock=GPU_LOCK,
        )
        set_job_state(job_id, status="ready", step=3, message="Garment ready", result=meta)
        print(f"[head_worker] Completed 3D garment {job_id} in {meta['timings']['totalSeconds']:.2f}s", flush=True)
    except Exception as exc:
        traceback.print_exc()
        set_job_state(job_id, status="failed", error=str(exc), message="Garment 3D build failed")


@app.get("/health")
def health():
    return jsonify(ok=True, modelLoaded=HY3D_PIPE is not None)


@app.post("/jobs/garment")
def create_garment_job():
    payload = request.get_json(force=True)
    job_id = str(payload["jobId"])
    work_dir = Path(payload["workDir"]).resolve()
    image_path = Path(payload["imagePath"]).resolve()
    filename_hint = str(payload.get("filename") or image_path.name)
    with JOBS_LOCK:
        JOBS[job_id] = {
            "jobId": job_id,
            "status": "queued",
            "step": 0,
            "message": "Queued for M5 GPU",
            # Turns True when cutout.png is complete: see report_cutout_ready in execute_garment_job.
            "cutoutReady": False,
            "result": None,
            "error": None,
            "createdAt": time.time(),
            "updatedAt": time.time(),
        }
    t = threading.Thread(target=execute_garment_job, args=(job_id, work_dir, image_path, filename_hint), daemon=True)
    t.start()
    return jsonify(JOBS[job_id]), 202


@app.post("/jobs/head")
def create_head_job():
    payload = request.get_json(force=True)
    job_id = str(payload["jobId"])
    work_dir = Path(payload["userDir"]).resolve()
    faces = payload.get("faces") or {}
    resume = bool(payload.get("resume", False))
    with JOBS_LOCK:
        JOBS[job_id] = {
            "jobId": job_id,
            "status": "queued",
            "step": 0,
            "message": "Queued for M5 GPU",
            "result": None,
            "error": None,
            "createdAt": time.time(),
            "updatedAt": time.time(),
        }
    t = threading.Thread(target=execute_head_job, args=(job_id, work_dir, faces, resume), daemon=True)
    t.start()
    return jsonify(JOBS[job_id]), 202


@app.get("/jobs/<job_id>")
def get_head_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return jsonify(error="Job not found"), 404
    return jsonify(job)


def _preload_bg():
    with GPU_LOCK:
        get_warm_hy3d_pipeline()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7788)
    parser.add_argument("--preload", action="store_true", help="Preload Hunyuan3D on startup")
    args = parser.parse_args()
    if args.preload:
        threading.Thread(target=_preload_bg, daemon=True).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True)
