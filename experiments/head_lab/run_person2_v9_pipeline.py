"""End-to-end v9 3D Head Generation Orchestrator (with parallel overlapped cloud turnaround + local M5 3D geometry)."""

import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
import types

from openai import OpenAI
from PIL import Image
import torch

# Stub optional pymeshlab before importing Hunyuan3D shapegen
if "pymeshlab" not in sys.modules:
    stub = types.ModuleType("pymeshlab")
    stub.MeshSet = object
    sys.modules["pymeshlab"] = stub

sys.path.insert(0, "/Users/alex/projects/supergeil/models/src/Hunyuan3D-2-main")
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline


def load_api_key(env_path: Path) -> str:
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if k.strip() == "OPENAI_KEY":
                return v.strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_KEY not found in .env")


def run_parallel_turnaround_views(subject_dir: Path, api_key: str) -> dict:
    """Generate +-90 deg side profiles and 180 deg rear headshot cutout in parallel via gpt-image-2.6-sunburst."""
    front_p = subject_dir / "selfie_front_normalized.png"
    left_p = subject_dir / "selfie_left_normalized.png"
    right_p = subject_dir / "selfie_right_normalized.png"

    specs = [
        (
            "profile_left_90",
            [front_p, left_p],
            subject_dir / "selfie_profile_left_90.png",
            "Generate an exact 90-degree pure side profile studio headshot cutout of this exact same young woman facing toward the RIGHT edge of the frame "
            "(showing her right nose/lip/chin profile, jawline-length dark brown wavy-curly hair framing the side and back of her head, and clean cylindrical bare neck stem below). "
            "Match the exact flat neutral 5500K studio lighting, skin tone, hair length, head scale, and clean horizontal neck-base cutoff of the reference cutouts "
            "(head, hair, and neck stem only on a 100% transparent background).",
        ),
        (
            "profile_right_90",
            [front_p, right_p],
            subject_dir / "selfie_profile_right_90.png",
            "Generate an exact 90-degree pure side profile studio headshot cutout of this exact same young woman facing toward the LEFT edge of the frame "
            "(showing her left nose/lip/chin profile, jawline-length dark brown wavy-curly hair framing the side and back of her head, and clean cylindrical bare neck stem below). "
            "Match the exact flat neutral 5500K studio lighting, skin tone, hair length, head scale, and clean horizontal neck-base cutoff of the reference cutouts "
            "(head, hair, and neck stem only on a 100% transparent background).",
        ),
        (
            "back_180",
            [left_p, right_p],
            subject_dir / "selfie_back_normalized.png",
            "Generate an exact 180-degree direct rear studio headshot cutout (back of the head and bare cylindrical neck stem) of this exact same young woman, "
            "showing the back of her voluminous jawline-length dark brown wavy-curly hair ending cleanly above the lower neck so the bare cylindrical neck stem extends cleanly below to a horizontal base cut. "
            "Match the exact flat neutral 5500K studio lighting, hair color/curl texture, head scale, and neck skin tone of the reference cutouts on a 100% transparent background.",
        ),
    ]

    def gen_one(spec):
        name, refs, dst, prompt = spec
        client = OpenAI(api_key=api_key)
        t0 = time.perf_counter()
        with refs[0].open("rb") as f1, refs[1].open("rb") as f2:
            res = client.images.edit(
                model="gpt-image-2.6-sunburst",
                image=[f1, f2],
                prompt=prompt,
                size="1024x1024",
                background="transparent",
            )
        data = base64.b64decode(res.data[0].b64_json)
        dst.write_bytes(data)
        dt = time.perf_counter() - t0
        print(f"  [turnaround:{name}] finished in {dt:.2f}s -> {dst.name}", flush=True)
        return name, round(dt, 2)

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        per_view = dict(pool.map(gen_one, specs))
    wall = round(time.perf_counter() - t_start, 2)
    return {"wall_seconds": wall, "per_view_seconds": per_view}


def run_local_3d_shape_and_uv(subject_dir: Path, lab_dir: Path) -> dict:
    """Run Hunyuan3D-2mini-Turbo on Apple M5 MPS followed by headless Blender 5.3 UV unwrap."""
    t_load0 = time.perf_counter()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "/Users/alex/projects/supergeil/models/Hunyuan3D-2mini",
        subfolder="hunyuan3d-dit-v2-mini-turbo",
        use_safetensors=True,
        device="mps",
        dtype=torch.float16,
    )
    pipe.enable_flashvdm(mc_algo="mc")
    load_s = round(time.perf_counter() - t_load0, 2)
    print(f"  [local-3d] Loaded Hunyuan3D-2mini-Turbo on MPS in {load_s:.2f}s", flush=True)

    front_img = Image.open(subject_dir / "selfie_front_normalized.png").convert("RGBA")
    t_gen0 = time.perf_counter()
    mesh = pipe(
        image=front_img,
        num_inference_steps=8,
        octree_resolution=384,
        num_chunks=20000,
        generator=torch.Generator("cpu").manual_seed(42),
        output_type="trimesh",
    )[0]
    raw_glb = subject_dir / "raw_hy3d_head.glb"
    mesh.export(str(raw_glb))
    hy3d_s = round(time.perf_counter() - t_gen0, 2)
    print(f"  [local-3d] Hunyuan3D sculpted mesh ({len(mesh.vertices)} verts, {len(mesh.faces)} tris) in {hy3d_s:.2f}s", flush=True)

    # Free MPS memory before Blender & v9 bake
    del pipe
    torch.mps.empty_cache()

    clean_glb = subject_dir / "clean_uv_head.glb"
    t_uv0 = time.perf_counter()
    subprocess.run(
        [
            "/opt/homebrew/bin/blender",
            "-b",
            "-P",
            str(lab_dir / "prepare_uv_head.py"),
            "--",
            str(raw_glb),
            str(clean_glb),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    uv_s = round(time.perf_counter() - t_uv0, 2)
    print(f"  [local-3d] Blender 5.3 genus-0 remesh + SLIM UV unwrap in {uv_s:.2f}s", flush=True)
    return {
        "model_load_cold_seconds": load_s,
        "hy3d_inference_warm_seconds": hy3d_s,
        "blender_uv_unwrap_seconds": uv_s,
        "total_local_geometry_warm_seconds": round(hy3d_s + uv_s, 2),
        "total_local_geometry_with_cold_load_seconds": round(load_s + hy3d_s + uv_s, 2),
    }


def main():
    subject_dir = Path(sys.argv[1]).resolve()
    lab_dir = Path(__file__).resolve().parent
    api_key = load_api_key(Path("/Users/alex/projects/supergeil/.env"))

    print("=== Stage 1: Overlapped Parallel Turnaround Synthesis (OpenAI) + 3D Mesh & UV Unwrap (M5 MPS) ===", flush=True)
    t_gen_wall0 = time.perf_counter()
    t_stage1_0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_turn = pool.submit(run_parallel_turnaround_views, subject_dir, api_key)
        fut_geom = pool.submit(run_local_3d_shape_and_uv, subject_dir, lab_dir)
        turn_stats = fut_turn.result()
        geom_stats = fut_geom.result()
    stage1_overlapped_s = round(time.perf_counter() - t_stage1_0, 2)
    print(f"Stage 1 overlapped wall-clock: {stage1_overlapped_s:.2f}s", flush=True)

    print("=== Stage 2: v9 4K PBR Head Bake ===", flush=True)
    out_glb = subject_dir / "head_v9_pbr.glb"
    t_bake0 = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            str(lab_dir / "bake_pbr_head_v9.py"),
            str(subject_dir / "clean_uv_head.glb"),
            str(out_glb),
            str(subject_dir),
        ],
        check=True,
    )
    bake_s = round(time.perf_counter() - t_bake0, 2)
    total_v9_gen_s = round(time.perf_counter() - t_gen_wall0, 2)

    report = {
        "stage1_overlapped_wall_seconds": stage1_overlapped_s,
        "turnaround_3views_parallel": turn_stats,
        "local_geometry": geom_stats,
        "v9_4k_pbr_bake_seconds": bake_s,
        "total_v9_generation_wall_seconds_cold": total_v9_gen_s,
        "total_v9_generation_wall_seconds_warm": round(
            max(turn_stats["wall_seconds"], geom_stats["total_local_geometry_warm_seconds"]) + bake_s, 2
        ),
    }
    (subject_dir / "timings_v9_generation.json").write_text(json.dumps(report, indent=2))
    print("=== v9 Generation Timing Summary ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
