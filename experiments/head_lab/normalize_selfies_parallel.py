"""Parallel studio normalization of 3 raw user selfies (front, left, right) via OpenAI gpt-image-2.6-sunburst."""

import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

from openai import OpenAI
from PIL import Image, ImageOps


COMMON_STYLE = (
    "Photorealistic 85mm studio headshot cutout for a 3D avatar head asset of this exact same young woman, "
    "preserving 100% of her exact facial identity, bone structure, nose, lips, eyebrows, green-hazel eyes, "
    "subtle small beauty mark on her right cheek, natural skin pores, and dark brown wavy-curly hair texture and part. "
    "Apply flat, even, shadowless 5500K neutral white diffused studio lighting (neutralizing warm orange ceiling light highlights, "
    "indoor color cast, and directional shadows). "
    "Output an isolated head-and-neck-only cutout cropped cleanly at the base of the neck above the collarbone "
    "(head, hair, and cylindrical neck stem only; no shoulders, torso, jewelry, or room background in the frame). "
    "Keep her natural brown curls framing her head and cheeks, neatly gathered and ending cleanly at chin/jawline level "
    "so the clean cylindrical neck stem extends clearly below to a horizontal neck-base cut on a 100% transparent background."
)


def load_api_key(env_path: Path) -> str:
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if k.strip() == "OPENAI_KEY":
                return v.strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_KEY not found in .env")


def main():
    out_dir = Path(sys.argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    uploads = {
        "front": Path("/Users/alex/.gemini/antigravity/brain/35c6a249-f7fe-4bd9-8a30-3f5d6c5e4aae/.user_uploaded/media_1796477165468_4385192c.jpg"),
        "left": Path("/Users/alex/.gemini/antigravity/brain/35c6a249-f7fe-4bd9-8a30-3f5d6c5e4aae/.user_uploaded/media_1796477165464_385a9bb5.jpg"),
        "right": Path("/Users/alex/.gemini/antigravity/brain/35c6a249-f7fe-4bd9-8a30-3f5d6c5e4aae/.user_uploaded/media_1796477165465_16c4f487.jpg"),
    }

    # Save EXIF-transposed raw copies into person2 directory for raw pore transfer and reference
    raw_paths = {}
    for role, src in uploads.items():
        dst = out_dir / f"selfie_{role}.jpg"
        ImageOps.exif_transpose(Image.open(src)).convert("RGB").save(dst, quality=96)
        raw_paths[role] = dst

    api_key = load_api_key(Path("/Users/alex/projects/supergeil/.env"))

    specs = [
        (
            "front",
            raw_paths["front"],
            out_dir / "selfie_front_normalized.png",
            f"Canonical 0-degree straight-on front view at level 0-degree eye pitch, looking directly into the camera. {COMMON_STYLE}",
        ),
        (
            "left",
            raw_paths["left"],
            out_dir / "selfie_left_normalized.png",
            f"Canonical 30-degree three-quarter view with head turned slightly toward the RIGHT side of the frame (showing her right cheek and right side of face) at level 0-degree eye pitch. {COMMON_STYLE}",
        ),
        (
            "right",
            raw_paths["right"],
            out_dir / "selfie_right_normalized.png",
            f"Canonical 30-degree three-quarter view with head turned slightly toward the LEFT side of the frame (showing her left cheek and left side of face) at level 0-degree eye pitch. {COMMON_STYLE}",
        ),
    ]

    def normalize_one(spec):
        role, src_p, dst_p, prompt = spec
        client = OpenAI(api_key=api_key)
        t0 = time.perf_counter()
        with src_p.open("rb") as fh:
            res = client.images.edit(
                model="gpt-image-2.6-sunburst",
                image=fh,
                prompt=prompt,
                size="1024x1024",
                background="transparent",
            )
        raw_bytes = base64.b64decode(res.data[0].b64_json)
        dst_p.write_bytes(raw_bytes)
        dt = time.perf_counter() - t0
        print(f"  [{role}] normalized in {dt:.2f}s -> {dst_p.name} ({len(raw_bytes)} bytes)", flush=True)
        return role, dt

    print("Launching 3 parallel OpenAI gpt-image-2.6-sunburst normalization requests...", flush=True)
    t_wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = dict(pool.map(normalize_one, specs))
    wall_s = time.perf_counter() - t_wall_start

    summary = {
        "parallel_wall_seconds": round(wall_s, 2),
        "per_image_seconds": {k: round(v, 2) for k, v in results.items()},
    }
    (out_dir / "timings_normalization.json").write_text(json.dumps(summary, indent=2))
    print(f"3-image parallel normalization finished in {wall_s:.2f}s: {summary['per_image_seconds']}", flush=True)


if __name__ == "__main__":
    main()
