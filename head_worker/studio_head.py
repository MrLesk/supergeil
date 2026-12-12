"""Optional offline reconstruction from one complete set of prepared studio views."""

from importlib.util import find_spec
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from PIL import Image

if __package__:
    from . import studio_shape as shape
    from .head_pipeline import PortraitError, ROLES, _read_view
else:
    import studio_shape as shape
    from head_pipeline import PortraitError, ROLES, _read_view

LAB = shape.ROOT / "experiments/head_lab"
VIEW_FILES = {
    "front": "selfie_front_normalized.png",
    "left": "selfie_left_normalized.png",
    "right": "selfie_right_normalized.png",
    "profile_left": "selfie_profile_left_90.png",
    "profile_right": "selfie_profile_right_90.png",
    "back": "selfie_back_normalized.png",
}


def available():
    """Keep the regular CPU worker independent of the optional studio install."""
    return (
        sys.platform == "darwin" and platform.machine() == "arm64"
        and shutil.which("blender") is not None
        and (shape.SOURCE / "hy3dgen/shapegen/pipelines.py").is_file()
        and all((shape.WEIGHTS / folder / name).is_file()
                for folder in (shape.SHAPE, shape.DECODER) for name in ("config.yaml", "model.fp16.safetensors"))
        and all(find_spec(name) is not None for name in (
            "torch", "torchvision", "pymeshlab", "diffusers", "transformers", "skimage",
            "einops", "accelerate", "safetensors", "yaml",
        ))
    )


def validate_views(files):
    """Accept square, transparent cutouts. Face cameras use one shared pixel scale."""
    if set(files) != set(VIEW_FILES):
        raise PortraitError("studio_views", "Choose all six studio views together.")
    sizes = {}
    for role, path in files.items():
        try:
            with Image.open(path, formats=["PNG"]) as im:
                if im.width != im.height or not 512 <= im.width <= 2048 or im.mode != "RGBA" or im.is_animated:
                    raise ValueError("Invalid cutout")
                low, high = im.getchannel("A").getextrema()
                if low > 10 or high < 245:
                    raise ValueError("Expected a visible head and a transparent background")
                sizes[role] = im.width
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise PortraitError("studio_views", "Choose square transparent PNG cutouts.") from exc
    if len({sizes[role] for role in ROLES}) != 1:
        raise PortraitError("studio_views", "Match the size of the three face views.")


def build_studio_head(work_dir: Path, files: dict[str, str], progress):
    start = time.perf_counter()
    progress(0, "Checking all six studio views")
    validate_views(files)
    if not available():
        raise PortraitError("studio_missing", "The local studio tools are missing.")
    front = _read_view(files["front"])
    if front.facing < .85:
        raise PortraitError("need_front", "Include a clear front view.")
    # Supply the baker with a private folder containing only these inputs. It
    # must never discover other photos or earlier results beside an upload.
    with TemporaryDirectory(prefix="studio-", dir=work_dir / "uploads") as tmp:
        stage = Path(tmp)
        for role, name in VIEW_FILES.items():
            shutil.copyfile(files[role], stage / name)
        # Only small previews without source metadata survive upload cleanup.
        for role in ROLES:
            with Image.open(stage / VIEW_FILES[role]) as source:
                preview = source.resize((512, 512), Image.Resampling.LANCZOS)
                preview.info.clear()
                preview.save(work_dir / VIEW_FILES[role])
        checked = time.perf_counter()
        progress(1, "Reconstructing your head and preparing the surface")
        raw, clean, output = (stage / name for name in ("raw.glb", "surface.glb", "head.glb"))
        try:
            subprocess.run([sys.executable, shape.__file__, stage / VIEW_FILES["front"], raw],
                           check=True, timeout=600)
            subprocess.run(["blender", "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                            "-P", LAB / "prepare_uv_head.py", "--", raw, clean], check=True, timeout=600)
            fitted = time.perf_counter()
            progress(2, "Matching six angles and building 4K textures")
            subprocess.run([sys.executable, LAB / "bake_pbr_head_v9.py", clean, output, stage],
                           check=True, timeout=600)
        except (subprocess.SubprocessError, OSError) as exc:
            raise PortraitError("studio_failed", "Studio reconstruction failed.") from exc
        progress(3, "Saving your 3D head")
        os.replace(output, work_dir / "head.glb")
    finished = time.perf_counter()
    return {
        "headGlbPath": str(work_dir / "head.glb"),
        "frontCutoutPath": str(work_dir / VIEW_FILES["front"]),
        "neckSkinHex": "#" + "".join(f"{round(c):02x}" for c in front.skin),
        "timings": {
            "detectionSeconds": round(checked - start, 3),
            "fitSeconds": round(fitted - checked, 3),
            "textureSeconds": round(finished - fitted, 3),
            "totalSeconds": round(finished - start, 3),
        },
    }
