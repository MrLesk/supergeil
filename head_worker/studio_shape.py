"""Reconstruct the initial head in an isolated process so GPU memory is freed before baking."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models/src/Hunyuan3D-2-main"
WEIGHTS = ROOT / "models/Hunyuan3D-2mini"
SHAPE = "hunyuan3d-dit-v2-mini-turbo"
DECODER = "hunyuan3d-vae-v2-mini-turbo"


def reconstruct(front: Path, output: Path):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="1")
    sys.path.insert(0, str(SOURCE))
    import torch
    from PIL import Image
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.models.autoencoders import ShapeVAE

    if not torch.backends.mps.is_available():
        raise RuntimeError("The studio build needs Metal acceleration on an Apple silicon Mac.")
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        str(WEIGHTS), subfolder=SHAPE, use_safetensors=True, device="mps", dtype=torch.float16,
    )
    # Explicitly load the local decoder. The default acceleration helper looks
    # for a different model online when it replaces the decoder itself.
    pipeline.vae = ShapeVAE.from_pretrained(str(WEIGHTS), subfolder=DECODER, use_safetensors=True, device="mps")
    pipeline.enable_flashvdm(replace_vae=False, mc_algo="mc")
    with Image.open(front) as image:
        mesh = pipeline(
            image=image.convert("RGBA"), num_inference_steps=16, octree_resolution=512, num_chunks=20_000,
            generator=torch.Generator("cpu").manual_seed(42), output_type="trimesh",
        )[0]
    mesh.export(output)


if __name__ == "__main__":
    reconstruct(Path(sys.argv[1]), Path(sys.argv[2]))
