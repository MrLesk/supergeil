"""Load Apple SHARP and turn one picture into 3D Gaussians ("splats").

SHARP is a neural network. It looks at one picture and predicts about 1.2 million
small coloured blobs (Gaussians) in 3D. Together the blobs look like the picture,
also when the camera moves a little.

This file only wraps the SHARP code in vendor/ml-sharp. See README.md for the setup.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EXPERIMENT_DIR = Path(__file__).resolve().parent
SHARP_SOURCE_DIR = EXPERIMENT_DIR / "vendor" / "ml-sharp" / "src"
CHECKPOINT_PATH = EXPERIMENT_DIR / "weights" / "sharp_2572gikvuh.pt"

# The SHARP package is not installed with pip. We import it from the cloned folder.
sys.path.insert(0, str(SHARP_SOURCE_DIR))

from sharp.models import PredictorParams, create_predictor  # noqa: E402
from sharp.utils.color_space import linearRGB2sRGB  # noqa: E402
from sharp.utils.gaussians import unproject_gaussians  # noqa: E402

from splat_file import Splats  # noqa: E402

# SHARP always works on a square picture of this size. It resizes the input itself.
INTERNAL_SIZE = 1536
# SHARP predicts one Gaussian for every 2 x 2 block of pixels, in two layers.
GRID_SIZE = INTERNAL_SIZE // 2
LAYER_COUNT = 2

# Diagonal of a 35 mm film frame (36 x 24 mm). Used to convert a focal length to pixels.
FILM_DIAGONAL_MM = float(np.hypot(36.0, 24.0))


def pick_device() -> torch.device:
    """Use the Apple GPU when it is available, otherwise the CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def focal_mm_to_pixels(focal_mm: float, width: int, height: int) -> float:
    """Convert a 35 mm equivalent focal length to pixels for a picture of this size."""
    return focal_mm * float(np.hypot(width, height)) / FILM_DIAGONAL_MM


def load_predictor(device: torch.device) -> torch.nn.Module:
    """Load the SHARP network and its weights. This takes a few seconds."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"SHARP weights are missing: {CHECKPOINT_PATH}. See README.md.")
    # weights_only=True refuses to run code that could be hidden in the checkpoint file.
    state_dict = torch.load(CHECKPOINT_PATH, weights_only=True)
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    predictor.eval()
    return predictor.to(device)


@torch.no_grad()
def predict_splats(
    predictor: torch.nn.Module, image: np.ndarray, focal_px: float, device: torch.device
) -> Splats:
    """Predict the Gaussians for one picture.

    image is an RGB picture as a uint8 array (height x width x 3).
    focal_px is the focal length of the camera in pixels.

    The result is in metres, in the camera's own coordinates: x points right,
    y points down and z points away from the camera.

    Gaussian number i belongs to grid cell (row, column) of layer `layer`, with
    i = layer * GRID_SIZE * GRID_SIZE + row * GRID_SIZE + column.
    """
    height, width = image.shape[:2]
    image_tensor = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
    resized = F.interpolate(
        image_tensor[None], size=(INTERNAL_SIZE, INTERNAL_SIZE), mode="bilinear", align_corners=True
    )
    disparity_factor = torch.tensor([focal_px / width], dtype=torch.float32, device=device)

    gaussians_ndc = predictor(resized, disparity_factor)

    # Camera matrix of the resized picture. The picture centre is the optical centre.
    intrinsics = torch.tensor(
        [
            [focal_px * INTERNAL_SIZE / width, 0, INTERNAL_SIZE / 2, 0],
            [0, focal_px * INTERNAL_SIZE / height, INTERNAL_SIZE / 2, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=torch.float32,
        device=device,
    )
    gaussians = unproject_gaussians(
        gaussians_ndc, torch.eye(4, device=device), intrinsics, (INTERNAL_SIZE, INTERNAL_SIZE)
    )
    # SHARP works with "linear" colours. Screens and web viewers expect sRGB colours.
    colors = linearRGB2sRGB(gaussians.colors[0])
    return Splats(
        positions=gaussians.mean_vectors[0].cpu().numpy(),
        scales=gaussians.singular_values[0].cpu().numpy(),
        rotations=gaussians.quaternions[0].cpu().numpy(),
        colors=colors.cpu().numpy(),
        opacities=gaussians.opacities[0].cpu().numpy(),
    )
