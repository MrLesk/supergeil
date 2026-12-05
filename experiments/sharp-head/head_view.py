"""One picture of the head, turned into a 3D surface.

SHARP predicts its Gaussians on a regular grid: one grid cell for every 2 x 2 pixels
of the (resized) picture. This makes the geometry easy: the Gaussian of cell
(row, column) is the piece of surface that the camera sees through that cell.
So we can treat a view like a depth camera and ask questions such as
"where does this 3D point appear in the other picture?".

Coordinates used here ("camera coordinates"): metres, the camera is at (0, 0, 0),
x points right, y points down and z points away from the camera.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

import sharp_model
from sharp_model import GRID_SIZE
from splat_file import Splats

CELL_COUNT = GRID_SIZE * GRID_SIZE
# A grid cell belongs to the head when at least this share of it is not transparent.
FOREGROUND_ALPHA = 0.5


@dataclass
class Transform:
    """Moves points from one camera's coordinates to another: new = scale * rotation @ old + shift."""

    scale: float = 1.0
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def apply(self, points: np.ndarray) -> np.ndarray:
        return self.scale * points @ self.rotation.T + self.shift

    def apply_inverse(self, points: np.ndarray) -> np.ndarray:
        return (points - self.shift) @ self.rotation / self.scale

    def rotate(self, directions: np.ndarray) -> np.ndarray:
        """Turn directions (for example surface normals) without moving or scaling them."""
        return directions @ self.rotation.T


@dataclass
class HeadView:
    """One picture with everything we know about it."""

    name: str
    picture: np.ndarray  # height x width x 3, uint8: the picture that SHARP saw
    alpha: np.ndarray  # GRID x GRID, 0..1: how much of each cell is covered by the head
    colors: np.ndarray  # GRID x GRID x 3, sRGB 0..1: colour of the picture in each cell
    focal_x: float  # focal length measured in grid cells, horizontally
    focal_y: float  # the same, vertically
    splats: Splats  # SHARP output in camera coordinates: two layers of GRID x GRID Gaussians
    # Filled in later by view_alignment.py: camera coordinates -> front camera coordinates.
    to_front: Transform = field(default_factory=Transform)

    @property
    def surface(self) -> np.ndarray:
        """GRID x GRID x 3: the 3D point that the camera sees through each cell (first layer)."""
        return self.splats.positions[:CELL_COUNT].reshape(GRID_SIZE, GRID_SIZE, 3)

    @property
    def foreground(self) -> np.ndarray:
        """GRID x GRID, True where the cell belongs to the head."""
        return self.alpha > FOREGROUND_ALPHA

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where do 3D points (camera coordinates) appear in this picture?

        Returns the grid column, the grid row (both with decimals) and the depth.
        """
        depth = points[:, 2]
        column = self.focal_x * points[:, 0] / depth + GRID_SIZE / 2 - 0.5
        row = self.focal_y * points[:, 1] / depth + GRID_SIZE / 2 - 0.5
        return column, row, depth

    def scale_depth(self, log_factor: np.ndarray) -> None:
        """Move every cell along its camera ray. log_factor is GRID x GRID; 0 means "stay"."""
        factor = np.exp(np.tile(log_factor.reshape(-1), sharp_model.LAYER_COUNT))[:, None]
        self.splats.positions = (self.splats.positions * factor).astype(np.float32)
        self.splats.scales = (self.splats.scales * factor).astype(np.float32)


def load_view(name: str, picture_path: Path, focal_mm: float, predictor, device) -> HeadView:
    """Read one picture with a transparent background and run SHARP on it."""
    picture = Image.open(picture_path)
    if picture.mode != "RGBA":
        raise ValueError(
            f"{picture_path.name} has no transparent background. "
            "This experiment needs normalized pictures (PNG with transparency)."
        )
    rgba = np.asarray(picture).astype(np.float32) / 255.0
    alpha = rgba[..., 3]
    # SHARP gets the head on a black background.
    rgb = (rgba[..., :3] * alpha[..., None] * 255.0).round().astype(np.uint8)
    height, width = alpha.shape

    focal_px = sharp_model.focal_mm_to_pixels(focal_mm, width, height)
    splats = sharp_model.predict_splats(predictor, rgb, focal_px, device)
    return HeadView(
        name=name,
        picture=rgb,
        alpha=_resize_to_grid(alpha),
        colors=np.stack([_resize_to_grid(rgba[..., channel]) for channel in range(3)], axis=-1),
        focal_x=focal_px * GRID_SIZE / width,
        focal_y=focal_px * GRID_SIZE / height,
        splats=splats,
    )


def _resize_to_grid(values: np.ndarray) -> np.ndarray:
    """Shrink a picture-sized array (values 0..1) to the Gaussian grid by averaging."""
    image = Image.fromarray(values.astype(np.float32))  # a float picture (PIL mode "F")
    return np.asarray(image.resize((GRID_SIZE, GRID_SIZE), Image.Resampling.BOX))


def surface_normals(surface: np.ndarray) -> np.ndarray:
    """GRID x GRID x 3: the direction each piece of surface faces, as unit vectors.

    The normals point towards the camera (their z value is negative).
    """
    along_columns = np.gradient(surface, axis=1)
    along_rows = np.gradient(surface, axis=0)
    normals = np.cross(along_columns, along_rows)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-12
    normals[normals[..., 2] > 0] *= -1
    return normals


def facing(surface: np.ndarray) -> np.ndarray:
    """GRID x GRID, 0..1: how directly the camera looks at each piece of surface.

    1 means the camera looks straight at it. Near 0 means it sees it from the side,
    so the picture has little detail there and the depth is unreliable.
    """
    to_camera = -surface / (np.linalg.norm(surface, axis=-1, keepdims=True) + 1e-12)
    return np.clip((surface_normals(surface) * to_camera).sum(axis=-1), 0.0, 1.0)


def sample_grid(grid: np.ndarray, column: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read a GRID x GRID (x channels) array at positions with decimals.

    Returns the values (mixed from the four nearest cells) and a mask that is False
    for positions outside the grid.
    """
    inside = (column >= 0) & (row >= 0) & (column <= GRID_SIZE - 1) & (row <= GRID_SIZE - 1)
    left = np.clip(np.floor(column).astype(int), 0, GRID_SIZE - 2)
    top = np.clip(np.floor(row).astype(int), 0, GRID_SIZE - 2)
    right_share = np.clip(column - left, 0.0, 1.0)
    bottom_share = np.clip(row - top, 0.0, 1.0)
    if grid.ndim == 3:
        right_share = right_share[:, None]
        bottom_share = bottom_share[:, None]
    values = (
        grid[top, left] * (1 - right_share) * (1 - bottom_share)
        + grid[top, left + 1] * right_share * (1 - bottom_share)
        + grid[top + 1, left] * (1 - right_share) * bottom_share
        + grid[top + 1, left + 1] * right_share * bottom_share
    )
    return values, inside
