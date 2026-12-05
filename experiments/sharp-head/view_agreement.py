"""Make the pictures agree about the shape of the head.

SHARP guesses the depth of every picture on its own. After the pictures are lined up
(view_alignment.py) their surfaces still differ by a few millimetres in places, for
example on the forehead. If we joined them like that, we would see steps and double
edges where one picture takes over from the next.

Here every view moves its surface a little, along its own camera rays, towards the
surface that the other views see. A view that looks straight at a spot is trusted
more than a view that sees the spot from the side. Where two views are trusted the
same, they meet in the middle. So after this step there is no step between them.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from head_view import HeadView, facing, sample_grid
from sharp_model import GRID_SIZE

# The front picture shows the eyes, nose and mouth best, so we trust it a bit more.
FRONT_TRUST_BONUS = 1.25
# Higher values make the most trusted view win more clearly.
TRUST_SHARPNESS = 3.0
# The work is done in rounds, from rough to fine. Each round has two settings:
# - Two views see "the same spot" only when their depths differ by less than this
#   share of the distance to the camera (0.08 is about 35 mm at 44 cm).
# - The correction changes slowly over the picture. This is its blur radius in grid cells.
ROUNDS = [(0.08, 24.0), (0.05, 16.0), (0.03, 10.0), (0.03, 10.0)]
# The trust is blurred a little, so that tiny bumps in the surface do not matter.
TRUST_SMOOTHING_CELLS = 3.0


def trust(view: HeadView) -> np.ndarray:
    """GRID x GRID: how much we trust each cell of this view (0 = not at all)."""
    bonus = FRONT_TRUST_BONUS if view.name == "front" else 1.0
    return bonus * gaussian_filter(facing(view.surface), TRUST_SMOOTHING_CELLS) * view.foreground


def agree_on_depth(views: list[HeadView]) -> None:
    """Move the surfaces of all views towards each other. Changes the views in place."""
    for max_depth_difference, smoothing_cells in ROUNDS:
        # First compute all corrections, then apply them, so the order of the views does not matter.
        corrections = [
            _depth_correction(
                view, [other for other in views if other is not view], max_depth_difference, smoothing_cells
            )
            for view in views
        ]
        for view, correction in zip(views, corrections):
            view.scale_depth(correction)


def _depth_correction(
    view: HeadView, others: list[HeadView], max_depth_difference: float, smoothing_cells: float
) -> np.ndarray:
    """GRID x GRID: how far each cell of `view` should move along its ray (as a log factor)."""
    own_weight = trust(view) ** TRUST_SHARPNESS
    weighted_sum = np.zeros((GRID_SIZE, GRID_SIZE))
    weight_total = own_weight.astype(np.float64)

    for other in others:
        # Every surface point of the other view says: "your surface should pass through me".
        points = view.to_front.apply_inverse(other.to_front.apply(other.surface.reshape(-1, 3)))
        column, row, wanted_depth = view.project(points)
        own_depth, inside = sample_grid(view.surface[..., 2], column, row)
        own_alpha, _ = sample_grid(view.alpha, column, row)

        log_factor = np.log(np.maximum(wanted_depth, 1e-6) / np.maximum(own_depth, 1e-6))
        same_spot = inside & (own_alpha > 0.9) & (np.abs(log_factor) < max_depth_difference)
        weight = (trust(other) ** TRUST_SHARPNESS).reshape(-1) * same_spot

        cell = (np.clip(np.rint(row).astype(int), 0, GRID_SIZE - 1), np.clip(np.rint(column).astype(int), 0, GRID_SIZE - 1))
        np.add.at(weighted_sum, cell, weight * log_factor)
        np.add.at(weight_total, cell, weight)

    # Blurring both sums gives a smooth weighted average. It also fades the correction
    # out softly at the border of the area that the other views can see.
    return gaussian_filter(weighted_sum, smoothing_cells) / (gaussian_filter(weight_total, smoothing_cells) + 1e-9)
