"""Join the views into one head.

Every view brings about 500,000 Gaussians for the head, and most parts of the head
are seen by two or three views. We must choose, and the rule is simple:

- The front picture gives the middle of the face (eyes, nose, mouth).
- Each side picture gives its side of the head (cheek, ear, side of the hair).
- In a narrow zone between them the Gaussians of both views are mixed at random,
  so there is no hard line.
- One exception: where the owner sees a spot only from the side (for example the
  front picture and the side of the nose), a view that sees the spot well takes over.
  A take-over always covers a patch of the head, never a single Gaussian.

"Middle" and "side" are measured as an angle around the head, seen from above:
0 degrees is straight ahead of the nose, 90 degrees is the ear.

The result uses "viewer coordinates": metres, the middle of the head at (0, 0, 0),
x towards the person's left, y up, z out of the face.
"""

import numpy as np
from scipy.ndimage import median_filter, minimum_filter
from scipy.spatial.transform import Rotation

from head_view import HeadView, facing, sample_grid
from sharp_model import LAYER_COUNT
from splat_file import Splats, merge

# The front picture owns everything up to this angle. The outer corner of the eye is
# at about 30 degrees and the cheekbone at about 45, so the border runs between them.
FRONT_HALF_ANGLE_DEGREES = 36.0
# Half the width of the zone where two views are mixed.
MIX_HALF_ANGLE_DEGREES = 5.0
# In the mixing zone both views keep a bit more than their share. This closes small
# cracks that would show the dark inside of the head.
MIX_OVERLAP = 0.25
# A cell is dropped when its own camera sees it this much from the side (cos of the
# angle). Such cells are the stretched "skirts" at the outline of the head.
MIN_FACING = 0.12
# Behind the ears we are stricter. There the side pictures see the head only from the
# side, and their stretched Gaussians would form the visible border of the head.
# head_completion.py replaces them with a smooth surface and uses them only as hints.
BACK_STARTS_AT_DEGREES = 90.0
MIN_FACING_AT_BACK = 0.3
# The owner sees a spot "badly" below WEAK_FACING. Another view sees it "well" above
# GOOD_FACING, and then takes over that spot.
WEAK_FACING = 0.35
GOOD_FACING = 0.5
# A take-over must cover a patch of cells, not single cells: a lone Gaussian from
# another picture shows as a dot, because every picture has slightly different light.
# So each cell follows the majority of the cells in a square of this size around it.
TAKE_OVER_PATCH_CELLS = 5
# Two views see the same spot when their depths differ by less than this share of the
# distance to the camera (0.018 is about 8 mm at 44 cm).
SAME_SPOT_DEPTH = 0.018
# Cells this close to the outline of the head (in grid cells) are dropped too.
OUTLINE_TRIM_CELLS = 2

# The middle of the head lies behind and a little below the eyes.
HEAD_CENTRE_BEHIND_EYES_M = 0.09
HEAD_CENTRE_BELOW_EYES_M = 0.02
# The lowest part of the neck fades out over this height, so the cut looks clean.
NECK_FADE_M = 0.03


def fuse(
    views: list[HeadView], axes: np.ndarray, eye_centre: np.ndarray, seed: int = 0
) -> tuple[Splats, Splats]:
    """Join all views into one set of Gaussians in viewer coordinates.

    `axes` and `eye_centre` describe the head in front camera coordinates.
    See view_alignment.head_axes.

    Returns (head, hints). `head` is what gets drawn. `hints` are stretched Gaussians
    from behind the ears: too ugly to draw, but head_completion.py reads the rough
    shape of the head from them.
    """
    random = np.random.default_rng(seed)
    forward, up = axes[2], axes[1]
    centre = eye_centre - forward * HEAD_CENTRE_BEHIND_EYES_M - up * HEAD_CENTRE_BELOW_EYES_M

    head_parts, hint_parts = [], []
    for view in views:
        others = [other for other in views if other is not view]
        in_viewer = _to_viewer_coordinates(view, view.splats, axes, centre)
        keep_chance, is_hint = _keep_chance(view, others, in_viewer.positions[: view.alpha.size], axes, centre)
        keep_cell = random.random(keep_chance.shape) < keep_chance
        # Half transparent pixels at the edge of the hair give half transparent Gaussians.
        in_viewer.opacities *= np.tile(view.alpha.reshape(-1), LAYER_COUNT)
        # Both layers of a cell are kept or dropped together.
        head_parts.append(in_viewer.select(np.tile(keep_cell, LAYER_COUNT)))
        hint_parts.append(in_viewer.select(np.tile(is_hint, LAYER_COUNT)))

    return merge(head_parts), merge(hint_parts)


def _keep_chance(
    view: HeadView, others: list[HeadView], cell_positions: np.ndarray, axes: np.ndarray, centre: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each grid cell of this view: the chance (0..1) that it goes into the final head.

    cell_positions are the cells' positions in viewer coordinates.
    Also returns which cells are only "hints" (see fuse).
    """
    # Angle around the head: 0 = straight ahead, positive towards the person's left.
    angle = np.degrees(np.arctan2(cell_positions[:, 0], cell_positions[:, 2]))
    if view.name == "front":
        chance = 1.0 - _smooth_step(_mix_position(np.abs(angle)) - MIX_OVERLAP)
    else:
        # A side view owns the side of the head that its camera stands on.
        camera_in_viewer = (view.to_front.shift - centre) @ axes.T
        side_sign = np.sign(camera_in_viewer[0])
        chance = _smooth_step(_mix_position(angle * side_sign) + MIX_OVERLAP)

    # The exception: views that see a spot well take over from a view that sees it badly.
    own_facing = facing(view.surface).reshape(-1)
    best_other_facing = _best_facing_of_others(view, others)
    sees_well, sees_badly = own_facing > GOOD_FACING, own_facing < WEAK_FACING
    chance[sees_well & (best_other_facing < WEAK_FACING) & (best_other_facing > 0)] = 1.0
    chance[sees_badly & (best_other_facing > GOOD_FACING)] = 0.0
    # A take-over must cover a patch of cells, not single cells. See TAKE_OVER_PATCH_CELLS.
    chance = median_filter(chance.reshape(view.alpha.shape), size=TAKE_OVER_PATCH_CELLS).reshape(-1)

    trimmed_outline = minimum_filter(view.alpha, size=2 * OUTLINE_TRIM_CELLS + 1) > 0.5
    usable = trimmed_outline.reshape(-1) & (own_facing > MIN_FACING)
    chance[~usable] = 0.0

    stretched_at_back = (np.abs(angle) > BACK_STARTS_AT_DEGREES) & (own_facing < MIN_FACING_AT_BACK)
    is_hint = usable & stretched_at_back & (chance > 0.5)
    chance[stretched_at_back] = 0.0
    return chance, is_hint


def _best_facing_of_others(view: HeadView, others: list[HeadView]) -> np.ndarray:
    """For each cell of `view`: how well the other views see the same spot (0 = they do not see it)."""
    best = np.zeros(view.alpha.size)
    points_in_front_frame = view.to_front.apply(view.surface.reshape(-1, 3))
    for other in others:
        column, row, depth = other.project(other.to_front.apply_inverse(points_in_front_frame))
        other_depth, inside = sample_grid(other.surface[..., 2], column, row)
        other_alpha, _ = sample_grid(other.alpha, column, row)
        other_facing, _ = sample_grid(facing(other.surface), column, row)
        depth_gap = np.abs(np.log(np.maximum(depth, 1e-6) / np.maximum(other_depth, 1e-6)))
        same_spot = inside & (other_alpha > 0.5) & (depth_gap < SAME_SPOT_DEPTH)
        best = np.maximum(best, np.where(same_spot, other_facing, 0.0))
    return best


def _mix_position(angle_degrees: np.ndarray) -> np.ndarray:
    """0 at the inner edge of the mixing zone, 1 at its outer edge."""
    inner_edge = FRONT_HALF_ANGLE_DEGREES - MIX_HALF_ANGLE_DEGREES
    return (angle_degrees - inner_edge) / (2 * MIX_HALF_ANGLE_DEGREES)


def _smooth_step(values: np.ndarray) -> np.ndarray:
    """0 below 0, 1 above 1, and a soft S-curve in between."""
    clipped = np.clip(values, 0.0, 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def _to_viewer_coordinates(view: HeadView, splats: Splats, axes: np.ndarray, centre: np.ndarray) -> Splats:
    """Move Gaussians from the view's camera coordinates to viewer coordinates."""
    positions = (view.to_front.apply(splats.positions.astype(np.float64)) - centre) @ axes.T
    turn = Rotation.from_matrix(axes @ view.to_front.rotation)
    # SciPy stores quaternions as (x, y, z, w). The splat file uses (w, x, y, z).
    old_rotations = Rotation.from_quat(splats.rotations[:, [1, 2, 3, 0]])
    rotations = (turn * old_rotations).as_quat()[:, [3, 0, 1, 2]]
    return Splats(
        positions=positions.astype(np.float32),
        scales=(splats.scales * view.to_front.scale).astype(np.float32),
        rotations=rotations.astype(np.float32),
        colors=splats.colors.copy(),
        opacities=splats.opacities.copy(),
    )


def neck_bottom(head: Splats) -> float:
    """The height (y) where the neck ends. A few stray Gaussians below it are ignored."""
    return float(np.percentile(head.positions[:, 1], 0.5))


def fade_out_neck(head: Splats, bottom_y: float) -> None:
    """Make the bottom of the neck fade out instead of ending in a ragged cut."""
    height = head.positions[:, 1]
    head.opacities *= _smooth_step((height - bottom_y) / NECK_FADE_M).astype(np.float32)
