"""Close the parts of the head that no picture shows.

Three pictures from the front cannot show the back or the top of the head. Without
them the head is an open shell, and from behind you look into the inside of the face.

We close the shell on a "globe map". Think of a globe with the middle of the head at
its centre. Every cell of the map is one direction, seen from the centre. For each
direction we note how far away the head surface is (the shape) and which colour it has.

- Shape: directions without data are filled in from their neighbours, like paint
  that spreads slowly. The neck is continued straight down to a level cut.
- Colour of the back: every cell takes the colour of a cell that the pictures show
  at the side of the head, at the same height. So hair at the side goes on as hair
  around the back, and the neck goes on as neck.
- Colour of the top: every cell takes the colour of a cell from the highest hair
  that the pictures show.
- Small holes inside the part that the pictures do show (for example in a nostril)
  get a patch in the colour around them, just below the surface.

The result is a believable stand-in. It is not the real back of this person's head.

Angles in this file are in degrees:
- "around": around the head, seen from above. 0 is the nose, 90 is straight to the
  side, 180 is the middle of the back.
- "above": above the head centre. 0 is level with the centre, 90 is straight up.

All coordinates here are viewer coordinates (see head_fusion.py).
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter, uniform_filter1d
from scipy.spatial.transform import Rotation

from splat_file import Splats

# The globe map has this many cells per degree, around the head and from top to bottom.
# Column 0 is the middle of the back and the nose is at MAP_WIDTH / 2. Row 0 is straight up.
CELLS_PER_DEGREE = 2
MAP_WIDTH = 360 * CELLS_PER_DEGREE
MAP_HEIGHT = 180 * CELLS_PER_DEGREE

# A direction counts as "shown" when good Gaussians with at least this much opacity
# lie in it. Every direction that is not shown gets a new Gaussian.
MIN_COVERAGE = 0.5
# A small hole in the shown part gets its new Gaussian this far below the surface
# around it. If good Gaussians cover the hole after all, the new one stays hidden.
HOLE_DEPTH_M = 0.002

# Where the ears are on the globe map. The same box is used on both sides of the head.
# The box is larger than an ear. Right above the ear the hair is often cut down to
# the skin, and that strip should not be copied around the head either.
EAR_AROUND_DEGREES = (62.0, 125.0)
EAR_TOP_DEGREES = 30.0
EAR_BOTTOM_DEGREES = -35.0
# Behind an ear, the new surface slopes from the rim of the ear down to the skull over
# this many degrees. This gives the ear a back wall, so it is not a thin open shell.
EAR_BACK_DEGREES = 8.0

# The shown part of a row ends where fewer than SOLID_SHARE of the next cells are shown.
SOLID_RUN_DEGREES = 5.0
SOLID_SHARE = 0.8
# The end of a row is the middle value of the ends of this many rows around it, so
# neighbouring rows end at about the same place.
END_SMOOTHING_ROWS = 9
# The back takes its colours from a strip at each side of the head that is this wide.
SIDE_STRIP_DEGREES = 25.0
# Right behind the end of the shown part, only this much of the strip is used.
NEAR_STRIP_DEGREES = 4.0
# In the middle of the back, the colours from the left and the right side are mixed
# over this width, so no line shows where they meet.
SIDE_MIX_DEGREES = 30.0
# At ear height the back takes its colours from this many degrees of rows above the
# ear box (hair) and below it (neck).
ROW_STRIP_DEGREES = 10.0
# Behind the ears the hair changes into the skin of the neck over this height.
NAPE_FADE_DEGREES = 15.0

# Above this angle the pictures show too little of the head. This part is the "top".
TOP_STARTS_AT_DEGREES = 62.0
# The top takes its colours from this ring of rows (degrees above the head centre).
TOP_RING_DEGREES = (58.0, 68.0)
# The front of the ring is left out, this many degrees to each side of the nose.
# With a high hairline it shows the forehead, not hair.
TOP_RING_FRONT_GAP_DEGREES = 60.0

# Blur sizes (in map cells) used to spread known values into the empty area,
# from far reaching to local.
FILL_BLUR_STEPS = [96, 48, 24, 12, 6, 3]
FILL_POLISH_ROUNDS = 60

FILL_OPACITY = 0.9
FILL_THICKNESS_M = 0.0004
# New Gaussians overlap their neighbours, so no gaps show between them.
FILL_OVERLAP = 0.75
# Where the new surface is steep (behind an ear), its Gaussians get longer to cover
# it. This is their largest allowed size. Without it, single long needles stick out.
FILL_MAX_SIZE_M = 0.002


def complete_head(head: Splats, hints: Splats, bottom_y: float, seed: int = 0) -> Splats:
    """Return new Gaussians for all directions that `head` does not cover.

    head: the good Gaussians that will be drawn.
    hints: stretched Gaussians that will not be drawn. They only help with the shape.
    bottom_y: nothing is added below this height (the cut of the neck).
    """
    random = np.random.default_rng(seed)
    weight, radius_sum, color_sum = _globe_map(head)
    hint_weight, hint_radius_sum, _ = _globe_map(hints)
    shown = weight >= MIN_COVERAGE

    # Two kinds of cells are not shown: small holes inside the shown part of the head
    # (for example inside an ear), and the back of the head behind its ends.
    left_end, right_end = _ends_of_shown_part(shown)
    column = np.arange(MAP_WIDTH)[None, :]
    steps_behind_end = np.maximum(left_end[:, None] - column, column - right_end[:, None])
    is_back = steps_behind_end >= 0

    # Shape: the distance from the head centre, for every direction.
    # A small hole lies just below the surface around it.
    seen_radius = radius_sum / np.maximum(weight, 1e-9)
    hole_radius = _fill_shape(seen_radius, shown) - HOLE_DEPTH_M
    # The back follows the smooth shape of the skull. Where no good Gaussian lies, a
    # hint is better than nothing. The ears are left out: they stick out, and the back
    # of the head would bulge if the filling started from them.
    hint_shown = hint_weight >= MIN_COVERAGE
    skull_radius = np.where(shown, seen_radius, hint_radius_sum / np.maximum(hint_weight, 1e-9))
    skull_radius = _fill_shape(skull_radius, (shown | hint_shown) & ~_ear_zone())
    # Behind an ear the surface does not jump from the rim of the ear to the skull.
    # It slopes down, which gives the ear a back wall.
    slope = np.clip(steps_behind_end / (EAR_BACK_DEGREES * CELLS_PER_DEGREE), 0.0, 1.0)
    back_share = np.where(_ear_zone(), slope, is_back)
    radius = hole_radius + back_share * (skull_radius - hole_radius)

    # Colour: a small hole takes the colour of the nearest shown cell. The back and
    # the top take colours that are picked from other parts of the head.
    own_color = _nearest_shown(color_sum / np.maximum(weight, 1e-9)[..., None], shown)
    back_color = _pick_colors_for_the_back(own_color, left_end, right_end, random)
    color = _color_the_top(np.where(is_back[..., None], back_color, own_color), random)

    positions = _globe_positions(radius)
    wanted = ~shown & (positions[..., 1] > bottom_y)
    return _make_gaussians(positions, color, wanted)


def _globe_map(splats: Splats) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort the Gaussians into the cells of the globe map.

    Returns per cell: the summed weight (opacity), the weighted sum of the distance from
    the head centre, and the weighted sum of the colour.
    """
    distance = np.linalg.norm(splats.positions, axis=1)
    around = np.arctan2(splats.positions[:, 0], splats.positions[:, 2])  # 0 = straight ahead
    above = np.arcsin(np.clip(splats.positions[:, 1] / np.maximum(distance, 1e-9), -1, 1))
    column = np.clip(((around + np.pi) / (2 * np.pi) * MAP_WIDTH).astype(int), 0, MAP_WIDTH - 1)
    row = np.clip(((np.pi / 2 - above) / np.pi * MAP_HEIGHT).astype(int), 0, MAP_HEIGHT - 1)
    cell = row * MAP_WIDTH + column

    opacity = splats.opacities.astype(np.float64)
    cell_count = MAP_WIDTH * MAP_HEIGHT
    weight = np.bincount(cell, weights=opacity, minlength=cell_count)
    radius = np.bincount(cell, weights=opacity * distance, minlength=cell_count)
    color = np.stack(
        [np.bincount(cell, weights=opacity * splats.colors[:, c], minlength=cell_count) for c in range(3)],
        axis=-1,
    )
    shape = (MAP_HEIGHT, MAP_WIDTH)
    return weight.reshape(shape), radius.reshape(shape), color.reshape(*shape, 3)


def _row_at(degrees_above: float) -> int:
    """The map row for a direction this many degrees above the head centre."""
    return int(round((90.0 - degrees_above) * CELLS_PER_DEGREE))


def _radians_above() -> np.ndarray:
    """For every map row: its angle above the head centre in radians (negative below it)."""
    return np.pi / 2 - (np.arange(MAP_HEIGHT) + 0.5) / MAP_HEIGHT * np.pi


def _ear_zone() -> np.ndarray:
    """True for the map cells of the two ear boxes. See EAR_AROUND_DEGREES."""
    around = np.abs((np.arange(MAP_WIDTH) + 0.5) / CELLS_PER_DEGREE - 180.0)
    rows = np.arange(MAP_HEIGHT)
    in_columns = (around > EAR_AROUND_DEGREES[0]) & (around < EAR_AROUND_DEGREES[1])
    in_rows = (rows >= _row_at(EAR_TOP_DEGREES)) & (rows < _row_at(EAR_BOTTOM_DEGREES))
    return in_rows[:, None] & in_columns[None, :]


def _blur(values: np.ndarray, size: float) -> np.ndarray:
    """Blur a globe map. Left and right edges touch (both are the back of the head)."""
    return gaussian_filter(values, size, mode=("nearest", "wrap"))


def _fill(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Fill the cells where `known` is False from the known cells around them."""
    filled = np.where(known, values, 0.0)
    have = known.astype(float)
    # Start with a very wide blur (reaches everywhere), then use narrower blurs where
    # they have enough known cells nearby. This keeps the filling close to its neighbours.
    result = np.full(values.shape, filled[known].mean())
    for size in FILL_BLUR_STEPS:
        blurred_values, blurred_have = _blur(filled, size), _blur(have, size)
        enough = blurred_have > 0.05
        result[enough] = blurred_values[enough] / blurred_have[enough]
    # Polish: let every filled cell become the average of its neighbours a few times.
    for _ in range(FILL_POLISH_ROUNDS):
        result = np.where(known, values, _blur(result, 1.5))
    return np.where(known, values, result)


def _fill_shape(radius: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Fill a map of distances from the head centre. Works like _fill, with one difference.

    Below the head centre lies the neck, and a neck goes straight down. So there we do
    not spread the distance from the head centre, but the distance from the vertical
    line through it. Spreading the first would bend the back of the neck inwards, like
    the underside of a ball.
    """
    sideways_share = np.cos(np.minimum(_radians_above(), 0.0))[:, None]
    return _fill(radius * sideways_share, known) / sideways_share


def _nearest_shown(values: np.ndarray, shown: np.ndarray) -> np.ndarray:
    """Give every cell that is not shown the value of the nearest shown cell."""
    nearest_row, nearest_column = distance_transform_edt(~shown, return_distances=False, return_indices=True)
    return values[nearest_row, nearest_column]


def _pick_colors_for_the_back(
    own_color: np.ndarray, left_end: np.ndarray, right_end: np.ndarray, random
) -> np.ndarray:
    """Return for every map cell the colour it gets if it belongs to the back of the head.

    own_color: every cell's own colour (see _nearest_shown for cells that are not shown).
    left_end, right_end: see _ends_of_shown_part.

    Every cell takes the colour of one cell that should look the same, picked at
    random. Picking at random avoids patterns that repeat, and it still gives the fine
    speckle of short hair.
    """
    shape = own_color.shape[:2]
    rows = np.arange(MAP_HEIGHT)[:, None]
    ear_top_row, ear_bottom_row = _row_at(EAR_TOP_DEGREES), _row_at(EAR_BOTTOM_DEGREES)
    is_ear_height = (rows >= ear_top_row) & (rows < ear_bottom_row)
    row_step = random.integers(0, int(ROW_STRIP_DEGREES * CELLS_PER_DEGREE), size=shape)

    # Which row a cell picks from. Most cells pick from their own row. At ear height the
    # ears are in the way: there a cell picks from the hair just above the ear boxes,
    # or from the neck just below them.
    own_row = np.broadcast_to(rows, shape)
    hair_row = np.where(is_ear_height, ear_top_row - 1 - row_step, own_row)
    neck_row = np.where(is_ear_height, ear_bottom_row + row_step, own_row)
    hair = _pick_from_sides(own_color, hair_row, left_end, right_end, random)
    neck = _pick_from_sides(own_color, neck_row, left_end, right_end, random)

    # At ear height the hair thins out towards the neck: fewer and fewer cells get hair.
    # Above the ear boxes all cells take the "hair" pick, below them the "neck" pick.
    hair_share = np.clip((ear_bottom_row - rows) / (NAPE_FADE_DEGREES * CELLS_PER_DEGREE), 0.0, 1.0)
    return np.where((random.random(shape) < hair_share)[..., None], hair, neck)


def _ends_of_shown_part(shown: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every row: the columns where the shown part of the head ends, on the left and on the right.

    Behind these columns lies the back of the head. A row where nothing is shown
    (at the very top, and below the cut of the neck) gets the ends of the nearest row
    where something is shown.
    """
    run = int(SOLID_RUN_DEGREES * CELLS_PER_DEGREE)
    solid = uniform_filter1d(shown.astype(float), size=run, axis=1, mode="constant") > SOLID_SHARE
    left_end = solid.argmax(axis=1)
    right_end = MAP_WIDTH - 1 - solid[:, ::-1].argmax(axis=1)
    has_solid = solid.any(axis=1)
    (nearest_row_with_solid,) = distance_transform_edt(~has_solid, return_distances=False, return_indices=True)
    left_end, right_end = left_end[nearest_row_with_solid], right_end[nearest_row_with_solid]
    return (
        median_filter(left_end, size=END_SMOOTHING_ROWS, mode="nearest"),
        median_filter(right_end, size=END_SMOOTHING_ROWS, mode="nearest"),
    )


def _pick_from_sides(
    own_color: np.ndarray, from_row: np.ndarray, left_end: np.ndarray, right_end: np.ndarray, random
) -> np.ndarray:
    """Pick a colour for every cell from the row `from_row`, out of the two side strips of that row.

    from_row: for every cell, the row to pick from.
    A cell that lies inside the shown part of that row takes the colour at its own column.

    A sketch of one row, seen from above and cut open at the middle of the back:

        back ........ left_end [strip] ---- face ---- [strip] right_end ........ back
             <- picks from the left strip                picks from the right strip ->
    """
    column = np.arange(MAP_WIDTH)[None, :]
    left, right = left_end[from_row], right_end[from_row]
    # Steps count cells, walking from an end towards the middle of the back.
    steps_from_left = (left - column) % MAP_WIDTH
    back_width = (left - right) % MAP_WIDTH
    is_behind_ends = steps_from_left <= back_width

    # Each side fills its half of the back. Around the middle both are mixed.
    mix = SIDE_MIX_DEGREES * CELLS_PER_DEGREE
    left_chance = np.clip(0.5 + (back_width / 2 - steps_from_left) / mix, 0.0, 1.0)
    from_left_side = random.random(from_row.shape) < left_chance
    steps_from_end = np.where(from_left_side, steps_from_left, back_width - steps_from_left)

    # Right behind the end we pick from the cells right in front of it, so the hair
    # goes on without a jump in brightness. Further behind we pick from more of the strip.
    strip_here = np.clip(
        steps_from_end, NEAR_STRIP_DEGREES * CELLS_PER_DEGREE, SIDE_STRIP_DEGREES * CELLS_PER_DEGREE
    )
    step_into_strip = (random.random(from_row.shape) * strip_here).astype(int)
    from_column = np.where(from_left_side, left + step_into_strip, right - step_into_strip)
    from_column = np.where(is_behind_ends, from_column, column) % MAP_WIDTH
    return own_color[from_row, from_column]


def _color_the_top(color: np.ndarray, random) -> np.ndarray:
    """Replace the colours of the top of the head.

    Every cell of the top takes the colour of a random cell from the ring of hair
    below it. See TOP_RING_DEGREES.
    """
    shape = color.shape[:2]
    ring_row = random.integers(_row_at(TOP_RING_DEGREES[1]), _row_at(TOP_RING_DEGREES[0]), size=shape)
    # The ring without its front: walk at least front_gap cells away from the nose.
    front_gap = int(TOP_RING_FRONT_GAP_DEGREES * CELLS_PER_DEGREE)
    steps_from_nose = random.integers(front_gap, MAP_WIDTH - front_gap, size=shape)
    ring_column = (MAP_WIDTH // 2 + steps_from_nose) % MAP_WIDTH
    is_top = np.arange(MAP_HEIGHT)[:, None] < _row_at(TOP_STARTS_AT_DEGREES)
    return np.where(is_top[..., None], color[ring_row, ring_column], color)


def _globe_positions(radius: np.ndarray) -> np.ndarray:
    """MAP_HEIGHT x MAP_WIDTH x 3: the 3D point of every map cell."""
    around = (np.arange(MAP_WIDTH) + 0.5) / MAP_WIDTH * 2 * np.pi - np.pi
    around, above = np.meshgrid(around, _radians_above())
    direction = np.stack(
        [np.cos(above) * np.sin(around), np.sin(above), np.cos(above) * np.cos(around)], axis=-1
    )
    return direction * radius[..., None]


def _make_gaussians(positions: np.ndarray, color: np.ndarray, wanted: np.ndarray) -> Splats:
    """One flat Gaussian for every wanted map cell, lying on the filled surface."""
    # The two directions along the surface: to the next column and to the next row.
    along_columns = np.roll(positions, -1, axis=1) - np.roll(positions, 1, axis=1)
    along_rows = np.gradient(positions, axis=0) * 2
    normal = np.cross(along_columns, along_rows)

    def unit(vectors: np.ndarray) -> np.ndarray:
        return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)

    first = unit(along_columns[wanted])
    third = unit(normal[wanted])
    second = np.cross(third, first)
    # The columns of this matrix are the Gaussian's own three axes.
    # SciPy gives quaternions as (x, y, z, w). The splat file uses (w, x, y, z).
    rotations = Rotation.from_matrix(np.stack([first, second, third], axis=-1)).as_quat()[:, [3, 0, 1, 2]]

    # Each Gaussian is as large as its map cell, and very thin.
    scales = np.stack(
        [
            np.minimum(np.linalg.norm(along_columns[wanted], axis=-1) / 2 * FILL_OVERLAP, FILL_MAX_SIZE_M),
            np.minimum(np.linalg.norm(along_rows[wanted], axis=-1) / 2 * FILL_OVERLAP, FILL_MAX_SIZE_M),
            np.full(int(wanted.sum()), FILL_THICKNESS_M),
        ],
        axis=-1,
    )
    return Splats(
        positions=positions[wanted].astype(np.float32),
        scales=np.maximum(scales, 1e-5).astype(np.float32),
        rotations=rotations.astype(np.float32),
        colors=np.clip(color[wanted], 0.0, 1.0).astype(np.float32),
        opacities=np.full(int(wanted.sum()), FILL_OPACITY, dtype=np.float32),
    )
