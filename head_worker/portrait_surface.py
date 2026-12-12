"""Reconstruct a short-haired head from three calibrated views, in millimetres.

The face is a surface through measured landmarks. Above the forehead and
towards the ears, intersect the three silhouettes. Only the neck attachment
and parts hidden from all three cameras need a full shape prior.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter

if __package__:
    from .portrait_camera import Camera, ORIGIN, solve_camera
else:
    from portrait_camera import Camera, ORIGIN, solve_camera


@dataclass
class Capture:
    cameras: list[Camera]
    landmarks: np.ndarray
    grid: np.ndarray
    angles: np.ndarray


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _blur_rings(grid, vertical, horizontal):
    # Each ring repeats its first vertex at the texture seam. Neighbouring
    # points there are on opposite ends of the array, just behind the head.
    blurred = gaussian_filter(grid[:, :-1], (vertical, horizontal, 0), mode=('reflect', 'wrap', 'nearest'))
    return np.concatenate([blurred, blurred[:, :1]], axis=1)


def _intersect(views, cameras):
    """Solve the six ray equations for each point. Preserve front registration."""
    equations = [cam.rays(view.points[:468, :2]) for cam, view in zip(cameras, views)]
    a, b = [np.concatenate(parts, axis=1) for parts in zip(*equations)]
    transpose = a.transpose(0, 2, 1)
    points = np.linalg.solve(transpose @ a, transpose @ b[..., None])[..., 0]
    # The eyes can look in different directions in the side shots. Estimate
    # their depth from all views, but pin the eyelids to the front camera ray.
    front, target = equations[0]
    target = target - front[:, :, 2] * points[:, 2:]
    points[:, :2] = np.linalg.solve(front[:, :, :2], target[..., None])[..., 0]
    return points + ORIGIN


def _outline(views, cameras, start, axis):
    """Find the last position on each ray that's still inside all three masks."""
    limit = np.full(start.shape[:2], 1.27)
    for camera, view in zip(cameras, views):
        mask = np.isin(view.labels, (1, 3)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        low = np.full_like(limit, .50)
        for _ in range(10):
            mid = (low + limit) * .5
            px = camera.project((start + axis * mid[..., None]).reshape(-1, 3))
            coords = px.reshape(*mid.shape, 2).astype(np.float32)
            inside = cv2.remap(mask, coords, None, cv2.INTER_NEAREST) > 0
            low = np.where(inside, mid, low)
            limit = np.where(inside, limit, mid)
    return _blur_rings(start + axis * limit[..., None], 1.45, 1.55)


def _grid(views, cameras, points, rim, angles, has_hair):
    # The vertical axis passes through the neck. Use a denser grid at the
    # front so the eyes, lips and bridge get most of the texture resolution.
    a = angles[None, :]
    ca, sa, side = np.cos(a), np.sin(a), abs(a)
    x, y, z = points.T
    z = z - 32
    theta = np.arctan2(x, z)
    radius = RBFInterpolator(np.c_[theta * 106, y], np.hypot(x, z), smoothing=38)
    left = [152, 377, 400, 378, 379, 365, 397, 288, 361]
    right = [152, 148, 176, 149, 150, 136, 172, 58, 132]
    jaw = (theta[left] - theta[right]) * .5
    if np.any(np.diff(jaw) <= 0):
        return None
    lower = np.interp(side, jaw, (y[left] + y[right]) * .5).clip(19, 61)
    face_y = lower + (181 - lower) * np.linspace(0, 1, 88)[:, None]
    face_a = np.broadcast_to(a.clip(-1.34, 1.34), face_y.shape)
    face_r = radius(np.c_[face_a.ravel() * 106, face_y.ravel()]).reshape(face_y.shape)

    # Above the brow the rays fan out from inside the cranium. On the lower
    # rings they point horizontally out from the neck axis.
    cap = np.linspace(0, np.pi / 2, 58)[1:, None]
    up = np.vstack((np.zeros_like(face_y), np.broadcast_to(np.sin(cap), (len(cap), a.size))))
    y = np.vstack((face_y, 181 + 135 * up[len(face_y):]))
    horizontal = np.sqrt(1 - up**2)
    axis = np.stack([94 * sa * horizontal, 135 * up, 119 * ca * horizontal], axis=-1)
    origin = np.zeros_like(axis) + [0, 181, 32]
    origin[:len(face_y), :, 1] = face_y
    outline = _outline(views, cameras, origin, axis)

    # Blend towards a rounded cranium where there is no rear camera.
    skull = (.84 + .16 * smooth(35, 108, y)) / np.hypot(sa / 92, ca / 119)
    skull *= 1 - .025 * smooth(167, 190, y)
    r = np.pad(face_r, ((0, len(cap)), (0, 0)), mode="edge")
    r += smooth(189, 264, y) * (skull - r)
    r += smooth(1.09, 1.34, side) * (skull - r)
    r = np.clip(r, skull * .73, skull * 1.41) * horizontal
    shape = np.stack([r * sa, y, 32 + r * ca], axis=-1)
    temple = smooth(1.04, 1.45, side) * smooth(67, 115, y)
    temple *= .46 + .54 * smooth(182, 232, y)
    crown = smooth(196, 252, y)
    weight = (temple + crown - temple * crown) * (1 - .96 * smooth(1.75, 2.4, side))
    weight *= 1 - .33 * smooth(.84, 1, up)
    shape += (outline - shape) * weight[..., None]
    shape[..., 1] -= 17 * smooth(250, 320, y) * smooth(144, 70, shape[..., 2])
    # All azimuths converge at the pole. Keep the hidden crown round while
    # retaining the measured silhouette over the forehead.
    crown = smooth(.66, .99, up) * smooth(126, 67, shape[..., 2])
    dome = 181 + 105 * up + 6 * smooth(33, 94, shape[..., 2])
    shape[..., 1] += (dome - shape[..., 1]) * crown
    blend = np.maximum(smooth(1.05, 1.5, side), smooth(174, 209, y))
    shape += .92 * blend[..., None] * (_blur_rings(shape, 3, 3) - shape)

    # An ear has a raised outer fold and a recess behind it. The intersection
    # alone would extend it into the skull all the way to the back.
    fold = smooth(1.51, .28, ((side - 1.58)/.24)**2 + ((y - 123)/34)**2)
    root = smooth(1.13, 1.53, side) * smooth(2.6, 2.1, side) * smooth(60, 79, y) * smooth(190, 148, y)
    inset = smooth(1.47, 1.77, side) * smooth(2.51, 2.1, side) * smooth(63, 92, y) * smooth(173, 146, y)
    shape += .82 * root[..., None] * (np.stack([skull * sa, y, 32 + skull * ca], -1) - shape)
    flare = 8 + 6 * smooth(1.38, 1.68, side) + 7 * smooth(94, 151, y)
    shape[..., 0] += np.sign(sa) * (fold * flare - 5 * root - 8 * inset)
    shape[..., 2] += fold * (5 * smooth(1.6, 1.38, side) - 9 * smooth(1.38, 1.66, side)) + 6 * inset
    # Taper the underside of the skull behind the ears into the neck.
    nape = smooth(1.6, 2.37, side) * smooth(159, 58, y)
    shape[..., 2] += 29 * nape
    shape[..., 0] *= 1 - .16 * nape

    # Ease the jaw into the same flat attachment used by the mannequin.
    t = np.linspace(0, 1, 19)[:-1, None, None]
    angle = np.arctan2(rim[:, 0], rim[:, 2] - 32)
    rad = np.interp(a, angle, np.hypot(rim[:, 0], rim[:, 2] - 32), period=2*np.pi)
    foot = np.stack([sa * rad, np.full_like(a, 5), ca * rad + 32], axis=-1)
    neck = foot * (1 - t) + shape[:1] * t
    neck[..., 1] += 9 * np.sin(np.pi * t[..., 0]) * smooth(1.43, .05, side)
    grid = np.concatenate([neck, shape])
    grid[1:] += (_blur_rings(grid, 1.6, 1.55) - grid)[1:] * smooth(50, 16, grid[1:, :, 1:2])
    if has_hair:
        x, y, z = grid.transpose(2, 0, 1).copy()
        wave = 1.3*np.sin(.18*x + .04*z) + .75*np.cos(.68*x - .14*z) + .72*np.cos(.78*x + .096*y)
        lift = smooth(231, 274, y) * smooth(46, 114, z)
        grid[..., 1] += 5 * smooth(210, 257, y) * smooth(90, 144, z) + lift * wave
        grid[..., 2] += lift * (3 + wave)
        grid[..., 0] += lift * x * .05
    grid[:, -1] = grid[:, 0]
    grid[-1] = grid[-1].mean(0)
    return grid


def fit_capture(views, anchors, ids, fitted, hair):
    """Use a dense surface only when a clear pair of opposing views agrees."""
    if len(views) != 3 or hair.width or min(np.ptp(v.points[:, 1]) for v in views) < 280:
        return None
    if any(np.isin(v.labels[0], (1, 3)).any() for v in views):
        return None
    cameras = [solve_camera(v, anchors, ids) for v in views]
    yaw = [c.rotation[2, 0] for c in cameras]
    if abs(yaw[0]) > .2 or min(yaw) > -.34 or max(yaw) < .34:
        return None
    if any(c.rotation[2, 2] < .52 or abs(c.rotation[2, 1]) > .35 for c in cameras):
        return None
    try:
        points = _intersect(views, cameras)
        if not np.isfinite(points).all() or np.any(points < [-118, 4, 25]) or np.any(points > [118, 243, 212]):
            return None
        if not 125 < points[454, 0] - points[234, 0] < 210 or not 158 < points[10, 1] - points[152, 1] < 220:
            return None
        for c, v in zip(cameras[1:], views[1:]):
            error = np.linalg.norm(c.project(points) - v.points[:468, :2], axis=1) * c.offset[2] / c.focal
            if np.percentile(error, 90) > 9:
                return None
        u = np.linspace(-1, 1, 289)
        angles = 1.87*u + (np.pi - 1.87)*u**5
        grid = _grid(views, cameras, points, fitted[fitted[:, 1] < 6], angles, hair.lift > 0)
    except np.linalg.LinAlgError:
        return None
    if grid is None or not np.isfinite(grid).all() or not 242 < grid[..., 1].max() < 346:
        return None
    return Capture(cameras, points, grid, angles)


def _strands(capture, view):
    """Grow tapered ribbons from measured hair only, sharing the head texture."""
    grid = capture.grid
    rows, cols = grid.shape[:2]
    rng = np.random.default_rng(42)
    n = 1150
    start = rng.uniform(-.305, .305, (n, 1))
    v0 = rng.uniform(.717, .849, (n, 1)) - .14 * abs(start)
    length = rng.uniform(.047, .128, (n, 1)) * (1 - 2.6 * abs(start))
    t = np.linspace(0, 1, 10)[None, :]
    u = .5 + start + t * rng.uniform(-.033, .061, (n, 1)) + np.sin(t * np.pi) * rng.normal(0, .01, (n, 1))
    coords = np.stack([u, v0 + length * t], -1)
    uv = (coords * [cols - 1, rows - 1]).astype(np.float32)
    center = cv2.remap(grid, uv, None, cv2.INTER_LINEAR)
    root = center[:, 0]
    px = capture.cameras[0].project(root).astype(np.float32)
    label = cv2.remap(view.labels, px[:, None, :], None, cv2.INTER_NEAREST)[:, 0]
    keep = (root[:, 1] > 214) & (root[:, 2] > 45) & (label == 1)
    if not np.any(keep):
        return None
    normal = np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0))
    normal /= np.maximum(1e-5, np.linalg.norm(normal, axis=2, keepdims=True))
    normal = cv2.remap(normal, uv, None, cv2.INTER_LINEAR)
    lift = rng.uniform(1, 5, (n, 1)) * (1 - smooth(.14, .28, abs(start)) * .68)
    center += normal * (np.sin(t * 2.85) * lift - .73)[..., None]
    right = np.cross(np.gradient(center, axis=1), normal)
    right /= np.maximum(1e-5, np.linalg.norm(right, axis=2, keepdims=True))
    right *= rng.uniform(.07, .27, (n, 1, 1)) * (1 - .86 * t[..., None])
    points = np.stack([center - right, center + right], 2)[keep]
    strand_uv = np.repeat(coords[keep], 2, axis=1)
    a = np.arange(points.size // 3).reshape(len(points), -1)[:, :-2:2].ravel()
    faces = np.vstack([np.c_[a, a+1, a+2], np.c_[a+2, a+1, a+3]])
    return points.reshape(-1, 3), strand_uv.reshape(-1, 2), faces


def topology(capture, view):
    """Join the rings, using a fan at the crown to avoid zero-area triangles."""
    grid = capture.grid
    rows, cols = grid.shape[:2]
    indices = np.arange(rows * cols).reshape(rows, cols)
    a, b = indices[:-2, :-1].ravel(), indices[1:-1, :-1].ravel()
    top = indices[-2, :-1]
    faces = np.vstack([np.c_[a, a+1, b], np.c_[b, a+1, b+1], np.c_[top, top+1, top+cols]])
    uv = np.stack(np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows)), axis=-1)
    vertices = grid.reshape(-1, 3)[:-1]
    uv = uv.reshape(-1, 2)[:-1]
    strands = _strands(capture, view)
    if strands is not None:
        points, strand_uv, triangles = strands
        faces = np.vstack([faces, triangles + len(vertices)])
        vertices = np.vstack([vertices, points])
        uv = np.vstack([uv, strand_uv])
    # In a very close shot the tracked points along the outline move as the
    # head turns. Limit the resulting width change in the longer studio lens.
    # Keep the central features and neck socket fixed, and retain the original
    # grid for projecting the textures from the calibrated cameras.
    p = capture.landmarks
    observed = view.points[:, :2]
    ratio = np.linalg.norm(observed[454] - observed[234]) / max(1, np.linalg.norm(observed[10] - observed[152]))
    width = p[454, 0] - p[234, 0]
    excess = 1 - ratio * (p[10, 1] - p[152, 1]) / width
    correction = smooth(700, 350, capture.cameras[0].offset[2]) * np.clip(.52 * excess, 0, .085)
    if correction:
        vertices = vertices.copy()
        x, y, _ = vertices.T
        x *= 1 - correction * smooth(42, 75, abs(x)) * smooth(5, 50, y)
    return faces, uv, vertices
