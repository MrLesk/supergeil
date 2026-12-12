"""Fit swept short hair to a measured hairline and the surface of the fitted skull.

The rest of the head, including the closely cropped sides, keeps its own texture.
Distances are millimetres until the final conversion to glTF metres.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import QhullError
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


@dataclass
class _Sweep:
    x: np.ndarray
    root: np.ndarray
    top: np.ndarray
    drift: float
    crest: float
    colour: np.ndarray
    rgb: np.ndarray


def _profile(view):
    """Express mask pixels in the portrait plane, removing roll and image scale."""
    brow = view.points[10, :2]
    down = view.points[152, :2] - brow
    length = np.linalg.norm(down)
    if length < 60:
        return None
    scale = length / 190
    down /= length
    right = np.array([down[1], -down[0]])
    y, x = np.where(view.labels == 1)
    if len(y) < 100 or np.count_nonzero(y == 0) > 3 * scale:
        return None
    delta = (np.column_stack([x, y]) - brow) / scale
    return delta @ right, 213 - delta @ down, view.rgb[y, x], scale, right, down


def _measure(views):
    front = views[0]
    profile = _profile(front)
    if profile is None:
        return None
    x, y, pixels, scale, right, down = profile
    # Require a central raised section and shorter sides. A full hair cap or
    # an incomplete view of the crown cannot establish the shape of the quiff.
    centre = (abs(x) < 36) & (y > 190)
    if centre.sum() < 800 * scale**2:
        return None
    bottom, peak = np.percentile(y[centre], [3, 99])
    span = peak - bottom
    if not (20 < span < 66 and bottom > 205 and peak > 256):
        return None
    sides = (abs(x) > 48) & (y < bottom - 8) & (y > 150)
    if sides.sum() > .52 * centre.sum():
        return None
    # Find an unbroken band of columns with enough hair to support a raised top.
    bins = np.arange(-66, 67, 2)
    root = np.full(len(bins), np.nan)
    top = root.copy()
    for i, u in enumerate(bins):
        selected = y[(abs(x - u) <= 1.5) & (y > bottom - 20)]
        if len(selected) > 8:
            root[i], top[i] = np.percentile(selected, [3, 98])
    active = np.where(top - root > .41 * span)[0]
    if len(active) < 25 or np.ptp(bins[active]) > 120 or np.max(np.diff(active)) > 3:
        return None
    columns = bins[active]
    root = gaussian_filter1d(root[active], 1.5)
    top = gaussian_filter1d(top[active], 1.5)
    # Sample the observed hair from root to crest. Prevent edge samples from
    # importing the room or skin by replacing out-of-mask pixels with hair tone.
    u = np.linspace(columns[0], columns[-1], 640)
    t = np.linspace(.075, .92, 256)[:, None]
    h = (1 - t) * np.interp(u, columns, root) + t * np.interp(u, columns, top)
    coords = front.points[10, :2] + scale * (u[:, None]*right + (213-h[..., None])*down)
    coords = coords.astype(np.float32)
    rgb = cv2.remap(front.rgb, coords, None, cv2.INTER_LINEAR)
    mask = cv2.remap((front.labels == 1).astype(np.float32), coords, None, cv2.INTER_LINEAR)
    rgb[mask < 1] = np.median(pixels[centre], axis=0)
    # The dominant direction of the strands is perpendicular to the strongest
    # intensity gradient. Fit it only in the hair, away from the silhouette.
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dy, dx = np.gradient(cv2.GaussianBlur(grey, (5, 5), .95)[20:-20, 45:-45])
    a, b = np.mean(dx*dx - dy*dy), -2 * np.mean(dx*dy)
    direction = .5 * np.arctan2(b, a)
    energy = np.mean(dx*dx + dy*dy)
    if energy < 1 or np.hypot(a, b) < .09 * energy or abs(direction) > 1.35:
        return None
    drift = np.clip(np.sin(direction) * span, -21, 21)
    # Use the angled views to distinguish the front crest from the skull apex.
    # Compensate for yaw, then constrain the estimate to the front of the scalp.
    depths = []
    colours = [np.percentile(pixels[centre], 31, axis=0)]
    for view in views[1:]:
        data = _profile(view)
        yaw = view.rotation[0, 2]
        if data is None or abs(yaw) < .28:
            continue
        sx, sy, pixels, *_ = data
        high = sy > np.percentile(sy, 91)
        if high.sum() < 20:
            continue
        depths.append(np.median(sx[high]) / yaw)
        colours.append(np.percentile(pixels[sy > np.percentile(sy, 60)], 29, axis=0))
    crest = np.clip(-np.median(depths) * .39, 18, 49) if depths else 32
    return _Sweep(columns, root, top, drift, crest, np.median(colours, axis=0), rgb)


def _texture(sweep, rng, views, anchors, grid, tone):
    """Keep local strand detail, correcting broad light differences between views."""
    rgb = sweep.rgb.astype(np.float32)
    # Keep bright isolated fibres and the broad direction of the combing.
    # A local exposure adjustment attenuates the photographer's overhead light
    # without removing the softer changes in colour between clumps.
    light = cv2.GaussianBlur(rgb, (0, 0), 23)
    target = sweep.colour * .91
    balanced = rgb * ((target + 13) / (light + 13))**.55
    height, width = 640, rgb.shape[1]
    t, u = np.mgrid[0:1:complex(height), -1:1:complex(width)]
    # Continue the colour and flow past the visible crest with fine strands.
    grain = np.zeros_like(u)
    for size, strength in [(15, .12), (83, .12), (426, .18)]:
        streak = rng.normal(size=(6, size)).astype(np.float32)
        grain += strength * cv2.resize(streak, (width, height), interpolation=cv2.INTER_CUBIC)
    # Map the photographed strands over the rising portion of the quiff. Sample
    # across the sweep in head space, so the sideways motion is applied once.
    x, y = cv2.resize(grid[..., :2], (width, height)).transpose(2, 0, 1)
    column = (x - sweep.x[0]) / np.ptp(sweep.x)
    progress = (y - y[0]) / np.maximum(1, y.max(0) - y[0])
    uv = np.stack([column*(width-1), np.minimum(progress, 1)*255], axis=2).astype(np.float32)
    close = cv2.remap(balanced.astype(np.float32), uv, None, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT_101)
    visible = np.clip((.39 - t) / .17, 0, 1)
    visible *= np.clip((np.minimum(column, 1-column) + .13)*4.2, 0, 1)
    # Preserve the darker central roots and let the sides blend into the crop.
    fade = .21 * np.abs(u)**6 + .20*t
    base = sweep.colour * (.82 + fade + .72 * grain)[..., None]
    base += (close - base) * visible[..., None] * .95

    # Extend the real hairline into the first few millimetres of the mesh.
    # This uses exactly the same camera as the neighbouring forehead.
    if __package__:
        from .head_pipeline import _camera
    else:
        from head_pipeline import _camera
    roots = np.zeros_like(base)
    weight = np.zeros_like(u)
    for i, view in enumerate(views):
        mapped = _camera(view, anchors, grid.reshape(-1, 3))
        xy = cv2.resize(mapped.reshape(*grid.shape[:2], 2).astype(np.float32), (width, height))
        source = cv2.remap(view.rgb, xy, None, cv2.INTER_LINEAR)
        mask = cv2.remap(np.isin(view.labels, (1, 3)).astype(np.float32), xy, None, cv2.INTER_LINEAR)
        side = 4 * (u * view.rotation[2, 0]).clip(min=0)**2 if i else 1
        contribution = side * (mask == 1)
        balance = np.clip(views[0].skin / np.maximum(1, view.skin), .76, 1.32)
        roots += contribution[..., None] * source * balance
        weight += contribution
    roots /= np.maximum(1e-6, weight[..., None])
    starts = (.061 + .19 * u**4) * np.clip(1 + .7*grain, .7, 1.3)
    amount = np.exp(-(t/starts)**2) * np.clip(weight*2, 0, 1)
    edge = np.clip((abs(u)**6 + t**2) * 1.3 - .36, 0, 1)
    base += edge[..., None] * (tone * (1 + .3*grain[..., None]) - base)
    # At grazing angles a bright patch of temple can cover the entire side.
    # Ease the skin highlight into the same short crop as the base mesh.
    temple = np.clip((abs(u) - .66) / .32, 0, 1)[..., None]
    limit = (1 - temple) * views[0].skin * 1.09 + temple * tone
    base += amount[..., None] * (np.minimum(roots, limit) - base)
    base += rng.normal(0, 3.2, size=(height, width, 1))
    # Taper the density along the real growth direction. The individual
    # strands meet the scalp at slightly different heights at the temples.
    reach = np.clip(t / (.063 + .25 * u**6), 0, 1)
    exposure = np.clip((1 - abs(u)) / .26, 0, 1)
    fade_back = np.clip((.79 - t) / .26, 0, 1)
    alpha = np.clip(1.6 * reach * exposure * fade_back + .68 * grain - .28, 0, 1)
    return Image.fromarray(np.dstack((base, alpha * 255)).clip(0, 255).astype(np.uint8))


def _grid(sweep, fitted):
    """Trace the hairline on the actual skull and lift the hair above the forehead."""
    crown = fitted[fitted[:, 1] > 175]
    if len(crown) < 4:
        return None
    try:
        surface = LinearNDInterpolator(crown[:, [0, 2]], crown[:, 1])
    except QhullError:
        return None
    v, u = np.mgrid[0:1:61j, -1:1:113j]
    lateral = np.linspace(max(-73, sweep.x[0] - 23), min(73, sweep.x[-1] + 23), u.shape[1])
    line = np.interp(lateral, sweep.x, sweep.root) - 1 - 20 * u[0]**6
    line += (1 - u[0]**2) * (.6 * np.sin(.93 * lateral) + .43 * np.cos(1.7 * lateral))
    # Find the front intersection of the measured hairline with the skull.
    z_scan = np.arange(15, 161, dtype=float)
    y_scan = surface(lateral[:, None], z_scan[None, :])
    front = gaussian_filter1d(np.max(np.where(y_scan >= line[:, None], z_scan, 0), axis=1), 1.5)
    if np.any(front < 47):
        return None

    side = np.maximum(0, 1 - u**2)
    flow = np.sin(np.pi * v)
    x = lateral * (1 - .06 * v) + sweep.drift * flow**.82 * side
    travel = np.maximum(60, front + 14 * side)
    z = front - travel * v
    scalp = surface(x, z)
    if not np.isfinite(scalp).all():
        return None
    # Follow the lower skull on either side while keeping the lifted crest
    # broad over the forehead. Measure its height where the hair lands after
    # sweeping sideways, since the skull drops towards the temples.
    peak = np.interp(.64 * lateral, sweep.x, sweep.top)
    depth = np.clip(front - sweep.crest, 51, 125)
    crest_x = lateral + .68 * sweep.drift * side[0]
    height = np.clip(peak - surface(crest_x, depth) + 6.5, 6, 43)
    profile = (1 - np.exp(-v/.085)) * np.exp(-((front - z - sweep.crest)/45)**2)
    wave = u + .036*np.sin(8*u + 5*v) + .028*np.cos(6*u - 9*v)
    ridge = 2.1*np.sin(15*wave + 5*v) + .78*np.sin(43*wave) + .6*np.sin(82*u - 8*v)
    lift = (height + ridge) * profile * (1 - u**6)**1.05
    x += (8.5 * u + 2.3 * np.sin(11*wave + v*9)) * side * profile
    y = scalp + lift - 2 - 4 * np.clip((v - .45) / .2, 0, 1)
    # Roll away from the head before brushing backwards. Bury the ends of the
    # surface below the skin at the roots and outer edges.
    falloff = np.exp(-((v - .135)/.155)**2)
    z += (14 + ridge) * (1 - np.exp(-v/.055)) * falloff * side
    z += (.95*ridge*side - 3.4) * np.exp(-v/.065)
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(z).all()):
        return None
    return np.stack((x, y, z), axis=2), np.stack(((u+1)*.5, 1-v), axis=2)


def _faces(rows, cols):
    ids = np.arange(rows * cols).reshape(rows, cols)
    i = ids[:-1, :-1].ravel()
    j = i + cols
    return np.vstack([np.column_stack((i, i+1, j)), np.column_stack((j, i+1, j+1))])


def _along_surface(grid, col, row):
    # Subpixel interpolation keeps the ends of the tapered strands distinct.
    x = col.astype(int)
    y = row.astype(int)
    a = (col - x)[..., None]
    b = (row - y)[..., None]
    return ((1 - b) * ((1 - a) * grid[y, x] + a * grid[y, x+1])
            + b * ((1 - a) * grid[y+1, x] + a * grid[y+1, x+1]))


def _strands(grid, uv, rng):
    """Taper small groups of strands over the top, with a few fine flyaways."""
    rows, cols = grid.shape[:2]
    vertices, coords, faces = [grid.reshape(-1, 3)], [uv.reshape(-1, 2)], [_faces(rows, cols)]
    offset = len(vertices[0])
    dx = np.gradient(grid, axis=1)
    dy = np.gradient(grid, axis=0)
    normals = np.cross(dx, dy)
    normals /= np.maximum(1e-6, np.linalg.norm(normals, axis=2, keepdims=True))
    # The first pass adds narrow rounded groups, the second isolated strands.
    # Half widths are fractions of the full surface width.
    for count, thickness, steps, width in [(122, .0038, 14, 3), (185, .0011, 15, 2)]:
        t, w = np.mgrid[0:1:complex(steps), -1:1:complex(width)]
        patches = _faces(steps, width)
        for i in range(count):
            start = rng.uniform(.006, .17)
            v = start + t * rng.uniform(.18, .66)
            u = (i + rng.random()) / count
            u = u + t * rng.normal(0, .034) + np.sin(t*7 + i)*.008 + thickness*w*(1 - .95*t)
            if np.min(u) < 0 or np.max(u) >= 1:
                continue
            pos = _along_surface(grid, u * (cols-1), v * (rows-1))
            n = _along_surface(normals, u * (cols-1), v * (rows-1))
            lift = np.sin(t*np.pi) * rng.uniform(1, 2.6 if width > 2 else 4.1)
            lift *= 1 - (2*u - 1)**4
            lift -= 1
            if width > 2:
                lift -= w**2 * .42
            vertices.append((pos + n * lift[..., None]).reshape(-1, 3))
            coords.append(np.column_stack([u.ravel(), 1-v.ravel()]))
            faces.append(patches + offset)
            offset += t.size
    return np.vstack(vertices), np.vstack(coords), np.vstack(faces)


def build_short_hair(views, fitted, anchors, hair):
    """Return a separate hair mesh for a measured quiff, otherwise keep the base texture."""
    if not views or hair.width:
        return None
    sweep = _measure(views)
    if sweep is None:
        return None
    surface = _grid(sweep, fitted)
    if surface is None:
        return None
    rng = np.random.default_rng(42)
    vertices, uv, faces = _strands(*surface, rng)
    image = _texture(sweep, rng, views, anchors, surface[0], hair.tone)
    material = PBRMaterial(baseColorTexture=image, roughnessFactor=.86, metallicFactor=0,
                           alphaMode="BLEND", doubleSided=True)
    return trimesh.Trimesh(vertices/1000, faces, process=False,
                           visual=TextureVisuals(uv=uv, material=material))
