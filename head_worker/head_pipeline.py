"""Build a three-view surface or fit the shipped CC0 head, then bake the photos locally.

The reference coordinates below are in millimetres, relative to the rig's weld
base. Only the exported mesh and feature centres are converted to metres.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import RLock
import time

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

if __package__:
    from .portrait_camera import solve_camera, triangulate
    from .portrait_surface import fit_capture, topology, smooth as _smooth
    from .short_hair import build_short_hair
else:
    from portrait_camera import solve_camera, triangulate
    from portrait_surface import fit_capture, topology, smooth as _smooth
    from short_hair import build_short_hair

register_heif_opener()
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REFERENCE = ROOT / "web/public/mannequins/male_realistic.glb"
ROLES = ("front", "left", "right")
LOCK = RLock()


class PortraitError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@lru_cache(maxsize=1)
def _models():
    detector = MODEL_DIR / "face_landmarker.task"
    segmenter = MODEL_DIR / "selfie_multiclass_256x256.tflite"
    if not detector.is_file() or not segmenter.is_file():
        raise PortraitError("missing_models", "Run .venv/bin/python head_worker/setup_models.py before building a head.")
    vision = mp.tasks.vision
    return (
        vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(detector)),
            num_faces=2, output_facial_transformation_matrixes=True,
        )),
        vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(segmenter)),
            output_category_mask=True, output_confidence_masks=False,
        )),
    )


def model_loaded():
    return _models.cache_info().currsize > 0


def preload():
    try:
        with LOCK:
            _models()
    except PortraitError as error:
        # Keep the worker available for clothing jobs while the user sets up the models.
        print(f"[head_worker] {error}", flush=True)


def segment_portrait(rgb: np.ndarray) -> np.ndarray:
    """Return labels for background, hair, body, face, clothes and accessories (0–5)."""
    with LOCK:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        mask = _models()[1].segment(image).category_mask
        return mask.numpy_view().reshape(rgb.shape[:2]).copy()


@dataclass
class View:
    rgb: np.ndarray
    labels: np.ndarray
    points: np.ndarray
    rotation: np.ndarray
    skin: np.ndarray
    focal_mm: float | None = None

    @property
    def facing(self):
        return self.rotation[2, 2]


def _focal_length(source):
    """Use only the 35 mm equivalent focal length. Discard all other metadata."""
    try:
        value = float(source.getexif().get_ifd(34665).get(41989, 0))
        return value if 16 <= value <= 150 else None
    except (OSError, ValueError, TypeError, SyntaxError, OverflowError):
        return None


def _read_view(path):
    try:
        with Image.open(path) as source:
            if source.width * source.height > 60_000_000:
                raise PortraitError("invalid_photo", "Please use a smaller photo.")
            focal_mm = _focal_length(source)
            source.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            rgb = np.array(ImageOps.exif_transpose(source).convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise PortraitError("invalid_photo", "Use a JPEG, PNG or HEIC photo.") from error
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    with LOCK:
        detected = _models()[0].detect(image)
    if not detected.face_landmarks:
        raise PortraitError("no_face", "Use a photo with a clear view of your face.")
    if len(detected.face_landmarks) > 1:
        raise PortraitError("multiple_faces", "Use a photo with just one person.")
    h, w = rgb.shape[:2]
    points = np.array([(p.x, p.y, p.z) for p in detected.face_landmarks[0]]) * [w, h, w]
    if np.ptp(points[:, 0]) < 100:
        raise PortraitError("face_too_small", "Move closer to the camera.")
    labels = segment_portrait(rgb)
    face = rgb[labels == 3]
    if len(face) < 100:
        raise PortraitError("no_face", "The face is obscured. Try even lighting.")
    return View(rgb, labels, points, detected.facial_transformation_matrixes[0][:3, :3],
                np.percentile(face, 64, axis=0), focal_mm)


def _preview(view):
    centre = view.points[[10, 152], :2].mean(axis=0)
    size = max(np.ptp(view.points[:, :2], axis=0)) * 1.65
    x, y = np.round(centre - [size / 2, size * .565]).astype(int)
    visible = np.isin(view.labels, (1, 3))
    rgba = Image.fromarray(np.where(visible[..., None], view.rgb, 0))
    alpha = visible.astype(np.uint8) * 255
    rgba.putalpha(Image.fromarray(cv2.GaussianBlur(alpha, (5, 5), 1)))
    return rgba.crop((x, y, x + int(size), y + int(size))).resize((512, 512), Image.Resampling.LANCZOS)


# MediaPipe point IDs paired with neutral landmarks on DefaultHead_male_Mesh.
# The same neutral base is fitted to every portrait, independently of body type.
ANCHORS = {
    152: (0, 24, 140), 199: (0, 44, 155), 17: (0, 65, 160), 13: (0, 75, 163),
    0: (0, 82, 164), 2: (0, 101, 163), 1: (0, 107, 172), 4: (0, 114, 175), 6: (0, 143, 156),
    168: (0, 158, 151), 10: (0, 213, 139),
}
for left, right, x, y, z in [
    (33, 263, 50, 147, 130), (133, 362, 19, 146, 141), (159, 386, 34, 154, 142),
    (145, 374, 35, 142, 142), (105, 334, 46, 171, 144), (61, 291, 31, 74, 151),
    (98, 327, 18, 106, 157), (239, 459, 10, 106, 164), (234, 454, 77, 124, 65), (127, 356, 79, 146, 65),
    (172, 397, 59, 61, 83), (148, 377, 19, 29, 131), (70, 300, 58, 163, 128),
    (50, 280, 47, 115, 137), (54, 284, 67, 199, 98),
]:
    ANCHORS[left] = (-x, y, z)
    ANCHORS[right] = (x, y, z)
NEUTRAL = np.array(list(ANCHORS.values()), dtype=float)
IDS = list(ANCHORS)


def _canonical(view):
    # Reverse the measured head pose. Image axes point down and into the picture.
    p = ((view.points - view.points[4]) * [1, -1, -1]) @ view.rotation
    height = p[10, 1] - p[152, 1]
    if not np.isfinite(height) or height < 1:
        raise PortraitError("need_front", "Include a clear front view.")
    p *= 190 / height
    p[:, 0] *= np.clip(np.ptp(p[:, 0]), 148, 169) / max(np.ptp(p[:, 0]), 1)
    p[:, 1] += 24 - p[152, 1]
    p[:, 2] += 175
    return p[IDS]


def _eye_surfaces(reference, original):
    """Cover both empty eye sockets with convex patches under the eyelids.

    The body asset has no eyeballs. Leaving the socket exposed stretches an
    eye photograph deep into the head, especially in three-quarter views.
    """
    vertices = [original]
    faces = [reference.faces]
    uv = [_uv_layout(reference)]
    y, x = np.mgrid[132:165:17j, 11:58:25j]
    # Fit the edges behind the eyelids and keep the corneal bulge visible.
    z = 143 - .32 * (x - 32) - .032 * (x - 32)**2 - .068 * (y - 148)**2
    for side in (-1, 1):
        ids = np.arange(x.size).reshape(x.shape) + sum(map(len, vertices))
        a, b = ids[:-1, :-1].ravel(), ids[1:, 1:].ravel()
        patch = np.vstack([np.column_stack([a, a + 1, b]), np.column_stack([b, b - 1, a])])
        faces.append(patch[:, ::-1] if side < 0 else patch)
        vertices.append(np.column_stack([side * x.ravel(), y.ravel(), z.ravel()]))
        # Reserve the unused bottom edge of each half of the head atlas.
        uv.append(np.column_stack([.04 + .25 * (side + 1) + (x.ravel() - 11) * .002,
                                   .02 + (y.ravel() - 132) * .004]))
    return np.vstack(vertices), np.vstack(faces), np.vstack(uv)


@dataclass
class Hair:
    tone: np.ndarray
    width: float
    lift: float
    texture: np.ndarray | None


def _hair(view):
    """Measure the crown and recover two strips of texture from longer styles."""
    y, x = np.nonzero(view.labels == 1)
    scale = 190 / max(1, view.points[152, 1] - view.points[10, 1])
    if len(x) * scale**2 < 450:
        return Hair(view.skin, 0, 0, None)
    tone = np.percentile(view.rgb[y, x], 40, axis=0)
    height = 24 + (view.points[152, 1] - y) * scale
    lift = np.clip(np.percentile(height, 99) - 265, 0, 24)
    long = np.count_nonzero((height > 0) & (height < 110)) * scale**2 > 2200
    if not long:
        return Hair(tone, 0, .35 * lift, None)

    # Read each side independently. Follow the measured outline row by row to
    # keep the user's curls and highlights, excluding face, clothes and background.
    strips = []
    centre = view.points[1, 0]
    width = np.clip(np.percentile(abs(x - centre), 90) * scale, 95, 131)
    for sign in (-1, 1):
        strip = np.zeros((640, 256, 3), dtype=np.uint8)
        valid = []
        rows = (view.points[152, 1] - np.linspace(216, -26, len(strip)) / scale).round().astype(int)
        for i, row in enumerate(rows):
            if not 0 <= row < len(view.labels):
                continue
            columns = np.flatnonzero(view.labels[row] == 1)
            columns = columns[(columns - centre) * sign > 0][::sign]
            if len(columns) * scale < 8:
                continue
            samples = np.linspace(.13, .80, strip.shape[1]) * (len(columns) - 1)
            strip[i] = view.rgb[row, columns[samples.round().astype(int)]]
            valid.append(i)
        if valid:
            missing = np.setdiff1d(np.arange(len(strip)), valid)
            strip[missing] = strip[np.interp(missing, valid, valid).astype(int)]
            # Reduce directional room lighting without losing real strand details.
            patch = cv2.resize(strip, (16, 40), interpolation=cv2.INTER_AREA).astype(np.float32)
            local = cv2.resize(cv2.GaussianBlur(patch, (7, 7), 2), strip.shape[1::-1])
            corrected = strip * np.clip((tone + 8) / (local + 8), .5, 1.6)**.72
            strips.append(np.clip(corrected, 0, 255).astype(np.uint8))
    if not strips:
        return Hair(tone, 0, .35 * lift, None)
    panel = np.hstack([strips[0], strips[-1][:, ::-1]])
    texture = np.hstack([panel, panel[:, ::-1], panel])
    return Hair(tone, width, lift, texture)


def _long_hair(hair):
    """A draped, wavy layer around the nape, terminating above the rig seam."""
    t, u = np.mgrid[0:1:65j, 0:1:185j]
    edge = .80 + .17 * np.cos(4 * t) + .038 * np.sin(21 * t + u * 5)
    angle = edge + (2 * np.pi - 2 * edge) * u
    wave = np.sin(102*u + 3*np.sin(8*t + u * 19)) + .5*np.sin(237*u + 12*t)
    radius = np.sqrt(np.clip(1 - ((.39 - t).clip(0) / .40)**2, 0, 1))
    w = radius * (92 + t * (hair.width - 92) + 5*wave)
    x = w * np.sin(angle)
    y = (266 + hair.lift) * (1 - t) + t * (35 + np.sin(u * 59) * 6 + wave * 5)
    z = 39 + radius * (115 + t * 10 + wave * 5) * np.cos(angle)
    # Curve the edges inwards, so there is no straight paper-thin edge by the cheeks.
    rim = _smooth(.065, 0, np.minimum(u, 1-u))
    x *= 1 - .16 * rim
    z -= rim * 15
    # Roll the lower edge back under the hair and separate the ends of the locks.
    taper = _smooth(.91, 1, t)
    z += taper * (29 - z) * .15
    x *= 1 - .09 * taper
    ids = np.arange(t.size).reshape(t.shape)
    a, b = ids[:-1, :-1].ravel(), ids[1:, 1:].ravel()
    faces = np.vstack([np.column_stack([a, b, a+1]), np.column_stack([a, b-1, b])])
    # Let loose locks fall in front of the thicker layer. Their texture follows
    # the same photograph, with a different end and curl for each lock.
    vertices = [np.column_stack([x.ravel(), y.ravel(), z.ravel()])]
    texcoords = [np.column_stack([u.ravel(), 1-t.ravel()])]
    patches = [faces]
    offset = t.size
    for i, start in enumerate(np.linspace(0, 1, 23).round(3)):
        centre = round(start * (t.shape[1] - 7))
        section = np.s_[:, centre:centre + 7]
        across = np.linspace(-1, 1, 7)
        along = t[section]
        arc = angle[section]
        curl = np.sin(i * 5 + along * 15) * 4
        reach = _smooth(.08, .55, along)
        bulge = ((1 - across**2) * 8 + curl - 3) * reach - 2 * (1 - reach)
        taper = .89 * _smooth(.68, 1, along)
        dx = bulge * np.sin(arc) + curl * reach
        dz = bulge * np.cos(arc)
        lock_x = x[section] + dx
        lock_z = z[section] + dz
        lock_x -= (lock_x - lock_x[:, 3:4]) * taper
        lock_z -= (lock_z - lock_z[:, 3:4]) * taper
        lock_y = y[section] - taper * (4 + 4*np.cos(23*i)) * (1 - across**2)
        vertices.append(np.column_stack([lock_x.ravel(), lock_y.ravel(), lock_z.ravel()]))
        texcoords.append(np.column_stack([u[section].ravel(), 1-along.ravel()]))
        indices = np.arange(arc.size).reshape(arc.shape) + offset
        a, b = indices[:-1, :-1].ravel(), indices[1:, 1:].ravel()
        patches.extend([np.column_stack([a, b, a+1]), np.column_stack([a, b-1, b])])
        offset += arc.size
    image = Image.fromarray(hair.texture)
    material = PBRMaterial(baseColorTexture=image, roughnessFactor=.87, metallicFactor=0, doubleSided=True)
    return trimesh.Trimesh(np.vstack(vertices) / 1000, np.vstack(patches),
                           visual=TextureVisuals(uv=np.vstack(texcoords), material=material),
                           process=False)


def _fit(views, hair):
    measured = _canonical(views[0])
    measured[:, 2] = np.median([_canonical(v)[:, 2] for v in views], axis=0)
    # Repeated front views do not provide enough parallax to recover depth.
    multi = np.ptp([v.rotation[2, 0] for v in views]) > .23
    if multi:
        measured = triangulate(views, measured, IDS)
    trust = [.96, .93, .73] if multi else [.88, .85, .44]
    shift = np.clip(measured - NEUTRAL, [-15, -14, -16], [15, 14, 16]) * trust
    reference = trimesh.load(REFERENCE, process=False).geometry["DefaultHead_male_Mesh"]
    original = (np.asarray(reference.vertices) - [0, 1.532, 0]) * 1000
    original, faces, uv = _eye_surfaces(reference, original)
    # Pin the neck, cranium and ear roots. A thin-plate spline smoothly interpolates
    # the displacements between the measured points, including around eyes and lips.
    fixed = np.array([(x, y, z) for x in (-65, 0, 65)
                      for y, z in [(6, 74), (8, -20), (126, 28), (210, -30), (248, 75)]])
    warp = RBFInterpolator(np.vstack([NEUTRAL, fixed]),
                           np.vstack([shift, np.zeros_like(fixed)]), smoothing=85)
    fitted = original + warp(original) * _smooth(7, 45, original[:, 1:2])
    x, y, z = original.T
    crown = _smooth(193, 265, y)
    fitted[:, 1] += hair.lift * crown * (.68 + .32 * np.cos(.030*x) * np.sin(.016*z))
    fitted[:, 0] += (.002 * hair.lift + .052) * x * _smooth(158, 225, y)
    # Ease the neck into the back of the jaw while preserving the original weld ring.
    neck = _smooth(8, 41, y) * _smooth(105, 51, y) * _smooth(107, 66, z)
    fitted[:, 0] -= .103 * x * neck
    # Locate the ear roots near the eye line. Preserve the folds of the outer ear.
    ear = _smooth(64, 82, abs(x)) * _smooth(88, 59, z) * _smooth(79, 105, y) * _smooth(177, 157, y)
    fitted[:, 0] -= np.sign(x) * 3.2 * ear * _smooth(78, 95, abs(x))
    fitted[:, 1] += 10.5 * ear
    # Retain the bridge while softening the projecting tip of the reference nose.
    nose = _smooth(26, 10, abs(x)) * _smooth(148, 169, z) * _smooth(90, 104, y)
    fitted[:, 2] -= (.9 if multi else 3) * nose
    # Lift the cheekbones separately from the photographic shading and round
    # off the front of the chin where the mandible meets the neck.
    malar = np.exp(-((abs(x) - 48) / 23)**2 - ((y - 119) / 17)**2)
    fitted[:, 2] += 2.2 * malar * _smooth(94, 128, z)
    fitted[:, 2] += 2.5 * _smooth(61, 36, y) * _smooth(105, 150, z)
    # Keep the nasal tip relative to the measured wings. The template nostrils
    # turn up much more sharply than the corresponding photo landmarks.
    wings = measured[[IDS.index(98), IDS.index(327)], 1].mean()
    tip_height = measured[IDS.index(1), 1] - wings
    fitted[:, 1] -= np.clip(8 - tip_height, 0, 6) * nose * _smooth(140, 110, y)
    # The reference lips are slightly parted. Close the gap for a measured
    # neutral mouth without collapsing the mesh or changing open expressions.
    points = views[0].points[:, :2]
    gap = np.linalg.norm(points[13] - points[14]) * 190 / max(1, np.linalg.norm(points[152] - points[10]))
    seam = 75 - .0015 * x**2
    lips = _smooth(36, 24, abs(x)) * _smooth(139, 151, z) * _smooth(6, 1.7, abs(y - seam))
    fitted[:, 1] -= .94 * _smooth(2, 0, gap) * (y - seam) * lips
    if multi:
        _refine_surface(fitted, measured)
    return faces, uv, fitted, NEUTRAL + warp(NEUTRAL)


def _refine_surface(fitted, measured):
    """Round transitions between the fitted landmarks and the template surface."""
    x, y, z = fitted.T.copy()
    # A phone camera exaggerates changes in width near the silhouette. Ease
    # only the excess spread of the outer face, keeping eye separation intact.
    temple = measured[[IDS.index(127), IDS.index(356)], 0]
    spread = np.clip((np.ptp(temple) - 158) / 17, 0, 1)
    contour = _smooth(24, 78, abs(x)) * _smooth(12, 65, y)
    fitted[:, 0] *= 1 - spread * contour * (.037 + .042 * _smooth(119, 62, y))
    # Carry the line of the jaw into the tip of the chin. In particular,
    # keep the neck's flat base from flattening the underside of the chin.
    jaw = np.exp(-((abs(x)-12)/27)**2 - ((y-33)/22)**2)
    fitted[:, 1] -= 7.5 * jaw * _smooth(82, 120, z) * _smooth(9, 20, y)
    fitted[:, 2] += 4 * _smooth(10, 36, y) * _smooth(58, 30, y) * _smooth(87, 130, z)
    cheek = np.exp(-((abs(x)-34)/22)**2 - ((y-96)/28)**2)
    fitted[:, 2] += 3.8 * cheek * _smooth(92, 120, z)

    # The stock eyelids, nostrils and lip boundaries have sharp ridges.
    # Relax depth in a small neighbourhood, preserving image coordinates
    # and identical positions on both sides of each texture seam.
    amount = _smooth(88, 124, z) * _smooth(14, 32, y) * _smooth(181, 135, y)
    active = amount > 0
    distances, neighbours = cKDTree(fitted).query(fitted[active], k=38)
    weights = np.exp(-(distances / 6.5)**2)
    weights /= weights.sum(axis=1, keepdims=True)
    depth = fitted[:, 2]
    for _ in range(3):
        mean = np.einsum("ij,ij->i", weights, depth[neighbours])
        depth[active] += .59 * amount[active] * (mean - depth[active])


def _match_lips(view, fitted, anchors):
    """Align the photographed lip seam with the mouth after texture projection."""
    points = view.points[:, :2]
    axis = points[10] - points[152]
    scale = np.linalg.norm(axis) / 190
    if scale < .1 or np.linalg.norm(points[13] - points[14]) > scale * 2:
        return
    # Use the measured curve in the frontal image. Moving the texture with
    # the surface avoids leaving a second mouth line under the photographed one.
    corners = anchors[[IDS.index(61), IDS.index(291)]]
    center = anchors[IDS.index(13)]
    rise = (points[[61, 291]] - points[13]) @ axis / (190 * scale**2)
    delta = np.clip(rise - (corners[:, 1] - center[1]), -4, 4)
    for vertices in (fitted, anchors):
        x, y, z = vertices.T
        side = (x > center[0]).astype(int)
        edge = np.exp(-((x - corners[side, 0])/15)**2 - ((y - center[1])/17)**2)
        vertices[:, 1] += delta[side] * edge * _smooth(124, 145, z)


def _camera(view, anchors, vertices):
    # Preserve the apparent size of near and far features in close phone photos.
    # Fit the residual error locally to keep eyelids and lips registered.
    camera = solve_camera(view, anchors, IDS)
    observed = view.points[IDS, :2]
    scale = camera.focal / camera.offset[2]
    correction = RBFInterpolator(anchors, observed - camera.project(anchors), smoothing=38)
    xy = camera.project(vertices) + correction(vertices)

    # At small pitch angles, projecting the nose's depth can copy the nostrils
    # onto the tip as well as the inside of the nose. Use a frontal reprojection
    # locally. The observed points still supply the exact scale and roll.
    x, y, z = vertices.T
    nose = _smooth(35, 16, abs(x)) * _smooth(84, 99, y) * _smooth(143, 119, y)
    planar = RBFInterpolator(anchors[:, :2], observed, smoothing=9)
    lips = _smooth(43, 26, abs(x)) * _smooth(54, 68, y) * _smooth(99, 83, y)
    xy += (planar(vertices[:, :2]) - xy) * (np.maximum(nose, lips) * _smooth(.86, .98, view.facing))[:, None]
    # Centre the photographed iris on the curved eye surface. The source and
    # mesh have different lid heights, especially in slight upward camera views.
    for top, bottom, pupil in ((159, 145, 468), (386, 374, 473)):
        center = anchors[[IDS.index(top), IDS.index(bottom)]].mean(0)
        eye = ((x - center[0])/17)**2 + ((y - center[1])/9)**2
        shift = np.clip(view.points[pupil, 1] - view.points[[top, bottom], 1].mean(), -2*scale, 2*scale)
        xy[:, 1] += (shift - .5*scale) * np.exp(-eye) * _smooth(115, 137, z)
    # At close range, projecting through the curved eye socket or the sides
    # of the nose changes the apparent size of the iris and the nostrils. Use
    # a plane through the eyes for the central detail, keeping perspective at
    # the silhouette. A turned view still needs the full camera projection.
    close = _smooth(.94, .99, view.facing) * _smooth(760, 420, camera.offset[2])
    if close > 0:
        eye_line = anchors[[IDS.index(i) for i in (159, 145, 386, 374)], :2].mean(0)
        pixel_scale = np.linalg.norm(view.points[152, :2] - view.points[10, :2]) / 190
        plane = (vertices[:, :2] - eye_line) @ view.rotation.T[:2, :2]
        plane = plane * [pixel_scale, -pixel_scale] + view.points[[468, 473], :2].mean(0)
        face = _smooth(79, 50, abs(x)) * _smooth(210, 172, y) * _smooth(20, 52, y) * _smooth(91, 124, z)
        bridge = np.exp(-(x/22)**4 - ((y-114)/20)**4)
        mouth = np.exp(-(x/31)**4 - ((y-77)/14)**4)
        xy += (plane - xy) * (close * face * (.79 - .56*mouth - .36*bridge))[:, None]
        # Sample just inside the chin outline. A close shot can otherwise
        # project a strip of neck onto the lower edge of a beard.
        chin = _smooth(59, 24, y) * _smooth(58, 31, abs(x)) * _smooth(80, 107, z)
        xy[:, 1] -= 6 * close * pixel_scale * chin
        # Mouth corners are further from the lens than the central lip.
        xy[:, 0] -= .046 * close * pixel_scale * x * mouth * _smooth(119, 142, z)
    return xy


def _uv_layout(reference):
    # The supplied CC0 mesh has separate left and right UV tiles. Put both
    # halves in one atlas, reserving their unused margins for the mouth cavity.
    uv = reference.visual.uv.copy()
    side = uv[:, 1] > 1
    uv[side, 1] -= 2
    mouth = uv[:, 0] > 1
    uv[mouth, 0] = .83 + (uv[mouth, 0] - 1.08) * .75
    uv[mouth, 1] = .33 + uv[mouth, 1] * .38
    uv[:, 0] = (uv[:, 0] + side) * .5
    return uv


def _rasterize(uv, faces, size):
    """Yield padded texture coordinates and barycentric weights in small batches."""
    w, h = size
    xy = uv * [w, -h] + [-.5, h - .5]
    labels = np.zeros((h, w), np.int32)
    for i, triangle in enumerate(np.rint(xy[faces] * 16).astype(np.int32)):
        cv2.fillConvexPoly(labels, triangle, i + 1, shift=4)
    for start in range(0, h, 96):
        y, x = np.nonzero(labels[start:start + 96])
        if not len(x):
            continue
        y += start
        corners = faces[labels[y, x] - 1]
        a, b, c = xy[corners].transpose(1, 2, 0)
        px, py = x - a[0], y - a[1]
        bx, by = b - a
        cx, cy = c - a
        det = bx * cy - by * cx
        det[abs(det) < 1e-8] = 1
        u = (px * cy - py * cx) / det
        v = (py * bx - px * by) / det
        weights = np.clip(np.column_stack((1 - u - v, u, v)), 0, 1)
        yield y, x, corners, weights / weights.sum(axis=1, keepdims=True)


def _sample(image, xy):
    # The 32767 pixel axis limit in OpenCV also applies to the destination map.
    ids = np.r_[np.arange(len(xy)), np.zeros(-len(xy) % 512, dtype=int)]
    samples = cv2.remap(image, xy[ids].astype(np.float32).reshape(-1, 512, 2), None, cv2.INTER_LINEAR)
    return samples.reshape(len(ids), -1)[:len(xy)]


def _balance(view):
    """Correct broad light falloff using only the detected face as a reference."""
    rgb = view.rgb.astype(np.float32)
    face = (view.labels == 3).astype(np.float32)
    small = cv2.resize(np.dstack((rgb * face[..., None], face)), (64, 64), interpolation=cv2.INTER_AREA)
    local = cv2.GaussianBlur(small, (13, 13), 2.25)
    tone = local[..., :3] / np.maximum(.01, local[..., 3:])
    light = np.clip((view.skin + 4) / (tone + 4), .71, 1.48)**.65
    correction = cv2.resize(light.astype(np.float32), face.shape[::-1])
    # Compress the remaining bright spots and shadows in the photographed
    # skin so the studio can illuminate it again from a different direction.
    detail = rgb * correction - view.skin.astype(np.float32)
    dark = _smooth(.05, .5, rgb.mean(axis=2) / max(1, view.skin.mean()))
    return np.clip(rgb * correction - detail * .05 * (dark * face)[..., None], 0, 255).astype(np.uint8)


def _eye_light(view, pixels, color):
    """Keep the original iris colour and restore small corneal reflections."""
    points = view.points[:, :2]
    for center, upper, lower in [(468, 159, 145), (473, 386, 374)]:
        # MediaPipe provides four rim points immediately after each pupil.
        radius = np.linalg.norm(points[center+1] - points[center+3]) * .5
        opening = np.linalg.norm(points[upper] - points[lower])
        if radius < 3 or opening < .46 * radius:
            continue
        x, y = ((pixels - points[center]) / radius).T
        visible = (abs(x) < 2.1) & (abs(y) < 1.6)
        if not np.any(visible):
            continue
        x, y = x[visible], y[visible]
        middle = (points[[upper, lower], 1].mean() - points[center, 1]) / radius
        lid = _smooth(1.05, .66, (x/2)**2 + ((y - middle) * 2 * radius / opening)**2)
        d = np.hypot(x, y)
        iris = _smooth(1.01, .83, d)
        raw = color[visible]
        value = raw.mean(axis=1, keepdims=True)
        white = raw*.52 + value*.48 + np.clip(175-value, 0, 85)*.125
        ring = raw + _smooth(.22, .6, d)[:, None] * np.clip(145-value, 0, 74)*.098
        reflected = white + (ring - white) * iris[:, None]
        # Two soft catchlights from a broad source, attenuated at the eyelid.
        glint = np.exp(-((x+.26)/.132)**2 - ((y+.15)/.115)**2)
        glint += .5*np.exp(-((x+.07)/.058)**2 - ((y+.15)/.104)**2)
        color[visible] += lid[:, None] * (reflected - raw + glint[:, None] * 108)


def _surface_detail(view):
    """Reuse small, masked patches of the user's skin and hair for unseen surfaces."""
    # Sampling the camera image directly at a grazing angle stretches a handful
    # of pixels across the whole cheek. Instead extend just the local detail.
    details = []
    for label, point in [(3, 50), (3, 280), (1, None)]:
        region = (view.labels == label).astype(np.uint8)
        region[[0, -1]] = 0
        region[:, [0, -1]] = 0
        border = cv2.distanceTransform(region, cv2.DIST_L2, 3)
        if point:
            x, y = view.points[point, :2].round().astype(int)
            if not (0 <= y < region.shape[0] and 0 <= x < region.shape[1]):
                details.append(None)
                continue
        else:
            y, x = np.unravel_index(np.argmax(border), border.shape)
        radius = int(min(border[y, x] * .64, .076 * np.ptp(view.points[:, 0])))
        if radius < 5:
            details.append(None)
            continue
        patch = view.rgb[y-radius:y+radius, x-radius:x+radius].astype(np.float32)
        patch -= cv2.GaussianBlur(patch, (0, 0), sigmaX=max(1., radius / 5))
        details.append(patch.clip(-35, 35))
    return details


def _tile(patch, u, v):
    if patch is None:
        return 0
    size = patch.shape[0] - 1
    # Reflect the edges to avoid visible lines between repetitions.
    xy = np.column_stack((u, v))
    return _sample(patch, size * abs(1 - np.mod(xy, 2)))


def _ear_colour(view, skin_mask, x, y, z):
    """Map the visible helix from each side of the front photograph onto the ear."""
    colour = np.broadcast_to(view.skin, (len(x), 3)).astype(float)
    scale = np.linalg.norm(view.points[152, :2] - view.points[10, :2]) / 190
    for side, temple, pupil in [(-1, 234, 468), (1, 454, 473)]:
        ids = np.where(x * side > 0)[0]
        if not len(ids):
            continue
        root = view.points[temple, 0]
        centre = view.points[pupil, 1] + scale * 12
        # The outer edge curves towards the skull at the bottom of the lobe.
        u = np.clip((abs(x[ids]) - 72) * .68 - (z[ids] - 40) * .14, 1, 17)
        v = (138 - y[ids]) * .84
        px = np.column_stack([root + side * scale * u, centre + v * scale])
        valid = _sample(skin_mask, px)[:, 0] == 1
        strength = _smooth(.86, .97, view.facing) * valid[:, None] * .22
        colour[ids] += strength * (_sample(view.rgb, px) - colour[ids])
    return colour


def _roughness(x, y, z, anchors, hair_mix):
    """Set local surface roughness for the eyes, lips, nose, skin and scalp."""
    # The wet edge of each eye and the lips reflect more of the environment
    # than skin. Keep the brow and surrounding lids close to the skin response.
    eyes = np.zeros_like(y)
    for upper, lower in [(159, 145), (386, 374)]:
        cx, cy, cz = anchors[[IDS.index(upper), IDS.index(lower)]].mean(0)
        eye = ((x - cx) / 14)**2 + ((y - cy) / 5.2)**2 + ((z - cz) / 12)**2
        eyes += _smooth(1.15, .3, eye)
    mid = anchors[IDS.index(13)]
    width = max(10, abs(anchors[IDS.index(61), 0]))
    lips = _smooth(1.25, .6, ((x - mid[0])/width)**2 + ((y - mid[1])/11)**2)
    nose = _smooth(28, 8, abs(x)) * _smooth(88, 110, y) * _smooth(148, 120, y)
    front = _smooth(110, 142, z)
    return .74 - .36 * eyes - (.22*lips + .12*nose) * front + .14 * hair_mix


def _skin_material(image, roughness):
    # Extract only high-frequency signal. Strong colour boundaries (eyelids,
    # nostrils or the edges of atlas islands) must not be embossed on the skin.
    # Match the secondary maps to the useful resolution of typical uploads.
    size = (image.width // 2, image.height // 2)
    grey = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    detail = grey - cv2.GaussianBlur(grey, (5, 5), .9)
    gx = cv2.Sobel(detail, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(detail, cv2.CV_32F, 0, 1)
    gain = .26 * _smooth(95, 28, np.hypot(gx, gy))
    normal = np.empty((*grey.shape, 3), np.uint8)
    normal[..., 0] = np.rint(128 - gain * gx)
    normal[..., 1] = np.rint(128 + gain * gy)
    normal[..., 2] = 255
    # glTF uses the green channel for roughness, blue for metallic response.
    response = np.zeros_like(normal)
    response[..., 1] = cv2.resize(roughness, size, interpolation=cv2.INTER_AREA)
    return PBRMaterial(baseColorTexture=image, normalTexture=Image.fromarray(normal),
                       metallicRoughnessTexture=Image.fromarray(response), roughnessFactor=1, metallicFactor=0)


def _capture_source(view, camera, skin, hair):
    """Match broad exposure across views without losing small colour variations."""
    valid = np.isin(view.labels, (1, 2, 3))
    mask = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
    rgb = np.where(valid[..., None], view.rgb, 0).astype(np.float32)
    size = (96, 96)
    small = cv2.resize(np.dstack((rgb, valid)), size, interpolation=cv2.INTER_AREA)
    local = cv2.GaussianBlur(small, (17, 17), 3.2)
    tone = local[..., :3] / np.maximum(.01, local[..., 3:])
    crop = cv2.resize((view.labels == 1).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    crop = cv2.GaussianBlur(crop, (5, 5), .9)
    hair_light = np.clip((hair.tone + 12) / (tone + 12), .36, 1.27)**.8
    skin_light = np.clip((skin + 5) / (tone + 5), .65, 1.44)**.54
    exposure = skin_light + (hair_light - skin_light) * crop[..., None] * .86
    rgb *= cv2.resize(exposure.astype(np.float32), mask.shape[::-1])
    # On a turned view the outer edge of the ear is on the silhouette.
    edge = None
    if abs(camera.rotation[2, 0]) > .3:
        inside = mask > max(3, 3.4 * camera.focal / camera.offset[2])
        edge = (np.argmax(inside, axis=1) if camera.rotation[2, 0] < 0 else
                mask.shape[1] - 1 - np.argmax(inside[:, ::-1], axis=1))
    return np.clip(rgb, 0, 255).astype(np.uint8), mask, edge


def _project_ear(camera, edge, px, angle, y):
    """Unfold the outer ear to avoid sampling the same pixels on both sides of the fold."""
    weight = _smooth(1.25, 1.43, angle) * _smooth(83, 106, y) * _smooth(169, 147, y)
    if not np.any(weight):
        return
    side = np.sign(camera.rotation[2, 0])
    root = np.column_stack([np.full(y.size, side * 89), y.ravel(), np.full(y.size, 62)])
    start = camera.project(root)[:, 0].reshape(y.shape)
    end = np.interp(px[..., 1], np.arange(len(edge)), edge)
    span = (end - start) * side * camera.offset[2] / camera.focal
    weight *= _smooth(5, 15, span) * _smooth(62, 46, span)
    t = np.clip((angle - 1.28) / .46, 0, 1)
    px[..., 0] += weight * (start + t * (end - start) - px[..., 0])


def _capture_colour(views, capture, sources, positions, angle):
    """Sample each point through the original cameras, preserving one pair of eyes."""
    x, y, z = positions.transpose(2, 0, 1)
    side = _smooth(.53, 1.01, angle) * (1 - .84 * _smooth(217, 264, y))
    side += (1 - side) * _smooth(76, 38, y) * _smooth(.32, .68, angle)
    # At the crest the camera looks along the surface. Sample just inside
    # the silhouette to keep flyaway hairs free of the background.
    inset = 2.4 * _smooth(206, 289, y) * _smooth(60, 106, z)
    inset += 3.4 * _smooth(150, 72, z) * _smooth(205, 271, y)
    total = np.zeros_like(y)
    colour = np.zeros_like(positions)
    for i, (camera, (rgb, mask, edge)) in enumerate(zip(capture.cameras, sources)):
        px = camera.project(positions.reshape(-1, 3)).reshape(*y.shape, 2).astype(np.float32)
        scale = camera.focal / camera.offset[2]
        px[..., 1] += inset * scale
        if edge is not None:
            _project_ear(camera, edge, px, angle, y)
        weight = _smooth(1, max(3, 3.4 * scale), cv2.remap(mask, px, None, cv2.INTER_LINEAR))
        if i:
            weight *= side * (x * camera.rotation[2, 0] > 0)
            weight *= 1 - _smooth(1.56, 1.93, angle) * _smooth(188, 219, y)
            weight *= 1 - _smooth(220, 289, y) * _smooth(136, 70, z)
        else:
            weight *= (1 - side) * (1 - _smooth(1.1, 1.43, angle))
        source = cv2.remap(rgb, px, None, cv2.INTER_LINEAR).astype(np.float32)
        if i == 0:
            _eye_light(views[0], px.reshape(-1, 2), source.reshape(-1, 3))
        total += weight
        colour += source * weight[..., None]
    colour /= np.maximum(1e-5, total[..., None])
    # Reduce shadows cast by the brow without bleaching the pupils.
    eye = _smooth(110, 126, z) * np.exp(-((abs(x) - 33)/26)**2 - ((y - 150)/16)**2)
    skin = views[0].skin
    eye *= _smooth(.08, .53, colour.mean(2) / max(1, skin.mean()))
    colour += .13 * eye[..., None] * np.maximum(skin - colour, 0)
    # Tone down the specular streaks along the temples and top of the hair.
    glare = .84 * _smooth(219, 274, y) + .58 * _smooth(130, 190, y) * _smooth(64, 104, abs(x))
    colour *= 1 - (.21 * glare.clip(0, 1) * _smooth(121, 235, colour.mean(2)))[..., None]
    return colour, _smooth(.01, .45, total)


def _shade_capture(views, capture, anchors, hair):
    """Bake the measured surface into one continuous map, with a seam at the back."""
    skin = views[0].skin.astype(np.float32)
    _, pore, scalp = _surface_detail(views[0])
    sources = [_capture_source(v, c, skin, hair) for v, c in zip(views, capture.cameras)]
    grid = capture.grid.astype(np.float32)
    height = 2048 if np.ptp(views[0].points[:, 1]) > 750 else 1280
    width = height * 3 // 2
    atlas = np.empty((height, width, 3), np.uint8)
    roughness = np.empty((height, width), np.uint8)
    rows = np.linspace(len(grid) - 1, 0, height, dtype=np.float32)
    cols = np.linspace(0, grid.shape[1] - 1, width, dtype=np.float32)
    angle = np.interp(cols, np.arange(grid.shape[1]), capture.angles).astype(np.float32)[None, :]
    side = abs(angle)
    hairline = np.interp(side, [0, .8, 1.2, 1.65, 1.85, 2.07, np.pi], [235, 215, 181, 147, 121, 91, 82])
    for j in range(0, height, 64):
        xs, ys = np.meshgrid(cols, rows[j:j+64])
        pos = cv2.remap(grid, xs, ys, cv2.INTER_LINEAR)
        x, y, z = pos.transpose(2, 0, 1)
        colour, strength = _capture_colour(views, capture, sources, pos, side)
        # Reuse only fine local detail in areas without a camera. The sides of
        # the neck fade to the body colour, preserving the chin above the join.
        u = 3.38 * angle + .077 * np.sin(y*.135 + 34*angle)
        v = .049 * y + .129 * np.cos(17*angle)

        def detail(patch):
            if patch is None:
                return 0
            return _tile(patch, u.ravel(), v.ravel()).reshape(pos.shape)

        fade = _smooth(-10, 36, y - hairline) if scalp is not None else np.zeros_like(y)
        back = hair.tone * (.78 + .54 * _smooth(264, 146, y))[..., None] + detail(scalp) * .75
        bare = skin + detail(pore) * .62
        ear = _smooth(1.45, 1.75, side) * _smooth(2.22, 1.84, side) * _smooth(78, 109, y) * _smooth(162, 122, y)
        base = bare + (back - bare) * fade[..., None]
        base *= 1 - .46 * ear[..., None]
        strength *= _smooth(2.16, 1.63, side)
        strength *= 1 - _smooth(1.68, 1.92, side) * _smooth(204, 157, y)
        strength *= 1 - _smooth(107, 43, z) * _smooth(237, 278, y)
        if scalp is not None:
            # Compress bright, backlit hair towards the median colour. A hard
            # intensity mask would leave dark holes between the highlights.
            crest = _smooth(231, 262, y)
            colour -= crest[..., None] * .62 * np.maximum(colour - hair.tone * .80, 0)
            temples = _smooth(195, 234, y) * _smooth(50, 122, z)
            colour -= temples[..., None] * .65 * np.maximum(colour - skin, 0)
        strength *= 1 - _smooth(1.08, 1.76, side) * _smooth(110, 67, y)
        strength *= _smooth(10, 52, y + np.clip(z - 91, 0, 48))
        chin = _smooth(49, 18, y) * _smooth(141, 112, z) * _smooth(84, 118, z)
        colour *= 1 - .30 * chin[..., None]
        atlas[j:j+64] = np.clip(base + (colour - base) * strength[..., None], 0, 255)
        roughness[j:j+64] = np.rint(255 * _roughness(x, y, z, anchors, fade))
    return _skin_material(Image.fromarray(atlas), roughness)


def _shade(views, fitted, anchors, faces, uv, hair):
    skin = views[0].skin.astype(float)
    left, right, scalp = _surface_detail(views[0])
    skin_mask = (views[0].labels == 3).astype(np.uint8)
    yaw = [view.rotation[2, 0] for view in views]
    missing = 1 - _smooth(.07, .42, np.array([-min(yaw), max(yaw)]))
    cameras = []
    projected = fitted.copy()
    # Undo the sculpted lift for projection so the photograph reaches the crown.
    projected[:, 1] -= hair.lift * _smooth(200, 265, projected[:, 1]) * .84
    for view in views:
        visible = np.isin(view.labels, (1, 3)).astype(np.uint8)
        border = cv2.distanceTransform(visible, cv2.DIST_L2, 3)
        width = np.ptp(view.points[:, 0])
        mask = _smooth(.012 * width, .044 * width, border)
        cameras.append((_camera(view, anchors, projected), mask,
                        np.clip(skin / np.maximum(view.skin, 1), .76, 1.32), _balance(view)))
    # Reserve enough texels for the eyes and fine beard detail in a close
    # portrait. Smaller uploads cannot provide that extra detail.
    size = 1792 if np.ptp(views[0].points[:, 1]) > 820 else 1280
    atlas = np.zeros((size, size*2, 3), dtype=np.uint8)
    valid = np.zeros(atlas.shape[:2], dtype=np.uint8)
    roughness = np.full(atlas.shape[:2], 189, dtype=np.uint8)
    for iy, ix, tri, weights in _rasterize(uv, faces, atlas.shape[1::-1]):
        def interp(values):
            return np.einsum("ni,nij->nj", weights, values[tri])

        x, y, z = interp(fitted).T
        angle = np.arctan2(x, z - 43)
        front = np.cos(angle)
        # Bring the hairline forward to the temples and wrap behind the ears.
        hairline = np.interp(front, [-1, -.36, -.23, -.09, .07, .19, .23, .36, .65, 1],
                            [95, 109, 145, 165, 169, 147, 147, 185, 218, 232])
        # Slight variation breaks up the boundary between the clipper fade and skin.
        hairline += .9 * np.sin(angle * 47) + .75 * np.sin(angle * 156 + y * .2)
        hair_mix = _smooth(-12, 17, y - hairline)
        if scalp is None:
            hair_mix *= 0
        if not hair.width:
            fade = _smooth(136, 239, y)
            hair_mix *= .22 + .78 * fade
        base = skin + (hair.tone - skin) * hair_mix[:, None]
        if hair.width:
            base += (hair.tone - base) * _smooth(.68, .38, front)[:, None] * _smooth(35, 85, y)[:, None]
        # Extend fine detail over the temples, jaw and back of the head.
        u = angle * 3.9 + .09 * np.cos(y*.14 + angle*7)
        v = y * .042 + .13 * np.sin(angle*15)
        pores = np.where((x < 0)[:, None], _tile(left, u, v), _tile(right, u, v))
        base += pores * .7 * (1 - hair_mix[:, None]) * _smooth(8, 56, y)[:, None]
        base += _tile(scalp, u, v) * hair_mix[:, None] * .34
        # Fine, directional variation on the unobserved rear of the scalp.
        strand = angle * 420 + 3 * np.sin(y*.06 + angle*21)
        grain = np.sin(strand) + .5 * np.sin(1.7*strand + .06*y) + np.sin(32*angle + .03*y)
        base *= 1 + .018 * (grain * hair_mix)[:, None]
        total = np.zeros(len(x))
        color = np.zeros_like(base)
        side = np.where(x < 0, missing[0], missing[1])
        for i, (view, (coords, mask, balance, rgb)) in enumerate(zip(views, cameras)):
            xy = interp(coords)
            coverage = _sample(mask, xy)[:, 0]
            strength = coverage * _smooth(-.05, .72, np.sin(angle)*view.rotation[2, 0] + front*view.facing)
            if i:
                # The central face always comes from one exposure to avoid ghost eyes.
                strength *= (1 - _smooth(.65, .85, front)) * _smooth(.08, .35, abs(view.rotation[2, 0]))
            else:
                front_pixels = xy
                strength *= 1 - (1 - side) * _smooth(.84, .68, front)
            total += strength
            color += _sample(rgb, xy) * balance * strength[:, None]
        mix = _smooth(.015, .52, total) * _smooth(55, 96, z)
        # A frontal exposure cannot capture the side of the cheek. Fade its
        # contribution before the ear or background gets stretched towards it.
        mix *= 1 - side * _smooth(.85, .58, front) * _smooth(218, 172, y)
        mix *= 1 - side * _smooth(125, 87, z) * _smooth(205, 137, y)
        # Only the two ear islands in the reference atlas receive the visible ear
        # texture. Adjacent scalp points can share almost the same world position.
        corner = uv[tri[:, 0]]
        ear = ((corner[:, 0] * 2) % 1 > .74) & (corner[:, 1] > .75)
        blend = _smooth(68, 79, abs(x[ear]))
        base[ear] += (_ear_colour(views[0], skin_mask, x[ear], y[ear], z[ear]) - base[ear]) * blend[:, None]
        mix[ear] = 0
        mix *= _smooth(7, 46, y + .85 * np.maximum(z - 96, 0))
        color /= np.maximum(1e-6, total[:, None])
        # Blend the underside of the chin into the neck.
        shade = np.exp(-(x/46)**2 - ((y-25)/19)**2) * _smooth(144, 118, z)
        base *= 1 - .33 * shade[:, None]
        color *= 1 - .22 * shade[:, None]
        # Eye sockets and the ridge between the eyes tend to receive the
        # least light in a phone portrait. Lift those shadows before relighting.
        for top, bottom in [(159, 145), (386, 374)]:
            cx, cy, _ = anchors[[IDS.index(top), IDS.index(bottom)]].mean(0)
            eye = np.exp(-((x - cx)/27)**2 - ((y - cy)/16)**2) * _smooth(105, 127, z)
            # Keep dark pupils distinct, and avoid tinting the whites of the eyes.
            shade = _smooth(.11, .65, color.mean(axis=1) / max(1, skin.mean()))
            color += (eye * shade)[:, None] * np.maximum(skin.mean() - color, 0) * .22
        _eye_light(views[0], front_pixels, color)
        # A camera does not see inside a nostril or between the lips. Darken
        # recessed samples relative to the fitted face, including side views.
        wing = np.where((x < 0)[:, None], anchors[IDS.index(239)], anchors[IDS.index(459)])
        inside = _smooth(8, 3, abs(x-wing[:, 0])) * _smooth(7, 2, abs(y-wing[:, 1]))
        recess = inside * _smooth(0, 5, wing[:, 2] - z)
        color += (np.minimum(color, .34 * skin) - color) * recess[:, None]
        mouth = (((corner[:, 0] * 2) % 1) > .825) & (corner[:, 1] < .73) & (y < 99)
        color[mouth] *= [.83, .67, .67]
        # Blend toward the scalp near the outer image silhouette.
        mix *= 1 - .43 * _smooth(202, 274, y) * _smooth(.85, .3, front)
        # A grazing phone photo catches intense highlights at the hairline.
        # Fall back to the cropped hair texture where the scalp turns away.
        temple = _smooth(.81, .47, front) * _smooth(151, 196, y)
        mix *= 1 - .53 * temple * hair_mix
        atlas[iy, ix] = np.clip(base + (color - base) * mix[:, None], 0, 255)
        roughness[iy, ix] = np.rint(255 * _roughness(x, y, z, anchors, hair_mix))
        valid[iy, ix] = 1
    # At full-body framing the face can be 80 pixels tall. Extend each
    # island with its closest edge colour so the mipmaps never filter a black
    # line into the middle of the face or across the eyelids.
    distance, nearest = cv2.distanceTransformWithLabels(
        1 - valid, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    gutter = (distance > 0) & (distance < 18)
    edge = nearest[gutter] - 1
    atlas[gutter] = atlas[valid > 0][edge]
    roughness[gutter] = roughness[valid > 0][edge]
    return _skin_material(Image.fromarray(atlas), roughness)


def _export(path, faces, fitted, uv, material, anchors, hair_mesh, captured=False):
    vertices = fitted / 1000
    # Average normals across the original UV seams without losing the UVs.
    unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
    normals = trimesh.Trimesh(unique, inverse[faces], process=False).vertex_normals[inverse]
    # The photo already contains fine eyelid, nose and lip shading. Smooth the
    # lighting normals locally without softening the silhouette or the texture.
    x, y, z = fitted.T
    eyes = _smooth(32, 19, abs(abs(x) - 34)) * _smooth(27, 16, abs(y - 149))
    mid = _smooth(58, 34, abs(x)) * _smooth(53, 38, abs(y - 92))
    blend = np.maximum(.92 * eyes, .77 * mid) * _smooth(107, 128, z)
    ids = blend > 0
    distance, nearby = cKDTree(fitted).query(fitted[ids], k=64)
    weights = np.exp(-(distance/8)**2)
    soft = np.einsum('ij,ijk->ik', weights, normals[nearby]) / weights.sum(axis=1, keepdims=True)
    normals[ids] += blend[ids, None] * (soft - normals[ids])
    # Reduce the second set of cast shadows over features already lit in the
    # photos. Keep the actual surface normal at the ears, jaw and silhouette.
    broad = _smooth(76, 38, abs(x)) * _smooth(107, 128, z) * _smooth(20, 54, y) * _smooth(214, 184, y)
    diffuse = np.column_stack([x/100, (y-137)/171, np.ones_like(x)])
    normals += .36 * broad[:, None] * (diffuse - normals)
    normals /= np.maximum(1e-8, np.linalg.norm(normals, axis=1, keepdims=True))
    mesh = trimesh.Trimesh(vertices, faces, process=False, vertex_normals=normals,
                           visual=TextureVisuals(uv=uv, material=material))
    if captured:
        mesh.metadata["photographic"] = True
    mesh.metadata["features"] = {
        label: (anchors[[IDS.index(i) for i in indices]].mean(axis=0) / 1000).tolist()
        for label, indices in [("leftEye", [386, 374]), ("rightEye", [159, 145]),
                               ("leftLip", [291]), ("rightLip", [61])]
    }
    scene = trimesh.Scene()
    scene.add_geometry(mesh, geom_name="Portrait")
    if hair_mesh is not None:
        scene.add_geometry(hair_mesh, geom_name="Hair")
    scene.export(path)


def build_head(work_dir: Path, input_faces: dict[str, str], progress):
    started = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    progress(0, "Finding facial features")
    photos = {role: _read_view(input_faces[role]) for role in ROLES if input_faces.get(role)}
    if not photos:
        raise PortraitError("no_face", "Include at least one photo.")
    views = sorted(photos.values(), key=lambda v: -v.facing)
    if views[0].facing < .85:
        raise PortraitError("need_front", "Include a clear front view.")
    for role in ROLES:
        _preview(photos.get(role, views[0])).save(work_dir / f"selfie_{role}_normalized.png")
    detected = time.perf_counter()
    progress(1, "Shaping your head")
    hair = _hair(views[0])
    faces, uv, fitted, anchors = _fit(views, hair)
    capture = fit_capture(views, anchors, IDS, fitted, hair)
    if capture is not None:
        faces, uv, fitted = topology(capture, views[0])
        anchors = capture.landmarks[IDS]
        hair_mesh = None
    else:
        hair_mesh = _long_hair(hair) if hair.width else build_short_hair(views, fitted, anchors, hair)
    shaped = time.perf_counter()
    progress(2, "Matching skin and hair")
    if capture is not None:
        material = _shade_capture(views, capture, anchors, hair)
    else:
        material = _shade(views, fitted, anchors, faces, uv, hair)
        _match_lips(views[0], fitted, anchors)
    baked = time.perf_counter()
    progress(3, "Saving your 3D head")
    path = work_dir / "head.glb"
    _export(path, faces, fitted, uv, material, anchors, hair_mesh, captured=capture is not None)
    return {
        "headGlbPath": str(path),
        "frontCutoutPath": str(work_dir / "selfie_front_normalized.png"),
        "neckSkinHex": "#" + "".join(f"{round(c):02x}" for c in views[0].skin),
        "timings": {
            "detectionSeconds": round(detected - started, 3),
            "fitSeconds": round(shaped - detected, 3),
            "textureSeconds": round(baked - shaped, 3),
            "totalSeconds": round(time.perf_counter() - started, 3),
        },
    }
