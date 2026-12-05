"""Find out how the side pictures sit relative to the front picture.

Each picture gives its own 3D surface, in its own camera coordinates. To join them
we need the move (rotation, shift and a small size change) that puts a side surface
on top of the front surface.

We get it from face landmarks. MediaPipe finds the same 478 points of the face in
every picture (corner of the eye, tip of the nose, ...). We look up the 3D position
of each point on both surfaces and compute the move that brings the pairs together.
"""

from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.vision import FaceLandmarksConnections

from head_view import HeadView, Transform, sample_grid
from sharp_model import GRID_SIZE

# The face landmark model is shared with the main app. See docs/head-scripts.md.
LANDMARK_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"

# MediaPipe also returns 10 iris points after the 468 face points. We do not use them here.
FACE_POINT_COUNT = 468
# A landmark counts as visible when the face surface around it is turned away from the
# camera by less than about 70 degrees (cos 70 degrees = 0.35).
MIN_LANDMARK_FACING = 0.35
# Landmark pairs that are further apart than this after the move are treated as mistakes.
MIN_OUTLIER_DISTANCE_M = 0.0015
ROBUST_FIT_ROUNDS = 6

# Landmark numbers used to build the head's own coordinate system.
RIGHT_EYE_OUTER = 33
LEFT_EYE_OUTER = 263
FOREHEAD_TOP = 10
CHIN = 152


class LandmarkFinder:
    """Finds the 478 MediaPipe face landmarks in pictures."""

    def __init__(self) -> None:
        if not LANDMARK_MODEL_PATH.is_file():
            raise FileNotFoundError(f"MediaPipe model is missing: {LANDMARK_MODEL_PATH}. See README.md.")
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARK_MODEL_PATH)),
            num_faces=1,
        )
        self._detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def find(self, view: HeadView) -> np.ndarray:
        """Return 478 x 3 landmarks in grid cells: column, row and a rough relative depth."""
        picture = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(view.picture))
        result = self._detector.detect(picture)
        if len(result.face_landmarks) != 1:
            raise ValueError(f"No face found in the {view.name} picture.")
        # MediaPipe gives positions as a share of the picture size (0..1). The depth uses
        # the same unit as x. The "- 0.5" moves from cell edges to cell centres.
        return np.array(
            [
                (point.x * GRID_SIZE - 0.5, point.y * GRID_SIZE - 0.5, point.z * GRID_SIZE)
                for point in result.face_landmarks[0]
            ]
        )


def align_to_front(front: HeadView, side: HeadView, front_landmarks: np.ndarray, side_landmarks: np.ndarray) -> float:
    """Set side.to_front from the landmarks. Returns the typical leftover error in metres."""
    front_points, front_visible = _landmarks_on_surface(front, front_landmarks)
    side_points, side_visible = _landmarks_on_surface(side, side_landmarks)
    both = front_visible & side_visible
    if both.sum() < 30:
        raise ValueError(f"The {side.name} and front pictures share too few visible face points.")

    source, target = side_points[both], front_points[both]
    good = np.ones(len(source), dtype=bool)
    # Some landmark pairs are wrong (for example near the edge of the face). We fit,
    # drop the worst pairs and fit again, a few times.
    for _ in range(ROBUST_FIT_ROUNDS):
        transform = _fit_transform(source[good], target[good])
        errors = np.linalg.norm(transform.apply(source) - target, axis=1)
        good = errors < max(2.5 * np.median(errors[good]), MIN_OUTLIER_DISTANCE_M)
    side.to_front = transform
    return float(np.median(errors[good]))


def head_axes(front: HeadView, front_landmarks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Describe where the head is and how it is turned, in front camera coordinates.

    Returns (axes, eye_centre). The rows of `axes` are three unit vectors:
    towards the person's left, up, and forward (out of the face).
    eye_centre is the point between the two outer eye corners.
    """
    points, _ = _landmarks_on_surface(front, front_landmarks)
    to_left = points[LEFT_EYE_OUTER] - points[RIGHT_EYE_OUTER]
    to_left /= np.linalg.norm(to_left)
    up = points[FOREHEAD_TOP] - points[CHIN]
    up -= to_left * (up @ to_left)  # make "up" exactly square to "left"
    up /= np.linalg.norm(up)
    forward = np.cross(to_left, up)
    eye_centre = (points[LEFT_EYE_OUTER] + points[RIGHT_EYE_OUTER]) / 2
    return np.stack([to_left, up, forward]), eye_centre


def _landmarks_on_surface(view: HeadView, landmarks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Look up the 3D surface point under each landmark, and say which landmarks are trustworthy."""
    points, inside = sample_grid(view.surface.astype(np.float64), landmarks[:, 0], landmarks[:, 1])
    alpha, _ = sample_grid(view.alpha, landmarks[:, 0], landmarks[:, 1])
    visible = inside & (alpha > 0.9) & (_landmark_facing(landmarks) > MIN_LANDMARK_FACING)
    visible[FACE_POINT_COUNT:] = False
    return points, visible


def _landmark_facing(landmarks: np.ndarray) -> np.ndarray:
    """For each landmark: how directly the camera sees the face surface around it (1 = straight on).

    MediaPipe also guesses landmarks on the far side of a turned face. Those are hidden
    in the picture, so the surface under them is a different part of the face. We find
    them with the triangles of MediaPipe's face mesh: a triangle that is turned away
    from the camera, or seen from the side, marks its corners as not visible.
    """
    triangles = _face_mesh_triangles()
    corner_a, corner_b, corner_c = (landmarks[triangles[:, i]] for i in range(3))
    normals = np.cross(corner_b - corner_a, corner_c - corner_a)
    # MediaPipe orders the corners so that triangles facing the camera get a negative z here.
    triangle_facing = -normals[:, 2] / (np.linalg.norm(normals, axis=1) + 1e-9)

    facing = np.ones(len(landmarks))
    for corner in range(3):
        np.minimum.at(facing, triangles[:, corner], triangle_facing)
    return facing


def _face_mesh_triangles() -> np.ndarray:
    """The triangles of MediaPipe's face mesh as rows of three landmark numbers.

    MediaPipe only ships the edges of the mesh. They are listed triangle by triangle
    (three edges each), so we can rebuild the triangles from them.
    """
    edges = FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    triangles = []
    for first in range(0, len(edges) - 2, 3):
        a, b = edges[first].start, edges[first].end
        c = edges[first + 1].end
        if len({a, b, c}) == 3:
            triangles.append((a, b, c))
    return np.array(triangles)


def _fit_transform(source: np.ndarray, target: np.ndarray) -> Transform:
    """Best rotation, shift and size change that moves `source` points onto `target` points.

    This is the standard "Umeyama" method.
    """
    source_centre, target_centre = source.mean(axis=0), target.mean(axis=0)
    source_centred, target_centred = source - source_centre, target - target_centre
    covariance = target_centred.T @ source_centred / len(source)
    u, singular_values, vt = np.linalg.svd(covariance)
    fix_mirror = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        fix_mirror[2, 2] = -1  # without this the result could be a mirror image
    rotation = u @ fix_mirror @ vt
    scale = float(np.trace(np.diag(singular_values) @ fix_mirror) / source_centred.var(axis=0).sum())
    shift = target_centre - scale * rotation @ source_centre
    return Transform(scale, rotation, shift)
