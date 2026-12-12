"""Estimate camera pose and facial dimensions from the supplied views, in mm."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


# A point inside the face near the line of sight. Translations are relative to
# this point so changing yaw doesn't also move the face across the frame.
ORIGIN = np.array([0., 135., 125.])


@dataclass
class Camera:
    rotation: np.ndarray
    offset: np.ndarray
    plane: np.ndarray
    focal: float

    def project(self, points):
        local = (points - ORIGIN) @ self.rotation.T
        depth = np.maximum(40., self.offset[2] - local[:, 2:])
        return self.plane + (local[:, :2] + self.offset[:2]) * [self.focal, -self.focal] / depth

    def rays(self, pixels):
        """Return the two linear projection equations per landmark."""
        slope = (pixels - self.plane) / [self.focal, -self.focal]
        matrix = self.rotation[:2] + slope[:, :, None] * self.rotation[2]
        return matrix, slope * self.offset[2] - self.offset[:2]


def _focal(view):
    # A phone camera's 35 mm equivalent refers to a full-frame diagonal.
    # Screenshots and webcam frames often lack this metadata.
    return np.hypot(*view.rgb.shape[:2]) * (view.focal_mm or 35.) / np.hypot(36, 24)


def solve_camera(view, anchors, ids):
    pixels = view.points[ids, :2]
    plane = np.array(view.rgb.shape[1::-1]) * .5
    scale = max(.1, np.linalg.norm(view.points[152, :2] - view.points[10, :2]) / 190)
    focal = _focal(view)
    axis = Rotation.from_matrix(view.rotation).as_rotvec()
    distance = max(160., focal / scale)
    # Adjust the lateral translation from the centre of the observed face.
    shift = (pixels.mean(0) - plane) / [scale, -scale] - (anchors.mean(0) - ORIGIN) @ view.rotation.T[:, :2]
    start = np.r_[axis, shift, distance]

    def camera(p):
        return Camera(Rotation.from_rotvec(p[:3]).as_matrix(), p[3:], plane, focal)

    def cost(p):
        residuals = (camera(p).project(anchors) - pixels) / scale
        return np.r_[residuals.ravel(), (p[:3] - axis) * 45, (p[5] - distance) * .06]

    result = least_squares(cost, start, loss='soft_l1', f_scale=3, max_nfev=25,
                           bounds=(np.r_[[-np.inf] * 5, 120.], np.inf))
    return camera(result.x)


def triangulate(views, prior, ids):
    """Intersect camera rays while keeping uncertain landmarks close to the prior."""
    front = views[0]
    # The temples and jaw are further from a selfie camera than the eyes.
    # Correct the width bias before fitting the common head in all cameras.
    scale = max(.1, np.linalg.norm(front.points[152, :2] - front.points[10, :2]) / 190)
    depth = max(220., _focal(front) / scale)
    prior = prior.copy()
    prior[:, 0] *= 1 + np.clip((135 - prior[:, 2]) / depth, -.05, .17)
    matrices, targets = [], []
    for view in views:
        camera = solve_camera(view, prior, ids)
        pixels = view.points[ids, :2]
        matrix, target = camera.rays(pixels)
        # Far-side landmarks on a turned face can be hidden behind its nose.
        facing = camera.rotation[2, 0] * prior[:, 0]
        agreement = np.linalg.norm(camera.project(prior) - pixels, axis=1) * camera.offset[2] / camera.focal
        weight = np.clip(1 + facing / 58, .25, 1) / np.hypot(1, agreement / 8)
        matrices.append(matrix * weight[:, None, None])
        targets.append(target * weight[:, None])
    matrices.append(np.broadcast_to(np.eye(3) * .52, (len(prior), 3, 3)))
    targets.append((prior - ORIGIN) * .52)
    system = np.concatenate(matrices, axis=1)
    transposed = system.transpose(0, 2, 1)
    rhs = transposed @ np.concatenate(targets, axis=1)[..., None]
    return np.linalg.solve(transposed @ system, rhs)[..., 0] + ORIGIN
