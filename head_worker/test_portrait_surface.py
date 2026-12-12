"""Synthetic cameras and masks for the three-view head reconstruction."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

if __package__:
    from . import head_pipeline as head
    from .portrait_camera import Camera
else:
    import head_pipeline as head
    from portrait_camera import Camera


def landmarks():
    t, y = np.meshgrid(np.linspace(-1.15, 1.15, 26), np.linspace(42, 198, 18))
    points = np.column_stack([85 * np.sin(t.ravel()), y.ravel(), 32 + 115 * np.cos(t.ravel())])
    for sign, ids in [(1, [152, 377, 400, 378, 379, 365, 397, 288, 361]),
                      (-1, [152, 148, 176, 149, 150, 136, 172, 58, 132])]:
        a = np.linspace(0, 1.24, len(ids))
        r = 108 - 21 * a
        points[ids] = np.column_stack([sign * r * np.sin(a), 24 + 44 * a**2, 32 + r * np.cos(a)])
    points[head.IDS] = head.NEUTRAL
    return points


def view(yaw):
    rotation = Rotation.from_euler('y', yaw, degrees=True).as_matrix()
    camera = Camera(rotation, np.array([0, 0, 410]), np.array([400, 400]), 780)
    points = np.zeros((478, 3))
    points[:468, :2] = camera.project(landmarks())
    points[468:] = points[159]
    labels = np.zeros((800, 800), np.uint8)
    cv2.ellipse(labels, (400, 370), (195, 295), 0, 0, 360, 3, -1)
    labels[:185] = np.where(labels[:185] == 3, 1, 0)
    skin = np.array([175, 124, 101])
    rgb = np.zeros((800, 800, 3), np.uint8)
    rgb[labels == 0] = [0, 255, 0]
    rgb[labels == 1] = [54, 35, 18]
    rgb[labels == 3] = skin
    focal = camera.focal * np.hypot(36, 24) / np.hypot(800, 800)
    return head.View(rgb, labels, points, rotation, skin, focal)


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.views = [view(0), view(-34), view(37)]
        self.hair = head._hair(self.views[0])
        t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        self.rim = np.column_stack([62 * np.sin(t), np.full_like(t, 5), 32 + 62 * np.cos(t)])

    def fit(self, views):
        return head.fit_capture(views, head.NEUTRAL, head.IDS, self.rim, self.hair)

    def test_surface_reprojects_landmarks_and_preserves_neck(self):
        capture = self.fit(self.views)
        self.assertIsNotNone(capture)
        np.testing.assert_allclose(capture.landmarks, landmarks(), atol=.5)
        np.testing.assert_allclose(capture.grid[:, 0], capture.grid[:, -1])
        x, y, z = capture.grid[0].T
        np.testing.assert_allclose(y, 5)
        np.testing.assert_allclose(np.hypot(x, z - 32), 62)
        original = capture.grid.copy()
        _, uv, vertices = head.topology(capture, self.views[0])
        self.assertGreaterEqual(uv.min(), 0)
        self.assertLessEqual(uv.max(), 1)
        # A near camera may affect the final silhouette, never the texture
        # projection, the central features or the socket where the body joins.
        np.testing.assert_array_equal(original, capture.grid)
        grid = original.reshape(-1, 3)[:-1]
        central = (abs(grid[:, 0]) < 42) | (grid[:, 1] == 5)
        np.testing.assert_array_equal(vertices[:len(grid)][central], grid[central])
        self.assertLess(np.ptp(vertices[:, 0]), np.ptp(grid[:, 0]))

    def test_build_selects_measured_surface_and_excludes_background(self):
        reference = (None, None, self.rim, head.NEUTRAL)
        with TemporaryDirectory() as directory:
            with patch.object(head, '_read_view', side_effect=self.views), patch.object(head, '_fit', return_value=reference):
                result = head.build_head(Path(directory), {name: name for name in head.ROLES}, lambda *_: None)
            mesh = trimesh.load(result['headGlbPath'], process=False).geometry['Portrait']
            self.assertTrue(mesh.nondegenerate_faces().all())
            self.assertTrue(mesh.metadata['photographic'])
            self.assertEqual(set(mesh.metadata['features']), {'leftLip', 'rightLip', 'leftEye', 'rightEye'})
            red, green, _ = np.asarray(mesh.visual.material.baseColorTexture.convert('RGB'), int).transpose(2, 0, 1)
            self.assertLessEqual((green - red).max(), 0, 'Background pixels leaked into the portrait')

    def test_missing_repeated_or_inconsistent_views_fall_back(self):
        front, side, opposite = self.views
        self.assertIsNone(self.fit([front, side]))
        self.assertIsNone(self.fit([front, side, side]))
        opposite.points[200:320, 0] += 65
        self.assertIsNone(self.fit(self.views))

    def test_long_or_cropped_hair_uses_reference_head(self):
        self.hair.width = 20
        self.assertIsNone(self.fit(self.views))
        self.hair.width = 0
        self.views[1].labels[0, 350:450] = 1
        self.assertIsNone(self.fit(self.views))
