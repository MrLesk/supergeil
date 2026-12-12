"""Offline geometry and privacy checks. All test pixels and landmarks are synthetic."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh

if __package__:
    from . import head_pipeline as head, service
    from .portrait_camera import solve_camera, triangulate
else:
    import head_pipeline as head
    import service
    from portrait_camera import solve_camera, triangulate


def sample_view():
    # Project the reference landmark positions into a synthetic portrait.
    points = np.zeros((478, 3))
    points[:] = [180, 180, 0]
    points[head.IDS] = head.NEUTRAL * [1, -1, -1] + [180, 310, 175]
    labels = np.zeros((360, 360), np.uint8)
    labels[50:280, 100:260] = 3
    labels[25:80, 110:250] = 1
    skin = np.array([146, 104, 85])
    rgb = np.zeros((360, 360, 3), np.uint8)
    rgb[labels == 3] = skin
    rgb[labels == 1] = [48, 34, 25]
    return head.View(rgb, labels, points, np.eye(3), skin)


class HeadTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def test_bad_image_does_not_fall_back_to_an_existing_preview(self):
        Image.new("RGB", (200, 200)).save(self.folder / "selfie_front_normalized.png")
        source = self.folder / "invalid.jpg"
        source.write_bytes(b"bad photo")
        with self.assertRaises(head.PortraitError) as error:
            head.build_head(self.folder, {"front": str(source)}, lambda *_: None)
        self.assertEqual(error.exception.code, "invalid_photo")
        self.assertFalse((self.folder / "head.glb").exists())

    def test_rejected_view_clears_the_job_upload_and_returns_a_safe_code(self):
        job_id = str(uuid4())
        root = self.folder.resolve()
        folder = root / "avatars" / "demo" / job_id
        photo = folder / "uploads" / "raw_front.jpg"
        photo.parent.mkdir(parents=True)
        photo.write_bytes(b"invalid")
        queue = service.JobQueue(root, service.execute_head_job, service.execute_garment_job)
        self.addCleanup(queue.db.close)
        payload = {"jobId": job_id, "userDir": str(folder), "faces": {"front": str(photo)}}
        with patch.object(service, "jobs", queue, create=True), service.app.test_client() as client:
            response = client.post("/jobs/head", json=payload)
            self.assertEqual(response.status_code, 202)
            self.assertTrue(queue.run_next())
            state = client.get(f"/jobs/{job_id}").get_json()
        self.assertEqual(state["errorCode"], "invalid_photo")
        self.assertIsNone(state["error"])
        self.assertNotIn(str(root), str(state))
        self.assertFalse(photo.exists())

    def test_require_a_front_view_before_creating_previews(self):
        view = sample_view()
        view.rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        with patch.object(head, "_read_view", return_value=view):
            with self.assertRaises(head.PortraitError) as error:
                head.build_head(self.folder, {"left": "only"}, lambda *_: None)
        self.assertEqual(error.exception.code, "need_front")
        self.assertFalse(list(self.folder.iterdir()))

    def test_one_view_exports_neck_texture_and_animation_points(self):
        steps = []
        with patch.object(head, "_read_view", return_value=sample_view()) as read:
            result = head.build_head(self.folder, {"front": "only"}, lambda step, _: steps.append(step))
        read.assert_called_once_with("only")
        self.assertEqual(steps, [0, 1, 2, 3])
        self.assertEqual(result["neckSkinHex"], "#926855")
        for role in head.ROLES:
            with Image.open(self.folder / f"selfie_{role}_normalized.png") as preview:
                self.assertEqual(preview.mode, "RGBA")
        scene = trimesh.load(result["headGlbPath"], process=False)
        mesh = scene.geometry["Portrait"]
        self.assertTrue(np.isfinite(mesh.vertices).all())
        self.assertTrue(np.all((mesh.visual.uv >= 0) & (mesh.visual.uv <= 1)))
        material = mesh.visual.material
        self.assertIsNotNone(material.baseColorTexture)
        self.assertIsNotNone(material.normalTexture)
        self.assertIsNotNone(material.metallicRoughnessTexture)
        surface = np.asarray(material.metallicRoughnessTexture)
        self.assertLess(surface[..., 1].min(), 130)  # Wet eye surface
        self.assertGreater(surface[..., 1].max(), 205)  # Hair
        self.assertEqual(surface[..., 2].max(), 0)  # No metal
        self.assertTrue(mesh.nondegenerate_faces().all())
        np.testing.assert_allclose(np.linalg.norm(mesh.vertex_normals, axis=1), 1, atol=1e-5)
        self.assertGreater(np.ptp(mesh.vertices[:, 1]), .24)
        self.assertGreater(np.sum(mesh.vertices[:, 1] < .012), 36)
        features = mesh.metadata["features"]
        distance = np.linalg.norm(np.subtract(features["leftEye"], features["rightEye"]))
        self.assertTrue(.035 < distance < .095)
        self.assertGreater(features["leftLip"][0], features["rightLip"][0])

    def test_measured_features_change_the_face_and_keep_the_rim_fixed(self):
        view = sample_view()
        hair = head._hair(view)
        before = head._fit([view], hair)[2]
        view.points[1, 0] += 9
        after = head._fit([view], hair)[2]
        self.assertGreater(np.max(abs(before - after)), 1)
        rim = before[:, 1] < 7
        np.testing.assert_allclose(before[rim], after[rim])

    def test_phone_perspective_restores_temple_width_and_nose_depth(self):
        # Generate three perspectives of a known face, then give the fit a
        # narrow prior with an underestimated nose projection.
        actual = head.NEUTRAL.copy()
        actual[:, 0] *= 1.04
        nose = head.IDS.index(4)
        actual[nose, 2] += 5
        views = []
        for yaw in [0, -42, 37]:
            view = sample_view()
            view.rotation = Rotation.from_euler('y', yaw, degrees=True).as_matrix()
            view.focal_mm = 30
            focal = np.hypot(360, 360) * view.focal_mm / np.hypot(36, 24)
            x, y, z = ((actual - [0, 135, 125]) @ view.rotation.T).T
            pixels = 180 + np.column_stack((x + 2, 3 - y)) * focal / (335 - z[:, None])
            view.points[head.IDS, :2] = pixels
            camera = solve_camera(view, actual, head.IDS)
            np.testing.assert_allclose(camera.project(actual), pixels, atol=.1)
            views.append(view)
        prior = actual.copy()
        prior[:, 0] *= 335 / (335 + (135 - prior[:, 2]).clip(-18, 60))
        prior[nose, 2] -= 5
        fitted = triangulate(views, prior, head.IDS)
        error = np.linalg.norm(fitted - actual, axis=1)
        self.assertLess(error.mean(), .5)
        self.assertLess(error[nose], 2)
        np.testing.assert_allclose(fitted, triangulate([views[0], views[2], views[1]], prior, head.IDS))

    def test_repeated_front_photos_without_metadata_keep_the_single_view_fit(self):
        view = sample_view()
        self.assertIsNone(head._focal_length(Image.fromarray(view.rgb)))
        hair = head._hair(view)
        _, _, vertices, anchors = head._fit([view], hair)
        repeated = head._fit([view, view, view], hair)
        np.testing.assert_allclose(vertices, repeated[2])
        self.assertTrue(np.isfinite(head._camera(view, anchors, vertices)).all())

    def test_refined_surface_preserves_neck_seams_and_eye_separation(self):
        view = sample_view()
        _, _, original, _ = head._fit([view], head._hair(view))
        wider = head.NEUTRAL.copy()
        wider[:, 0] *= 1.15
        fitted = original.copy()
        head._refine_surface(fitted, wider)
        self.assertTrue(np.isfinite(fitted).all())
        self.assertGreater(np.max(abs(fitted - original)), 1)
        rim = original[:, 1] < 7
        np.testing.assert_array_equal(fitted[rim], original[rim])
        eyes = (abs(original[:, 1]-150) < 15) & (original[:, 2] > 115)
        np.testing.assert_allclose(fitted[eyes, 1], original[eyes, 1], rtol=0, atol=1e-7)
        centers = eyes & (abs(abs(original[:, 0])-34) < 3)
        self.assertTrue(centers.any())
        np.testing.assert_allclose(fitted[centers, 0], original[centers, 0], atol=.25)
        _, index, inverse = np.unique(original, axis=0, return_index=True, return_inverse=True)
        np.testing.assert_allclose(fitted, fitted[index][inverse])

    def test_lip_curve_follows_both_corners_only_for_a_closed_mouth(self):
        view = sample_view()
        anchors = head.NEUTRAL.copy()
        view.points[14] = view.points[13]
        view.points[61, 1] -= 3
        view.points[291, 1] += 2
        vertices = anchors.copy()
        head._match_lips(view, vertices, anchors)
        np.testing.assert_allclose(vertices, anchors)
        self.assertGreater(anchors[head.IDS.index(61), 1], 74)
        self.assertLess(anchors[head.IDS.index(291), 1], 74)
        view.points[14, 1] += 9
        before = vertices.copy()
        head._match_lips(view, vertices, anchors)
        np.testing.assert_array_equal(vertices, before)

    def test_reflection_stays_on_the_open_eye(self):
        view = sample_view()
        view.points[468:473, :2] = [[146, 162], [152, 162], [146, 156], [140, 162], [146, 168]]
        pixels = np.array([[144.4, 161.1], [144, 149], [144, 172], [113, 162]])
        color = np.full((len(pixels), 3), 60.)
        head._eye_light(view, pixels, color)
        self.assertGreater(color[0, 0], 95)
        np.testing.assert_array_equal(color[1:], 60)
        view.points[159] = view.points[145]
        before = color.copy()
        head._eye_light(view, pixels, color)
        np.testing.assert_array_equal(color, before)

    def test_ear_texture_does_not_copy_the_background(self):
        view = sample_view()
        view.rgb[:] = (0, 255, 0)
        view.labels[:] = 0
        ears = np.array([[-87, 130, 42], [87, 130, 42]], dtype=float)
        sampled = head._ear_colour(view, view.labels, *ears.T)
        np.testing.assert_equal(sampled, np.tile(view.skin, (2, 1)))

    def test_cropped_cheek_and_bare_scalp_skip_detail_sampling(self):
        view = sample_view()
        view.labels[:] = 3
        view.points[50, 0] = 2
        left, right, scalp = head._surface_detail(view)
        self.assertIsNone(left)
        self.assertIsNotNone(right)
        self.assertIsNone(scalp)
        self.assertTrue(np.all(np.isfinite(right)))

    def test_hair_layer_stays_above_the_neck_seam(self):
        view = sample_view()
        view.labels[75:300, 30:100] = 1
        view.rgb[view.labels == 1] = [42, 33, 25]
        hair = head._hair(view)
        self.assertGreater(hair.width, 0)
        layer = head._long_hair(hair)
        self.assertGreater(layer.bounds[0, 1], .01)
        self.assertTrue(np.isfinite(layer.vertex_normals).all())


if __name__ == "__main__":
    unittest.main()
