"""Offline tests for the six-view build. No personal files or GPU required."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

if __package__:
    from . import studio_head as studio
    from .job_queue import STUDIO_ROLES
else:
    import studio_head as studio
    from job_queue import STUDIO_ROLES


class StudioHeadTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.uploads = self.work / "uploads"
        self.uploads.mkdir()
        self.files = {}
        self.assertEqual(set(studio.VIEW_FILES), STUDIO_ROLES)
        for role in STUDIO_ROLES:
            path = self.uploads / f"raw_{role}.png"
            sample = Image.new("RGBA", (512, 512), (0, 0, 0, 254))
            sample.putpixel((0, 0), (0, 0, 0, 0))
            info = PngInfo()
            info.add_text("comment", "sensitive metadata")
            sample.save(path, pnginfo=info)
            self.files[role] = str(path)

    def test_require_matched_scale_and_transparency(self):
        studio.validate_views(self.files)
        for mode, size in (("RGB", 512), ("RGBA", 256), ("RGBA", 1024)):
            with self.subTest(mode=mode, size=size):
                sample = Image.new(mode, (size, size), "white")
                sample.putpixel((0, 0), 0)
                sample.save(self.files["left"])
                with self.assertRaises(studio.PortraitError) as error:
                    studio.validate_views(self.files)
                self.assertEqual(error.exception.code, "studio_views")

    def test_never_use_unrelated_files_and_release_intermediates(self):
        (self.work / "selfie_front.jpeg").write_bytes(b"other portrait")
        steps = []

        def run(args, *, check, timeout):
            self.assertTrue(check and timeout > 0)
            if args[1] == studio.shape.__file__:
                self.assertEqual(args[2].name, studio.VIEW_FILES["front"])
                self.assertEqual({p.name for p in args[2].parent.iterdir()}, set(studio.VIEW_FILES.values()))
                args[3].write_bytes(b"raw")
            elif args[0] == "blender":
                self.assertEqual(args[-2].read_bytes(), b"raw")
                args[-1].write_bytes(b"clean")
            else:
                self.assertEqual(args[-3].read_bytes(), b"clean")
                self.assertFalse((args[-1] / "selfie_front.jpeg").exists())
                args[-2].write_bytes(b"complete")

        front = SimpleNamespace(facing=1, skin=[191, 144, 121])
        with (patch.object(studio, "available", return_value=True),
              patch.object(studio, "_read_view", return_value=front),
              patch.object(studio.subprocess, "run", side_effect=run)):
            result = studio.build_studio_head(self.work, self.files, lambda step, _: steps.append(step))
        self.assertEqual(steps, [0, 1, 2, 3])
        self.assertEqual(Path(result["headGlbPath"]).read_bytes(), b"complete")
        self.assertEqual(result["neckSkinHex"], "#bf9079")
        self.assertEqual(list(self.uploads.glob("studio-*")), [])
        self.assertFalse((self.work / studio.VIEW_FILES["back"]).exists())
        for role in studio.ROLES:
            with Image.open(self.work / studio.VIEW_FILES[role]) as preview:
                self.assertEqual(preview.size, (512, 512))
                self.assertNotIn("comment", preview.info)

    def test_smoothing_removes_a_thin_spike_and_keeps_face_points_fixed(self):
        import sys
        with patch.object(sys, "path", [str(studio.LAB), *sys.path]):
            import bake_pbr_head_v9 as baker
        side = 25
        x, z = np.mgrid[:side, :side].reshape(2, -1) * .001 - .012
        slab = np.column_stack((x, np.full_like(x, .25), z))
        tip = len(slab) // 2
        slab[tip, 1] += .009
        vertices = np.vstack([slab, [.03, .14, .08]])
        quads = [i * side + j for i in range(side - 1) for j in range(side - 1)]
        faces = np.array([[q, q + 1, q + side] for q in quads] +
                         [[q + 1, q + side + 1, q + side] for q in quads])
        result = baker.smooth_isolated_strands(vertices, faces, .18)
        self.assertLess(result[tip, 1], .251)
        np.testing.assert_array_equal(result[-1], vertices[-1])
        np.testing.assert_array_equal(result[0], vertices[0])

    def test_feature_positions_come_from_the_visible_side(self):
        # The lab scripts normally run in their own process from the repo root.
        import sys
        with patch.object(sys, "path", [str(studio.LAB), *sys.path]):
            import bake_pbr_head_v9 as baker
        positions = np.array([[.032, .03, .05], [-.032, .03, .05], [.025, -.04, .05], [-.025, -.04, .05]])
        front = np.repeat(positions, 4, axis=0)
        vertices = np.vstack([front, front * [1, 1, -1]])
        normals = np.tile([0., 0., 1.], (len(vertices), 1))
        camera = np.array([0., 0., 0., 0., 0., -1., 0.])
        pixels = baker.v4.cam_project(positions, camera, 512)[0]
        landmarks = np.zeros((468, 2))
        landmarks[[386, 374]], landmarks[[159, 145]], landmarks[291], landmarks[61] = pixels
        view = SimpleNamespace(alpha=np.zeros((512, 512)), landmarks_2d=landmarks)
        result = baker.expression_points(vertices, normals, view, camera)
        np.testing.assert_allclose([result[k] for k in ("leftEye", "rightEye", "leftLip", "rightLip")], positions)
