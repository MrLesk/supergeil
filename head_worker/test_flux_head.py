"""Verify the FLAME and FLUX script handoffs without photos or a GPU."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

if __package__:
    from . import flux_head as flux
else:
    import flux_head as flux


class FluxHeadTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.uploads = self.work / "uploads"
        self.uploads.mkdir()
        self.files = {role: f"{role}.jpg" for role in ("right", "front", "left")}
        # A camera preview is mirrored. The left slot points right in the raw image.
        self.turns = {"front.jpg": 0, "left.jpg": .45, "right.jpg": -.4}
        self.enterContext(patch.object(flux, "available", return_value=True))
        self.enterContext(patch.object(flux, "_read_view", side_effect=lambda path: SimpleNamespace(
            facing=1, skin=[191, 144, 121], rotation={(0, 2): self.turns[path]})))
        self.enterContext(patch.object(flux, "_preview", return_value=Image.new("RGBA", (1, 1))))
        self.steps = []

    def build(self):
        return flux.build_flux_head(self.work, self.files, lambda step, _: self.steps.append(step))

    def test_runs_in_view_order_and_publishes_only_the_final_mesh(self):
        scripts = []

        def run(command, **kwargs):
            _, script, *args = command
            scripts.append(script.name)
            self.assertFalse((self.work / "head.glb").exists())
            output = args[-1]
            self.assertTrue(output.is_relative_to(self.uploads))
            if script.name == "head_pipeline.py":
                self.assertEqual(args[1:4], ["front.jpg", "right.jpg", "left.jpg"])
            else:
                self.assertTrue(args[0].is_file())
            if script.name == "head_imagegen.py":
                self.assertEqual(args[4:7], ["front.jpg", "right.jpg", "left.jpg"])
            if script.name == "head_hair_detail.py":
                self.assertEqual([p.name for p in args[4:7]],
                                 ["left-generated.png", "right-generated.png", "front-generated.png"])
            output.write_bytes(script.name.encode())

        with patch.object(flux.subprocess, "run", side_effect=run):
            result = self.build()
        self.assertEqual(scripts, ["head_pipeline.py", "head_imagegen.py", "head_front_match.py",
                                   "head_side_refine.py", "head_hair_detail.py"])
        self.assertEqual(self.steps, [0, 1, 2, 3])
        self.assertEqual(result["neckSkinHex"], "#bf9079")
        self.assertEqual(Path(result["headGlbPath"]).read_bytes(), b"head_hair_detail.py")
        self.assertEqual(list(self.uploads.iterdir()), [])

    def test_rejects_repeated_sides_before_starting_flux(self):
        self.turns["left.jpg"] = -.42
        with patch.object(flux, "_run") as script, self.assertRaises(flux.PortraitError) as caught:
            self.build()
        self.assertEqual(caught.exception.code, "flux_views")
        script.assert_not_called()

    def test_failed_edit_discards_intermediate_meshes(self):
        with (patch.object(flux.subprocess, "run", side_effect=[None, subprocess.CalledProcessError(1, "edit")]),
              self.assertRaises(flux.PortraitError) as caught):
            self.build()
        self.assertEqual(caught.exception.code, "flux_failed")
        self.assertFalse((self.work / "head.glb").exists())
        self.assertEqual(list(self.uploads.iterdir()), [])
