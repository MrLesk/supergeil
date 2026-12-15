"""Offline checks for the Dust preview adapter. No portraits or weights required."""

import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import trimesh

from experiments.head_lab.dust_head import load_view, mesh_views, portrait


def solid(extents, rgba):
    part = trimesh.creation.box(extents=extents)
    part.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(baseColorFactor=rgba))
    return part


class DustPreviewTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "head.glb"

    def test_portrait_has_embedded_skin_colour_and_preserves_instances(self):
        source = trimesh.Scene()
        source.add_geometry(solid([.02] * 3, [0, 255, 0, 255]), node_name="eye")
        source.add_geometry(solid([.2, .28, .18], [255, 128, 0, 255]), node_name="face")
        source.add_geometry(solid([.25, .4, .2], [20, 10, 5, 255]), node_name="curl", geom_name="lock")
        source.graph.update(frame_to="curl.001", geometry="lock", translation=[.1, 0, 0])
        source.export(self.path)

        data = portrait(self.path, ["curl"])
        header = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])
        self.assertEqual(header["meshes"][0]["name"], "Portrait")
        self.assertTrue(all("bufferView" in image for image in header["images"]))
        self.assertNotIn('"uri"', json.dumps(header))
        preview = trimesh.load_scene(io.BytesIO(data), file_type="glb", process=False)
        np.testing.assert_allclose(preview.bounds, source.bounds, atol=1e-6)
        self.assertEqual(len(preview.to_mesh().faces), 48)
        skin = preview.geometry["Portrait"]
        self.assertEqual(skin.visual.material.baseColorTexture.getpixel((0, 0)), (255, 188, 0))
        hair = [mesh for name, mesh in preview.geometry.items() if name.startswith("Hair_")]
        self.assertEqual([len(part.faces) for part in hair], [24])

    def test_rejects_bad_hair_names_and_unrelated_mesh_inputs(self):
        source = trimesh.Scene()
        source.add_geometry(solid([.2] * 3, [255, 128, 0, 255]), node_name="face")
        source.export(self.path)
        for prefixes in (["typo"], ["face"]):
            with self.assertRaisesRegex(ValueError, "hair node"):
                portrait(self.path, prefixes)
        with self.assertRaisesRegex(ValueError, "front-matched"):
            mesh_views(self.path)

    def test_view_keeps_aspect_ratio_and_flattens_alpha_on_white(self):
        image = Image.new("RGBA", (256, 512), (0, 0, 0, 128))
        path = self.path.with_suffix(".png")
        image.save(path)
        view = load_view(path)
        self.assertEqual(view.size, (512, 512))
        self.assertEqual(view.getpixel((127, 256)), (255, 255, 255))
        self.assertEqual(view.getpixel((128, 256)), (127, 127, 127))


if __name__ == "__main__":
    unittest.main()
