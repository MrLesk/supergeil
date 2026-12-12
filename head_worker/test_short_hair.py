"""Offline checks for the short hairstyle. All pixels and landmarks are synthetic."""

import unittest

import numpy as np

if __package__:
    from . import head_pipeline as head, short_hair
else:
    import head_pipeline as head
    import short_hair


def portrait(slope=.4, colour=(81, 57, 42), shift=0):
    scale = 2
    points = np.zeros((478, 3))
    points[:] = [180, 180, 0]
    points[head.IDS] = head.NEUTRAL * [1, -1, -1] + [180, 310, 175]
    y, x = np.indices((360 * scale, 360 * scale)) / scale
    x = x - 180 - shift
    height = 310 - y
    labels = np.zeros(x.shape, dtype=np.uint8)
    labels[(abs(x) < 70) & (height > 30) & (height < 250)] = 3
    hair = (abs(x) < 49) & (height > 232 + 2*np.sin(x/12)) & (height < 279 - 12*(x/49)**2)
    labels[hair] = 1
    skin = np.array([161., 114., 93.])
    rgb = np.zeros((*x.shape, 3), dtype=np.uint8)
    rgb[labels == 3] = skin
    rgb[hair] = colour + 19*np.sin(1.7 * (x[hair] - slope*height[hair]))[:, None]
    return head.View(rgb, labels, points * scale, np.eye(3), skin)


class ShortHairTests(unittest.TestCase):
    def test_sweep_follows_strands_and_angled_views(self):
        front = portrait()
        measured = short_hair._measure([front])
        self.assertGreater(measured.drift, 5)
        self.assertLess(short_hair._measure([portrait(slope=-.4)]).drift, -5)
        side = portrait(colour=(116, 87, 67), shift=-27)
        side.rotation = np.array([[.8, 0, .6], [0, 1, 0], [-.6, 0, .8]])
        combined = short_hair._measure([front, side])
        self.assertLess(combined.crest, measured.crest)
        self.assertTrue(np.all(combined.colour > measured.colour))

    def test_hair_rises_above_the_fitted_skull_and_exports_repeatably(self):
        view = portrait()
        hair = head._hair(view)
        _, _, fitted, anchors = head._fit([view], hair)
        mesh = short_hair.build_short_hair([view], fitted, anchors, hair)
        self.assertIsNotNone(mesh)
        self.assertTrue(np.isfinite(mesh.vertices).all())
        self.assertTrue((mesh.area_faces > 0).all())
        self.assertTrue(((mesh.visual.uv >= 0) & (mesh.visual.uv <= 1)).all())
        self.assertGreater(mesh.bounds[1, 1], fitted[:, 1].max()/1000 + .003)
        self.assertLess(mesh.bounds[1, 1], .32)
        self.assertGreater(mesh.bounds[1, 2], .095)
        # A raised centre alone gives a pointed silhouette. The high part
        # should stay broad over the forehead, with a shorter drop on the sides.
        x, y, z = mesh.vertices.T
        crest = (y > y.max() - .015) & (z > .065)
        self.assertLess(x[crest].min(), -.035)
        self.assertGreater(x[crest].max(), .035)
        alpha = np.asarray(mesh.visual.material.baseColorTexture)[:, :, 3]
        self.assertGreater(np.mean(alpha[80:220, 180:460]), 240)
        self.assertLess(np.mean(alpha[:, [0, -1]]), 10)
        repeat = short_hair.build_short_hair([view], fitted, anchors, hair)
        np.testing.assert_array_equal(mesh.vertices, repeat.vertices)
        np.testing.assert_array_equal(mesh.visual.material.baseColorTexture,
                                      repeat.visual.material.baseColorTexture)
        self.assertEqual(mesh.export(file_type="glb"), repeat.export(file_type="glb"))

    def test_background_pixels_never_enter_hair_texture(self):
        view = portrait()
        hair = head._hair(view)
        _, _, fitted, anchors = head._fit([view], hair)
        mesh = short_hair.build_short_hair([view], fitted, anchors, hair)
        view.rgb[view.labels == 0] = [255, 0, 255]
        changed = short_hair.build_short_hair([view], fitted, anchors, hair)
        np.testing.assert_array_equal(mesh.visual.material.baseColorTexture,
                                      changed.visual.material.baseColorTexture)

    def test_skip_missing_cropped_flat_and_long_hair(self):
        for style in ('shaved', 'cropped', 'flat', 'long', 'buzz'):
            with self.subTest(style=style):
                view = portrait()
                if style == 'shaved':
                    view.labels[:] = 0
                elif style == 'cropped':
                    view.labels = view.labels[76:]
                    view.rgb = view.rgb[76:]
                    view.points[:, 1] -= 76
                elif style == 'flat':
                    view.rgb[view.labels == 1] = [40, 35, 29]
                elif style == 'long':
                    view.labels[110:580, 180:235] = 1
                else:
                    view.labels[120:300, 225:265] = 1
                    view.labels[120:300, 455:495] = 1
                self.assertIsNone(short_hair.build_short_hair([view], None, None, head._hair(view)))


if __name__ == '__main__':
    unittest.main()
