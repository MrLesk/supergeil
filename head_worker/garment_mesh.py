"""Draft paired front/back panels in mm for the relaxed Supergeil mannequins.

Profiles were measured from horizontal sections of web/public/mannequins.
Each sleeve starts on the actual armhole. Each leg starts on half the pelvis.
Duplicate boundary vertices allow independent UVs and skeleton weights.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from trimesh.visual.texture import TextureVisuals

# Y, half width, back, front. A little room across chest, seat and belly
# bridges the two sides of the body instead of following every concavity.
TORSO = {
    "male": [
        (480, 235, -120, 140),
        (760, 220, -109, 143),
        (840, 207, -110, 140),
        (920, 187, -123, 139),
        (1000, 176, -94, 147),
        (1100, 164, -75, 154),
        (1170, 161, -86, 158),
        (1260, 174, -108, 155),
        (1320, 182, -124, 162),
        (1380, 185, -129, 139),
        (1440, 188, -111, 101),
        (1490, 188, -87, 83),
        (1540, 180, -49, 90),
    ],
    "female": [
        (480, 220, -110, 144),
        (780, 211, -110, 130),
        (860, 205, -127, 123),
        (930, 192, -137, 117),
        (990, 181, -116, 144),
        (1060, 162, -68, 158),
        (1140, 133, -42, 162),
        (1210, 138, -56, 167),
        (1260, 151, -70, 174),
        (1310, 166, -83, 185),
        (1390, 170, -96, 131),
        (1450, 169, -91, 97),
        (1510, 166, -66, 86),
        (1540, 162, -48, 90),
    ],
}
# Y, centre X, centre Z, horizontal radius, depth radius.
ARM = {
    "male": [
        (870, 298, 23, 29, 39),
        (940, 294, 12, 32, 37),
        (1060, 269, -18, 50, 56),
        (1150, 250, -31, 47, 51),
        (1250, 224, -27, 55, 64),
        (1340, 202, -19, 57, 79),
        (1460, 196, -15, 54, 75),
    ],
    "female": [
        (870, 280, -8, 28, 44),
        (940, 269, -23, 27, 34),
        (1060, 231, -45, 45, 43),
        (1140, 207, -59, 50, 41),
        (1250, 189, -43, 44, 48),
        (1340, 182, -34, 49, 59),
        (1460, 175, -14, 49, 62),
    ],
}
LEG = {
    "male": [
        (65, 188, -43, 42, 65),
        (155, 180, -64, 38, 47),
        (344, 166, -56, 63, 66),
        (465, 149, -23, 60, 67),
        (565, 129, 4, 66, 79),
        (690, 116, 18, 91, 99),
        (795, 103, 30, 100, 106),
    ],
    "female": [
        (65, 137, -26, 39, 66),
        (153, 136, -45, 34, 45),
        (344, 133, -43, 62, 62),
        (465, 119, -16, 56, 62),
        (565, 112, 6, 66, 72),
        (690, 114, 15, 80, 93),
        (795, 108, 16, 96, 101),
    ],
}


def profile(points, y):
    table = np.array(points)
    return PchipInterpolator(table[:, 0], table[:, 1:])(y).T


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def ring(n):
    angle = np.linspace(-np.pi / 2, np.pi / 2, n + 1)
    return np.sin(angle), np.maximum(0, np.cos(angle)) ** 0.81


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


@lru_cache(maxsize=2)
def body_surface(gender):
    """Match the actual rest pose used by the viewer, including the shoulder blades."""
    path = Path(__file__).resolve().parents[1] / "web/public/mannequins" / f"{gender}_realistic.glb"
    scene = trimesh.load(path, process=False)
    body = scene.geometry[f"MannequinBody_{gender}_Mesh"]
    return cKDTree(body.vertices), np.asarray(body.vertex_normals)


def clearance(scene, gender):
    """Resolve small intersections, sharing the adjustment across all stitched seams."""
    tree, normals = body_surface(gender)
    pieces = [part for key, part in scene.geometry.items() if key != "hood"]
    vertices = np.vstack([part.vertices for part in pieces])
    offsets = np.cumsum([0] + [len(part.vertices) for part in pieces])
    # Weld only in the working copy. Preserve the UV and animation splits on export.
    points, idx = np.unique(vertices.round(6), axis=0, return_inverse=True)
    faces = idx[np.vstack([part.faces + i for i, part in zip(offsets, pieces)])]
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    adjacency = csr_matrix((np.ones(len(edges)), edges.T), shape=(len(points),) * 2)
    adjacency = adjacency + adjacency.T
    weights = np.asarray(adjacency.sum(axis=1))
    for _ in range(2):
        distances, nearest = tree.query(points)
        normal = normals[nearest]
        signed = np.sum((points - tree.data[nearest]) * normal, axis=1)
        # Exclude deep folds touching the opposite side of the armpit.
        lift = np.where(distances < 0.045, np.clip(0.009 - signed, 0, 0.022), 0)
        raw = normal * lift[:, None]
        delta = raw
        for _ in range(8):
            delta = 0.23 * raw + 0.77 * (adjacency @ delta) / weights
        points += delta
    for part, i, j in zip(pieces, offsets, offsets[1:]):
        part.vertices = points[idx[i:j]]


class Draft:
    def __init__(self, pattern, gender, material):
        self.p = pattern
        self.gender = gender
        self.mat = material
        self.scene = trimesh.Scene()
        self.ease = {"regular": 16, "fitted": 8, "oversized": 38, "cropped": 16}[pattern.fit]
        if pattern.category == "outerwear":
            self.ease += 16
        if pattern.hood:
            self.ease += 8

    def add(self, name, panels):
        """Map visible fabric directly to the photograph and the reverse to a clean swatch."""
        vertices, uv, faces = [], [], []
        offset = 0
        for sign, points, u, v in panels:
            m, n = points.shape[:2]
            vertices.append(points.reshape(-1, 3))
            if sign < 0:
                u = 0.875 + 0.109 * points[..., 0] / 350
                v = (1580 - points[..., 1]) / 1600
            else:
                u = 0.75 * np.clip(u, 0.004, 0.996)
            uv.append(np.stack(np.broadcast_arrays(u, 1 - np.clip(v, 0.004, 0.996)), -1).reshape(-1, 2))
            i = np.arange(m * n).reshape(m, n)[:-1, :-1].ravel() + offset
            f = np.vstack([np.column_stack([i, i + n, i + 1]), np.column_stack([i + 1, i + n, i + n + 1])])
            faces.append(f if sign > 0 else f[:, ::-1])
            offset += m * n
        mesh = trimesh.Trimesh(
            np.vstack(vertices) * 0.001,
            np.vstack(faces),
            process=False,
            visual=TextureVisuals(uv=np.vstack(uv), material=self.mat),
        )
        self.scene.add_geometry(mesh, node_name=name, geom_name=name)

    def top(self):
        p = self.p
        tank = p.sub_type == "sleeveless_top"
        coat = p.sub_type == "long_coat"
        female = self.gender == "female"
        ease = self.ease
        hem = 514 if coat else 825 if p.sub_type == "jacket" else 927
        if p.fit == "cropped":
            hem = 1055
        elif p.fit == "oversized" and not coat:
            hem = 834
        elif p.fit == "fitted" and not coat:
            hem = 967
        hem += np.clip((p.boxiness - 0.58) * 120, -26, 24)
        pit = 1260
        a, c = ring(72)
        # Neckline and shoulder line share their ends but curve differently at the front and back.
        shoulder = (174 if female else 191) + ease * 0.48
        collar = (97 if tank else 80) + 3 * female
        shoulder_y = 1503 + ease * 0.4
        neck = np.sqrt(np.clip(1 - (a * shoulder / collar) ** 2, 0, 1))
        t = np.linspace(0, 1, 25)[:, None]
        y = np.linspace(pit, hem, int((pit - hem) / 8) + 1)[:, None]
        r, rear, front = profile(TORSO[self.gender], y[:, 0])
        v_pit = np.clip(p.split, 0.32, 0.48) if p.split < 1 else 0.4
        if coat:
            v_pit = 0.29
        if p.hood:
            v_pit = 0.51
        v = v_pit + (p.hem - 0.012 - v_pit) * (pit - y) / (pit - hem)
        # Measure taper and flare relative to the waist, then allow for body clearance.
        drape = gaussian_filter1d(np.clip((p.span(v[:, 0]) / max(p.span(0.55), 1) - 1) * 40, -3, 21), 2)
        if p.fit == "oversized" or p.hood:
            r = np.maximum(r, r[0] - 6)
        r += ease + drape
        lo = []
        seams = {}
        for sign in (1, -1):
            edge = (front if sign > 0 else rear) + sign * (ease + drape * 0.6)
            mid = (front + rear) * 0.5 - (88 if female else 47) * np.exp(-(((y[:, 0] - 1270) / 76) ** 2))
            ripple = (2.1 * np.sin(23 * a + y / 72) + 1.6 * np.cos(17 * a - y / 39)) * smooth((pit - y) / 120)
            ripple += 1.8 * np.exp(-(((y - hem - 10) / 5) ** 2))
            ripple += 3 * np.sin(y / 11 + 4 * a) * np.exp(-(((y - hem - 80) / 60) ** 2))
            x = (r[:, None] + ripple) * a
            z = mid[:, None] + ((edge - mid)[:, None] + sign * ripple) * c ** (0.68 if sign < 0 else 0.73)
            lower = xyz(x, y + 1.6 * np.sin(12 * a) * smooth((pit - y) / 160), z)
            # The open armhole follows a half ellipse in side view.
            top_y = shoulder_y + np.minimum((1 - abs(a)) * 66, 34)
            top_y = top_y - (137 if tank else 81) * neck if sign > 0 else top_y - 11 * neck
            yu = (1 - t) * top_y + t * pit
            xu = a * (shoulder * (1 - t) + r[0] * t - (38 if tank else 14) * np.sin(t * np.pi))
            arc = np.sin(np.pi * t) ** 0.76
            arm_z = -17 * (1 - t) + t * mid[0] + sign * arc * ((88 if female else 98) + ease * 0.87)
            curve = PchipInterpolator(*np.array(TORSO[self.gender])[:, [0, 3 if sign > 0 else 2]].T)
            crown = curve(yu) + sign * ease
            # Open out from the collar into the chest, with the rim lifted for a stitched band.
            neck_z = 7 + sign * neck * (100 if sign > 0 else 88) - 22 * abs(a) ** 2
            zu = arm_z + (crown - arm_z) * c ** (0.72 if sign < 0 else 0.78)
            zu += (neck_z - zu[0]) * np.maximum(0, 1 - t / 0.32) ** 2
            if sign < 0:
                zu -= (12 if female else 19) * np.sin(np.pi * t) ** 2 * c + 22 * np.exp(
                    -(((t - 0.15) / 0.12) ** 2)
                ) * c
            if sign > 0:
                zu += (
                    (28 if female else 8)
                    * np.exp(-(((t - 0.35) / 0.31) ** 2))
                    * a
                    * a
                    * np.sin(np.pi * t) ** 0.4
                )
            zu += sign * 2.6 * np.exp(-(((t - 0.05) / 0.028) ** 2))
            zu[0] = neck_z
            upper = xyz(xu, yu, zu)
            upper[-1] = lower[0]
            points = np.vstack((upper[:-1], lower))
            seams[sign] = upper
            start_v = (0.151 if p.hood else 0.06) + neck * (0.14 if tank else 0.02 if p.hood else 0.052)
            vu = (1 - t) * start_v + t * v_pit
            width = p.span(v)
            uv_upper = 0.5 + xu / r[0] * p.span(v_pit) * 0.98 / self.photo_width
            uv_lower = 0.5 + a * width * 0.985 / self.photo_width
            if p.hood:
                # The spread arms and raised hood make a flat lay wider than a worn chest.
                # Correct the aspect on the central print while preserving peripheral seams.
                uv_upper -= 0.105 * (uv_upper - 0.5) * (1 - a * a)
                uv_lower -= 0.105 * (uv_lower - 0.5) * (1 - a * a)
            lo.append((sign, points, np.vstack((uv_upper[:-1], uv_lower)), np.vstack((vu[:-1], v + 0 * a))))
        self.add("bodice", lo)
        if not tank:
            for side in (-1, 1):
                self.sleeve(side, seams, v_pit)
        if p.hood:
            self.hood()

    def sleeve(self, side, seams, v_pit):
        p = self.p
        short = p.sub_type == "short_sleeve_top"
        ease = self.ease
        end = 1185 if short else 920
        if short:
            end += np.clip((0.49 - p.cuff) * 240, -65, 63) - (70 if p.fit == "oversized" else 0)
        t = np.linspace(0, 1, 18 if short else 43)[:, None]
        # u runs from outer shoulder to armpit. Morph this loop into a round sleeve cap.
        u = np.linspace(0, 1, 25)
        b = np.cos(u * np.pi)
        a = np.sin(u * np.pi)
        band = smooth((t - 0.86) / 0.045)
        arm_y = (1 - t) * 1330 + t * end
        cx, cz, rx, rz = profile(ARM[self.gender], arm_y[:, 0])
        e = ease * 0.67 + (7 if short else 3)
        wave = (
            np.sin(t * 46 + 3 * b) * np.exp(-(((t - 0.5) / 0.26) ** 2)) * 2.8 + np.sin(12 * u + 4 * t) * 1.6
        )
        extra = e + wave - band * (e * 0.43) + 3 * np.exp(-(((t - 0.85) / 0.03) ** 2))
        x = cx[:, None] + b * (rx[:, None] + extra)
        y = arm_y + (1 - t) * (b * 49 - 14)
        # Different widths in the reference image at the shoulder and wrist.
        cap_y = 0.224 if p.hood else 0.14
        v = (1 - t) * (cap_y + (v_pit - cap_y) * u) + t * (p.cuff - 0.023)
        inside = np.interp(v, np.linspace(0, 1, len(p.sleeve_inside)), p.sleeve_inside)
        outside = np.maximum(p.span(v, True), inside)
        pix = inside + (0.5 + 0.413 * b) * (outside - inside)
        photo_u = 0.5 + side * pix / self.photo_width
        panels = []
        for sign in (1, -1):
            z = cz[:, None] + sign * a * (rz[:, None] + extra)
            tube = xyz(side * x, y, z)
            seam = seams[sign][:, 0 if side < 0 else -1]
            # Round the shoulder without pulling the underarm down into a point.
            blend = np.minimum(1, t / (0.77 if short else 0.44))
            tube += (seam - tube[0]) * (1 - blend[..., None]) ** 2
            bulge = np.sin(np.pi * blend) ** 0.82
            tube[:, :, 1] += 26 * bulge * (1 + b)
            tube[:, :, 0] += side * bulge * (9 if self.gender == "male" else 16) * np.maximum(0, b)
            tube[:, :, 2] += bulge * a * (sign * 15 - 9)
            if sign > 0:
                tube[:, :, 2] += (36 if self.gender == "female" else 9) * bulge * a**0.67
            if sign < 0:
                tube[:, :, 2] -= 18 * bulge * a**0.7
            if side > 0:
                panels.append((sign, tube[:, ::-1], photo_u[:, ::-1], v[:, ::-1]))
            else:
                panels.append((sign, tube, photo_u, v))
        self.add("sleeve_left" if side > 0 else "sleeve_right", panels)

    def hood(self):
        # A folded cowl with a deep draped centre falling between the shoulder blades.
        a = np.linspace(-np.pi, np.pi, 73)
        b = np.linspace(0, -2 * np.pi, 27)[:, None]
        back = np.maximum(0, np.cos(a))
        chin = np.maximum(0, -np.cos(a))
        fold = 4 * np.sin(5 * b + a * 2)
        x = np.sin(a) * (118 + (34 + fold) * np.cos(b))
        z = -np.cos(a) * (115 + (38 + fold) * np.cos(b)) - 20 * back + 4 * chin
        y = 1524 - 93 * back**4 + (41 - 17 * chin + fold) * np.sin(b) - 53 * chin**3
        self.add("hood", [(-1, xyz(x, y, z), None, None)])

    def bottom(self):
        p = self.p
        skirt = p.sub_type == "skirt"
        short = p.sub_type == "shorts"
        wide = p.fit == "oversized"
        end = 518 if skirt else 817
        a, c = ring(96)
        y = np.linspace(1018, end, 64 if skirt else 25)[:, None]
        r, rear, front = profile(TORSO[self.gender], y[:, 0])
        v = (1018 - y) / (1018 - end) * (0.963 if skirt else 0.25)
        # Waistband and pleats. The lower skirt is free of the body.
        band = 2 * np.tanh((y - 978) / 3)
        flare = np.clip((p.span(v) / max(p.span(0.1), 1) - 1) * 95, 0, 85) if skirt else 0
        pleat = (8 if p.pleats else 2) * np.cos(np.arcsin(a) * 28) * smooth((975 - y) / 180)
        radius = r[:, None] + 12 + flare + band + pleat
        panels = []
        start = {}
        for sign in (1, -1):
            mid = ((front + rear) * 0.5)[:, None]
            depth = (front if sign > 0 else rear)[:, None] + sign * (13 + band + pleat + flare * 0.66)
            seat = np.exp(-(((y - 862) / 100) ** 2))
            panel = xyz(a * radius, y, mid + c ** (1 - 0.43 * seat) * (depth - mid + sign * seat * 4))
            start[sign] = panel[-1]
            panels.append((sign, panel, 0.5 + a * p.span(v) * 0.982 / self.photo_width, v + 0.014))
        self.add("skirt" if skirt else "waistband", panels)
        if skirt:
            return
        # Estimate short length from the aspect ratio. Full-length hems
        # stay just clear of the feet, except for explicit ankle crops.
        short_hem = np.clip(1018 - 455 * len(p.width) / self.photo_width, 478, 655)
        hem = short_hem if short else 215 if p.fit == "cropped" else 91
        y = np.linspace(end, hem, 32 if short else 85)[:, None]
        cx, cz, rx, rz = profile(LEG[self.gender], y[:, 0])
        a, c = ring(48)
        transition = smooth((end - y) / 104)
        v_start = v[-1, 0] + 0.014
        v = v_start + (end - y) / (end - hem) * (0.981 - v_start)
        gap = np.interp(v, np.linspace(0, 1, len(self.leg_gap)), self.leg_gap)
        # Follow the width of one leg, excluding the gap. A deep split or
        # a wide stance in the photo must not make the entire leg wider.
        ease = 6 if p.fit == "fitted" else 17 if wide else 11
        leg_width = gaussian_filter1d((p.span(v) - gap)[:, 0], 2)
        taper = leg_width[:, None] / max(leg_width[0], 1)
        flat_radius = np.clip(92 * taper, 52, 105)
        if wide:
            flat_radius = np.maximum(flat_radius, 94)
        elif p.fit == "fitted":
            flat_radius = np.minimum(flat_radius, 51)
        rx = np.maximum(rx[:, None] + ease, flat_radius)
        rz = np.maximum(rz[:, None] + ease, flat_radius)
        for side in (-1, 1):
            panels = []
            crease = np.sin(y / 10 + 4 * a) * np.exp(-(((y - 510) / 64) ** 2)) * 2.5
            crease += np.cos(y / 67 + 13 * a) * 2 + np.sin(y / 9 + 3 * a) * smooth((214 - y) / 83) * 2.5
            x = np.maximum(0, cx[:, None] + (rx + crease) * a)
            # Meet at the centreline until the inseam has rounded into two tubes.
            x[:, 0] *= smooth((end - y[:, 0] - 104) / 36)
            for sign in (1, -1):
                z = cz[:, None] + sign * c * (rz + crease)
                tube = xyz(side * x, y, z)
                seam = start[sign][48:] if side > 0 else start[sign][48::-1]
                tube += (seam - tube[0]) * (1 - transition[..., None])
                u = 0.5 + side * (gap + (0.5 + 0.48 * a) * (p.span(v) - gap)) / self.photo_width
                u += (0.5 + seam[:, 0] / radius[-1, 0] * p.span(0.25) * 0.982 / self.photo_width - u[0]) * (
                    1 - transition
                )
                if side < 0:
                    panels.append((sign, tube[:, ::-1], u[:, ::-1], v))
                else:
                    panels.append((sign, tube, u, v))
            self.add("leg_left" if side > 0 else "leg_right", panels)

    def build(self, crop):
        self.photo_width = crop.shape[1]
        if self.p.category == "bottoms":
            mid = self.photo_width // 2
            self.leg_gap = np.argmax(crop[:, mid:, 3] > 145, axis=1)
            self.bottom()
        else:
            self.top()
        clearance(self.scene, self.gender)
        return self.scene
