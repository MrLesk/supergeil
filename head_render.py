"""CPU orthographic rendering and visibility for script-only GLB processing."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


SIZE = 512
VIEWS = (("front", 0), ("left", -35), ("right", 35))
BACKGROUND = (23, 25, 29)
LIGHT = np.array([-.27, .33, .90])


def sample(image, xy, interpolation=cv2.INTER_LINEAR):
    """Sample in pixel-center coordinates without OpenCV's large-axis limit."""
    xy = np.asarray(xy, dtype=np.float32)
    if not len(xy):
        return np.empty((0, *image.shape[2:]), dtype=image.dtype)
    parts = []
    for batch in np.array_split(xy, max(1, (len(xy)+16383)//16384)):
        result = cv2.remap(image, batch[:, :1], batch[:, 1:2], interpolation, borderMode=cv2.BORDER_REPLICATE)
        parts.append(result[:, 0])
    return np.concatenate(parts)


def linear_to_srgb(color):
    return np.where(color <= .0031308, 12.92*color, 1.055*np.maximum(color, 0)**(1/2.4)-.055)


def srgb_to_linear(color):
    return np.where(color <= .04045, color/12.92, ((color+.055)/1.055)**2.4)


@dataclass(frozen=True)
class Camera:
    center: np.ndarray
    rotation: np.ndarray
    scale: float
    principal: tuple[float, float] = (256, 255.5)

    def project(self, points):
        view = (points - self.center) @ self.rotation.T
        return view[:, :2]*[self.scale, -self.scale] + self.principal, view[:, 2]


def cameras(scene):
    rotations = [Rotation.from_euler('y', angle, degrees=True).as_matrix() for _, angle in VIEWS]
    vertices = np.vstack([mesh.vertices for mesh in scene.geometry.values()])
    width = max(np.ptp(vertices @ rotation[0]) for rotation in rotations)
    scale = .9*min(390/width, 475/np.ptp(vertices[:, 1]))
    return [Camera(scene.bounds.mean(axis=0), rotation, scale) for rotation in rotations]


def rasterize(mesh, camera, depth, owners, part, image=None, *, unlit=False):
    xy, z = camera.project(mesh.vertices)
    triangles = xy[mesh.faces]
    low = np.maximum(0, np.ceil(triangles.min(axis=1)-.5).astype(int))
    high = np.minimum(SIZE-1, np.floor(triangles.max(axis=1)-.5).astype(int))
    valid = (high >= low).all(axis=1)
    if image is not None:
        if not unlit:
            normals = mesh.vertex_normals @ camera.rotation.T
        if mesh.visual.kind == 'texture':
            material = mesh.visual.material
            texture = np.asarray(material.baseColorTexture.convert('RGBA' if material.alphaMode == 'MASK' else 'RGB'))
        else:
            colors = 255*linear_to_srgb(mesh.visual.vertex_colors[:, :3]/255)
    for face, triangle, (x0, y0), (x1, y1) in zip(mesh.faces[valid], triangles[valid], low[valid], high[valid]):
        start, middle, end = triangle
        a, b = middle-start, end-start
        area = a[0]*b[1] - a[1]*b[0]
        if abs(area) < 1e-8:
            continue
        yy, xx = np.mgrid[y0:y1+1, x0:x1+1]
        dx, dy = xx+.5-start[0], yy+.5-start[1]
        u, v = (dx*b[1]-dy*b[0])/area, (a[0]*dy-a[1]*dx)/area
        inside = (u >= -1e-7) & (v >= -1e-7) & (u+v <= 1+1e-7)
        ys, xs = yy[inside], xx[inside]
        bary = np.column_stack((1-u[inside]-v[inside], u[inside], v[inside]))
        distance = bary @ z[face]
        visible = distance > depth[ys, xs]
        if not visible.any():
            continue
        ys, xs = ys[visible], xs[visible]
        if image is not None:
            bary = bary[visible]
            if mesh.visual.kind == 'texture':
                uv = bary @ mesh.visual.uv[face]
                pixel = uv*[texture.shape[1], -texture.shape[0]] + [-.5, texture.shape[0]-.5]
                color = sample(texture, pixel)
                if texture.shape[2] == 4:
                    opaque = color[:, 3] >= 255*(material.alphaCutoff if material.alphaCutoff is not None else .5)
                    ys, xs, bary, color = ys[opaque], xs[opaque], bary[opaque], color[opaque, :3]
                    distance = distance[visible][opaque]
                else:
                    distance = distance[visible]
            else:
                color = bary @ colors[face]
                distance = distance[visible]
            if not unlit:
                normal = bary @ normals[face]
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
                diffuse = np.maximum(0, normal @ LIGHT)
                ambient = .68 if part == 1 else .50
                color = color*(ambient + (1-ambient)*diffuse[:, None])
            image[ys, xs] = np.rint(color).clip(0, 255).astype(np.uint8)
        else:
            distance = distance[visible]
        depth[ys, xs] = distance
        owners[ys, xs] = part


def render(head, hair, camera, *, color=False):
    depth = np.full((SIZE, SIZE), -np.inf)
    owners = np.zeros((SIZE, SIZE), dtype=np.uint8)
    image = np.full((SIZE, SIZE, 3), BACKGROUND, dtype=np.uint8) if color else None
    rasterize(head, camera, depth, owners, 1, image)
    if hair is not None:
        rasterize(hair, camera, depth, owners, 2, image)
    return depth, owners, image
