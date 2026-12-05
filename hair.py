"""Procedural layered curls fitted to the surface of an upright FLAME head."""

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


def scalp_radii(origin, directions, triangles):
    """Find the outer surface along each ray from inside the skull."""
    first, second, third = triangles.transpose(1, 0, 2)
    edge_a, edge_b = second - first, third - first
    start = origin - first
    cross_start = np.cross(start, edge_a)
    distance_numerator = np.einsum('ij,ij->i', edge_b, cross_start)
    radii = []
    for batch in np.array_split(directions, max(1, (len(directions) + 47) // 48)):
        cross_ray = np.cross(batch[:, None], edge_b[None])
        determinant = np.einsum('bfi,fi->bf', cross_ray, edge_a)
        inverse = np.divide(1, determinant, out=np.zeros_like(determinant), where=np.abs(determinant) > 1e-10)
        u = np.einsum('bfi,fi->bf', cross_ray, start) * inverse
        v = (batch @ cross_start.T) * inverse
        distance = distance_numerator * inverse
        hit = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7) & (distance > 0)
        radii.extend(np.max(np.where(hit, distance, 0), axis=1))
    radii = np.asarray(radii)
    if np.any(radii == 0):
        raise ValueError('Could not fit the hairstyle to the scalp surface.')
    return radii


def directions(theta, phi):
    return np.stack((np.sin(theta)*np.sin(phi), np.cos(phi), np.cos(theta)*np.sin(phi)), axis=-1)


def hairline(theta):
    # The front stops above the forehead. The sides and back reach farther down the skull.
    return 0.98 + 0.37*(1-np.cos(theta)) + 0.048*np.sin(2*theta+0.5) + 0.025*np.sin(7*theta)


def grid_faces(rows, columns, reverse=False):
    corner = np.arange(rows * columns).reshape(rows, columns)[:-1, :-1].ravel()
    faces = np.vstack((
        np.column_stack((corner, corner+1, corner+columns)),
        np.column_stack((corner+1, corner+columns+1, corner+columns)),
    ))
    return faces[:, ::-1] if reverse else faces


def hair_texture():
    size = 256
    rng = np.random.default_rng(42)
    y, x = np.indices((size, size), dtype=np.float64) / (size - 1)
    noise = rng.normal(0, .055, size)
    strand_index = np.rint(((x + .012*np.sin(7*y+4*x)) % 1) * (size - 1)).astype(int)
    highlights = .13*(.5+.5*np.cos(2*np.pi*(x-.28+.045*np.sin(11*y))))**3
    sheen = .87 + highlights + noise[strand_index] + .045*np.sin(2*np.pi*(7*x+.23*np.sin(8*y)))
    depth = .80 + .20*np.sin((.12 + .80*y)*np.pi/2)
    color = (sheen*depth)[..., None] * np.array([92, 63, 48])
    return Image.fromarray(np.rint(color).clip(0, 255).astype(np.uint8))


def layered_curls(vertices, faces):
    """Create a scalp cap and tapered locks as one independently removable mesh."""
    rng = np.random.default_rng(675)
    crown = vertices[:, 1].max()
    upper = vertices[vertices[:, 1] > crown-.108]
    radius = np.ptp(upper[:, 0]) / 2
    center = (upper.min(axis=0) + upper.max(axis=0)) / 2
    origin = np.array([center[0], crown - 1.26*radius, center[2]])
    triangles = vertices[faces]

    cap_angles = np.linspace(-np.pi, np.pi, 81)
    ring_fraction = np.linspace(.009, 1, 32)
    cap_theta, cap_t = np.meshgrid(cap_angles, ring_fraction)
    cap_dirs = directions(cap_theta, cap_t * hairline(cap_theta)).reshape(-1, 3)
    cap_radii = scalp_radii(origin, cap_dirs, triangles)
    volume = radius*(.10 + .042*np.cos(5*cap_theta - 3*cap_t)) * (1-.82*cap_t**6)
    cap = origin + (cap_radii + volume.ravel())[:, None] * cap_dirs
    cap_faces = grid_faces(*cap_t.shape, reverse=True)
    crown_point = origin + [0, scalp_radii(origin, np.array([[0, 1, 0]]), triangles)[0] + .12*radius, 0]
    cap_faces = np.vstack((cap_faces, np.column_stack((np.full(len(cap_angles)-1, len(cap)), np.arange(1, len(cap_angles)), np.arange(len(cap_angles)-1)))))
    parts = [np.vstack((cap, crown_point))]
    indices = [cap_faces]
    coordinates = [np.vstack((np.column_stack(((cap_theta.ravel()+np.pi)/(2*np.pi), 1-cap_t.ravel())), [.5, 1]))]
    vertex_offset = len(parts[0])

    # The angular gaps leave the front of the face open. Three layers give the curls depth.
    left = np.linspace(-3.05, -.64, 13)
    right = np.linspace(.62, 3.08, 13)
    lock_angles = np.tile(np.concatenate((left, right)), 3)
    layer = np.repeat(np.arange(3), len(left)+len(right))
    lock_angles += rng.uniform(-.058, .058, len(lock_angles))
    root_angles = hairline(lock_angles) * rng.uniform(.68, .99, len(layer))
    root_dirs = directions(lock_angles, root_angles)
    roots = origin + (scalp_radii(origin, root_dirs, triangles) + .040*radius)[:, None] * root_dirs

    length = np.linspace(0, 1, 88)
    cross_section = np.linspace(0, 2*np.pi, 15)
    tube_faces = grid_faces(len(length), len(cross_section))
    tube_uv = np.column_stack((np.tile(cross_section/(2*np.pi), len(length)), np.repeat(1-length, len(cross_section))))
    for theta, tier, root in zip(lock_angles, layer, roots):
        spread = np.sin(length * np.pi/2) ** .92
        sway = (.13*np.sin(2*theta) + rng.uniform(-.10, .10)) * spread
        flow = np.stack((np.sin(theta+sway), np.zeros_like(length), np.cos(theta+sway)), axis=1)
        across = np.stack((flow[:, 2], np.zeros_like(length), -flow[:, 0]), axis=1)
        final_radius = radius * (1.29 + .15*tier + rng.uniform(-.10, .14))
        root_radius = np.linalg.norm((root - origin)[[0, 2]])
        drape = root_radius + (final_radius-root_radius) * spread
        blend = np.minimum(1, 4*length)[:, None]
        middle = root + blend * (origin + drape[:, None]*flow - root)
        drop = radius * (3.40 + rng.uniform(-.46, .50) - .17*tier)
        middle[:, 1] = root[1] - drop*length
        phase = rng.uniform(0, 2*np.pi)
        spiral = phase + 2*np.pi*rng.uniform(3.0, 5.4) * length**1.16
        amplitude = radius * rng.uniform(.085, .20) * np.sin(.93*np.pi*length)**.55
        middle += amplitude[:, None] * (np.sin(spiral)[:, None]*flow + .88*np.cos(spiral)[:, None]*across)

        tangent = np.gradient(middle, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        width_axis = np.cross(tangent, flow)
        width_axis /= np.linalg.norm(width_axis, axis=1, keepdims=True)
        depth_axis = np.cross(tangent, width_axis)
        width = radius * rng.uniform(.054, .112) * (.66+.34*spread) * (.04+.96*np.sqrt(1-length))
        grooves = 1 + .10*np.cos(5*cross_section + phase)
        tube = middle[:, None] + width[:, None, None] * grooves[None, :, None] * (
            width_axis[:, None]*np.cos(cross_section)[None, :, None]
            + .62*depth_axis[:, None]*np.sin(cross_section)[None, :, None]
        )
        parts.append(tube.reshape(-1, 3))
        indices.append(tube_faces + vertex_offset)
        coordinates.append(tube_uv)
        vertex_offset += len(tube_uv)

    mesh = trimesh.Trimesh(vertices=np.vstack(parts), faces=np.vstack(indices), process=False)
    mesh.visual = TextureVisuals(
        uv=np.vstack(coordinates),
        material=PBRMaterial(baseColorTexture=hair_texture(), roughnessFactor=.80, metallicFactor=0, doubleSided=True),
    )
    return mesh
