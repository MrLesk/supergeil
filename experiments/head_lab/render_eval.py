"""Render a standardized multi-angle PBR comparison sheet of a GLB head against the normalized selfies."""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_studio_world():
    world = bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()
    bg = nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.94, 0.95, 0.97, 1.0)
    bg.inputs["Strength"].default_value = 0.55
    out = nodes.new("ShaderNodeOutputWorld")
    links.new(bg.outputs["Background"], out.inputs["Surface"])


def add_area_light(name, location, energy, size, color, target):
    light_data = bpy.data.lights.new(name=name, type="AREA")
    light_data.energy = energy
    light_data.size = size
    light_data.color = color
    obj = bpy.data.objects.new(name=name, object_data=light_data)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(location)
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return obj


def upgrade_materials_for_sss():
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                if "skin" in mat.name.lower() or "head" in mat.name.lower():
                    if "Subsurface Weight" in node.inputs:
                        node.inputs["Subsurface Weight"].default_value = 0.18
                    if "Subsurface Scale" in node.inputs:
                        node.inputs["Subsurface Scale"].default_value = 0.008
                    if "Subsurface Radius" in node.inputs:
                        node.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)


def compute_bounds(objects):
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for obj in objects:
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            world_pt = obj.matrix_world @ Vector(corner)
            mins.x = min(mins.x, world_pt.x)
            mins.y = min(mins.y, world_pt.y)
            mins.z = min(mins.z, world_pt.z)
            maxs.x = max(maxs.x, world_pt.x)
            maxs.y = max(maxs.y, world_pt.y)
            maxs.z = max(maxs.z, world_pt.z)
    return mins, maxs


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    glb_path = Path(argv[0]).resolve()
    out_dir = Path(argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    clear_scene()
    setup_studio_world()
    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    upgrade_materials_for_sss()
    mins, maxs = compute_bounds(meshes)
    center = (mins + maxs) * 0.5
    height = max(maxs.z - mins.z, 1e-3)
    focus = Vector((center.x, center.y, mins.z + height * 0.54))

    add_area_light("KeyLight", (focus.x + height * 1.4, focus.y - height * 2.4, focus.z + height * 1.1), 18.0 * (height ** 2), height * 1.6, (1.0, 0.97, 0.94), focus)
    add_area_light("FillLight", (focus.x - height * 1.8, focus.y - height * 2.0, focus.z + height * 0.4), 10.0 * (height ** 2), height * 2.0, (0.92, 0.96, 1.0), focus)
    add_area_light("RimLight", (focus.x - height * 0.6, focus.y + height * 2.2, focus.z + height * 1.3), 12.0 * (height ** 2), height * 1.2, (1.0, 0.99, 0.96), focus)

    cam_data = bpy.data.cameras.new("EvalCam")
    cam_obj = bpy.data.objects.new("EvalCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = True
        scene.cycles.device = "GPU"
    except Exception:
        pass
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = 900
    scene.render.resolution_y = 900

    # Blender imports glTF (+Y up, +Z forward) transformed so character faces -Y with +Z up.
    views = [
        ("front", 0.0, 0.0, 58.0, 2.55, focus),
        ("left", -29.2, 0.0, 58.0, 2.55, focus),
        ("right", 30.8, 0.0, 58.0, 2.55, focus),
        ("back_quarter", -135.0, 5.0, 58.0, 2.65, focus),
        ("zoom_eyes", -5.0, 1.0, 75.0, 1.38, Vector((center.x, center.y, mins.z + height * 0.58))),
    ]

    for name, yaw_deg, pitch_deg, lens_mm, dist_mult, look_at in views:
        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        dist = height * dist_mult
        # Front in Blender glTF import is along -Y
        dx = math.sin(yaw) * math.cos(pitch) * dist
        dy = -math.cos(yaw) * math.cos(pitch) * dist
        dz = math.sin(pitch) * dist
        cam_obj.location = look_at + Vector((dx, dy, dz))
        cam_data.lens = lens_mm
        direction = look_at - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out_dir / f"{name}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
