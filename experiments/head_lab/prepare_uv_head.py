"""Clean via 1.6mm Voxel Remesh (genus-0 manifold), slice neck loop, mark connected back seam, and unwrap single UV sheet."""

import heapq
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


def mark_connected_back_seam(bm: bmesh.types.BMesh):
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    boundary_verts = [v for v in bm.verts if v.is_boundary]
    if not boundary_verts:
        return
    # Start at the rear-most boundary vertex near x = 0 (+Y is back in Blender)
    start_v = max(boundary_verts, key=lambda v: v.co.y - 3.0 * abs(v.co.x))
    # End near the top-back crown (x ~ 0, y ~ +0.02, high z)
    max_z = max(v.co.z for v in bm.verts)
    end_v = min(bm.verts, key=lambda v: abs(v.co.x) * 3.0 + abs(v.co.y - 0.02) + abs(v.co.z - max_z * 0.88))

    # Dijkstra shortest path biased to stay along the rear midline (x = 0, y > 0)
    dist = {start_v.index: 0.0}
    prev_edge = {}
    pq = [(0.0, start_v.index)]
    while pq:
        d, u_idx = heapq.heappop(pq)
        if u_idx == end_v.index:
            break
        if d > dist.get(u_idx, 1e18):
            continue
        u = bm.verts[u_idx]
        for e in u.link_edges:
            w = e.other_vert(u)
            mid = 0.5 * (u.co + w.co)
            penalty = 1.0 + 18.0 * abs(mid.x) + (8.0 if mid.y < 0.0 else 0.0)
            nd = d + e.calc_length() * penalty
            if nd < dist.get(w.index, 1e18):
                dist[w.index] = nd
                prev_edge[w.index] = (u_idx, e)
                heapq.heappush(pq, (nd, w.index))

    for e in bm.edges:
        e.seam = e.is_boundary

    cur = end_v.index
    while cur in prev_edge:
        u_idx, edge = prev_edge[cur]
        edge.seam = True
        cur = u_idx


def attach_uv_export_material(obj):
    mat = bpy.data.materials.new(name="UVExportMat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    tex = nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.new("DummyUV", width=64, height=64)
    tex.image = img
    if bsdf:
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    in_glb = Path(argv[0]).resolve()
    out_glb = Path(argv[1]).resolve()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(in_glb))

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bpy.context.view_layer.objects.active = meshes[0]
    for o in meshes:
        o.select_set(True)
    if len(meshes) > 1:
        bpy.ops.object.join()

    obj = bpy.context.view_layer.objects.active
    obj.name = "SupergeilHead"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Keep only largest connected component before voxel remesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    visited = set()
    components = []
    for v in bm.verts:
        if v.index in visited:
            continue
        comp = []
        stack = [v]
        visited.add(v.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb.index not in visited:
                    visited.add(nb.index)
                    stack.append(nb)
        components.append(comp)
    components.sort(key=len, reverse=True)
    for comp in components[1:]:
        bmesh.ops.delete(bm, geom=comp, context="VERTS")

    # Normalize height to 0.295m in metric human scale
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    z_min, z_max = min(zs), max(zs)
    scale = 0.295 / max(z_max - z_min, 1e-4)
    for v in bm.verts:
        v.co.x = (v.co.x - cx) * scale
        v.co.y = (v.co.y - cy) * scale
        v.co.z = (v.co.z - z_min) * scale
    has_open_edges = any(e.is_boundary or not e.is_manifold for e in bm.edges)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    bpy.context.view_layer.update()

    # If Hunyuan3D produced any open or non-manifold edges (e.g. thin cap brim or hair lock),
    # add a thin inward solidify wall before OpenVDB voxel remesh so the volume stays 100% watertight.
    if has_open_edges:
        sol = obj.modifiers.new(name="SolidifySeal", type="SOLIDIFY")
        sol.thickness = 0.006
        sol.offset = -1.0
        bpy.ops.object.modifier_apply(modifier=sol.name)

    # 1.15mm native OpenVDB Voxel Remesh -> higher facial crispness on eyelids, nostrils, and lips
    obj.data.remesh_voxel_size = 0.00115
    bpy.ops.object.voxel_remesh()
    # Keep only the main outer shell component (drop any tiny 8-vertex floating voxel specks)
    bm_v = bmesh.new()
    bm_v.from_mesh(obj.data)
    bm_v.verts.ensure_lookup_table()
    vis_v = set()
    v_comps = []
    for v in bm_v.verts:
        if v.index in vis_v:
            continue
        comp = []
        st = [v]
        vis_v.add(v.index)
        while st:
            cur = st.pop()
            comp.append(cur)
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb.index not in vis_v:
                    vis_v.add(nb.index)
                    st.append(nb)
        v_comps.append(comp)
    v_comps.sort(key=len, reverse=True)
    for comp in v_comps[1:]:
        bmesh.ops.delete(bm_v, geom=comp, context="VERTS")
    bmesh.ops.recalc_face_normals(bm_v, faces=list(bm_v.faces))
    bm_v.to_mesh(obj.data)
    bm_v.free()
    obj.data.update()
    bpy.ops.object.shade_smooth()

    # Subtle corrective smooth to polish voxel grid while keeping crisp eyelids, nostrils, and hair locks
    sm = obj.modifiers.new(name="Smooth", type="CORRECTIVE_SMOOTH")
    sm.factor = 0.22
    sm.iterations = 2
    sm.smooth_type = "LENGTH_WEIGHTED"
    sm.use_only_smooth = True
    bpy.ops.object.modifier_apply(modifier=sm.name)

    # Decimate to ~82k triangles before slicing open the neck boundary for denser facial geometry
    target_faces = 82000
    cur_faces = len(obj.data.polygons)
    if cur_faces > target_faces:
        dec = obj.modifiers.new(name="Decimate", type="DECIMATE")
        dec.ratio = target_faces / cur_faces
        bpy.ops.object.modifier_apply(modifier=dec.name)

    # Slice flat bottom neck cap so mesh becomes a pure genus-0 topological disc (1 boundary loop)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    cut_z = 0.295 * 0.048
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm,
        geom=geom,
        plane_co=Vector((0.0, 0.0, cut_z)),
        plane_no=Vector((0.0, 0.0, 1.0)),
        clear_inner=True,
        clear_outer=False,
    )
    for v in bm.verts:
        v.co.z -= cut_z
    bmesh.ops.triangulate(bm, faces=list(bm.faces))

    # Remove any tiny isolated fragments created by the neck plane cut
    bm.verts.ensure_lookup_table()
    visited = set()
    comps = []
    for v in bm.verts:
        if v.index in visited:
            continue
        c = []
        st = [v]
        visited.add(v.index)
        while st:
            cur = st.pop()
            c.append(cur)
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb.index not in visited:
                    visited.add(nb.index)
                    st.append(nb)
        comps.append(c)
    comps.sort(key=len, reverse=True)
    for c in comps[1:]:
        bmesh.ops.delete(bm, geom=c, context="VERTS")

    mark_connected_back_seam(bm)
    euler_char = len(bm.verts) - len(bm.edges) + len(bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    def uv_is_valid(mesh_data) -> tuple[bool, float, float, float]:
        uv_layer = mesh_data.uv_layers.active
        if not uv_layer or not uv_layer.data or not mesh_data.polygons:
            return False, 0.0, 0.0, 0.0
        us = [d.uv[0] for d in uv_layer.data]
        vs = [d.uv[1] for d in uv_layer.data]
        span_u = max(us) - min(us)
        span_v = max(vs) - min(vs)
        if span_u < 0.15 or span_v < 0.15:
            return False, span_u, span_v, 0.0
        nonzero_faces = 0
        for poly in mesh_data.polygons:
            if poly.loop_total < 3:
                continue
            uv0 = uv_layer.data[poly.loop_start].uv
            uv1 = uv_layer.data[poly.loop_start + 1].uv
            uv2 = uv_layer.data[poly.loop_start + 2].uv
            area2 = abs((uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv2[0] - uv0[0]) * (uv1[1] - uv0[1]))
            if area2 > 1e-10:
                nonzero_faces += 1
        cov = nonzero_faces / max(len(mesh_data.polygons), 1)
        return (cov >= 0.88), span_u, span_v, cov

    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")

    uv_method_used = "MINIMUM_STRETCH"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    try:
        bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", iterations=40, margin=0.004)
    except TypeError:
        uv_method_used = "ANGLE_BASED"
        bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.004)
    bpy.ops.object.mode_set(mode="OBJECT")

    ok_uv, su, sv, cov = uv_is_valid(obj.data)
    if not ok_uv:
        print(f"Warning: {uv_method_used} collapsed UVs (euler={euler_char}, span={su:.3f}x{sv:.3f}, cov={cov:.3f}); trying ANGLE_BASED...")
        uv_method_used = "ANGLE_BASED"
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.004)
        bpy.ops.object.mode_set(mode="OBJECT")
        ok_uv, su, sv, cov = uv_is_valid(obj.data)

    if not ok_uv:
        # Mesh has topological handles (genus > 0, e.g. hoop earrings or closed hair loops):
        # fall back to smart_project so every triangle gets a valid, distortion-free UV island.
        print(f"Warning: ANGLE_BASED collapsed UVs (euler={euler_char}, span={su:.3f}x{sv:.3f}, cov={cov:.3f}); falling back to smart_project...")
        uv_method_used = "SMART_PROJECT"
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(72.0),
            island_margin=0.012,
            area_weight=0.0,
            correct_aspect=True,
            scale_to_bounds=True,
        )
        bpy.ops.object.mode_set(mode="OBJECT")
        ok_uv, su, sv, cov = uv_is_valid(obj.data)

    if not ok_uv:
        raise RuntimeError(f"UV unwrapping failed after all fallbacks (euler={euler_char}, span={su:.3f}x{sv:.3f}, cov={cov:.3f})")

    bpy.ops.object.shade_smooth()
    attach_uv_export_material(obj)

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        export_texcoords=True,
        export_normals=True,
        export_yup=True,
    )
    print(
        f"Exported UV head ({uv_method_used}, euler={euler_char}, cov={cov:.3f}) to {out_glb}: "
        f"verts={len(obj.data.vertices)}, faces={len(obj.data.polygons)}"
    )


if __name__ == "__main__":
    main()
