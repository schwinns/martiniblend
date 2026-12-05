# src/martiniblend/render_modes.py
from __future__ import annotations

import bpy
import numpy as np

from .engine import SESSION
from .radii import get_martini_radii

SLICE_POINT_GN = "MartiniBlend_SlicePoints"
SLICE_MESH_GN = "MartiniBlend_SliceMesh"
POINTS_GN = "MartiniBlend_Points"

SLICE_MOD_NAME = "MartiniSlice"
POINTS_MOD_NAME = "MartiniPoints"
VIZ_MOD_NAME = "MartiniViz"
POINT_RADIUS_ATTR = "mb_point_radius"


def detect_coordinate_transform(
    obj: bpy.types.Object | None,
    universe,
) -> tuple[float, np.ndarray]:
    """Detect scale (A -> Blender units) and origin offset used by load_system()."""
    if "coord_scale" in SESSION and "coord_offset" in SESSION:
        return float(SESSION["coord_scale"]), np.asarray(SESSION["coord_offset"], dtype=np.float32)

    scale = 0.1  # standard Angstrom -> nm fallback
    offset = np.zeros(3, dtype=np.float32)

    if obj is not None and obj.type == "MESH" and universe is not None:
        n_verts = len(obj.data.vertices)
        if n_verts > 0 and n_verts == len(universe.atoms):
            mesh_co = np.empty(n_verts * 3, dtype=np.float32)
            obj.data.vertices.foreach_get("co", mesh_co)
            mesh_co = mesh_co.reshape((-1, 3))

            raw_co = universe.atoms.positions.astype(np.float32)
            raw_span = float(np.linalg.norm(np.ptp(raw_co, axis=0)))
            mesh_span = float(np.linalg.norm(np.ptp(mesh_co, axis=0)))
            if raw_span > 1e-6 and mesh_span > 1e-6:
                ratio = mesh_span / raw_span
                if abs(ratio - 0.1) < 0.01:
                    scale = 0.1
                elif abs(ratio - 1.0) < 0.05:
                    scale = 1.0
                else:
                    scale = ratio
            offset = np.mean(mesh_co - raw_co * scale, axis=0).astype(np.float32)

    SESSION["coord_scale"] = scale
    SESSION["coord_offset"] = offset
    return scale, offset


def get_coord_scale() -> float:
    obj = bpy.data.objects.get(SESSION.get("object_name", ""))
    scale, _ = detect_coordinate_transform(obj, SESSION.get("universe"))
    return scale


def _build_slice_node_group(name: str, domain: str) -> bpy.types.NodeTree:
    existing = bpy.data.node_groups.get(name)
    if existing is not None:
        return existing

    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    iface = tree.interface
    iface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    iface.new_socket("Slice Enabled", in_out="INPUT", socket_type="NodeSocketBool")

    s_norm = iface.new_socket("Slice Normal", in_out="INPUT", socket_type="NodeSocketVector")
    s_norm.default_value = (0.0, 0.0, 1.0)

    iface.new_socket("Slice Distance", in_out="INPUT", socket_type="NodeSocketFloat")

    s_thick = iface.new_socket("Slice Thickness", in_out="INPUT", socket_type="NodeSocketFloat")
    s_thick.default_value = 0.0
    s_thick.min_value = 0.0

    iface.new_socket("Slice Invert", in_out="INPUT", socket_type="NodeSocketBool")
    iface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes = tree.nodes
    links = tree.links
    group_in = nodes.new("NodeGroupInput")
    group_out = nodes.new("NodeGroupOutput")

    pos_node = nodes.new("GeometryNodeInputPosition")

    norm_node = nodes.new("ShaderNodeVectorMath")
    norm_node.operation = "NORMALIZE"
    links.new(group_in.outputs["Slice Normal"], norm_node.inputs[0])

    dot_node = nodes.new("ShaderNodeVectorMath")
    dot_node.operation = "DOT_PRODUCT"
    links.new(pos_node.outputs["Position"], dot_node.inputs[0])
    links.new(norm_node.outputs["Vector"], dot_node.inputs[1])

    # Half-space cut: dot(pos, n) > distance
    half_gt = nodes.new("ShaderNodeMath")
    half_gt.operation = "GREATER_THAN"
    links.new(dot_node.outputs["Value"], half_gt.inputs[0])
    links.new(group_in.outputs["Slice Distance"], half_gt.inputs[1])

    # Slab cut (when Thickness > 0): |dot(pos, n) - distance| > thickness / 2
    sub_node = nodes.new("ShaderNodeMath")
    sub_node.operation = "SUBTRACT"
    links.new(dot_node.outputs["Value"], sub_node.inputs[0])
    links.new(group_in.outputs["Slice Distance"], sub_node.inputs[1])

    abs_node = nodes.new("ShaderNodeMath")
    abs_node.operation = "ABSOLUTE"
    links.new(sub_node.outputs["Value"], abs_node.inputs[0])

    half_thick = nodes.new("ShaderNodeMath")
    half_thick.operation = "MULTIPLY"
    half_thick.inputs[1].default_value = 0.5
    links.new(group_in.outputs["Slice Thickness"], half_thick.inputs[0])

    slab_gt = nodes.new("ShaderNodeMath")
    slab_gt.operation = "GREATER_THAN"
    links.new(abs_node.outputs["Value"], slab_gt.inputs[0])
    links.new(half_thick.outputs["Value"], slab_gt.inputs[1])

    use_slab = nodes.new("ShaderNodeMath")
    use_slab.operation = "GREATER_THAN"
    use_slab.inputs[1].default_value = 0.0
    links.new(group_in.outputs["Slice Thickness"], use_slab.inputs[0])

    mode_switch = nodes.new("GeometryNodeSwitch")
    mode_switch.input_type = "BOOLEAN"
    links.new(use_slab.outputs["Value"], mode_switch.inputs["Switch"])
    links.new(half_gt.outputs["Value"], mode_switch.inputs["False"])
    links.new(slab_gt.outputs["Value"], mode_switch.inputs["True"])

    invert_xor = nodes.new("FunctionNodeBooleanMath")
    invert_xor.operation = "XOR"
    links.new(mode_switch.outputs["Output"], invert_xor.inputs[0])
    links.new(group_in.outputs["Slice Invert"], invert_xor.inputs[1])

    enabled_and = nodes.new("FunctionNodeBooleanMath")
    enabled_and.operation = "AND"
    links.new(invert_xor.outputs["Boolean"], enabled_and.inputs[0])
    links.new(group_in.outputs["Slice Enabled"], enabled_and.inputs[1])

    delete_geo = nodes.new("GeometryNodeDeleteGeometry")
    delete_geo.domain = domain
    delete_geo.mode = "ALL"
    links.new(group_in.outputs["Geometry"], delete_geo.inputs["Geometry"])
    links.new(enabled_and.outputs["Boolean"], delete_geo.inputs["Selection"])
    links.new(delete_geo.outputs["Geometry"], group_out.inputs["Geometry"])

    return tree


def _build_points_node_group() -> bpy.types.NodeTree:
    existing = bpy.data.node_groups.get(POINTS_GN)
    if existing is not None:
        return existing

    tree = bpy.data.node_groups.new(POINTS_GN, "GeometryNodeTree")
    iface = tree.interface
    iface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")

    s_scale = iface.new_socket("Radius Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    s_scale.default_value = 1.0
    s_scale.min_value = 0.01

    iface.new_socket("Material", in_out="INPUT", socket_type="NodeSocketMaterial")
    iface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes = tree.nodes
    links = tree.links
    group_in = nodes.new("NodeGroupInput")
    group_out = nodes.new("NodeGroupOutput")

    rad_attr = nodes.new("GeometryNodeInputNamedAttribute")
    rad_attr.data_type = "FLOAT"
    rad_attr.inputs["Name"].default_value = POINT_RADIUS_ATTR

    visible_gt = nodes.new("ShaderNodeMath")
    visible_gt.operation = "GREATER_THAN"
    visible_gt.inputs[1].default_value = 0.0
    links.new(rad_attr.outputs["Attribute"], visible_gt.inputs[0])

    scaled_rad = nodes.new("ShaderNodeMath")
    scaled_rad.operation = "MULTIPLY"
    links.new(rad_attr.outputs["Attribute"], scaled_rad.inputs[0])
    links.new(group_in.outputs["Radius Scale"], scaled_rad.inputs[1])

    to_points = nodes.new("GeometryNodeMeshToPoints")
    to_points.mode = "VERTICES"
    links.new(group_in.outputs["Geometry"], to_points.inputs["Mesh"])
    links.new(visible_gt.outputs["Value"], to_points.inputs["Selection"])
    links.new(scaled_rad.outputs["Value"], to_points.inputs["Radius"])

    set_mat = nodes.new("GeometryNodeSetMaterial")
    links.new(to_points.outputs["Points"], set_mat.inputs["Geometry"])
    links.new(group_in.outputs["Material"], set_mat.inputs["Material"])
    links.new(set_mat.outputs["Geometry"], group_out.inputs["Geometry"])

    return tree


def _set_modifier_input(mod: bpy.types.NodesModifier, socket_name: str, value) -> None:
    if mod.node_group is None:
        return
    for item in mod.node_group.interface.items_tree:
        if getattr(item, "in_out", None) == "INPUT" and item.name == socket_name:
            mod[item.identifier] = value
            return


def _move_modifier_to_index(obj: bpy.types.Object, mod: bpy.types.Modifier, target_idx: int) -> None:
    idx = list(obj.modifiers).index(mod)
    if idx != target_idx:
        obj.modifiers.move(idx, target_idx)


def ensure_bead_modifiers(obj: bpy.types.Object) -> tuple[bpy.types.NodesModifier, bpy.types.NodesModifier]:
    """Ensure MartiniSlice (index 0) and MartiniPoints exist on the main bead object."""
    slice_mod = obj.modifiers.get(SLICE_MOD_NAME)
    if slice_mod is None:
        slice_mod = obj.modifiers.new(name=SLICE_MOD_NAME, type="NODES")
    slice_mod.node_group = _build_slice_node_group(SLICE_POINT_GN, domain="POINT")
    _move_modifier_to_index(obj, slice_mod, 0)

    points_mod = obj.modifiers.get(POINTS_MOD_NAME)
    if points_mod is None:
        points_mod = obj.modifiers.new(name=POINTS_MOD_NAME, type="NODES")
    points_mod.node_group = _build_points_node_group()

    return slice_mod, points_mod


def ensure_mesh_slice_modifier(obj: bpy.types.Object) -> bpy.types.NodesModifier:
    """Attach the face-slicing modifier to an isosurface mesh."""
    mod = obj.modifiers.get(SLICE_MOD_NAME)
    if mod is None:
        mod = obj.modifiers.new(name=SLICE_MOD_NAME, type="NODES")
    mod.node_group = _build_slice_node_group(SLICE_MESH_GN, domain="FACE")
    return mod


def _update_point_radius_attribute(scene: bpy.types.Scene, obj: bpy.types.Object) -> None:
    """Populate mb_point_radius on obj.data using Martini bead radii and active selections."""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return

    s = scene.martini_settings
    u = SESSION.get("universe")
    scale = get_coord_scale()

    if u is not None and len(u.atoms) == n_verts:
        base_radii = get_martini_radii(u.atoms, scale=scale, force_field=s.force_field)
        if len(s.selections) > 0:
            radii = np.zeros(n_verts, dtype=np.float32)
            for item in s.selections:
                if not item.enabled or not item.query.strip():
                    continue
                try:
                    ag = u.select_atoms(item.query)
                except Exception:
                    continue
                if len(ag) > 0:
                    radii[ag.indices] = base_radii[ag.indices] * float(item.radius_scale)
        else:
            radii = base_radii
    elif "radius" in mesh.attributes:
        radii = np.empty(n_verts, dtype=np.float32)
        mesh.attributes["radius"].data.foreach_get("value", radii)
    else:
        radii = np.full(n_verts, 2.64 * scale, dtype=np.float32)

    attr = mesh.attributes.get(POINT_RADIUS_ATTR)
    if attr is None:
        attr = mesh.attributes.new(name=POINT_RADIUS_ATTR, type="FLOAT", domain="POINT")
    attr.data.foreach_set("value", radii)


def _apply_slice_inputs(mod: bpy.types.NodesModifier, s) -> None:
    _set_modifier_input(mod, "Slice Enabled", bool(s.slice_enabled))
    _set_modifier_input(mod, "Slice Normal", tuple(s.slice_normal))
    _set_modifier_input(mod, "Slice Distance", float(s.slice_distance))
    _set_modifier_input(mod, "Slice Thickness", float(s.slice_thickness))
    _set_modifier_input(mod, "Slice Invert", bool(s.slice_invert))


def sync_render_and_slice(scene: bpy.types.Scene) -> None:
    """Sync render mode (Spheres vs Points) and slicing across beads and isosurfaces."""
    s = scene.martini_settings
    use_points = s.render_mode == "POINTS"

    bead_obj = bpy.data.objects.get(SESSION.get("object_name", ""))
    if bead_obj is not None and bead_obj.type == "MESH":
        slice_mod, points_mod = ensure_bead_modifiers(bead_obj)
        _apply_slice_inputs(slice_mod, s)

        if use_points:
            _update_point_radius_attribute(scene, bead_obj)

        mat = bead_obj.active_material or bpy.data.materials.get("Martini_Default")
        _set_modifier_input(points_mod, "Radius Scale", float(s.points_radius_scale))
        if mat is not None:
            _set_modifier_input(points_mod, "Material", mat)

        points_mod.show_viewport = use_points
        points_mod.show_render = use_points

        viz_mod = bead_obj.modifiers.get(VIZ_MOD_NAME)
        if viz_mod is not None:
            viz_mod.show_viewport = not use_points
            viz_mod.show_render = not use_points

        bead_obj.update_tag()

    # Sync slicing on all MartiniBlend isosurface objects
    for obj in scene.objects:
        if obj.get("martiniblend_type") == "isosurface":
            mod = ensure_mesh_slice_modifier(obj)
            _apply_slice_inputs(mod, s)
            obj.update_tag()

    if bpy.context.view_layer is not None:
        bpy.context.view_layer.update()