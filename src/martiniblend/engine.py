# src/martiniblend/engine.py
from __future__ import annotations

import bpy
import numpy as np
import MDAnalysis as mda
from MDAnalysis.exceptions import NoDataError

from .martini import ANGSTROM_TO_BLENDER, extract_martini_attributes
from .radii import classify_universe_bead_sizes, radii_from_size_classes

# Module-level session registry (holds live MDAnalysis Universe in Blender's Python process)
SESSION: dict[str, object] = {
    "universe": None,
    "object_name": "MartiniSystem",
    "base_radii": None,
    "base_colors": None,
    "bead_size_classes": None,
    "raw_frame_cache": {
        "universe_id": None,
        "frame_idx": None,
        "positions": None,
        "dimensions": None,
    },
    "warned_no_bonds": False,
}

SLICE_MESH_NG_NAME = "MartiniSliceMesh"
SLICE_MOD_NAME = "MartiniSlice"


def _box_center_from_dimensions(dims: np.ndarray) -> np.ndarray:
    """Compute the center of a periodic unit cell (orthorhombic or triclinic) in Angstroms."""
    try:
        from MDAnalysis.lib.mdamath import triclinic_vectors

        vecs = triclinic_vectors(dims)
        return (0.5 * np.sum(vecs, axis=0)).astype(np.float32)
    except Exception:
        return (np.asarray(dims[:3], dtype=np.float32) * 0.5)


def _get_center_atomgroup(u: mda.Universe, scene: bpy.types.Scene | None) -> tuple[mda.AtomGroup, bool]:
    """Return (atom_group, is_custom_selection) to center at the Blender origin."""
    s = getattr(scene, "martini_settings", None) if scene is not None else None
    if s is not None:
        for layer in s.selections:
            if getattr(layer, "center", False) and layer.query.strip():
                try:
                    ag = u.select_atoms(layer.query)
                except Exception as exc:
                    print(f"[MartiniBlend] Invalid center selection '{layer.query}': {exc}")
                    break
                if len(ag) > 0:
                    return ag, True
                print(
                    f"[MartiniBlend] Center selection '{layer.query}' matched 0 atoms; "
                    "falling back to full system center."
                )
                break
    return u.atoms, False


def load_system(
    topology: str,
    trajectory: str | None = None,
    top_itp: str | None = None,
    step: int = 1,
    force_field: str = "martini3",
):
    """Load a single frame or full trajectory into a Geometry-Nodes-driven Blender object."""
    u = mda.Universe(topology, trajectory) if trajectory else mda.Universe(topology)
    SESSION["universe"] = u
    SESSION["warned_no_bonds"] = False

    extracted_radii, colors, bonds = extract_martini_attributes(u, top_file=top_itp)

    # Attach parsed .top/.itp bonds to the Universe so PBC fragment wrap/unwrap works without a .tpr
    if bonds and (not hasattr(u, "bonds") or len(u.bonds) == 0):
        try:
            u.add_TopologyAttr("bonds", bonds)
        except Exception:
            pass

    # Compute Martini bead radii (R/S/T) in Blender units for Spheres, Points, and Isosurfaces
    size_classes = classify_universe_bead_sizes(u, fallback_radii=extracted_radii)
    radii = radii_from_size_classes(size_classes, scale=ANGSTROM_TO_BLENDER, force_field=force_field)
    SESSION["bead_size_classes"] = size_classes
    SESSION["base_radii"] = radii
    SESSION["base_colors"] = colors

    # Seed raw coordinate cache for frame 0 BEFORE centering so PBC/centering toggles are reversible
    ts = u.trajectory.ts
    SESSION["raw_frame_cache"] = {
        "universe_id": id(u),
        "frame_idx": 0,
        "positions": u.atoms.positions.copy(),
        "dimensions": ts.dimensions.copy() if ts.dimensions is not None else None,
    }

    # Center initial frame on the Blender origin (0, 0, 0)
    if len(u.atoms) > 0:
        u.atoms.positions = u.atoms.positions - u.atoms.positions.mean(axis=0)

    # Create Mesh: vertices = CG beads, edges = CG bonds
    mesh = bpy.data.meshes.new("MartiniMesh")
    coords = (u.atoms.positions * ANGSTROM_TO_BLENDER).astype(np.float32)
    mesh.from_pydata(coords.tolist(), bonds, [])
    mesh.update()

    # Store Named Attributes on POINT domain
    _set_point_attr(mesh, "bead_radius", "FLOAT", radii)
    _set_point_attr(mesh, "bead_color", "FLOAT_COLOR", colors.ravel())
    _set_point_attr(mesh, "bead_visible", "BOOLEAN", np.ones(len(u.atoms), dtype=bool))
    _set_point_attr(mesh, "bond_visible", "BOOLEAN", np.ones(len(u.atoms), dtype=bool))

    obj = bpy.data.objects.new(SESSION["object_name"], mesh)
    bpy.context.collection.objects.link(obj)

    # Attach Geometry Nodes tree & Cycles material
    mat = create_martini_material("Martini_Default")
    attach_geometry_nodes(obj, mat)

    # Configure Blender timeline for single frame vs trajectory
    scene = bpy.context.scene
    n_traj_frames = len(u.trajectory)
    scene.frame_start = 1
    scene.frame_end = max(1, (n_traj_frames + step - 1) // step)
    scene.frame_set(1)

    _register_frame_handler()
    return obj


def _set_point_attr(mesh, name: str, data_type: str, flat_array: np.ndarray):
    attr = mesh.attributes.get(name) or mesh.attributes.new(name=name, type=data_type, domain="POINT")
    prop = "color" if data_type == "FLOAT_COLOR" else "value"
    attr.data.foreach_set(prop, flat_array)


def update_martini_radii(scene):
    """Recompute base Martini bead radii when the force field changes and refresh all layers."""
    size_classes = SESSION.get("bead_size_classes")
    if size_classes is None:
        return
    s = getattr(scene, "martini_settings", None)
    force_field = s.force_field if s is not None else "martini3"
    SESSION["base_radii"] = radii_from_size_classes(
        size_classes,
        scale=ANGSTROM_TO_BLENDER,
        force_field=force_field,
    )
    apply_selection_layers(scene)


def apply_selection_layers(scene):
    """Evaluate all interactive MDAnalysis selection layers and push overrides to mesh attributes."""
    u: mda.Universe | None = SESSION.get("universe")
    obj = bpy.data.objects.get(SESSION["object_name"])
    if u is None or obj is None:
        return

    s = getattr(scene, "martini_settings", None)
    n = len(u.atoms)
    radii = SESSION["base_radii"].copy()
    colors = SESSION["base_colors"].copy()
    visible = np.zeros(n, dtype=bool)
    show_bonds = np.zeros(n, dtype=bool)

    layers = s.selections if s is not None else []
    if len(layers) == 0:
        visible[:] = True
        show_bonds[:] = True
    else:
        for layer in layers:
            if not layer.enabled:
                continue
            try:
                ag = u.select_atoms(layer.query)
            except Exception as exc:
                print(f"[MartiniBlend] Invalid selection '{layer.query}': {exc}")
                continue
            idx = ag.indices
            visible[idx] = True
            radii[idx] *= layer.radius_scale
            if layer.override_color:
                colors[idx] = tuple(layer.color)
            if layer.show_bonds:
                show_bonds[idx] = True

    mesh = obj.data
    _set_point_attr(mesh, "bead_radius", "FLOAT", radii)
    _set_point_attr(mesh, "bead_color", "FLOAT_COLOR", colors.ravel())
    _set_point_attr(mesh, "bead_visible", "BOOLEAN", visible)
    _set_point_attr(mesh, "bond_visible", "BOOLEAN", show_bonds)
    mesh.update()


def create_martini_material(name: str, preset: str = "MATTE"):
    """Create a Cycles material reading the vertex `bead_color` attribute."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "bead_color"

    links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if preset == "MATTE":
        bsdf.inputs["Roughness"].default_value = 0.65
    elif preset == "GLOSSY":
        bsdf.inputs["Roughness"].default_value = 0.15
        bsdf.inputs["Coat Weight"].default_value = 0.5
    elif preset == "GLASS":
        bsdf.inputs["Roughness"].default_value = 0.05
        bsdf.inputs["Transmission Weight"].default_value = 0.9
        bsdf.inputs["IOR"].default_value = 1.45

    return mat


def _add_slice_nodes(
    nodes,
    links,
    geo_socket,
    enabled_socket,
    normal_socket,
    distance_socket,
    thickness_socket,
    invert_socket,
    domain: str = "POINT",
):
    """Build reusable plane/slab slicing nodes inside a Geometry Nodes tree."""
    pos = nodes.new("GeometryNodeInputPosition")

    norm = nodes.new("ShaderNodeVectorMath")
    norm.operation = "NORMALIZE"
    links.new(normal_socket, norm.inputs[0])

    dot = nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    links.new(pos.outputs["Position"], dot.inputs[0])
    links.new(norm.outputs["Vector"], dot.inputs[1])

    # Half-space cut: dot(pos, n) > distance
    half_gt = nodes.new("FunctionNodeCompare")
    half_gt.data_type = "FLOAT"
    half_gt.operation = "GREATER_THAN"
    links.new(dot.outputs["Value"], half_gt.inputs[0])
    links.new(distance_socket, half_gt.inputs[1])

    # Slab cut (when thickness > 0): |dot(pos, n) - distance| > thickness / 2
    sub = nodes.new("ShaderNodeMath")
    sub.operation = "SUBTRACT"
    links.new(dot.outputs["Value"], sub.inputs[0])
    links.new(distance_socket, sub.inputs[1])

    abs_n = nodes.new("ShaderNodeMath")
    abs_n.operation = "ABSOLUTE"
    links.new(sub.outputs["Value"], abs_n.inputs[0])

    half_thick = nodes.new("ShaderNodeMath")
    half_thick.operation = "MULTIPLY"
    half_thick.inputs[1].default_value = 0.5
    links.new(thickness_socket, half_thick.inputs[0])

    slab_gt = nodes.new("FunctionNodeCompare")
    slab_gt.data_type = "FLOAT"
    slab_gt.operation = "GREATER_THAN"
    links.new(abs_n.outputs["Value"], slab_gt.inputs[0])
    links.new(half_thick.outputs["Value"], slab_gt.inputs[1])

    use_slab = nodes.new("FunctionNodeCompare")
    use_slab.data_type = "FLOAT"
    use_slab.operation = "GREATER_THAN"
    use_slab.inputs[1].default_value = 0.0
    links.new(thickness_socket, use_slab.inputs[0])

    mode_sw = nodes.new("GeometryNodeSwitch")
    mode_sw.input_type = "BOOLEAN"
    links.new(use_slab.outputs["Result"], mode_sw.inputs["Switch"])
    links.new(half_gt.outputs["Result"], mode_sw.inputs["False"])
    links.new(slab_gt.outputs["Result"], mode_sw.inputs["True"])

    invert_xor = nodes.new("FunctionNodeBooleanMath")
    invert_xor.operation = "XOR"
    links.new(mode_sw.outputs["Output"], invert_xor.inputs[0])
    links.new(invert_socket, invert_xor.inputs[1])

    enabled_and = nodes.new("FunctionNodeBooleanMath")
    enabled_and.operation = "AND"
    links.new(invert_xor.outputs["Boolean"], enabled_and.inputs[0])
    links.new(enabled_socket, enabled_and.inputs[1])

    del_geo = nodes.new("GeometryNodeDeleteGeometry")
    del_geo.domain = domain
    del_geo.mode = "ALL"
    links.new(geo_socket, del_geo.inputs["Geometry"])
    links.new(enabled_and.outputs["Boolean"], del_geo.inputs["Selection"])
    return del_geo.outputs["Geometry"]


def attach_geometry_nodes(obj, material):
    """Build procedural Spheres/Bonds, fast Points, and Slicing Geometry Nodes tree (Blender 4.2+ / 5.x)."""
    mod = obj.modifiers.new(name="MartiniViz", type="NODES")
    ng = bpy.data.node_groups.new("MartiniBeadsAndBonds", "GeometryNodeTree")
    mod.node_group = ng

    # Define modifier sockets (Blender 4.0+ interface API)
    iface = ng.interface
    iface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    iface.new_socket("Bond Radius", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.006
    s_sub = iface.new_socket("Sphere Subdivisions", in_out="INPUT", socket_type="NodeSocketInt")
    s_sub.default_value = 3
    s_sub.min_value = 1
    s_sub.max_value = 5
    iface.new_socket("Use Points", in_out="INPUT", socket_type="NodeSocketBool").default_value = False
    s_pscale = iface.new_socket("Point Size Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    s_pscale.default_value = 1.0
    s_pscale.min_value = 0.05
    iface.new_socket("Slice Enabled", in_out="INPUT", socket_type="NodeSocketBool").default_value = False
    s_norm = iface.new_socket("Slice Normal", in_out="INPUT", socket_type="NodeSocketVector")
    s_norm.default_value = (0.0, 0.0, 1.0)
    iface.new_socket("Slice Distance", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.0
    s_thick = iface.new_socket("Slice Thickness", in_out="INPUT", socket_type="NodeSocketFloat")
    s_thick.default_value = 0.0
    s_thick.min_value = 0.0
    iface.new_socket("Slice Invert", in_out="INPUT", socket_type="NodeSocketBool").default_value = False
    iface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n = ng.nodes
    l = ng.links
    n_in = n.new("NodeGroupInput")
    n_out = n.new("NodeGroupOutput")

    # Stage 0: Plane / Slab Slicing (culls beads + connected bonds before geometry generation)
    sliced_geo = _add_slice_nodes(
        n,
        l,
        geo_socket=n_in.outputs["Geometry"],
        enabled_socket=n_in.outputs["Slice Enabled"],
        normal_socket=n_in.outputs["Slice Normal"],
        distance_socket=n_in.outputs["Slice Distance"],
        thickness_socket=n_in.outputs["Slice Thickness"],
        invert_socket=n_in.outputs["Slice Invert"],
        domain="POINT",
    )

    # Read Named Attributes
    attr_rad = n.new("GeometryNodeInputNamedAttribute")
    attr_rad.data_type = "FLOAT"
    attr_rad.inputs["Name"].default_value = "bead_radius"

    attr_vis = n.new("GeometryNodeInputNamedAttribute")
    attr_vis.data_type = "BOOLEAN"
    attr_vis.inputs["Name"].default_value = "bead_visible"

    attr_bond_vis = n.new("GeometryNodeInputNamedAttribute")
    attr_bond_vis.data_type = "BOOLEAN"
    attr_bond_vis.inputs["Name"].default_value = "bond_visible"

    # --- Mode A: CG Beads (Instanced Icospheres with Martini radii) + CG Bonds ---
    m2p = n.new("GeometryNodeMeshToPoints")
    ico = n.new("GeometryNodeMeshIcoSphere")
    ico.inputs["Radius"].default_value = 1.0
    inst = n.new("GeometryNodeInstanceOnPoints")
    realize = n.new("GeometryNodeRealizeInstances")  # Required so Cycles reads point attributes per vertex

    l.new(sliced_geo, m2p.inputs["Mesh"])
    l.new(attr_vis.outputs["Attribute"], m2p.inputs["Selection"])
    l.new(n_in.outputs["Sphere Subdivisions"], ico.inputs["Subdivisions"])
    l.new(m2p.outputs["Points"], inst.inputs["Points"])
    l.new(ico.outputs["Mesh"], inst.inputs["Instance"])
    l.new(attr_rad.outputs["Attribute"], inst.inputs["Scale"])
    l.new(inst.outputs["Instances"], realize.inputs["Geometry"])

    m2c = n.new("GeometryNodeMeshToCurve")
    circle = n.new("GeometryNodeCurvePrimitiveCircle")
    circle.inputs["Resolution"].default_value = 12
    c2m = n.new("GeometryNodeCurveToMesh")
    c2m.inputs["Fill Caps"].default_value = False

    l.new(sliced_geo, m2c.inputs["Mesh"])
    l.new(attr_bond_vis.outputs["Attribute"], m2c.inputs["Selection"])
    l.new(n_in.outputs["Bond Radius"], circle.inputs["Radius"])
    l.new(m2c.outputs["Curve"], c2m.inputs["Curve"])
    l.new(circle.outputs["Curve"], c2m.inputs["Profile Curve"])

    join = n.new("GeometryNodeJoinGeometry")
    smooth = n.new("GeometryNodeSetShadeSmooth")
    l.new(realize.outputs["Geometry"], join.inputs["Geometry"])
    l.new(c2m.outputs["Mesh"], join.inputs["Geometry"])
    l.new(join.outputs["Geometry"], smooth.inputs["Geometry"])

    # --- Mode B: Fast Native Blender Points (bypasses sphere/bond tessellation) ---
    pt_rad_mul = n.new("ShaderNodeMath")
    pt_rad_mul.operation = "MULTIPLY"
    l.new(attr_rad.outputs["Attribute"], pt_rad_mul.inputs[0])
    l.new(n_in.outputs["Point Size Scale"], pt_rad_mul.inputs[1])

    m2p_fast = n.new("GeometryNodeMeshToPoints")
    m2p_fast.mode = "VERTICES"
    l.new(sliced_geo, m2p_fast.inputs["Mesh"])
    l.new(attr_vis.outputs["Attribute"], m2p_fast.inputs["Selection"])
    l.new(pt_rad_mul.outputs["Value"], m2p_fast.inputs["Radius"])

    # --- Switch Mode & Assign Material ---
    render_sw = n.new("GeometryNodeSwitch")
    render_sw.input_type = "GEOMETRY"
    l.new(n_in.outputs["Use Points"], render_sw.inputs["Switch"])
    l.new(smooth.outputs["Geometry"], render_sw.inputs["False"])
    l.new(m2p_fast.outputs["Points"], render_sw.inputs["True"])

    set_mat = n.new("GeometryNodeSetMaterial")
    set_mat.inputs["Material"].default_value = material
    l.new(render_sw.outputs["Output"], set_mat.inputs["Geometry"])
    l.new(set_mat.outputs["Geometry"], n_out.inputs["Geometry"])


def _get_or_create_mesh_slice_group() -> bpy.types.NodeTree:
    existing = bpy.data.node_groups.get(SLICE_MESH_NG_NAME)
    if existing is not None:
        return existing

    ng = bpy.data.node_groups.new(SLICE_MESH_NG_NAME, "GeometryNodeTree")
    iface = ng.interface
    iface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    iface.new_socket("Slice Enabled", in_out="INPUT", socket_type="NodeSocketBool").default_value = False
    s_norm = iface.new_socket("Slice Normal", in_out="INPUT", socket_type="NodeSocketVector")
    s_norm.default_value = (0.0, 0.0, 1.0)
    iface.new_socket("Slice Distance", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.0
    s_thick = iface.new_socket("Slice Thickness", in_out="INPUT", socket_type="NodeSocketFloat")
    s_thick.default_value = 0.0
    s_thick.min_value = 0.0
    iface.new_socket("Slice Invert", in_out="INPUT", socket_type="NodeSocketBool").default_value = False
    iface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n = ng.nodes
    l = ng.links
    n_in = n.new("NodeGroupInput")
    n_out = n.new("NodeGroupOutput")

    sliced = _add_slice_nodes(
        n,
        l,
        geo_socket=n_in.outputs["Geometry"],
        enabled_socket=n_in.outputs["Slice Enabled"],
        normal_socket=n_in.outputs["Slice Normal"],
        distance_socket=n_in.outputs["Slice Distance"],
        thickness_socket=n_in.outputs["Slice Thickness"],
        invert_socket=n_in.outputs["Slice Invert"],
        domain="FACE",
    )
    l.new(sliced, n_out.inputs["Geometry"])
    return ng


def ensure_mesh_slice_modifier(obj: bpy.types.Object) -> bpy.types.NodesModifier:
    """Attach the face-slicing modifier to an isosurface mesh."""
    mod = obj.modifiers.get(SLICE_MOD_NAME)
    if mod is None:
        mod = obj.modifiers.new(name=SLICE_MOD_NAME, type="NODES")
    mod.node_group = _get_or_create_mesh_slice_group()
    return mod


def get_gn_socket_id(mod: bpy.types.NodesModifier, socket_name: str) -> str | None:
    """Return the internal Blender socket identifier for a named Geometry Nodes input."""
    if mod is None or mod.node_group is None:
        return None
    for item in mod.node_group.interface.items_tree:
        if getattr(item, "in_out", None) == "INPUT" and item.name == socket_name:
            return item.identifier
    return None


def _set_gn_input(mod: bpy.types.NodesModifier, socket_name: str, value) -> None:
    ident = get_gn_socket_id(mod, socket_name)
    if ident is not None:
        mod[ident] = value


def _apply_slice_inputs(mod: bpy.types.NodesModifier, s) -> None:
    _set_gn_input(mod, "Slice Enabled", bool(s.slice_enabled))
    _set_gn_input(mod, "Slice Normal", tuple(s.slice_normal))
    _set_gn_input(mod, "Slice Distance", float(s.slice_distance) * ANGSTROM_TO_BLENDER)
    _set_gn_input(mod, "Slice Thickness", float(s.slice_thickness) * ANGSTROM_TO_BLENDER)
    _set_gn_input(mod, "Slice Invert", bool(s.slice_invert))


def sync_geometry_nodes(scene: bpy.types.Scene) -> None:
    """Push render mode (Spheres vs Points) and slicing settings to MartiniViz and all isosurfaces."""
    s = getattr(scene, "martini_settings", None)
    if s is None:
        return

    bead_obj = bpy.data.objects.get(SESSION["object_name"])
    if bead_obj is not None and "MartiniViz" in bead_obj.modifiers:
        mod = bead_obj.modifiers["MartiniViz"]
        _set_gn_input(mod, "Use Points", s.render_mode == "POINTS")
        _set_gn_input(mod, "Point Size Scale", float(s.points_radius_scale))
        _apply_slice_inputs(mod, s)
        bead_obj.update_tag()

    for obj in scene.objects:
        if obj.get("martiniblend_type") == "isosurface":
            mod = ensure_mesh_slice_modifier(obj)
            _apply_slice_inputs(mod, s)
            obj.update_tag()

    if bpy.context.view_layer is not None:
        bpy.context.view_layer.update()


def _load_raw_frame(u: mda.Universe, traj_idx: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Read and cache raw trajectory coordinates so per-frame PBC edits are non-destructive."""
    cache = SESSION["raw_frame_cache"]
    clamped = max(0, min(int(traj_idx), len(u.trajectory) - 1))
    ts = u.trajectory[clamped]

    if (
        cache["universe_id"] != id(u)
        or cache["frame_idx"] != clamped
        or cache["positions"] is None
    ):
        cache["universe_id"] = id(u)
        cache["frame_idx"] = clamped
        cache["positions"] = u.atoms.positions.copy()
        cache["dimensions"] = ts.dimensions.copy() if ts.dimensions is not None else None

    raw_pos = cache["positions"].copy()
    dims = cache["dimensions"].copy() if cache["dimensions"] is not None else None
    return raw_pos, dims


def update_frame_coordinates(scene: bpy.types.Scene, force_isosurfaces: bool = False) -> None:
    """Sync trajectory frame, optional per-frame PBC wrap/unwrap, and origin centering into Blender vertices."""
    u: mda.Universe | None = SESSION.get("universe")
    obj = bpy.data.objects.get(SESSION["object_name"])
    if u is None or obj is None:
        return

    s = getattr(scene, "martini_settings", None)
    step = max(1, s.traj_step) if s is not None else 1
    traj_idx = min(max(0, (scene.frame_current - scene.frame_start) * step), len(u.trajectory) - 1)

    raw_pos, dims = _load_raw_frame(u, traj_idx)
    u.atoms.positions = raw_pos

    pbc_mode = s.pbc_mode if s is not None else "NONE"
    pbc_compound = s.pbc_compound if s is not None else "fragments"
    has_box = dims is not None and np.all(dims[:3] > 0.0)
    center_ag, is_custom_center = _get_center_atomgroup(u, scene)

    if has_box and pbc_mode == "WRAP":
        if is_custom_center:
            # Make molecules whole before computing selection COG, then shift to box center before wrapping
            try:
                u.atoms.unwrap(compound=pbc_compound, reference="cog", inplace=True)
            except NoDataError:
                pass
            box_center = _box_center_from_dimensions(dims)
            sel_cog = center_ag.positions.mean(axis=0)
            u.atoms.positions += box_center - sel_cog
        try:
            u.atoms.wrap(compound=pbc_compound, box=dims, inplace=True)
        except NoDataError:
            u.atoms.wrap(compound="residues", box=dims, inplace=True)
    elif has_box and pbc_mode == "UNWRAP":
        try:
            u.atoms.unwrap(compound=pbc_compound, reference="cog", inplace=True)
        except NoDataError:
            if not SESSION.get("warned_no_bonds", False):
                print(
                    "[MartiniBlend] PBC Unwrap skipped: topology has no bonds "
                    "(load a .tpr or pass --top to enable fragment unwrapping)."
                )
                SESSION["warned_no_bonds"] = True

    # Center on the chosen selection (or full system by default) at the Blender origin (0, 0, 0)
    if len(center_ag) > 0:
        center = center_ag.positions.mean(axis=0)
        u.atoms.positions -= center

    coords = (u.atoms.positions * ANGSTROM_TO_BLENDER).astype(np.float32)
    obj.data.vertices.foreach_set("co", coords.ravel())
    obj.data.update()

    # Re-evaluate dynamic selections (e.g. "around 8 protein") if enabled
    if s is not None and any(layer.updating for layer in s.selections):
        apply_selection_layers(scene)

    if s is not None and (force_isosurfaces or s.iso_update_per_frame):
        from .isosurface import refresh_tracked_isosurfaces

        refresh_tracked_isosurfaces(scene)


def _on_frame_change(scene, depsgraph=None):
    """Sync MDAnalysis coordinates (and PBC/centering/isosurfaces) whenever the frame changes."""
    u: mda.Universe | None = SESSION.get("universe")
    if u is None or len(u.trajectory) <= 1:
        return
    update_frame_coordinates(scene)


def _register_frame_handler():
    handlers = bpy.app.handlers.frame_change_pre
    handlers[:] = [h for h in handlers if getattr(h, "__name__", "") != "_on_frame_change"]
    handlers.append(_on_frame_change)