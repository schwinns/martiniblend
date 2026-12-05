# src/martiniblend/engine.py
from __future__ import annotations
import bpy
import numpy as np
import MDAnalysis as mda
from .martini import ANGSTROM_TO_BLENDER, extract_martini_attributes

# Module-level session registry (holds live MDAnalysis Universe in Blender's Python process)
SESSION: dict[str, object] = {
    "universe": None,
    "object_name": "MartiniSystem",
    "base_radii": None,
    "base_colors": None,
}


def load_system(topology: str, trajectory: str | None = None, top_itp: str | None = None, step: int = 1):
    """Load a single frame or full trajectory into a Geometry-Nodes-driven Blender object."""
    u = mda.Universe(topology, trajectory) if trajectory else mda.Universe(topology)
    SESSION["universe"] = u

    radii, colors, bonds = extract_martini_attributes(u, top_file=top_itp)
    SESSION["base_radii"] = radii
    SESSION["base_colors"] = colors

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


def apply_selection_layers(scene):
    """Evaluate all interactive MDAnalysis selection layers and push overrides to mesh attributes."""
    u: mda.Universe | None = SESSION.get("universe")
    obj = bpy.data.objects.get(SESSION["object_name"])
    if u is None or obj is None:
        return

    n = len(u.atoms)
    radii = SESSION["base_radii"].copy()
    colors = SESSION["base_colors"].copy()
    visible = np.zeros(n, dtype=bool)
    show_bonds = np.zeros(n, dtype=bool)

    layers = scene.martini_settings.selections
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


def attach_geometry_nodes(obj, material):
    """Build procedural bead-instancing and bond-cylinder Geometry Nodes tree (Blender 4.2+ / 5.x)."""
    mod = obj.modifiers.new(name="MartiniViz", type="NODES")
    ng = bpy.data.node_groups.new("MartiniBeadsAndBonds", "GeometryNodeTree")
    mod.node_group = ng

    # Define modifier sockets (Blender 4.0+ interface API)
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Bond Radius", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.006
    ng.interface.new_socket("Sphere Subdivisions", in_out="INPUT", socket_type="NodeSocketInt").default_value = 3
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n = ng.nodes
    l = ng.links
    n_in = n.new("NodeGroupInput")
    n_out = n.new("NodeGroupOutput")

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

    # --- Branch 1: CG Beads (Instanced Icospheres) ---
    m2p = n.new("GeometryNodeMeshToPoints")
    ico = n.new("GeometryNodeMeshIcoSphere")
    ico.inputs["Radius"].default_value = 1.0
    inst = n.new("GeometryNodeInstanceOnPoints")
    realize = n.new("GeometryNodeRealizeInstances")  # Required so Cycles reads point attributes per vertex

    l.new(n_in.outputs["Geometry"], m2p.inputs["Mesh"])
    l.new(attr_vis.outputs["Attribute"], m2p.inputs["Selection"])
    l.new(n_in.outputs["Sphere Subdivisions"], ico.inputs["Subdivisions"])
    l.new(m2p.outputs["Points"], inst.inputs["Points"])
    l.new(ico.outputs["Mesh"], inst.inputs["Instance"])
    l.new(attr_rad.outputs["Attribute"], inst.inputs["Scale"])
    l.new(inst.outputs["Instances"], realize.inputs["Geometry"])

    # --- Branch 2: CG Bonds (Edges -> Curve -> Cylinders) ---
    m2c = n.new("GeometryNodeMeshToCurve")
    circle = n.new("GeometryNodeCurvePrimitiveCircle")
    circle.inputs["Resolution"].default_value = 12
    c2m = n.new("GeometryNodeCurveToMesh")
    c2m.inputs["Fill Caps"].default_value = False

    l.new(n_in.outputs["Geometry"], m2c.inputs["Mesh"])
    l.new(attr_bond_vis.outputs["Attribute"], m2c.inputs["Selection"])
    l.new(n_in.outputs["Bond Radius"], circle.inputs["Radius"])
    l.new(m2c.outputs["Curve"], c2m.inputs["Curve"])
    l.new(circle.outputs["Curve"], c2m.inputs["Profile Curve"])

    # --- Combine, Smooth, and Assign Material ---
    join = n.new("GeometryNodeJoinGeometry")
    smooth = n.new("GeometryNodeSetShadeSmooth")
    set_mat = n.new("GeometryNodeSetMaterial")
    set_mat.inputs["Material"].default_value = material

    l.new(realize.outputs["Geometry"], join.inputs["Geometry"])
    l.new(c2m.outputs["Mesh"], join.inputs["Geometry"])
    l.new(join.outputs["Geometry"], smooth.inputs["Geometry"])
    l.new(smooth.outputs["Geometry"], set_mat.inputs["Geometry"])
    l.new(set_mat.outputs["Geometry"], n_out.inputs["Geometry"])


def _on_frame_change(scene, depsgraph=None):
    """Sync MDAnalysis coordinates into Blender vertices whenever the frame changes."""
    u: mda.Universe | None = SESSION.get("universe")
    obj = bpy.data.objects.get(SESSION["object_name"])
    if u is None or obj is None or len(u.trajectory) <= 1:
        return

    step = max(1, scene.martini_settings.traj_step)
    traj_idx = min((scene.frame_current - 1) * step, len(u.trajectory) - 1)
    u.trajectory[traj_idx]

    coords = (u.atoms.positions * ANGSTROM_TO_BLENDER).astype(np.float32)
    obj.data.vertices.foreach_set("co", coords.ravel())
    obj.data.update()

    # Re-evaluate dynamic selections (e.g. "around 8 protein") if enabled
    if any(s.updating for s in scene.martini_settings.selections):
        apply_selection_layers(scene)


def _register_frame_handler():
    handlers = bpy.app.handlers.frame_change_pre
    handlers[:] = [h for h in handlers if getattr(h, "__name__", "") != "_on_frame_change"]
    handlers.append(_on_frame_change)