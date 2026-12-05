import bpy

# =============================================================================
# 1. MartiniBlend Attribute Contract (adjust to match your mesh importer)
# =============================================================================

ATTR_EDGE_TYPE = "edge_type"
ATTR_EDGE_FLAGS = "edge_flags"
ATTR_EDGE_EPSILON = "edge_epsilon"
ATTR_BEAD_CLASS_ID = "bead_class_id"

# edge_type integer IDs (EDGE domain)
EDGE_TYPE_COVALENT = 0
EDGE_TYPE_CONSTRAINT = 1
EDGE_TYPE_ELASTIC = 2
EDGE_TYPE_GO = 3

# edge_flags bitmask (EDGE domain)
FLAG_HIDDEN = 1 << 0      # Suppresses edge rendering (e.g., PBC wrap / masked)
FLAG_HIGHLIGHT = 1 << 1   # Boosts radius and drives shader highlight emission
FLAG_DASHED = 1 << 2      # Forces segmented/dashed cylinder rendering

# bead_class_id integer IDs (POINT domain) -> Martini chemical classes
BEAD_CLASS_COLORS = [
    (0.18, 0.52, 0.90, 1.0),  # 0: P (Polar)
    (0.20, 0.72, 0.56, 1.0),  # 1: N (Intermediate / Nonpolar)
    (0.86, 0.72, 0.28, 1.0),  # 2: C (Apolar / Hydrophobic)
    (0.88, 0.22, 0.36, 1.0),  # 3: Q (Charged)
    (0.62, 0.32, 0.85, 1.0),  # 4: X (Halo)
    (0.55, 0.82, 0.96, 1.0),  # 5: W (Water)
    (0.76, 0.78, 0.82, 1.0),  # 6: D / T / Special
]
BEAD_CLASS_WATER = 5

NODE_GROUP_NAME = "MartiniBlend_Style"


# =============================================================================
# 2. Node Graph Helpers (Blender 4.0 - 5.x Safe)
# =============================================================================

def get_socket(sockets, name):
    """Return the first enabled socket matching `name` (handles typed nodes like Compare)."""
    for sock in sockets:
        if sock.name == name and sock.enabled:
            return sock
    return sockets[name]


def add_node(nt, bl_idname, loc=(0, 0), label="", parent=None):
    node = nt.nodes.new(bl_idname)
    node.location = loc
    if label:
        node.label = label
    if parent is not None:
        node.parent = parent
    return node


def add_interface_socket(nt, name, socket_type, in_out="INPUT",
                         default=None, min_val=None, max_val=None, parent=None):
    sock = nt.interface.new_socket(
        name=name,
        in_out=in_out,
        socket_type=socket_type,
        parent=parent,
    )
    if default is not None and hasattr(sock, "default_value"):
        sock.default_value = default
    if min_val is not None and hasattr(sock, "min_value"):
        sock.min_value = min_val
    if max_val is not None and hasattr(sock, "max_value"):
        sock.max_value = max_val
    return sock


def add_bit_test(nt, flags_socket, bit_value, x, y, parent=None):
    """Test `(flags & bit_value) != 0` via floor(flags / bit) % 2 > 0.5 (all Blender 4.x/5.x)."""
    div = add_node(nt, "ShaderNodeMath", (x, y), f"Flags / {bit_value}", parent)
    div.operation = "DIVIDE"
    nt.links.new(flags_socket, div.inputs[0])
    div.inputs[1].default_value = float(bit_value)

    flr = add_node(nt, "ShaderNodeMath", (x + 170, y), "Floor", parent)
    flr.operation = "FLOOR"
    nt.links.new(div.outputs["Value"], flr.inputs[0])

    mod = add_node(nt, "ShaderNodeMath", (x + 340, y), "Mod 2", parent)
    mod.operation = "MODULO"
    nt.links.new(flr.outputs["Value"], mod.inputs[0])
    mod.inputs[1].default_value = 2.0

    cmp = add_node(nt, "FunctionNodeCompare", (x + 510, y), f"Bit {bit_value}", parent)
    cmp.data_type = "FLOAT"
    cmp.operation = "GREATER_THAN"
    nt.links.new(mod.outputs["Value"], get_socket(cmp.inputs, "A"))
    get_socket(cmp.inputs, "B").default_value = 0.5
    return cmp.outputs["Result"]


def add_bool_op(nt, op, sock_a, sock_b=None, loc=(0, 0), parent=None):
    node = add_node(nt, "FunctionNodeBooleanMath", loc, op, parent)
    node.operation = op
    nt.links.new(sock_a, node.inputs[0])
    if sock_b is not None:
        nt.links.new(sock_b, node.inputs[1])
    return node.outputs["Boolean"]


# =============================================================================
# 3. Companion Shaders (driven by bead_class_id, edge_epsilon, edge_is_highlighted)
# =============================================================================

def _setup_bead_class_color_chain(nt, attr_type="GEOMETRY"):
    """Map integer `bead_class_id` to exact Martini colors using a CONSTANT ColorRamp."""
    attr = add_node(nt, "ShaderNodeAttribute", (-720, 120), "bead_class_id")
    attr.attribute_name = ATTR_BEAD_CLASS_ID
    attr.attribute_type = attr_type

    n_classes = len(BEAD_CLASS_COLORS)
    max_id = float(max(1, n_classes - 1))

    map_r = add_node(nt, "ShaderNodeMapRange", (-520, 120), "Normalize Class ID")
    map_r.clamp = True
    map_r.inputs["From Min"].default_value = 0.0
    map_r.inputs["From Max"].default_value = max_id
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = 1.0
    nt.links.new(attr.outputs["Fac"], map_r.inputs["Value"])

    ramp = add_node(nt, "ShaderNodeValToRGB", (-300, 120), "Martini Class Palette")
    ramp.color_ramp.interpolation = "CONSTANT"
    elems = ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = BEAD_CLASS_COLORS[0]
    elems[1].position = 0.5 / max_id
    elems[1].color = BEAD_CLASS_COLORS[1]
    for idx in range(2, n_classes):
        el = elems.new((idx - 0.5) / max_id)
        el.color = BEAD_CLASS_COLORS[idx]

    nt.links.new(map_r.outputs["Result"], ramp.inputs["Fac"])
    return ramp.outputs["Color"]


def _wire_highlight_emission(nt, bsdf, highlight_color=(1.0, 0.85, 0.25, 1.0), strength=1.5):
    """Drive subtle emission from the `edge_is_highlighted` attribute written by GN."""
    if "Emission Color" not in bsdf.inputs or "Emission Strength" not in bsdf.inputs:
        return
    hl_attr = add_node(nt, "ShaderNodeAttribute", (-520, -200), "edge_is_highlighted")
    hl_attr.attribute_name = "edge_is_highlighted"
    hl_attr.attribute_type = "GEOMETRY"

    mult = add_node(nt, "ShaderNodeMath", (-280, -200), "Highlight Strength")
    mult.operation = "MULTIPLY"
    nt.links.new(hl_attr.outputs["Fac"], mult.inputs[0])
    mult.inputs[1].default_value = strength

    bsdf.inputs["Emission Color"].default_value = highlight_color
    nt.links.new(mult.outputs["Value"], bsdf.inputs["Emission Strength"])


def get_or_create_materials():
    """Create default MartiniBlend materials if they do not already exist."""
    mats = {}

    def _fresh_mat(name):
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = add_node(nt, "ShaderNodeOutputMaterial", (340, 0))
        bsdf = add_node(nt, "ShaderNodeBsdfPrincipled", (40, 0))
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat, nt, bsdf

    # 1. Beads (reads bead_class_id from INSTANCER domain on instanced spheres)
    mat, nt, bsdf = _fresh_mat("MB_Bead_Mat")
    col = _setup_bead_class_color_chain(nt, attr_type="INSTANCER")
    nt.links.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.32
    mats["bead"] = mat

    # 2. Covalent Bonds (reads crisp per-half-bond bead_class_id from GEOMETRY domain)
    mat, nt, bsdf = _fresh_mat("MB_Covalent_Mat")
    col = _setup_bead_class_color_chain(nt, attr_type="GEOMETRY")
    nt.links.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.35
    _wire_highlight_emission(nt, bsdf, (1.0, 0.9, 0.4, 1.0), strength=1.2)
    mats["covalent"] = mat

    # 3. Constraints (rigid LINCS rings/backbone — metallic slate/amber look)
    mat, nt, bsdf = _fresh_mat("MB_Constraint_Mat")
    bsdf.inputs["Base Color"].default_value = (0.88, 0.58, 0.18, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.55
    bsdf.inputs["Roughness"].default_value = 0.28
    _wire_highlight_emission(nt, bsdf, (1.0, 0.75, 0.25, 1.0), strength=1.4)
    mats["constraint"] = mat

    # 4. Elastic Network (ElNeDyn springs — crisp cyan/teal)
    mat, nt, bsdf = _fresh_mat("MB_Elastic_Mat")
    bsdf.inputs["Base Color"].default_value = (0.12, 0.78, 0.84, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.40
    _wire_highlight_emission(nt, bsdf, (0.35, 0.95, 1.0, 1.0), strength=1.5)
    mats["elastic"] = mat

    # 5. Go Contacts (color-mapped by edge_epsilon: weak lavender -> strong magenta/gold)
    mat, nt, bsdf = _fresh_mat("MB_Go_Mat")
    eps_attr = add_node(nt, "ShaderNodeAttribute", (-700, 120), "edge_epsilon")
    eps_attr.attribute_name = ATTR_EDGE_EPSILON
    eps_attr.attribute_type = "GEOMETRY"

    eps_map = add_node(nt, "ShaderNodeMapRange", (-500, 120), "Epsilon 0-12 kJ/mol")
    eps_map.clamp = True
    eps_map.inputs["From Min"].default_value = 0.0
    eps_map.inputs["From Max"].default_value = 12.0
    nt.links.new(eps_attr.outputs["Fac"], eps_map.inputs["Value"])

    ramp = add_node(nt, "ShaderNodeValToRGB", (-280, 120), "Go Epsilon Ramp")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.32, 0.36, 0.85, 1.0)
    mid = ramp.color_ramp.elements.new(0.55)
    mid.color = (0.86, 0.24, 0.58, 1.0)
    ramp.color_ramp.elements[-1].position = 1.0
    ramp.color_ramp.elements[-1].color = (1.0, 0.72, 0.16, 1.0)

    nt.links.new(eps_map.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.30
    _wire_highlight_emission(nt, bsdf, (1.0, 0.4, 0.75, 1.0), strength=1.8)
    mats["go"] = mat

    return mats


# =============================================================================
# 4. Geometry Nodes Builder
# =============================================================================

def _build_edge_branch(
    nt,
    split_mesh_sock,
    edge_type_sock,
    not_hidden_sock,
    is_dashed_flag_sock,
    hl_mult_sock,
    profile_curve_sock,
    target_type_id,
    show_sock,
    radius_sock,
    material_sock,
    dash_toggle_sock=None,
    dash_length_sock=None,
    extra_filter_sock=None,
    split_half_bonds=False,
    y_offset=0,
    title="Branch",
):
    """Build a complete edge-styling lane: filter -> curve -> optional half-bond/dashes -> mesh."""
    frame = add_node(nt, "NodeFrame", (0, y_offset), title)

    # 1) Match edge_type == target_type_id
    cmp_type = add_node(nt, "FunctionNodeCompare", (0, y_offset), f"type == {target_type_id}", frame)
    cmp_type.data_type = "INT"
    cmp_type.operation = "EQUAL"
    nt.links.new(edge_type_sock, get_socket(cmp_type.inputs, "A"))
    get_socket(cmp_type.inputs, "B").default_value = target_type_id

    sel = add_bool_op(nt, "AND", cmp_type.outputs["Result"], not_hidden_sock, (200, y_offset), frame)
    sel = add_bool_op(nt, "AND", sel, show_sock, (370, y_offset), frame)
    if extra_filter_sock is not None:
        sel = add_bool_op(nt, "AND", sel, extra_filter_sock, (540, y_offset), frame)

    # 2) Convert selected split edges into independent 2-point splines
    m2c = add_node(nt, "GeometryNodeMeshToCurve", (740, y_offset), "Edges to Splines", frame)
    nt.links.new(split_mesh_sock, m2c.inputs["Mesh"])
    nt.links.new(sel, m2c.inputs["Selection"])
    curve_sock = m2c.outputs["Curve"]

    # 3) Optional crisp half-bond split for covalent bonds (prevents INT interpolation artifacts)
    if split_half_bonds:
        bc1 = add_node(nt, "GeometryNodeInputNamedAttribute", (740, y_offset - 220), "Bead Class 1", frame)
        bc1.data_type = "INT"
        bc1.inputs["Name"].default_value = "_mb_bead_class_1"

        bc2 = add_node(nt, "GeometryNodeInputNamedAttribute", (740, y_offset - 360), "Bead Class 2", frame)
        bc2.data_type = "INT"
        bc2.inputs["Name"].default_value = "_mb_bead_class_2"

        trim_a = add_node(nt, "GeometryNodeTrimCurve", (960, y_offset + 90), "Half Bond A", frame)
        trim_a.mode = "FACTOR"
        nt.links.new(curve_sock, trim_a.inputs["Curve"])
        get_socket(trim_a.inputs, "Start").default_value = 0.0
        get_socket(trim_a.inputs, "End").default_value = 0.5

        store_a = add_node(nt, "GeometryNodeStoreNamedAttribute", (1160, y_offset + 90), "Set Class A", frame)
        store_a.domain = "CURVE"
        store_a.data_type = "INT"
        store_a.inputs["Name"].default_value = ATTR_BEAD_CLASS_ID
        nt.links.new(trim_a.outputs["Curve"], store_a.inputs["Geometry"])
        nt.links.new(get_socket(bc1.outputs, "Attribute"), get_socket(store_a.inputs, "Value"))

        trim_b = add_node(nt, "GeometryNodeTrimCurve", (960, y_offset - 120), "Half Bond B", frame)
        trim_b.mode = "FACTOR"
        nt.links.new(curve_sock, trim_b.inputs["Curve"])
        get_socket(trim_b.inputs, "Start").default_value = 0.5
        get_socket(trim_b.inputs, "End").default_value = 1.0

        store_b = add_node(nt, "GeometryNodeStoreNamedAttribute", (1160, y_offset - 120), "Set Class B", frame)
        store_b.domain = "CURVE"
        store_b.data_type = "INT"
        store_b.inputs["Name"].default_value = ATTR_BEAD_CLASS_ID
        nt.links.new(trim_b.outputs["Curve"], store_b.inputs["Geometry"])
        nt.links.new(get_socket(bc2.outputs, "Attribute"), get_socket(store_b.inputs, "Value"))

        join_halves = add_node(nt, "GeometryNodeJoinGeometry", (1360, y_offset), "Join Halves", frame)
        nt.links.new(store_a.outputs["Geometry"], join_halves.inputs["Geometry"])
        nt.links.new(store_b.outputs["Geometry"], join_halves.inputs["Geometry"])
        curve_sock = join_halves.outputs["Geometry"]

    # 4) Dashed vs. Solid curve splitting (honors both branch toggle and per-edge FLAG_DASHED)
    x_dash = 1560
    if dash_toggle_sock is not None:
        dash_sel = add_bool_op(nt, "OR", dash_toggle_sock, is_dashed_flag_sock, (x_dash - 170, y_offset - 220), frame)
    else:
        dash_sel = is_dashed_flag_sock

    sep_dash = add_node(nt, "GeometryNodeSeparateGeometry", (x_dash, y_offset), "Split Dashed/Solid", frame)
    sep_dash.domain = "CURVE"
    nt.links.new(curve_sock, sep_dash.inputs["Geometry"])
    nt.links.new(dash_sel, sep_dash.inputs["Selection"])

    # Clamp dash length >= 0.01 to prevent zero-length resample freeze
    safe_len = add_node(nt, "ShaderNodeMath", (x_dash, y_offset - 220), "Safe Dash Length", frame)
    safe_len.operation = "MAXIMUM"
    safe_len.inputs[1].default_value = 0.01
    if dash_length_sock is not None:
        nt.links.new(dash_length_sock, safe_len.inputs[0])
    else:
        safe_len.inputs[0].default_value = 0.14

    resample = add_node(nt, "GeometryNodeResampleCurve", (x_dash + 200, y_offset + 90), "Resample Dashes", frame)
    resample.mode = "LENGTH"
    nt.links.new(sep_dash.outputs["Selection"], resample.inputs["Curve"])
    nt.links.new(safe_len.outputs["Value"], resample.inputs["Length"])

    dash_c2m = add_node(nt, "GeometryNodeCurveToMesh", (x_dash + 400, y_offset + 90), "Polyline", frame)
    nt.links.new(resample.outputs["Curve"], dash_c2m.inputs["Curve"])

    idx_node = add_node(nt, "GeometryNodeInputIndex", (x_dash + 200, y_offset - 100), "Edge Index", frame)
    idx_mod = add_node(nt, "ShaderNodeMath", (x_dash + 370, y_offset - 100), "Index % 2", frame)
    idx_mod.operation = "MODULO"
    nt.links.new(idx_node.outputs["Index"], idx_mod.inputs[0])
    idx_mod.inputs[1].default_value = 2.0

    odd_cmp = add_node(nt, "FunctionNodeCompare", (x_dash + 540, y_offset - 100), "Odd Segment", frame)
    odd_cmp.data_type = "FLOAT"
    odd_cmp.operation = "GREATER_THAN"
    nt.links.new(idx_mod.outputs["Value"], get_socket(odd_cmp.inputs, "A"))
    get_socket(odd_cmp.inputs, "B").default_value = 0.5

    del_odd = add_node(nt, "GeometryNodeDeleteGeometry", (x_dash + 620, y_offset + 90), "Delete Gaps", frame)
    del_odd.domain = "EDGE"
    del_odd.mode = "ALL"
    nt.links.new(dash_c2m.outputs["Mesh"], del_odd.inputs["Geometry"])
    nt.links.new(odd_cmp.outputs["Result"], del_odd.inputs["Selection"])

    dash_m2c = add_node(nt, "GeometryNodeMeshToCurve", (x_dash + 820, y_offset + 90), "Dash Splines", frame)
    nt.links.new(del_odd.outputs["Geometry"], dash_m2c.inputs["Mesh"])

    join_curves = add_node(nt, "GeometryNodeJoinGeometry", (x_dash + 1020, y_offset), "Merge Solid+Dashed", frame)
    nt.links.new(sep_dash.outputs["Inverted"], join_curves.inputs["Geometry"])
    nt.links.new(dash_m2c.outputs["Curve"], join_curves.inputs["Geometry"])

    # 5) Radius (base radius * highlight multiplier) -> Cylinder Mesh -> Smooth -> Material
    rad_mul = add_node(nt, "ShaderNodeMath", (x_dash + 1020, y_offset - 190), "Final Radius", frame)
    rad_mul.operation = "MULTIPLY"
    nt.links.new(radius_sock, rad_mul.inputs[0])
    nt.links.new(hl_mult_sock, rad_mul.inputs[1])

    set_rad = add_node(nt, "GeometryNodeSetCurveRadius", (x_dash + 1220, y_offset), "Set Radius", frame)
    nt.links.new(join_curves.outputs["Geometry"], set_rad.inputs["Curve"])
    nt.links.new(rad_mul.outputs["Value"], set_rad.inputs["Radius"])

    c2m = add_node(nt, "GeometryNodeCurveToMesh", (x_dash + 1420, y_offset), "Sweep Cylinder", frame)
    nt.links.new(set_rad.outputs["Curve"], c2m.inputs["Curve"])
    nt.links.new(profile_curve_sock, c2m.inputs["Profile Curve"])
    c2m.inputs["Fill Caps"].default_value = True

    smooth = add_node(nt, "GeometryNodeSetShadeSmooth", (x_dash + 1620, y_offset), "Shade Smooth", frame)
    smooth.domain = "FACE"
    nt.links.new(c2m.outputs["Mesh"], smooth.inputs["Geometry"])
    smooth.inputs["Shade Smooth"].default_value = True

    set_mat = add_node(nt, "GeometryNodeSetMaterial", (x_dash + 1820, y_offset), "Set Material", frame)
    nt.links.new(smooth.outputs["Geometry"], set_mat.inputs["Geometry"])
    nt.links.new(material_sock, set_mat.inputs["Material"])

    return set_mat.outputs["Geometry"]


def build_martiniblend_node_group(name=NODE_GROUP_NAME):
    """Create or rebuild the MartiniBlend Geometry Nodes group."""
    mats = get_or_create_materials()

    existing = bpy.data.node_groups.get(name)
    if existing is not None:
        bpy.data.node_groups.remove(existing)

    nt = bpy.data.node_groups.new(name, "GeometryNodeTree")

    # --- Modifier Interface (collapsible panels) ---
    add_interface_socket(nt, "Geometry", "NodeSocketGeometry", "INPUT")
    add_interface_socket(nt, "Geometry", "NodeSocketGeometry", "OUTPUT")

    p_beads = nt.interface.new_panel("Beads")
    add_interface_socket(nt, "Show Beads", "NodeSocketBool", default=True, parent=p_beads)
    add_interface_socket(nt, "Hide Water Beads", "NodeSocketBool", default=True, parent=p_beads)
    add_interface_socket(nt, "Bead Radius", "NodeSocketFloat", default=0.22, min_val=0.01, max_val=2.0, parent=p_beads)
    add_interface_socket(nt, "Bead Subdivisions", "NodeSocketInt", default=2, min_val=1, max_val=5, parent=p_beads)
    add_interface_socket(nt, "Bead Material", "NodeSocketMaterial", default=mats["bead"], parent=p_beads)

    p_cov = nt.interface.new_panel("Covalent Bonds")
    add_interface_socket(nt, "Show Covalent", "NodeSocketBool", default=True, parent=p_cov)
    add_interface_socket(nt, "Covalent Radius", "NodeSocketFloat", default=0.075, min_val=0.005, max_val=1.0, parent=p_cov)
    add_interface_socket(nt, "Covalent Material", "NodeSocketMaterial", default=mats["covalent"], parent=p_cov)

    p_con = nt.interface.new_panel("Constraints")
    add_interface_socket(nt, "Show Constraints", "NodeSocketBool", default=True, parent=p_con)
    add_interface_socket(nt, "Constraint Radius", "NodeSocketFloat", default=0.065, min_val=0.005, max_val=1.0, parent=p_con)
    add_interface_socket(nt, "Dash Constraints", "NodeSocketBool", default=False, parent=p_con)
    add_interface_socket(nt, "Constraint Dash Length", "NodeSocketFloat", default=0.14, min_val=0.02, max_val=2.0, parent=p_con)
    add_interface_socket(nt, "Constraint Material", "NodeSocketMaterial", default=mats["constraint"], parent=p_con)

    p_eln = nt.interface.new_panel("Elastic Network")
    add_interface_socket(nt, "Show Elastic Network", "NodeSocketBool", default=True, parent=p_eln)
    add_interface_socket(nt, "Elastic Radius", "NodeSocketFloat", default=0.032, min_val=0.005, max_val=0.5, parent=p_eln)
    add_interface_socket(nt, "Dash Elastic", "NodeSocketBool", default=True, parent=p_eln)
    add_interface_socket(nt, "Elastic Dash Length", "NodeSocketFloat", default=0.18, min_val=0.02, max_val=2.0, parent=p_eln)
    add_interface_socket(nt, "Elastic Material", "NodeSocketMaterial", default=mats["elastic"], parent=p_eln)

    p_go = nt.interface.new_panel("Go Contacts")
    add_interface_socket(nt, "Show Go Contacts", "NodeSocketBool", default=True, parent=p_go)
    add_interface_socket(nt, "Go Epsilon Min", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=50.0, parent=p_go)
    add_interface_socket(nt, "Go Epsilon Max", "NodeSocketFloat", default=12.0, min_val=0.1, max_val=50.0, parent=p_go)
    add_interface_socket(nt, "Go Radius Min", "NodeSocketFloat", default=0.018, min_val=0.002, max_val=0.5, parent=p_go)
    add_interface_socket(nt, "Go Radius Max", "NodeSocketFloat", default=0.055, min_val=0.005, max_val=0.5, parent=p_go)
    add_interface_socket(nt, "Dash Go Contacts", "NodeSocketBool", default=True, parent=p_go)
    add_interface_socket(nt, "Go Dash Length", "NodeSocketFloat", default=0.14, min_val=0.02, max_val=2.0, parent=p_go)
    add_interface_socket(nt, "Go Material", "NodeSocketMaterial", default=mats["go"], parent=p_go)

    p_glob = nt.interface.new_panel("Flags & Quality")
    add_interface_socket(nt, "Respect Hidden Flag", "NodeSocketBool", default=True, parent=p_glob)
    add_interface_socket(nt, "Highlight Radius Mult", "NodeSocketFloat", default=1.45, min_val=1.0, max_val=4.0, parent=p_glob)
    add_interface_socket(nt, "Profile Resolution", "NodeSocketInt", default=8, min_val=3, max_val=32, parent=p_glob)

    # --- Group Input / Output ---
    g_in = add_node(nt, "NodeGroupInput", (-1800, 0))
    g_out = add_node(nt, "NodeGroupOutput", (4050, 0))

    # --- Shared Named Attribute Readers ---
    f_attrs = add_node(nt, "NodeFrame", (-1500, 0), "Attribute & Flag Decoding")

    attr_etype = add_node(nt, "GeometryNodeInputNamedAttribute", (-1480, 420), ATTR_EDGE_TYPE, f_attrs)
    attr_etype.data_type = "INT"
    attr_etype.inputs["Name"].default_value = ATTR_EDGE_TYPE

    attr_eflags = add_node(nt, "GeometryNodeInputNamedAttribute", (-1480, 120), ATTR_EDGE_FLAGS, f_attrs)
    attr_eflags.data_type = "INT"
    attr_eflags.inputs["Name"].default_value = ATTR_EDGE_FLAGS

    attr_eeps = add_node(nt, "GeometryNodeInputNamedAttribute", (-1480, -320), ATTR_EDGE_EPSILON, f_attrs)
    attr_eeps.data_type = "FLOAT"
    attr_eeps.inputs["Name"].default_value = ATTR_EDGE_EPSILON

    attr_bclass = add_node(nt, "GeometryNodeInputNamedAttribute", (-1480, -560), ATTR_BEAD_CLASS_ID, f_attrs)
    attr_bclass.data_type = "INT"
    attr_bclass.inputs["Name"].default_value = ATTR_BEAD_CLASS_ID

    etype_sock = get_socket(attr_etype.outputs, "Attribute")
    eflags_sock = get_socket(attr_eflags.outputs, "Attribute")
    eeps_sock = get_socket(attr_eeps.outputs, "Attribute")
    bclass_sock = get_socket(attr_bclass.outputs, "Attribute")

    # Decode edge_flags bitmask
    is_hidden = add_bit_test(nt, eflags_sock, FLAG_HIDDEN, -1240, 220, f_attrs)
    is_highlight = add_bit_test(nt, eflags_sock, FLAG_HIGHLIGHT, -1240, 40, f_attrs)
    is_dashed_flag = add_bit_test(nt, eflags_sock, FLAG_DASHED, -1240, -140, f_attrs)

    hidden_active = add_bool_op(nt, "AND", is_hidden, g_in.outputs["Respect Hidden Flag"], (-560, 220), f_attrs)
    not_hidden = add_bool_op(nt, "NOT", hidden_active, None, (-380, 220), f_attrs)

    # Highlight radius multiplier field: 1.0 when normal, Highlight Radius Mult when flagged
    hl_mix = add_node(nt, "ShaderNodeMix", (-560, 40), "Highlight Radius Factor", f_attrs)
    hl_mix.data_type = "FLOAT"
    nt.links.new(is_highlight, hl_mix.inputs["Factor"])
    get_socket(hl_mix.inputs, "A").default_value = 1.0
    nt.links.new(g_in.outputs["Highlight Radius Mult"], get_socket(hl_mix.inputs, "B"))
    hl_mult_sock = get_socket(hl_mix.outputs, "Result")

    # --- Pre-Split Preparation (capture endpoint bead_class_id & highlight onto EDGE domain) ---
    f_prep = add_node(nt, "NodeFrame", (-1000, -760), "Edge Prep & Split")

    edge_verts = add_node(nt, "GeometryNodeInputMeshEdgeVertices", (-1200, -820), "Edge Endpoints", f_prep)

    eval_bc1 = add_node(nt, "GeometryNodeFieldAtIndex", (-960, -760), "Class at V1", f_prep)
    eval_bc1.domain = "POINT"
    eval_bc1.data_type = "INT"
    nt.links.new(edge_verts.outputs["Vertex Index 1"], eval_bc1.inputs["Index"])
    nt.links.new(bclass_sock, get_socket(eval_bc1.inputs, "Value"))

    eval_bc2 = add_node(nt, "GeometryNodeFieldAtIndex", (-960, -940), "Class at V2", f_prep)
    eval_bc2.domain = "POINT"
    eval_bc2.data_type = "INT"
    nt.links.new(edge_verts.outputs["Vertex Index 2"], eval_bc2.inputs["Index"])
    nt.links.new(bclass_sock, get_socket(eval_bc2.inputs, "Value"))

    store_bc1 = add_node(nt, "GeometryNodeStoreNamedAttribute", (-740, -760), "Store _mb_bead_class_1", f_prep)
    store_bc1.domain = "EDGE"
    store_bc1.data_type = "INT"
    store_bc1.inputs["Name"].default_value = "_mb_bead_class_1"
    nt.links.new(g_in.outputs["Geometry"], store_bc1.inputs["Geometry"])
    nt.links.new(get_socket(eval_bc1.outputs, "Value"), get_socket(store_bc1.inputs, "Value"))

    store_bc2 = add_node(nt, "GeometryNodeStoreNamedAttribute", (-540, -760), "Store _mb_bead_class_2", f_prep)
    store_bc2.domain = "EDGE"
    store_bc2.data_type = "INT"
    store_bc2.inputs["Name"].default_value = "_mb_bead_class_2"
    nt.links.new(store_bc1.outputs["Geometry"], store_bc2.inputs["Geometry"])
    nt.links.new(get_socket(eval_bc2.outputs, "Value"), get_socket(store_bc2.inputs, "Value"))

    store_hl = add_node(nt, "GeometryNodeStoreNamedAttribute", (-340, -760), "Store edge_is_highlighted", f_prep)
    store_hl.domain = "EDGE"
    store_hl.data_type = "FLOAT"
    store_hl.inputs["Name"].default_value = "edge_is_highlighted"
    nt.links.new(store_bc2.outputs["Geometry"], store_hl.inputs["Geometry"])
    nt.links.new(is_highlight, get_socket(store_hl.inputs, "Value"))

    # Split edges so every bond/contact becomes an isolated 2-vertex spline with unmixed edge attributes
    split_edges = add_node(nt, "GeometryNodeSplitEdges", (-140, -760), "Isolate Edges", f_prep)
    nt.links.new(store_hl.outputs["Geometry"], split_edges.inputs["Mesh"])
    split_mesh_sock = split_edges.outputs["Mesh"]

    # Shared unit circle profile for Curve to Mesh
    profile = add_node(nt, "GeometryNodeCurvePrimitiveCircle", (2600, 1450), "Bond Profile")
    profile.mode = "RADIUS"
    profile.inputs["Radius"].default_value = 1.0
    nt.links.new(g_in.outputs["Profile Resolution"], profile.inputs["Resolution"])
    profile_sock = profile.outputs["Curve"]

    # --- Branch 0: Coarse-Grained Beads (POINT domain, styled via bead_class_id) ---
    f_beads = add_node(nt, "NodeFrame", (0, 1550), "Beads (bead_class_id)")

    is_water = add_node(nt, "FunctionNodeCompare", (0, 1550), "Is Water", f_beads)
    is_water.data_type = "INT"
    is_water.operation = "EQUAL"
    nt.links.new(bclass_sock, get_socket(is_water.inputs, "A"))
    get_socket(is_water.inputs, "B").default_value = BEAD_CLASS_WATER

    hide_water_mask = add_bool_op(nt, "AND", is_water.outputs["Result"], g_in.outputs["Hide Water Beads"], (200, 1550), f_beads)
    keep_bead = add_bool_op(nt, "NOT", hide_water_mask, None, (380, 1550), f_beads)
    bead_sel = add_bool_op(nt, "AND", keep_bead, g_in.outputs["Show Beads"], (560, 1550), f_beads)

    m2p = add_node(nt, "GeometryNodeMeshToPoints", (760, 1550), "Bead Points", f_beads)
    m2p.mode = "VERTICES"
    nt.links.new(g_in.outputs["Geometry"], m2p.inputs["Mesh"])
    nt.links.new(bead_sel, m2p.inputs["Selection"])

    ico = add_node(nt, "GeometryNodeMeshIcoSphere", (760, 1320), "Unit Bead Sphere", f_beads)
    ico.inputs["Radius"].default_value = 1.0
    nt.links.new(g_in.outputs["Bead Subdivisions"], ico.inputs["Subdivisions"])

    ico_smooth = add_node(nt, "GeometryNodeSetShadeSmooth", (960, 1320), "Smooth Bead", f_beads)
    ico_smooth.domain = "FACE"
    nt.links.new(ico.outputs["Mesh"], ico_smooth.inputs["Geometry"])
    ico_smooth.inputs["Shade Smooth"].default_value = True

    ico_mat = add_node(nt, "GeometryNodeSetMaterial", (1160, 1320), "Bead Material", f_beads)
    nt.links.new(ico_smooth.outputs["Geometry"], ico_mat.inputs["Geometry"])
    nt.links.new(g_in.outputs["Bead Material"], ico_mat.inputs["Material"])

    inst_beads = add_node(nt, "GeometryNodeInstanceOnPoints", (1380, 1500), "Instance Beads", f_beads)
    nt.links.new(m2p.outputs["Points"], inst_beads.inputs["Points"])
    nt.links.new(ico_mat.outputs["Geometry"], inst_beads.inputs["Instance"])
    nt.links.new(g_in.outputs["Bead Radius"], inst_beads.inputs["Scale"])

    # --- Branch 1: Covalent Bonds (edge_type == 0, crisp half-bond bead_class_id coloring) ---
    cov_geo = _build_edge_branch(
        nt, split_mesh_sock, etype_sock, not_hidden, is_dashed_flag, hl_mult_sock, profile_sock,
        target_type_id=EDGE_TYPE_COVALENT,
        show_sock=g_in.outputs["Show Covalent"],
        radius_sock=g_in.outputs["Covalent Radius"],
        material_sock=g_in.outputs["Covalent Material"],
        split_half_bonds=True,
        y_offset=850,
        title="Covalent Bonds (edge_type = 0)",
    )

    # --- Branch 2: Constraints (edge_type == 1) ---
    con_geo = _build_edge_branch(
        nt, split_mesh_sock, etype_sock, not_hidden, is_dashed_flag, hl_mult_sock, profile_sock,
        target_type_id=EDGE_TYPE_CONSTRAINT,
        show_sock=g_in.outputs["Show Constraints"],
        radius_sock=g_in.outputs["Constraint Radius"],
        material_sock=g_in.outputs["Constraint Material"],
        dash_toggle_sock=g_in.outputs["Dash Constraints"],
        dash_length_sock=g_in.outputs["Constraint Dash Length"],
        y_offset=180,
        title="Constraints (edge_type = 1)",
    )

    # --- Branch 3: Elastic Network (edge_type == 2) ---
    eln_geo = _build_edge_branch(
        nt, split_mesh_sock, etype_sock, not_hidden, is_dashed_flag, hl_mult_sock, profile_sock,
        target_type_id=EDGE_TYPE_ELASTIC,
        show_sock=g_in.outputs["Show Elastic Network"],
        radius_sock=g_in.outputs["Elastic Radius"],
        material_sock=g_in.outputs["Elastic Material"],
        dash_toggle_sock=g_in.outputs["Dash Elastic"],
        dash_length_sock=g_in.outputs["Elastic Dash Length"],
        y_offset=-480,
        title="Elastic Network (edge_type = 2)",
    )

    # --- Branch 4: Go Contacts (edge_type == 3, filtered and radius-scaled by edge_epsilon) ---
    eps_filter = add_node(nt, "FunctionNodeCompare", (-220, -1160), "epsilon >= Go Epsilon Min")
    eps_filter.data_type = "FLOAT"
    eps_filter.operation = "GREATER_EQUAL"
    nt.links.new(eeps_sock, get_socket(eps_filter.inputs, "A"))
    nt.links.new(g_in.outputs["Go Epsilon Min"], get_socket(eps_filter.inputs, "B"))

    eps_to_rad = add_node(nt, "ShaderNodeMapRange", (2320, -1380), "Epsilon -> Go Radius")
    eps_to_rad.clamp = True
    nt.links.new(eeps_sock, eps_to_rad.inputs["Value"])
    nt.links.new(g_in.outputs["Go Epsilon Min"], eps_to_rad.inputs["From Min"])
    nt.links.new(g_in.outputs["Go Epsilon Max"], eps_to_rad.inputs["From Max"])
    nt.links.new(g_in.outputs["Go Radius Min"], eps_to_rad.inputs["To Min"])
    nt.links.new(g_in.outputs["Go Radius Max"], eps_to_rad.inputs["To Max"])

    go_geo = _build_edge_branch(
        nt, split_mesh_sock, etype_sock, not_hidden, is_dashed_flag, hl_mult_sock, profile_sock,
        target_type_id=EDGE_TYPE_GO,
        show_sock=g_in.outputs["Show Go Contacts"],
        radius_sock=eps_to_rad.outputs["Result"],
        material_sock=g_in.outputs["Go Material"],
        dash_toggle_sock=g_in.outputs["Dash Go Contacts"],
        dash_length_sock=g_in.outputs["Go Dash Length"],
        extra_filter_sock=eps_filter.outputs["Result"],
        y_offset=-1160,
        title="Go Contacts (edge_type = 3, weighted by edge_epsilon)",
    )

    # --- Join All Styled Layers ---
    join_all = add_node(nt, "GeometryNodeJoinGeometry", (3760, 0), "Combine MartiniBlend")
    for geo_out in (inst_beads.outputs["Instances"], cov_geo, con_geo, eln_geo, go_geo):
        nt.links.new(geo_out, join_all.inputs["Geometry"])

    nt.links.new(join_all.outputs["Geometry"], g_out.inputs["Geometry"])
    return nt


def attach_martiniblend_modifier(obj, node_group=None):
    """Attach (or update) the MartiniBlend Geometry Nodes modifier on `obj`."""
    if node_group is None:
        node_group = build_martiniblend_node_group()
    mod = obj.modifiers.get("MartiniBlend") or obj.modifiers.new("MartiniBlend", "NODES")
    mod.node_group = node_group
    return mod


# =============================================================================
# 5. Demo Mesh Builder (runs only if no mesh object is currently active)
# =============================================================================

def create_demo_martini_mesh(name="MartiniBlend_Demo"):
    """Build a small CG helix/ring fragment exercising all 4 edge types and attributes."""
    verts = [
        (0.0, 0.0, 0.0),   # 0: P (backbone)
        (0.9, 0.2, 0.3),   # 1: N
        (1.8, 0.0, 0.6),   # 2: C
        (2.4, 0.8, 0.4),   # 3: C (aromatic ring bead 1)
        (1.9, 1.5, 0.1),   # 4: Q (aromatic ring bead 2)
        (0.8, 1.3, 0.0),   # 5: X
        (0.2, -1.2, 0.5),  # 6: W (water bead - hidden when Hide Water Beads is on)
    ]
    edges = [
        (0, 1),  # 0: Covalent
        (1, 2),  # 1: Covalent
        (2, 3),  # 2: Constraint (rigid ring)
        (3, 4),  # 3: Constraint (rigid ring, highlighted)
        (4, 2),  # 4: Constraint (rigid ring)
        (0, 5),  # 5: Elastic network
        (1, 5),  # 6: Elastic network (hidden flag test)
        (0, 4),  # 7: Go contact (strong, epsilon = 9.414 kJ/mol)
        (1, 3),  # 8: Go contact (moderate, epsilon = 4.2 kJ/mol)
    ]

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, edges, [])
    mesh.update()

    bead_classes = [0, 1, 2, 2, 3, 4, 5]
    edge_types = [
        EDGE_TYPE_COVALENT, EDGE_TYPE_COVALENT,
        EDGE_TYPE_CONSTRAINT, EDGE_TYPE_CONSTRAINT, EDGE_TYPE_CONSTRAINT,
        EDGE_TYPE_ELASTIC, EDGE_TYPE_ELASTIC,
        EDGE_TYPE_GO, EDGE_TYPE_GO,
    ]
    edge_flags = [
        0, 0,
        0, FLAG_HIGHLIGHT, 0,
        0, FLAG_HIDDEN,
        FLAG_HIGHLIGHT, 0,
    ]
    edge_epsilons = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.414, 4.2]

    attr_bc = mesh.attributes.new(ATTR_BEAD_CLASS_ID, "INT", "POINT")
    attr_bc.data.foreach_set("value", bead_classes)

    attr_et = mesh.attributes.new(ATTR_EDGE_TYPE, "INT", "EDGE")
    attr_et.data.foreach_set("value", edge_types)

    attr_ef = mesh.attributes.new(ATTR_EDGE_FLAGS, "INT", "EDGE")
    attr_ef.data.foreach_set("value", edge_flags)

    attr_ep = mesh.attributes.new(ATTR_EDGE_EPSILON, "FLOAT", "EDGE")
    attr_ep.data.foreach_set("value", edge_epsilons)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj


if __name__ == "__main__":
    ng = build_martiniblend_node_group()
    active = bpy.context.active_object
    if active is None or active.type != "MESH":
        active = create_demo_martini_mesh()
    attach_martiniblend_modifier(active, ng)
    print(f"Applied '{ng.name}' to '{active.name}'.")