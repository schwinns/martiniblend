# src/martiniblend/ui.py
import bpy
from bpy.props import (
    BoolProperty, CollectionProperty, EnumProperty,
    FloatProperty, FloatVectorProperty, IntProperty, StringProperty,
)
from .engine import (
    SESSION,
    apply_selection_layers,
    create_martini_material,
    get_gn_socket_id,
    sync_geometry_nodes,
    update_frame_coordinates,
    update_martini_radii,
)
from .isosurface import create_or_update_isosurface
from .scene import configure_cycles, frame_object

_SYNCING_CENTER = False


def _update_layers(self, context):
    apply_selection_layers(context.scene)
    if getattr(self, "center", False):
        update_frame_coordinates(context.scene, force_isosurfaces=True)


def _update_center_selection(self, context):
    global _SYNCING_CENTER
    if _SYNCING_CENTER:
        return
    _SYNCING_CENTER = True
    try:
        s = context.scene.martini_settings
        if self.center:
            for item in s.selections:
                if item != self and item.center:
                    item.center = False
        update_frame_coordinates(context.scene, force_isosurfaces=True)
    finally:
        _SYNCING_CENTER = False


def _update_force_field(self, context):
    update_martini_radii(context.scene)


def _update_step(self, context):
    u = SESSION.get("universe")
    if u is not None:
        step = max(1, self.traj_step)
        context.scene.frame_end = max(1, (len(u.trajectory) + step - 1) // step)
    update_frame_coordinates(context.scene)


def _update_render_or_slice(self, context):
    sync_geometry_nodes(context.scene)


def _update_slice_plane(self, context):
    presets = {
        "YZ": (1.0, 0.0, 0.0),
        "XZ": (0.0, 1.0, 0.0),
        "XY": (0.0, 0.0, 1.0),
    }
    if self.slice_plane in presets:
        self.slice_normal = presets[self.slice_plane]
    sync_geometry_nodes(context.scene)


def _update_pbc(self, context):
    update_frame_coordinates(context.scene, force_isosurfaces=True)


class MartiniSelectionItem(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", default="Selection")
    query: StringProperty(name="MDAnalysis Query", default="not resname W", update=_update_layers)
    enabled: BoolProperty(name="Visible", default=True, update=_update_layers)
    updating: BoolProperty(name="Update Every Frame", default=False)
    center: BoolProperty(
        name="Center on Selection",
        description="Center the simulation on the Blender origin (0, 0, 0) using this selection",
        default=False,
        update=_update_center_selection,
    )
    override_color: BoolProperty(name="Custom Color", default=False, update=_update_layers)
    color: FloatVectorProperty(
        name="Color", subtype="COLOR", size=4,
        min=0.0, max=1.0, default=(0.2, 0.7, 0.9, 1.0),
        update=_update_layers,
    )
    radius_scale: FloatProperty(name="Size Scale", min=0.1, max=3.0, default=1.0, update=_update_layers)
    show_bonds: BoolProperty(name="Show Bonds", default=True, update=_update_layers)


class MartiniSettings(bpy.types.PropertyGroup):
    selections: CollectionProperty(type=MartiniSelectionItem)
    active_index: IntProperty(default=0)
    material_preset: EnumProperty(
        name="Material",
        items=[("MATTE", "Matte", ""), ("GLOSSY", "Glossy", ""), ("GLASS", "Glass", "")],
        default="MATTE",
    )
    force_field: EnumProperty(
        name="Martini Radii",
        description="Martini bead radius table applied to Spheres, Points, and Isosurfaces",
        items=[
            ("martini3", "Martini 3", "R=2.64 A, S=2.30 A, T=1.91 A"),
            ("martini2", "Martini 2", "R=2.64 A, S=2.41 A"),
        ],
        default="martini3",
        update=_update_force_field,
    )

    # --- Render Mode ---
    render_mode: EnumProperty(
        name="Render Mode",
        description="Switch between instanced Spheres + Bonds and fast native Blender Points",
        items=[
            ("SPHERES", "Spheres", "Instanced icospheres with Martini bead sizes and bond cylinders"),
            ("POINTS", "Points", "Fast native Blender point primitives with Martini bead sizes"),
        ],
        default="SPHERES",
        update=_update_render_or_slice,
    )
    points_radius_scale: FloatProperty(
        name="Point Size Scale",
        description="Global radius multiplier in Points mode",
        min=0.05,
        soft_max=3.0,
        default=1.0,
        update=_update_render_or_slice,
    )

    # --- Slicing ---
    slice_enabled: BoolProperty(
        name="Enable Slice",
        default=False,
        update=_update_render_or_slice,
    )
    slice_plane: EnumProperty(
        name="Plane",
        items=[
            ("YZ", "YZ Plane (Normal X)", "Slice perpendicular to the X axis"),
            ("XZ", "XZ Plane (Normal Y)", "Slice perpendicular to the Y axis"),
            ("XY", "XY Plane (Normal Z)", "Slice perpendicular to the Z axis"),
            ("CUSTOM", "Custom Normal", "Define an arbitrary slicing plane normal"),
        ],
        default="XY",
        update=_update_slice_plane,
    )
    slice_normal: FloatVectorProperty(
        name="Normal",
        size=3,
        default=(0.0, 0.0, 1.0),
        subtype="XYZ",
        update=_update_render_or_slice,
    )
    slice_distance: FloatProperty(
        name="Distance (A)",
        description="Plane offset in Angstroms along the normalized plane normal",
        default=0.0,
        soft_min=-200.0,
        soft_max=200.0,
        step=50,
        update=_update_render_or_slice,
    )
    slice_thickness: FloatProperty(
        name="Slab Thickness (A)",
        description="0 = half-space cut; >0 = keep a slab of this thickness in Angstroms",
        default=0.0,
        min=0.0,
        soft_max=200.0,
        step=50,
        update=_update_render_or_slice,
    )
    slice_invert: BoolProperty(
        name="Invert Slice",
        default=False,
        update=_update_render_or_slice,
    )

    # --- Periodic Boundary Conditions ---
    pbc_mode: EnumProperty(
        name="PBC Mode",
        description="Apply periodic boundary wrapping or unwrapping per frame",
        items=[
            ("NONE", "None", "Use raw trajectory coordinates"),
            ("WRAP", "Wrap", "Wrap coordinates into the primary unit cell each frame"),
            ("UNWRAP", "Unwrap", "Make molecules whole across periodic boundaries each frame"),
        ],
        default="NONE",
        update=_update_pbc,
    )
    pbc_compound: EnumProperty(
        name="Compound",
        description="Molecular grouping kept intact during wrap/unwrap",
        items=[
            ("fragments", "Fragments", "Keep bonded molecules intact"),
            ("residues", "Residues", "Keep residues intact"),
            ("atoms", "Atoms", "Wrap individual beads"),
        ],
        default="fragments",
        update=_update_pbc,
    )

    # --- Isosurface (Marching Cubes) ---
    iso_selection: StringProperty(
        name="Selection",
        description="MDAnalysis selection string for the isosurface",
        default="not resname W",
    )
    iso_name: StringProperty(
        name="Object Name",
        default="MartiniIsosurface",
    )
    iso_voxel_size: FloatProperty(
        name="Voxel Size (A)",
        description="Grid spacing in Angstroms (smaller = finer mesh)",
        default=1.5,
        min=0.25,
        soft_max=5.0,
    )
    iso_probe_radius: FloatProperty(
        name="Probe Radius (A)",
        description="Extra radius added to Martini sphere sizes (0 = exact bead surface)",
        default=0.0,
        min=0.0,
        soft_max=5.0,
    )
    iso_smooth_sigma: FloatProperty(
        name="Smoothing",
        description="Optional Gaussian smoothing sigma (in voxels) before marching cubes",
        default=0.0,
        min=0.0,
        soft_max=3.0,
    )
    iso_update_per_frame: BoolProperty(
        name="Update Per Frame",
        description="Recompute marching cubes isosurfaces on every frame change",
        default=False,
    )

    # --- Trajectory & Render ---
    traj_step: IntProperty(name="Trajectory Step", min=1, default=1, update=_update_step)
    cycles_samples: IntProperty(name="Samples", min=8, max=4096, default=128)
    output_path: StringProperty(name="Output", subtype="FILE_PATH", default="//martini_render.png")


class MARTINI_OT_AddSelection(bpy.types.Operator):
    bl_idname = "martini.add_selection"
    bl_label = "Add Selection"

    def execute(self, context):
        s = context.scene.martini_settings
        item = s.selections.add()
        item.name = f"Selection {len(s.selections)}"
        s.active_index = len(s.selections) - 1
        apply_selection_layers(context.scene)
        return {"FINISHED"}


class MARTINI_OT_RemoveSelection(bpy.types.Operator):
    bl_idname = "martini.remove_selection"
    bl_label = "Remove Selection"

    def execute(self, context):
        s = context.scene.martini_settings
        if s.selections:
            was_centered = s.selections[s.active_index].center
            s.selections.remove(s.active_index)
            s.active_index = max(0, s.active_index - 1)
            apply_selection_layers(context.scene)
            if was_centered:
                update_frame_coordinates(context.scene, force_isosurfaces=True)
        return {"FINISHED"}


class MARTINI_OT_ApplyMaterial(bpy.types.Operator):
    bl_idname = "martini.apply_material"
    bl_label = "Apply Material Preset"

    def execute(self, context):
        preset = context.scene.martini_settings.material_preset
        create_martini_material("Martini_Default", preset=preset)
        return {"FINISHED"}


class MARTINI_OT_CreateIsosurface(bpy.types.Operator):
    bl_idname = "martini.create_isosurface"
    bl_label = "Create Isosurface"
    bl_description = "Generate a Marching Cubes isosurface on Martini sphere surfaces"
    bl_options = {"REGISTER", "UNDO"}

    selection_override: StringProperty(default="")
    name_override: StringProperty(default="")

    def execute(self, context):
        s = context.scene.martini_settings
        selection = self.selection_override.strip() or s.iso_selection
        name = self.name_override.strip() or s.iso_name

        try:
            obj = create_or_update_isosurface(
                scene=context.scene,
                selection=selection,
                name=name,
                voxel_size=s.iso_voxel_size,
                probe_radius=s.iso_probe_radius,
                smooth_sigma=s.iso_smooth_sigma,
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        self.report({"INFO"}, f"Created '{obj.name}' ({len(obj.data.polygons)} faces).")
        return {"FINISHED"}


class MARTINI_OT_FrameCamera(bpy.types.Operator):
    bl_idname = "martini.frame_camera"
    bl_label = "Auto-Frame System"

    def execute(self, context):
        obj = bpy.data.objects.get(SESSION["object_name"])
        if obj and context.scene.camera:
            frame_object(context.scene.camera, obj)
        return {"FINISHED"}


class MARTINI_OT_Render(bpy.types.Operator):
    bl_idname = "martini.render"
    bl_label = "Render with Cycles"
    animation: BoolProperty(default=False)

    def execute(self, context):
        s = context.scene.martini_settings
        configure_cycles(context.scene, samples=s.cycles_samples, output_path=s.output_path)
        bpy.ops.render.render("INVOKE_DEFAULT", animation=self.animation, write_still=not self.animation)
        return {"FINISHED"}


class MARTINI_PT_MainPanel(bpy.types.Panel):
    bl_label = "MartiniBlend"
    bl_idname = "MARTINI_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MartiniBlend"

    def draw(self, context):
        layout = self.layout
        s = context.scene.martini_settings

        # --- Selections ---
        box = layout.box()
        box.label(text="MDAnalysis Selections")
        row = box.row()
        row.operator("martini.add_selection", icon="ADD")
        row.operator("martini.remove_selection", icon="REMOVE")

        for item in s.selections:
            sub = box.box()
            row = sub.row()
            row.prop(item, "enabled", text="")
            row.prop(item, "query", text="")
            sub.prop(item, "radius_scale")
            sub.prop(item, "show_bonds")
            sub.prop(item, "updating")
            sub.prop(item, "center")
            r2 = sub.row()
            r2.prop(item, "override_color")
            if item.override_color:
                r2.prop(item, "color", text="")
            iso_op = sub.operator("martini.create_isosurface", text="Isosurface From Selection", icon="META_BALL")
            iso_op.selection_override = item.query
            iso_op.name_override = f"Iso_{item.name}"

        # --- Render Mode, Radii, Materials, Camera & Lights ---
        box = layout.box()
        box.label(text="Appearance & Render Mode")
        box.prop(s, "render_mode", expand=True)
        if s.render_mode == "POINTS":
            box.prop(s, "points_radius_scale")
        box.prop(s, "force_field")

        row = box.row()
        row.prop(s, "material_preset", text="")
        row.operator("martini.apply_material", text="Apply")

        obj = bpy.data.objects.get(SESSION["object_name"])
        if s.render_mode == "SPHERES" and obj and "MartiniViz" in obj.modifiers:
            mod = obj.modifiers["MartiniViz"]
            bond_id = get_gn_socket_id(mod, "Bond Radius")
            if bond_id:
                box.prop(mod, f'["{bond_id}"]', text="Bond Radius")
            subdiv_id = get_gn_socket_id(mod, "Sphere Subdivisions")
            if subdiv_id:
                box.prop(mod, f'["{subdiv_id}"]', text="Sphere Subdivisions")

        box.operator("martini.frame_camera", icon="CAMERA_DATA")
        if context.scene.camera:
            box.prop(context.scene.camera.data, "lens", text="Focal Length (mm)")
        if "KeyLight" in bpy.data.objects:
            box.prop(bpy.data.objects["KeyLight"].data, "energy", text="Key Light Energy")

        # --- Slicing ---
        box = layout.box()
        box.label(text="Slicing", icon="MOD_BOOLEAN")
        box.prop(s, "slice_enabled")
        col = box.column(align=True)
        col.enabled = s.slice_enabled
        col.prop(s, "slice_plane")
        if s.slice_plane == "CUSTOM":
            col.prop(s, "slice_normal")
        col.prop(s, "slice_distance")
        col.prop(s, "slice_thickness")
        col.prop(s, "slice_invert")

        # --- Periodic Boundary Conditions ---
        box = layout.box()
        box.label(text="Periodic Boundaries (Per Frame)", icon="MESH_CUBE")
        box.prop(s, "pbc_mode", expand=True)
        if s.pbc_mode != "NONE":
            box.prop(s, "pbc_compound")

        # --- Isosurface (Marching Cubes) ---
        box = layout.box()
        box.label(text="Isosurface (Marching Cubes)", icon="META_BALL")
        box.prop(s, "iso_selection")
        box.prop(s, "iso_name")
        box.prop(s, "iso_voxel_size")
        box.prop(s, "iso_probe_radius")
        box.prop(s, "iso_smooth_sigma")
        box.prop(s, "iso_update_per_frame")
        op = box.operator("martini.create_isosurface", text="Create / Update Isosurface", icon="ADD")
        op.selection_override = ""
        op.name_override = ""

        # --- Trajectory & Cycles Render ---
        box = layout.box()
        box.label(text="Trajectory & Cycles Render")
        box.prop(s, "traj_step")
        box.prop(s, "cycles_samples")
        box.prop(context.scene.render, "resolution_x", text="Width")
        box.prop(context.scene.render, "resolution_y", text="Height")
        box.prop(s, "output_path")
        row = box.row()
        op1 = row.operator("martini.render", text="Render Frame", icon="RENDER_STILL")
        op1.animation = False
        op2 = row.operator("martini.render", text="Render Trajectory", icon="RENDER_ANIMATION")
        op2.animation = True


CLASSES = (
    MartiniSelectionItem,
    MartiniSettings,
    MARTINI_OT_AddSelection,
    MARTINI_OT_RemoveSelection,
    MARTINI_OT_ApplyMaterial,
    MARTINI_OT_CreateIsosurface,
    MARTINI_OT_FrameCamera,
    MARTINI_OT_Render,
    MARTINI_PT_MainPanel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.martini_settings = bpy.props.PointerProperty(type=MartiniSettings)


def unregister():
    if hasattr(bpy.types.Scene, "martini_settings"):
        del bpy.types.Scene.martini_settings
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)