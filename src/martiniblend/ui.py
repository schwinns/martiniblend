# src/martiniblend/ui.py
import bpy
from bpy.props import (
    BoolProperty, CollectionProperty, EnumProperty,
    FloatProperty, FloatVectorProperty, IntProperty, StringProperty,
)
from .engine import SESSION, apply_selection_layers, create_martini_material
from .scene import configure_cycles, frame_object


def _update_layers(self, context):
    apply_selection_layers(context.scene)


def _update_step(self, context):
    u = SESSION.get("universe")
    if u is not None:
        step = max(1, self.traj_step)
        context.scene.frame_end = max(1, (len(u.trajectory) + step - 1) // step)


class MartiniSelectionItem(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", default="Selection")
    query: StringProperty(name="MDAnalysis Query", default="not resname W", update=_update_layers)
    enabled: BoolProperty(name="Visible", default=True, update=_update_layers)
    updating: BoolProperty(name="Update Every Frame", default=False)
    override_color: BoolProperty(name="Custom Color", default=False, update=_update_layers)
    color: FloatVectorProperty(name="Color", subtype="COLOR", size=4, min=0.0, max=1.0, default=(0.2, 0.7, 0.9, 1.0), update=_update_layers)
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
            s.selections.remove(s.active_index)
            s.active_index = max(0, s.active_index - 1)
            apply_selection_layers(context.scene)
        return {"FINISHED"}


class MARTINI_OT_ApplyMaterial(bpy.types.Operator):
    bl_idname = "martini.apply_material"
    bl_label = "Apply Material Preset"

    def execute(self, context):
        preset = context.scene.martini_settings.material_preset
        create_martini_material("Martini_Default", preset=preset)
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

        for i, item in enumerate(s.selections):
            sub = box.box()
            row = sub.row()
            row.prop(item, "enabled", text="")
            row.prop(item, "query", text="")
            sub.prop(item, "radius_scale")
            sub.prop(item, "show_bonds")
            sub.prop(item, "updating")
            r2 = sub.row()
            r2.prop(item, "override_color")
            if item.override_color:
                r2.prop(item, "color", text="")

        # --- Materials, Bonds, Camera & Lights ---
        box = layout.box()
        box.label(text="Appearance & Scene")
        row = box.row()
        row.prop(s, "material_preset", text="")
        row.operator("martini.apply_material", text="Apply")

        obj = bpy.data.objects.get(SESSION["object_name"])
        if obj and "MartiniViz" in obj.modifiers:
            box.prop(obj.modifiers["MartiniViz"], '["Socket_1"]', text="Bond Radius")

        box.operator("martini.frame_camera", icon="CAMERA_DATA")
        if context.scene.camera:
            box.prop(context.scene.camera.data, "lens", text="Focal Length (mm)")
        if "KeyLight" in bpy.data.objects:
            box.prop(bpy.data.objects["KeyLight"].data, "energy", text="Key Light Energy")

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
    MartiniSelectionItem, MartiniSettings,
    MARTINI_OT_AddSelection, MARTINI_OT_RemoveSelection,
    MARTINI_OT_ApplyMaterial, MARTINI_OT_FrameCamera,
    MARTINI_OT_Render, MARTINI_PT_MainPanel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.martini_settings = bpy.props.PointerProperty(type=MartiniSettings)