# src/martiniblend/scene.py
import bpy
import mathutils


def setup_studio_scene(target_obj):
    """Clear default objects, build a 3-point Cycles studio lighting rig, and frame the system."""
    bpy.ops.object.select_all(action="DESELECT")
    for name in ("Cube", "Light"):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    # World background (subtle neutral ambient light)
    world = bpy.context.scene.world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.04, 0.045, 0.055, 1.0)
        bg.inputs["Strength"].default_value = 0.4

    # 3-point area lights (Key, Fill, Rim)
    bbox = [target_obj.matrix_world @ mathutils.Vector(c) for c in target_obj.bound_box]
    center = sum(bbox, mathutils.Vector()) / 8.0
    radius = max((v - center).length for v in bbox) or 1.0

    _add_area_light("KeyLight", center + mathutils.Vector((2.0, -2.0, 2.5)) * radius, center, energy=150 * radius**2, size=radius)
    _add_area_light("FillLight", center + mathutils.Vector((-2.5, -1.5, 1.0)) * radius, center, energy=60 * radius**2, size=radius * 1.5)
    _add_area_light("RimLight", center + mathutils.Vector((0.0, 2.5, 2.0)) * radius, center, energy=90 * radius**2, size=radius)

    cam = bpy.context.scene.camera or _create_camera()
    frame_object(cam, target_obj)


def _create_camera():
    cam_data = bpy.data.cameras.new("MartiniCamera")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("MartiniCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def frame_object(cam_obj, target_obj, distance_factor: float = 2.6):
    bbox = [target_obj.matrix_world @ mathutils.Vector(c) for c in target_obj.bound_box]
    center = sum(bbox, mathutils.Vector()) / 8.0
    radius = max((v - center).length for v in bbox) or 1.0

    cam_obj.location = center + mathutils.Vector((0.0, -radius * distance_factor, radius * 0.4))
    direction = center - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.clip_start = max(0.001, radius * 0.01)
    cam_obj.data.clip_end = max(100.0, radius * 50.0)


def _add_area_light(name, location, target, energy, size):
    data = bpy.data.lights.new(name=name, type="AREA")
    data.energy = energy
    data.size = size
    obj = bpy.data.objects.new(name=name, object_data=data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (target - location).to_track_quat("-Z", "Y").to_euler()
    return obj


def configure_cycles(scene, samples: int = 128, res_x: int = 1920, res_y: int = 1080, output_path: str = "//render.png", use_gpu: bool = True):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.device = "GPU" if use_gpu else "CPU"
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.filepath = output_path

    if output_path.lower().endswith(".mp4"):
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
    else:
        scene.render.image_settings.file_format = "PNG"