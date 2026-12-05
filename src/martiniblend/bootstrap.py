# src/martiniblend/bootstrap.py
import argparse
import sys
import bpy
from martiniblend.engine import SESSION, apply_selection_layers, load_system
from martiniblend.isosurface import create_or_update_isosurface
from martiniblend.pbc import apply_pbc_to_current_frame
from martiniblend.render_modes import detect_coordinate_transform, sync_render_and_slice
from martiniblend.scene import configure_cycles, setup_studio_scene
from martiniblend.ui import register


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology", required=True)
    parser.add_argument("--trajectory", default=None)
    parser.add_argument("--top", dest="top_itp", default=None)
    parser.add_argument("--select", default="not resname W")
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--output", default="//martini_render.png")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--render-mode", choices=["spheres", "points"], default="spheres")
    parser.add_argument("--pbc", choices=["none", "wrap", "unwrap"], default="none")
    parser.add_argument("--pbc-compound", choices=["fragments", "residues", "atoms"], default="fragments")
    parser.add_argument("--force-field", choices=["martini3", "martini2"], default="martini3")
    parser.add_argument("--isosurface", default=None, help="Optional MDAnalysis selection for initial isosurface")
    parser.add_argument("--iso-voxel-size", type=float, default=1.5)
    args = parser.parse_args(argv)

    register()
    obj = load_system(args.topology, args.trajectory, args.top_itp, step=args.step)
    setup_studio_scene(obj)

    # Record the coordinate scale & origin offset used by load_system()
    detect_coordinate_transform(obj, SESSION.get("universe"))

    scene = bpy.context.scene
    s = scene.martini_settings
    s.traj_step = args.step
    s.cycles_samples = args.samples
    s.output_path = args.output
    s.force_field = args.force_field
    s.render_mode = args.render_mode.upper()
    s.pbc_mode = args.pbc.upper()
    s.pbc_compound = args.pbc_compound
    s.iso_selection = args.select
    s.iso_voxel_size = args.iso_voxel_size

    # Populate initial interactive selection
    layer = s.selections.add()
    layer.name = "Initial"
    layer.query = args.select
    apply_selection_layers(scene)

    # Apply initial PBC mode and attach slice / points modifiers
    apply_pbc_to_current_frame(scene)
    sync_render_and_slice(scene)

    if args.isosurface:
        create_or_update_isosurface(
            scene=scene,
            selection=args.isosurface,
            name="MartiniIsosurface",
            voxel_size=args.iso_voxel_size,
            force_field=args.force_field,
        )

    configure_cycles(scene, samples=args.samples, output_path=args.output)

    if args.headless:
        is_anim = args.trajectory is not None and scene.frame_end > 1
        bpy.ops.render.render(animation=is_anim, write_still=not is_anim)


if __name__ == "__main__":
    main()