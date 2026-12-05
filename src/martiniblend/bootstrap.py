# src/martiniblend/bootstrap.py
import argparse
import sys
import bpy
from martiniblend.engine import apply_selection_layers, load_system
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
    args = parser.parse_args(argv)

    register()
    obj = load_system(args.topology, args.trajectory, args.top_itp, step=args.step)
    setup_studio_scene(obj)

    scene = bpy.context.scene
    s = scene.martini_settings
    s.traj_step = args.step
    s.cycles_samples = args.samples
    s.output_path = args.output

    # Populate initial interactive selection
    layer = s.selections.add()
    layer.name = "Initial"
    layer.query = args.select
    apply_selection_layers(scene)

    configure_cycles(scene, samples=args.samples, output_path=args.output)

    if args.headless:
        is_anim = args.trajectory is not None and scene.frame_end > 1
        bpy.ops.render.render(animation=is_anim, write_still=not is_anim)


if __name__ == "__main__":
    main()