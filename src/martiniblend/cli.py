# src/martiniblend/cli.py
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Visualize Martini CG simulations in Blender.")
    parser.add_argument("topology", help="Topology/structure file (.tpr, .gro, .pdb)")
    parser.add_argument("trajectory", nargs="?", default=None, help="Optional trajectory (.xtc, .trr, .dcd)")
    parser.add_argument("--top", dest="top_itp", default=None, help="Optional GROMACS .top file for Martini bead types/bonds")
    parser.add_argument("--select", default="not resname W", help="Initial MDAnalysis selection string")
    parser.add_argument("--center", default=None, help="Optional MDAnalysis selection to center at the Blender origin")
    parser.add_argument("--step", type=int, default=1, help="Trajectory frame stride")
    parser.add_argument("--render-mode", choices=["spheres", "points"], default="spheres", help="Initial geometry representation")
    parser.add_argument("--force-field", choices=["martini3", "martini2"], default="martini3", help="Martini bead radius table")
    parser.add_argument("--pbc", choices=["none", "wrap", "unwrap"], default="none", help="Per-frame periodic boundary handling")
    parser.add_argument("--pbc-compound", choices=["fragments", "residues", "atoms"], default="fragments", help="Molecular grouping for PBC wrap/unwrap")
    parser.add_argument("--isosurface", default=None, help="Optional MDAnalysis selection for an initial Marching Cubes isosurface")
    parser.add_argument("--iso-voxel-size", type=float, default=1.5, help="Voxel size in Angstroms for the initial isosurface")
    parser.add_argument("--samples", type=int, default=128, help="Cycles render samples")
    parser.add_argument("--output", default="./martini_render.png", help="Render output path (.png or .mp4)")
    parser.add_argument("--headless", action="store_true", help="Render immediately without opening GUI")
    parser.add_argument("--blender", default=os.environ.get("BLENDER_BIN", "blender"), help="Path to Blender executable")
    args = parser.parse_args()

    blender_bin = shutil.which(args.blender) or args.blender
    bootstrap = Path(__file__).parent / "bootstrap.py"

    # Pass active virtual environment site-packages so Blender can import MDAnalysis & martiniblend
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(sys.path)

    cmd = [blender_bin]
    if args.headless:
        cmd.append("--background")
    cmd += [
        "--python-use-system-env",
        "--python", str(bootstrap),
        "--",
        "--topology", str(Path(args.topology).resolve()),
        "--select", args.select,
        "--step", str(args.step),
        "--render-mode", args.render_mode,
        "--force-field", args.force_field,
        "--pbc", args.pbc,
        "--pbc-compound", args.pbc_compound,
        "--iso-voxel-size", str(args.iso_voxel_size),
        "--samples", str(args.samples),
        "--output", str(Path(args.output).resolve()),
    ]
    if args.trajectory:
        cmd += ["--trajectory", str(Path(args.trajectory).resolve())]
    if args.top_itp:
        cmd += ["--top", str(Path(args.top_itp).resolve())]
    if args.center:
        cmd += ["--center", args.center]
    if args.isosurface:
        cmd += ["--isosurface", args.isosurface]
    if args.headless:
        cmd.append("--headless")

    subprocess.run(cmd, env=env, check=True)