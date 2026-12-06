# MartiniBlend :cocktail: :camera:

Interactive and scriptable visualization of **Martini coarse-grained (CG) molecular dynamics simulations** in Blender, powered by MDAnalysis and Cycles.

:bangbang: **WARNING:** This package was written primarily by Gemini Neon. Use with caution. Requires **Blender 4.5 LTS or 5.x** with the `blender` executable available on your `PATH` (or passed via `--blender` / `BLENDER_BIN`).

---

## Features

- **Direct MDAnalysis Integration:** Load GROMACS `.tpr`, `.gro`, `.pdb`, and trajectory files (`.xtc`, `.trr`, `.dcd`) directly into Blender without pre-converting meshes.
- **Martini-Aware Sizing & Coloring:** Automatic Martini 3 (`R`, `S`, `T`) and Martini 2 (`R`, `S`) bead radii, Martini chemical coloring, and bond topology extraction from `.tpr` or `.top`/`.itp` files (via `vermouth`).
- **Layered MDAnalysis Selections:** Create multiple live selection layers with independent visibility, color overrides, radius scaling, bond toggles, dynamic per-frame updates, and selection-based centering.
- **Spheres, Fast Points, and Isosurfaces:** Switch seamlessly between instanced spheres with bonds, fast native Blender points for large systems, and smooth union-of-spheres molecular surfaces.
- **Real-Time Slicing & Per-Frame PBC:** Interactive half-space or slab slicing across beads, bonds, and isosurfaces, plus non-destructive per-frame periodic boundary wrapping/unwrapping.
- **Studio Cycles Rendering:** Pre-configured 3-point Cycles lighting rig, camera auto-framing, material presets (`Matte`, `Glossy`, `Glass`), and headless still/animation rendering.

---

## Prerequisites & Installation

### Requirements
- **Python** `>= 3.11` (ideally matching Blender's embedded Python minor version when using `--python-use-system-env`)
- **Blender** `4.5 LTS` or `5.x`
- Python dependencies (installed automatically by `pip`): `MDAnalysis>=2.7`, `numpy>=1.26`, `vermouth>=0.10`, `scikit-image`, `scipy`

### Install from Source

```bash
git clone [https://github.com/schwinns/martiniblend.git](https://github.com/schwinns/martiniblend.git)
cd martiniblend
pip install .
```

---

## Examples

### Basic Command-Line Usage

#### Open a snapshot interactively
```bash
martiniblend system.tpr
```

#### MD trajectory
```bash
martiniblend system.tpr traj.xtc
```

#### Coordinate file + Martini topology
Since a coordinate file (e.g. `.gro`) lacks bead types and bonds, supply `--top` to parse bead sizes, colors, and connectivity.
```bash
martiniblend system.gro traj.xtc --top topol.top
```
#### Initial MDAnalysis selection & trajectory stride
By default, water beads (`not resname W`) are hidden. Change the initial selection with `--select` and the trajectory stride with `--step`.
```bash
martiniblend system.tpr traj.xtc --select "resname Me2Hx" --step 10
```

### Advanced Command-Line Usage

#### Center on selection with PBC wrapping
```bash
martiniblend system.tpr traj.xtc \
  --select "all" \
  --center "resid 1" \
  --pbc wrap \
  --pbc-compound fragments
```

#### Isosurface
```bash
martiniblend system.tpr --select "all" --isosurface "not resname W ION" --iso-voxel-size 1.2
```

#### Render without Blender GUI
```bash
# Single frame PNG
martiniblend system.tpr \
  --select "all" \
  --samples 256 \
  --output ./snapshot.png \
  --headless

# Trajectory animation to MP4 (H.264)
martiniblend system.tpr traj.xtc \
  --step 5 \
  --pbc wrap \
  --center "resid 1" \
  --samples 64 \
  --output ./trajectory.mp4 \
  --headless
```

---

## Blender UI Guide
When launched interactively, open the right-hand 3D Viewport sidebar (press `N`) and select the **MartiniBlend** tab.

### 1. MDAnalysis Selections
Build layered molecular representations using any valid MDAnalysis selection syntax:

* **Add / Remove Selection:** Stack multiple layers evaluated in order.
* **Visible (checkbox):** Toggle visibility of beads in the layer.
* **Size Scale:** Multiply Martini bead radii for atoms in this layer (`0.1`–`3.0`).
* **Show Bonds:** Toggle bond cylinders for beads in this layer.
* **Update Every Frame:** Re-evaluate dynamic distance/region queries on every trajectory frame.
* **Center on Selection:** Checkbox that centers the entire simulation at the Blender origin `(0, 0, 0)` around this selection's geometric center (recomputed every frame for trajectories). Selecting this option automatically unchecks it on other layers; unchecking it reverts to centering the whole simulation. When PBC Mode is set to Wrap, molecules are unwrapped and shifted so the centered selection stays intact in the middle of the periodic box.
* **Custom Color:** Override the default Martini chemical coloring with a custom RGBA swatch.
* **Isosurface From Selection:** Generate an isosurface for that layer's query.

### 2. Appearance & Render Mode

* **Render Mode** (`Spheres` / `Points`): Toggle between instanced icospheres + bond cylinders and fast native Blender point clouds (with **Point Size Scale** in Points mode, or **Bond Radius** and **Sphere Subdivisions** in Spheres mode).
* **Martini Radii** (`Martini 3` / `Martini 2`): Switch bead size tables live across Spheres, Points, and Isosurfaces.
* **Material Preset** (`Matte` / `Glossy` / `Glass`): Apply Cycles Principled BSDF presets reading per-bead colors.
* **Auto-Frame System, Focal Length (mm), & Key Light Energy:** Quickly re-frame the active camera on the system and adjust studio camera/lighting settings.

### 3. Slicing
Non-destructive slicing applied simultaneously to beads, bonds, and isosurfaces:

* **Enable Slice:** Toggle cross-sectional cutting on or off.
* **Plane** (`YZ`, `XZ`, `XY`, `Custom Normal`): Choose a cardinal slicing plane or enter a custom 3D normal vector.
* **Distance (Å):** Offset along the plane normal relative to the Blender origin `(0, 0, 0)`.
* **Slab Thickness (Å):** 0 performs a half-space cut; values `> 0` retain a slab of the specified thickness centered at **Distance**.
* **Invert Slice:** Flip the kept and discarded sides.

### 4. Periodic Boundaries (Per Frame)

* **PBC Mode** (`None` / `Wrap` / `Unwrap`): Non-destructively transform raw trajectory coordinates on each frame.
* **Compound** (`Fragments` / `Residues` / `Atoms`): Control which molecular units remain whole across box boundaries.

### 5. Isosurface (Marching Cubes)
Generate smooth union-of-spheres molecular surfaces colored by nearest Martini bead:

* **Selection & Object Name:** Target MDAnalysis query and resulting Blender mesh name.
* **Voxel Size (Å):** Marching Cubes grid resolution (smaller values produce finer meshes).
* **Probe Radius (Å):** Extra radius added to Martini bead spheres (`0` = exact bead surface).
* **Smoothing:** Optional Gaussian filter sigma (in voxels) applied to the signed distance field before surface extraction.
* **Update Per Frame:** Recompute all tracked MartiniBlend isosurfaces automatically during trajectory playback/rendering.

### 6. Trajectory & Cycles Render

* **Trajectory Step:** Interactively change frame stride and automatically update Blender's timeline length.
* **Samples, Width, Height, & Output:** Configure Cycles sample count, resolution, and destination path (`.png` or `.mp4`).
* **Render Frame / Render Trajectory:** Launch Cycles rendering directly from the panel.