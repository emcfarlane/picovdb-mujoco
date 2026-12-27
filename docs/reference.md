# Reference

This page lists the settings, the Python functions, and the limits of the plugin. The [README](../README.md) says what the plugin is for and when not to use it.

## The `.pvdb` file as a model asset

```xml
<model name="bowl" content_type="model/pvdb" file="bowl.pvdb?voxel=0.005&amp;density=700"/>
```

- `voxel` is the width of a voxel in metres. It has no default, because a `.pvdb` file has no unit.
- `density` is in kg/m³. The default is 1000, as for a geom. The mass, the centre of mass, and the inertia come from the voxels.
- `content_type` is required. Without it MuJoCo reports "could not find decoder".
- `file` is relative to the file of the model. It must be a file on the disk. MuJoCo's virtual files (`assets=` in Python) don't work.

The asset has one body, `shape`. Attach it with `<attach model="bowl" body="shape" prefix="bowl_"/>`.

- The shape keeps the axes of the file, and in MuJoCo z is up. If y is up in your file, turn the body with `quat="0.7071 0.7071 0 0"`.
- Each `<attach>` adds a mesh of 20 to 40 MB to the model. In Python, `add` uses one mesh for all copies.
- The shape has MuJoCo's default friction, contact settings, and colour. The `<default>` of your model doesn't apply to it. To change these values, use Python or write the model by hand.

## Python functions

```python
import mujoco, picovdb_mujoco

spec = mujoco.MjSpec()
body = spec.worldbody.add_body(pos=[0, 0, 0.5])
body.add_freejoint()
geom = picovdb_mujoco.add(spec, body, "bowl.pvdb", voxel=0.005, density=700)
```

- `add(spec, body, file, voxel, density=1000)` adds the shape to a body, sets the mass of the body, and returns the geom. It refuses a body that already has a geom or a mass. MuJoCo ignores the mass of geoms that you add to this body later. Give each of them its own child body without joints.
- `mass(file, voxel, density=1000)` returns the mass in kg, its centre in metres, and the 3 x 3 inertia about that centre.
- `mjcf(file, voxel, density=1000)` returns a model as text, with the shape in a body named `shape`.

`MjSpec.to_xml()` writes the full path of the file.

## Models by hand

This command prints a model with all settings, to copy from:

```sh
python -m picovdb_mujoco bowl.pvdb --voxel 0.005 --density 700
```

The model has an instance of the plugin `picovdb.sdf`, a mesh, and a body with an `<inertial>` and a geom. The instance has these settings:

- `file` is relative to the working directory, not to the model. A full path is safer.
- `voxel` is the width of a voxel in metres.
- `x`, `y`, and `z` are the point of the file, in metres, that becomes the origin of the geom. Use the centre of mass, and give the geom the same `pos`. If the origin is under the foot of the shape, the shape sinks about a centimetre into a plane and shakes. The plugin warns about this fault.

The geom and the body have rules of their own:

- The geom needs `type="sdf"` and its own `<plugin>`. With `type="mesh"` it is a convex hull. Without the `<plugin>`, MuJoCo stops at the first contact with "Octree not found".
- A body that moves needs the `<inertial>`, because MuJoCo 4.2.0 computes a wrong centre of mass and a wrong inertia for every SDF plugin. Don't set `<compiler inertiafromgeom="true"/>`, which ignores the `<inertial>`.

A C program loads the library with `mj_loadPluginLibrary` and a full path. This command prints the path:

```sh
python -c "import picovdb_mujoco.library as l; print(l.PATH)"
```

## Files that change

A compiled model keeps the mesh that MuJoCo made from the file. It doesn't keep the file. If the file changes, the next `MjData` has the old mesh and the new distances. The plugin warns about most changes, but it can miss small ones.

After a change, make the model again:

- If the XML names the file as a `<model>` asset, read the XML again.
- If you use `add`, build a new `MjSpec`. An old `MjSpec` keeps the mass and the inertia of the old file, and nothing warns about them.
- If you wrote the model by hand, or with `to_xml()`, print it again with `python -m picovdb_mujoco`. Its XML has the mass and the inertia as numbers.

## Files in memory

The plugin keeps a file in memory after the last `MjData` that uses it is gone. When unused files take more than 64 MB together, the plugin closes the ones that were used least recently. It checks when you compile a model, create an `MjData`, or read another file with `mass` or `mjcf`. For files of an `MjSpec` that is never compiled, the limit is 1 GB.

When a model needs a closed file, the plugin reads the file again. The read can take a second. If models with large files take turns, keep an `MjData` of each model.

## Limits of MuJoCo 4.2.0

Most of these faults are in MuJoCo, and this plugin doesn't work around them.

- **`<replicate>` around a shape crashes**, also around an `<attach>`. In a model by hand it works if the geom has the settings itself. Write `<plugin plugin="picovdb.sdf">` with the `<config>` lines in it, not `<plugin instance="shape"/>`. In Python, call `add` for each copy.
- **An `MjData` that was pickled and loaded again crashes.** `multiprocessing` pickles what it sends. Send the `MjModel` and the state from `mj_getState`.
- **Height fields and ropes don't touch a shape.** MuJoCo warns when a shape falls through a height field, but not when a rope falls through a shape. Cloth sinks in by 1 to 2.5 cm.
- **A plane touches only the convex hull of a shape**, at 4 points at most.
- **Rays are unreliable**, from `mj_ray` and rangefinders. Of the rays at a ball with a radius of 40 voxels, 22% reported the far side and 7% missed. With `--width 12` the numbers were 3% and 8%.
- **Small, fast things can pass through.** A ball of 4 mm at 1 m/s went through a slab of 10 mm with a timestep of 1 ms. It also went through MuJoCo's own box.
- **Things without friction slow down.** A box lost more than half of its speed on a flat shape, because MuJoCo takes some contact normals from inside the box.
- **Balls creep on flat ground**, most of all on ground thinner than 2 voxels. The directions from the voxels are slightly off. Rolling friction stops them: `condim="6" friction="1 0.005 0.001"`.

## Files that work well

This command makes a file from an STL:

```sh
picovdb mesh --voxel 2 --width 12 --type u16 in.stl out.pvdb
```

- `--voxel` is in the units of the STL. For an STL in millimetres, `--voxel 2` goes with `voxel=0.002` in the model.
- `--width 12` stores distances up to 12 voxels from the surface, instead of 3. A step is then 15 to 30% shorter, and fewer rays go wrong. The voxels take 2.7 times the memory.
- `--type u16` stores each distance in 16 bits. The default, `f32`, takes 32 bits.
- Make walls at least 2 voxels thick, or better 3.
- MuJoCo samples a shape at about 100 points along each side. It can miss parts that are thinner than a hundredth of the shape.
- The voxels round sharp edges by up to about one voxel.
- Small things come out too heavy. The inertia of a ball is 5% too large at 10 voxels across, 11% at 7, and 33% at 4. A wall of 1.4 voxels is 1 to 3% too heavy. A wall of 0.6 voxels is 3 to 35% too heavy, or missing.
