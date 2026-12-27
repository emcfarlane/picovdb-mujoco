"""A .pvdb file as the shape of a thing in MuJoCo. To import this is enough to load the plugin.

`file` is the path of a .pvdb file with one solid. `voxel` is how many metres a voxel is wide, as a .pvdb file has no
unit. `density` is in kg/m^3."""
import ctypes, os
import mujoco, numpy as np
from . import library

__all__ = ['add', 'mass', 'mjcf']

library.load()
_library = ctypes.CDLL(library.PATH)
_library.picovdb_mass.argtypes = [ctypes.c_char_p, ctypes.c_double, ctypes.c_double, ctypes.c_bool, np.ctypeslib.ndpointer(float, shape=10)]
_library.picovdb_model.argtypes = [ctypes.c_char_p, ctypes.c_double, ctypes.c_double, ctypes.c_bool, ctypes.c_char_p, ctypes.c_size_t]
_library.picovdb_mass.restype = _library.picovdb_model.restype = ctypes.c_char_p

def _call(function, file, voxel, density, compiles, *out):
    """`compiles`: a model with the file will be compiled, so that more files stay open for that."""
    wrong = function(os.fsencode(file), voxel, density, compiles, *out)
    if wrong: raise ValueError(f"can't use {os.fspath(file)!r}: {wrong.decode()}")

def _mass(file, voxel, density, compiles):
    out = np.empty(10)
    _call(_library.picovdb_mass, file, voxel, density, compiles, out)
    kg, x, y, z, xx, yy, zz, xy, xz, yz = out
    return float(kg), np.array([x, y, z]), np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])

def mass(file, voxel, density=1000):
    """The mass in kg, its centre in metres, and the 3 x 3 inertia about that centre in kg m^2, in the axes of the file."""
    return _mass(file, voxel, density, False)

def mjcf(file, voxel, density=1000):
    """A model as text, with the file in a body named "shape", and its mass."""
    text = ctypes.create_string_buffer(1 << 14)
    _call(_library.picovdb_model, file, voxel, density, False, text, len(text))
    return text.value.decode()

def add(spec, body, file, voxel, density=1000):
    """Adds the file to a body of an MjSpec, with its mass, and returns the geom.

    To place the shape, move the body: the mass doesn't follow the geom. The mass of the body is then fixed, and MuJoCo
    doesn't count that of geoms you add later. So give each other geom that moves with it a child body without joints."""
    kg, center, inertia = _mass(file, voxel, density, True)
    path = os.fsdecode(os.path.realpath(file))
    try: path.encode()
    except UnicodeEncodeError: raise ValueError(f"can't add {path!r}: MuJoCo takes only names in UTF-8") from None
    if body != spec.worldbody:
        if body.geoms or body.mass or body.explicitinertial:
            raise ValueError(f"can't add {os.fspath(file)!r}: the body has a geom or a mass already, which would no longer count. Add it to a child body without joints, from body.add_body()")
        if body.compiler.inertiafromgeom == mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_TRUE:
            raise ValueError(f"can't add {os.fspath(file)!r}: the model says inertiafromgeom=\"true\", so MuJoCo would take a wrong mass from the geom in place of the right one. Set body.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_AUTO. Then the mass of a body comes from its geoms only if it has no other")
        body.mass, body.ipos, body.explicitinertial = kg, center, True
        body.fullinertia = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    # The origin of the geom is its centre of mass. plugin.c says why. The model's defaults decide on friction, colour and
    # the like. But the mass wouldn't follow a place or a turn from there, and MuJoCo refuses fromto and shellinertia here.
    numbers = dict(zip(('voxel', 'x', 'y', 'z'), (voxel, *center)))
    mesh = _mesh(spec, {'file': path, **{key: repr(float(x)) for key, x in numbers.items()}})
    geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_SDF, meshname=mesh.name, pos=center, quat=[1, 0, 0, 0], fromto=[np.nan] * 6, typeinertia=mujoco.mjtGeomInertia.mjINERTIA_VOLUME)
    geom.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    geom.plugin.active, geom.plugin.name = True, mesh.plugin.name
    return geom

def _mesh(spec, config):
    """The mesh of these settings, which is made if there is none: each takes 20 to 40 MB in the model."""
    for mesh in spec.meshes:
        instance = spec.plugin(mesh.plugin.name) if mesh.plugin.name else None
        if instance and instance.plugin_name == 'picovdb.sdf' and dict(instance.config) == config: return mesh
    names = {x.name for x in (*spec.meshes, *spec.plugins)}
    stem, n = os.path.splitext(os.path.basename(config['file']))[0], 1
    name = stem
    while name in names: name = f'{stem}_{(n := n + 1)}'
    spec.activate_plugin('picovdb.sdf')
    spec.add_plugin(name=name, plugin_name='picovdb.sdf', active=True).config = config
    mesh = spec.add_mesh(name=name, scale=[1, 1, 1])  # many models have another default, and MuJoCo refuses it here
    mesh.plugin.active, mesh.plugin.name = True, name
    return mesh
