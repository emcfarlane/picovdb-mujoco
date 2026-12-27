# What the tests share: settings, shapes made from formulas, models with a field in them, and the lines
# that say pass or fail. The settings come from the environment, see run.py.
import atexit, ctypes, glob, os, shutil, subprocess, sys, tempfile
import mujoco, numpy as np, picovdb_mujoco, trimesh
from skimage.measure import marching_cubes

NAME = 'picovdb.sdf'
if not os.environ.get('WORK'):
    folder = tempfile.TemporaryDirectory(prefix='pvdb-tests-')
    atexit.register(folder.cleanup)
    os.environ['WORK'] = folder.name
os.makedirs(os.environ['WORK'], exist_ok=True)
# Processes started by a test get the same settings. MuJoCo writes MUJOCO_LOG.TXT into the current folder, so go to WORK.
os.environ['WORK'] = WORK = os.path.abspath(os.environ['WORK'])
os.environ['PICOVDB'] = os.path.abspath(shutil.which(os.environ.get('PICOVDB', 'picovdb')) or sys.exit('PICOVDB: no such command'))
os.chdir(WORK)


# --- Pass and fail ---
counts = {'pass': 0, 'FAIL': 0}

def check(name, ok, detail=''):
    word = 'pass' if ok else 'FAIL'
    counts[word] += 1
    print(f'{word}  {name}: {detail}', flush=True)

def refused(name, words, call):
    """The call must fail, with a message that has these words."""
    try: call()
    except ValueError as e: said = ' '.join(str(e).split())
    else: said = None
    check(f'{name} is refused', said and all(w in said for w in words), 'made without a word' if said is None else f'says "{said}"' if all(w in said for w in words) else f'the message has not all of {words}: "{said}"')

def note(name, detail):
    """Neither a pass nor a failure: a number to keep, or a test that could not run."""
    print(f'note  {name}: {detail}', flush=True)

def finish():
    print(f'{counts["pass"]} passed, {counts["FAIL"]} failed', flush=True)
    sys.exit(1 if counts['FAIL'] or not counts['pass'] else 0)


# --- Shapes: functions of x, y, z that give the distance, negative inside. All in voxels ---
def box(half, center=(0, 0, 0)):
    def f(x, y, z):
        q = [np.abs(v - c) - h for v, c, h in zip((x, y, z), center, half)]
        return np.sqrt(sum(np.maximum(v, 0) ** 2 for v in q)) + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0)
    return f

def ball(r, c=(0, 0, 0)): return lambda x, y, z: np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) - r
def torus(R, r): return lambda x, y, z: np.sqrt((np.sqrt(x * x + y * y) - R) ** 2 + z * z) - r
def without(a, b): return lambda x, y, z: np.maximum(a(x, y, z), -b(x, y, z))
def both(a, b): return lambda x, y, z: np.minimum(a(x, y, z), b(x, y, z))

def turned(f, R, center=(0, 0, 0)):
    """The shape f, turned by the matrix R and then moved to the center."""
    def g(x, y, z):
        p = [v - c for v, c in zip((x, y, z), center)]
        return f(*(sum(R[i, j] * p[i] for i in range(3)) for j in range(3)))
    return g

def triangles(f, low, high, step=0.41):
    """The surface of the shape as a mesh. Low and high are its corners. The step between samples of the formula is in
    voxels. It doesn't divide 1, so that the triangles favour no voxel."""
    axes = [np.arange(a - 1.7, b + 2, step, dtype=np.float32) for a, b in zip(low, high)]
    values = np.broadcast_to(f(*np.meshgrid(*axes, indexing='ij', sparse=True)), [len(a) for a in axes]).astype(np.float32)
    points, faces, _, _ = marching_cubes(values, 0, spacing=(step,) * 3)
    mesh = trimesh.Trimesh(points + [a[0] for a in axes], faces, process=True)
    if mesh.volume < 0: mesh.invert()
    return mesh

def field(name, f, low, high, step=0.41, width=3):
    """Writes the shape as WORK/name.pvdb, unless it is there, and returns the path. The width is that of the band with exact
    distances, in voxels on each side of the surface."""
    path = f'{WORK}/{name}.pvdb'
    if os.path.exists(path): return path
    mesh = triangles(f, low, high, step)
    part = f'{WORK}/{name}.{os.getpid()}'  # other tests may make the same shape at the same time
    mesh.export(f'{part}.stl')
    subprocess.run([os.environ['PICOVDB'], 'mesh', '--voxel', '1', '--width', str(width), f'{part}.stl', f'{part}.pvdb'], check=True, capture_output=True)
    os.remove(f'{part}.stl')
    os.replace(f'{part}.pvdb', path)
    return path

# A box of 60 x 60 x 30 cm in voxels of 5 mm, with a hollow: part of a ball of 30 cm around (0, 0, 40 cm).
BOWL = without(box((60, 60, 30), (0, 0, 30)), ball(60, (0, 0, 80))), (-60, -60, 0), (60, 60, 60)
def bowl(): return field('bowl', *BOWL)

# Uneven ground, 1 x 1 m in voxels of 5 mm: bumps, a hollow and waves, with edges that rise so that nothing rolls away.
def height(x, y):
    h = 14 * (x / 100) ** 4 + 14 * (y / 100) ** 4 + 1.5 * np.sin(x / 6) * np.sin(y / 7)
    for u, v, high, wide in ((-35, 22, 14, 14), (30, 36, 10, 9), (12, -42, 15, 12), (52, -18, 8, 8), (-22, -30, -17, 16)):
        h = h + high * np.exp(-((x - u) ** 2 + (y - v) ** 2) / (2 * wide ** 2))
    return h

def ground(x, y, z): return np.maximum(np.maximum(z - height(x, y), -30 - z), np.maximum(np.abs(x), np.abs(y)) - 100)
GROUND = ground, (-100, -100, -30), (100, 100, 40), 0.83
def landscape(): return field('landscape', *GROUND)

def above_landscape(p):
    """The distance of points to that ground, all in voxels. To first order, so it is right close to the ground."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    slope = np.hypot(height(x + .01, y) - height(x - .01, y), height(x, y + .01) - height(x, y - .01)) / .02
    return (z - height(x, y)) / np.sqrt(1 + slope ** 2)


# --- Models ---
# Rolling friction, so that balls stop. Contacts that are stiffer than usual, so that the gap is that of the field.
RUB = '<default><geom condim="6" friction="1 .01 .01" solref=".005 1"/></default>'

def model(fields, bodies, assets='', option='', extra=''):
    """fields: name -> (file, metres per voxel). A geom takes the shape with SDF(name)."""
    instances = ''.join(f'<instance name="{n}"><config key="file" value="{file}"/><config key="voxel" value="{voxel}"/></instance>' for n, (file, voxel) in fields.items())
    meshes = ''.join(f'<mesh name="{n}"><plugin instance="{n}"/></mesh>' for n in fields)
    return mujoco.MjModel.from_xml_string(f'<mujoco><option {option}/><size memory="100M"/><extension><plugin plugin="{NAME}">{instances}</plugin></extension>'
        f'<asset>{meshes}{assets}</asset><worldbody>{bodies}</worldbody>{extra}</mujoco>')

def SDF(name, more=''): return f'<geom type="sdf" mesh="{name}" {more}><plugin instance="{name}"/></geom>'
def inertial(mesh, density):
    """MuJoCo 4.2.0 puts the mass of a moving SDF in the wrong place, so each needs this line."""
    mesh.density = density
    return inertial_line(mesh.mass, mesh.center_mass, mesh.moment_inertia)
def inertial_line(mass, center, I):
    return f'<inertial mass="{mass:.9g}" pos="{numbers(center)}" fullinertia="{numbers([I[0][0], I[1][1], I[2][2], I[0][1], I[0][2], I[1][2]])}"/>'
def numbers(v): return ' '.join(f'{x:.9g}' for x in np.ravel(v))
def quat(R): q = np.empty(4); mujoco.mju_mat2Quat(q, np.ravel(R).astype(float)); return q
def turn(axis, degrees): return trimesh.transformations.rotation_matrix(np.radians(degrees), axis)[:3, :3]
def steps(m, d, n):
    for _ in range(n): mujoco.mj_step(m, d)
def settle(m, d, seconds=10, still=.005):
    """Steps until no body moves more than `still` metres in half a second. Returns how far the last one moved."""
    half = round(.5 / m.opt.timestep)
    for _ in range(round(seconds / .5)):
        before = d.xpos.copy()
        steps(m, d, half)
        moved = np.linalg.norm(d.xpos - before, axis=1).max()
        if moved < still: break
    return moved

def inertia_of(m, body):
    """What MuJoCo made of the inertia of a body: 3 x 3, about its centre of mass and in the axes of the body."""
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, m.body_iquat[body])
    return R.reshape(3, 3) * m.body_inertia[body] @ R.reshape(3, 3).T

def process_size():
    """The memory of this process, in MB."""
    return int(subprocess.run(['ps', '-o', 'rss=', '-p', str(os.getpid())], capture_output=True, text=True).stdout) / 1024

def on_surface(mesh, n=4000): return trimesh.sample.sample_surface(mesh, n, seed=1)[0]


# --- The plugin's own lookup, called as MuJoCo calls it: every SDF plugin has these two functions ---
class Plugin(ctypes.Structure):  # mjpPlugin in mujoco/mjplugin.h
    _fields_ = [('name', ctypes.c_char_p), ('nattribute', ctypes.c_int), ('attributes', ctypes.c_void_p), ('capabilityflags', ctypes.c_int), ('needstage', ctypes.c_int)] \
        + [(n, ctypes.c_void_p) for n in 'nstate nsensordata init destroy copy reset compute advance visualize actuator_act_dot'.split()] \
        + [('sdf_distance', ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)),
           ('sdf_gradient', ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int))]

def look_up(m, d, geom, points):
    """Distance and gradient of the field of a geom, at points in the frame of the geom, in metres."""
    library = ctypes.CDLL(next(p for p in glob.glob(os.path.dirname(mujoco.__file__) + '/*mujoco.*') if 'filament' not in p))
    library.mjp_getPlugin.restype = ctypes.POINTER(Plugin)
    plugin = library.mjp_getPlugin(NAME.encode(), None).contents
    points = np.ascontiguousarray(points, dtype=np.float64)
    gradient = np.zeros_like(points)
    at, to, data, instance = points.ctypes.data, gradient.ctypes.data, d._address, int(m.geom_plugin[geom])
    distance = np.array([plugin.sdf_distance(at + 24 * i, data, instance) for i in range(len(points))])
    for i in range(len(points)): plugin.sdf_gradient(to + 24 * i, at + 24 * i, data, instance)
    return distance, gradient
