# The functions of the Python package, picovdb_mujoco.add and mjcf, and its command. mass has a test of its own. Guards
# against a wrong mass without a word, also by what else the model says, a mesh for each use of the same file, names that
# collide, a spec that is changed by a call that failed, text that MuJoCo doesn't read, files that stay open, and things
# that sink into the floor as the origin of their file isn't inside them: MuJoCo then drops contacts with a plane.
import gc, pathlib, time
from common import *

V, DENSITY = .005, 700
half, middle = np.array([20, 10, 5]), np.array([30, -7, 4])
R = turn([1, 2, 3], 40)
reach = np.abs(R) @ half + 1
plank = field('plank', turned(box(half), R, middle), middle - reach, middle + reach)
KG = DENSITY * 8 * half.prod() * V ** 3

# --- Planks from one file, one of them half as large ---
spec = mujoco.MjSpec()
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, .1])
geoms = []
for i, (file, voxel) in enumerate([(plank, V), ('plank.pvdb', V), (pathlib.Path(plank), V / 2)]):  # paths of three kinds
    body = spec.worldbody.add_body(name=f'plank {i}', pos=[0, .4 * i, .4])
    body.add_freejoint()
    geoms.append(picovdb_mujoco.add(spec, body, file, voxel=voxel, density=DENSITY))
geoms[1].rgba = [1, 0, 0, 1]
m = spec.compile()
check('one instance and one mesh for the same file and size', m.nplugin == 2 and m.nmesh == 2, f'{m.nplugin} instances and {m.nmesh} meshes for 3 geoms in 2 sizes')
check('it returns the geom', np.allclose(m.geom_rgba[2], [1, 0, 0, 1]) and m.geom_type[2] == mujoco.mjtGeom.mjGEOM_SDF, f'the second one has the colour {m.geom_rgba[2]}')

def lie_flat(name, m):
    d = mujoco.MjData(m)
    settle(m, d)
    for i, voxel in enumerate((V, V, V / 2)):
        mat = d.xmat[i + 1].reshape(3, 3)
        high, flat = (d.xpos[i + 1] + mat @ middle * voxel)[2] / voxel, abs((mat @ R)[2, 2])
        check(f'plank {i} lies flat on the ground, {name}', abs(high - half[2]) < .3 and flat > .999, f'its middle is {high:.2f} voxels high ({half[2]}, .3 either way), its short side is {np.degrees(np.arccos(min(flat, 1))):.1f} degrees from upright')
        kg, center, I = picovdb_mujoco.mass(plank, voxel, DENSITY)
        off = abs(m.body_mass[i + 1] / kg - 1), np.abs(m.body_ipos[i + 1] - center).max() / voxel, np.abs(inertia_of(m, i + 1) - I).max() / I.max()
        check(f'plank {i} has the mass, centre and inertia of picovdb_mujoco.mass, {name}', max(off) < 1e-4, f'{max(off):.1e} off (1e-4)')
lie_flat('made with add', m)
lie_flat('after to_xml and back', mujoco.MjModel.from_xml_string(spec.to_xml()))

# --- Two files of one name, and with the name of a mesh that is there ---
os.makedirs(WORK + '/other', exist_ok=True)
shutil.copyfile(bowl(), WORK + '/other/plank.pvdb')
spec = mujoco.MjSpec()
spec.add_mesh(name='plank', uservert=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]).ravel())
for file in (plank, WORK + '/other/plank.pvdb', plank): picovdb_mujoco.add(spec, spec.worldbody, file, V)  # the world may have many
m = spec.compile()
reaches = m.geom_aabb[:, 3] / V
check('files of one name stay apart', m.nplugin == 2 and m.nmesh == 3 and np.abs(reaches - [reach[0] - 1, 60, reach[0] - 1]).max() < 1, f'{m.nplugin} instances, {m.nmesh} meshes, half lengths of {reaches.round(1)} voxels')

# --- With other geoms ---
spec = mujoco.MjSpec()
body = spec.worldbody.add_body()
body.add_freejoint()
body.add_geom(size=[.05, 0, 0], density=1000)
refused('a body with a geom', ['plank.pvdb', 'child body'], lambda: picovdb_mujoco.add(spec, body, plank, V))
check('and nothing is added', not spec.meshes and not spec.plugins and len(body.geoms) == 1 and not body.explicitinertial, f'{len(spec.meshes)} meshes, {len(spec.plugins)} instances, {len(body.geoms)} geom')
child = body.add_body()
picovdb_mujoco.add(spec, child, plank, V, DENSITY)
refused('a second .pvdb in one body', ['child body'], lambda: picovdb_mujoco.add(spec, child, plank, V))
heavy = spec.worldbody.add_body(mass=3, ipos=[0, 0, 0], fullinertia=[1, 1, 1, 0, 0, 0])  # MuJoCo takes it without explicitinertial
refused('a body with a mass', ['mass already', 'child body'], lambda: picovdb_mujoco.add(spec, heavy, plank, V))
m = spec.compile()
right = KG + 1000 * 4 / 3 * np.pi * .05 ** 3
check('in a child body, as the message says, both masses count', abs(m.body_subtreemass[1] / right - 1) < .005 and m.nv == 6, f'{m.body_subtreemass[1]:.4f} kg ({right:.4f}, 0.5% either way), {m.nv} ways to move')

spec = mujoco.MjSpec()
body = spec.worldbody.add_body()
for name, words, file, voxel, density in [('a missing file', ['nowhere.pvdb', 'no such file'], 'nowhere.pvdb', V, 1), ('voxel 0', ['voxel'], plank, 0, 1), ('density nan', ['density'], plank, V, float('nan'))]:
    refused(name, words, lambda: picovdb_mujoco.add(spec, body, file, voxel, density))
name = os.fsdecode(os.fsencode(WORK) + b'/\xff.pvdb')
try: shutil.copyfile(plank, name)
except OSError: note('a name that is not UTF-8', 'NOT TESTED, as this system refuses such names')
else: refused('a name that is not UTF-8', ['UTF-8'], lambda: picovdb_mujoco.add(spec, body, name, V))
check('and nothing is added either', not spec.meshes and not spec.plugins and not body.geoms and not body.explicitinertial, f'{len(spec.meshes)} meshes, {len(spec.plugins)} instances, {len(body.geoms)} geoms')

# --- What else a model says about its geoms and masses ---
spec = mujoco.MjSpec.from_string('<mujoco><compiler inertiafromgeom="true"/><worldbody><body name="b"/></worldbody></mujoco>')
body = spec.body('b')
refused('a model that takes every mass from the geoms', ['inertiafromgeom', 'AUTO'], lambda: picovdb_mujoco.add(spec, body, plank, V, DENSITY))
check('and nothing is added there', not spec.meshes and not spec.plugins and not body.geoms and not body.explicitinertial, f'{len(spec.meshes)} meshes, {len(spec.plugins)} instances, {len(body.geoms)} geoms')
kg, center, I = picovdb_mujoco.mass(plank, V, DENSITY)
wrong = []
defaults = ['geom ' + s for s in ('pos="0 0 1"', 'quat="0 1 0 0"', 'euler="0 0 90"', 'axisangle="1 0 0 90"', 'xyaxes="0 1 0 -1 0 0"', 'zaxis="1 0 0"', 'fromto="0 0 0 0 0 1"', 'type="box" size="1 1 1"', 'mass="3"', 'density="5"', 'shellinertia="true"')] + ['mesh scale=".001 .001 .001"']
for default in defaults:
    spec = mujoco.MjSpec.from_string(f'<mujoco><compiler inertiafromgeom="auto"/><default><geom friction="2"/><default class="c"><{default}/></default></default><worldbody><body name="b" childclass="c"/></worldbody></mujoco>'
        if default.startswith('geom') else f'<mujoco><default><geom friction="2"/><{default}/></default><worldbody><body name="b"/></worldbody></mujoco>')
    picovdb_mujoco.add(spec, spec.body('b'), plank, V, DENSITY)
    try: m = spec.compile()
    except ValueError as e: wrong.append(f'{default}: {" ".join(str(e).split())[:80]}'); continue
    if not (m.geom_type[0] == mujoco.mjtGeom.mjGEOM_SDF and np.allclose(m.geom_pos[0], center) and np.allclose(m.geom_quat[0], [1, 0, 0, 0]) and abs(m.body_mass[1] / kg - 1) < 1e-9
        and np.allclose(m.body_ipos[1], center) and np.abs(inertia_of(m, 1) - I).max() < 1e-6 * I.max() and m.geom_friction[0, 0] == 2): wrong.append(default)
check('the defaults of a model change its friction, but not its place, size or mass', not wrong, f'wrong with {wrong}' if wrong else f'{len(defaults)} of them')

# --- The command ---
def command(*args):
    package = os.path.dirname(os.path.dirname(picovdb_mujoco.__file__))
    return subprocess.run([sys.executable, '-B', '-m', 'picovdb_mujoco', *args], capture_output=True, text=True, timeout=600, env={**os.environ, 'PYTHONPATH': package})
r = command('plank.pvdb', '--voxel', str(V), '--density', str(DENSITY))
check('the command prints what mjcf gives', r.returncode == 0 and r.stdout == picovdb_mujoco.mjcf(plank, V, DENSITY), r.stderr[-300:] or f'{len(r.stdout)} letters')
m = mujoco.MjModel.from_xml_string(r.stdout)
kg, center, I = picovdb_mujoco.mass(plank, V, DENSITY)
check('MuJoCo reads it', abs(m.body('shape').mass[0] - kg) < 1e-12 and np.allclose(m.body('shape').ipos, center) and np.allclose(np.sort(m.body('shape').inertia), np.linalg.eigvalsh(I)), f'{m.body("shape").mass[0]:.4f} kg')
for name, words, args in [('a missing file', 'no such file', ('nowhere.pvdb', '--voxel', '1')), ('no voxel size', '--voxel', (plank,)), ('voxel "5 mm"', '--voxel', (plank, '--voxel', '5 mm')), ('voxel 0', 'voxel', (plank, '--voxel', '0'))]:
    r = command(*args)
    check(f'the command refuses {name}', r.returncode and words in r.stderr and 'Traceback' not in r.stderr and not r.stdout, r.stderr.strip()[-200:])

# --- Memory ---
for function in (picovdb_mujoco.mass, picovdb_mujoco.mjcf):
    gc.collect()
    before = process_size()
    for i in range(40):
        shutil.copyfile(bowl(), f'{WORK}/add_{i}.pvdb')
        function(f'{WORK}/add_{i}.pvdb', V)
        os.remove(f'{WORK}/add_{i}.pvdb')
    check(f'{function.__name__} of 40 files keeps few of them open', process_size() - before < 150, f'{process_size() - before:.0f} MB more (150; each file takes about 10)')

# Other files stay open if the one asked for is, as another thread may need them: two of 55 MB that nobody uses now.
plate = field('bad_plate', box((250, 250, 4)), (-250, -250, -4), (250, 250, 4), step=1.13)
files = {f'g{i}': (f'{WORK}/add_open_{i}.pvdb', V) for i in range(2)}
for file, _ in files.values(): shutil.copyfile(plate, file)
m = model(files, ''.join(SDF(n) for n in files))
mujoco.MjData(m)
for function in (picovdb_mujoco.mass, picovdb_mujoco.mjcf):
    function(files['g0'][0], V)
    start = time.thread_time()
    mujoco.MjData(m)
    took = (time.thread_time() - start) * 1e3
    check(f'{function.__name__} of an open file closes no other', took < 50, f'the next mjData took {took:.1f} ms (50; to read one file takes over 200)')

finish()
