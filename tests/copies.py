# The same field in several places: copies of the data, saved models, several geoms, other sizes, turned geoms. Guards
# against copies that share or lose what the plugin keeps, a saved model that doesn't find its plugin or its settings,
# a file whose voxel size is that of the first user, and lookups in the wrong frame.
import copy
from common import *

V = .005
def bits(d): return d.qpos.tobytes() + d.qvel.tobytes()
FULL = mujoco.mjtState.mjSTATE_INTEGRATION

def carry_on(path):
    """In a new process: goes on with a saved model from a saved state."""
    m = mujoco.MjModel.from_binary_path(path)
    d = mujoco.MjData(m)
    mujoco.mj_setState(m, d, np.load(path + '.npy'), FULL)
    steps(m, d, 300)
    print('RESULT ' + bits(d).hex())
if sys.argv[1:]:
    carry_on(sys.argv[1])
    sys.exit(0)

# A box and a ball are falling into a bowl when the data is copied, and hit it after that.
m = model({'g': (bowl(), V)}, SDF('g') + '<body pos=".05 0 .3" quat="1 .3 .2 .1"><freejoint/><geom type="box" size=".03 .04 .02"/></body><body pos="-.08 .02 .3"><freejoint/><geom type="sphere" size=".03"/></body>')
d = mujoco.MjData(m)
steps(m, d, 60)
state = np.empty(mujoco.mj_stateSize(m, FULL))
mujoco.mj_getState(m, d, state, FULL)
new = copy.copy(d)
used = mujoco.MjData(m)
steps(m, used, 300)
mujoco.mj_copyData(used, m, d)
steps(m, d, 300)
true = bits(d)
check('the box and the ball touch the bowl, or this shows nothing', d.ncon > 4, f'{d.ncon} contacts')
del d  # the copies must not need it
steps(m, new, 300)
check('copy.copy of the data goes the same way', bits(new) == true, 'same bits' if bits(new) == true else 'other bits')
steps(m, used, 300)
check('mj_copyData into data that was in use goes the same way', bits(used) == true, 'same bits' if bits(used) == true else 'other bits')

saved = WORK + '/copies.mjb'
mujoco.mj_saveModel(m, saved, None)
np.save(saved + '.npy', state)
r = subprocess.run([sys.executable, '-B', __file__, saved], capture_output=True, text=True, timeout=600)
got = r.stdout.split('RESULT ')[-1].strip()
check('a saved model goes the same way in a new process', got == true.hex(), 'same bits' if got == true.hex() else f'exit code {r.returncode}, {" ".join(r.stderr.split())[-200:] or "other bits"}')


# Balls come to rest in the hollows of bowls that are moved, turned, and of half the size.
bowls = {  # name: instance, frame of the geom, metres per voxel
    'as it is': ('g', [0, 0, 0], np.eye(3), V),
    'the same instance, moved and turned': ('g', [1, .3, -.2], turn([0, 0, 1], 90) @ turn([1, 0, 0], 25), V),
    'the same instance, tilted the other way': ('g', [0, 1, .1], turn([0, 1, 0], -30), V),
    'the same file with half the voxel size': ('small', [-1, 0, 0], np.eye(3), V / 2),
    'the small one, turned': ('small', [-1, 1, 0], turn([1, 1, 0], 20), V / 2)}
bodies = ''
for i, (instance, at, R, voxel) in enumerate(bowls.values()):
    bodies += SDF(instance, f'pos="{numbers(at)}" quat="{numbers(quat(R))}"')
    bodies += f'<body pos="{numbers(at + R @ [0, 0, 80 * voxel] - [0, 0, 40 * voxel])}"><freejoint/><geom type="sphere" size="{6 * voxel}"/></body>'
m = model({'g': (bowl(), V), 'small': (bowl(), V / 2)}, bodies, extra=RUB)
check('5 geoms with 2 instances', m.nplugin == 2 and m.nmesh == 2, f'{m.nplugin} instances, {m.nmesh} meshes')
d = mujoco.MjData(m)
settle(m, d)
for i, (name, (_, at, R, voxel)) in enumerate(bowls.items()):
    gap = 60 - 6 - np.linalg.norm(d.xpos[i + 1] - (at + R @ [0, 0, 80 * voxel])) / voxel
    check(f'a ball in a bowl, {name}', abs(gap) < .1, f'gap {gap:.3f} voxels (.1 either way)')

finish()
