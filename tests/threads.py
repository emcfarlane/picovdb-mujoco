# Many threads ask the same field. Guards against a lookup that remembers something between two calls: MuJoCo calls the
# lookup for one mjData from several threads at once when it has a pool, and the compiler makes several meshes at once.
import threading
from mujoco import rollout
from common import *

V = .005
GEOMS = ['<geom type="sphere" size=".03"/>', '<geom type="box" size=".03 .02 .04"/>', '<geom type="capsule" size=".02 .03"/>']
def things(high, apart, wide):
    r = np.random.default_rng(7)
    return ''.join(f'<body pos="{numbers([*r.uniform(-wide, wide, 2), high + apart * (i // 4)])}" quat="{numbers(r.normal(size=4))}"><freejoint/>{GEOMS[i % 3]}</body>' for i in range(24))

# One state that doesn't move, with many contacts. Each time they are found again they must be the same, to the last bit.
m = model({'g': (bowl(), V)}, SDF('g') + things(.16, .02, .15))
d = mujoco.MjData(m)
def contacts():
    mujoco.mj_collision(m, d)
    return d.contact.dist.tobytes() + d.contact.pos.tobytes() + d.contact.frame.tobytes()
mujoco.mj_forward(m, d)
alone, count = contacts(), d.ncon
differ = sum(contacts() != alone for _ in range(300))
check('contacts found again without a pool of threads', differ == 0 and count > 50, f'{differ} of 300 times others than the first time, {count} contacts (over 50, or the test is worth little)')
mujoco.mju_threadpool(d, 3)
differ = sum(contacts() != alone for _ in range(3000))
check('contacts found with a pool of 3 threads', differ == 0, f'{differ} of 3000 times other contacts than alone')

# Several mjData of one model, each in its own thread.
m = model({'g': (bowl(), V)}, SDF('g') + things(.4, .08, .2))
def run(seed, out):
    d = mujoco.MjData(m)
    d.qvel[:] = np.random.default_rng(seed).normal(size=m.nv) * .1
    steps(m, d, 1000)
    out[seed] = d.qpos.tobytes()
alone, together = {}, {}
for seed in range(3): run(seed, alone)
for _ in range(3):
    threads = [threading.Thread(target=run, args=(seed, together)) for seed in range(3)]
    for t in threads: t.start()
    for t in threads: t.join()
    if together != alone: break
check('3 mjData in 3 threads', together == alone, 'the same as one after the other' if together == alone else 'NOT the same as one after the other')

FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS
start, d = np.zeros((6, mujoco.mj_stateSize(m, FULL))), mujoco.MjData(m)
for seed in range(6):
    d.qvel[:] = np.random.default_rng(seed).normal(size=m.nv) * .1
    mujoco.mj_getState(m, d, start[seed], FULL)
alone, _ = rollout.rollout(m, d, start, nstep=500)
together, _ = rollout.rollout(m, [mujoco.MjData(m) for _ in range(3)], start, nstep=500)
check('mujoco.rollout with 3 threads', (alone == together).all(), f'{(alone != together).any(axis=(1, 2)).sum()} of 6 ways differ from those with 1')

# The compiler asks for the meshes of several fields at once, here all of the same file.
def meshes(m): return [m.mesh_vert[a:a + n].tobytes() for a, n in zip(m.mesh_vertadr, m.mesh_vertnum)]
one = meshes(model({'g': (bowl(), V)}, SDF('g')))[0]
differ = sum(mesh != one for _ in range(10) for mesh in meshes(model({n: (bowl(), V) for n in 'abcd'}, ''.join(SDF(n) for n in 'abcd'))))
check('4 fields of one file compiled at once', differ == 0, f'{differ} of 40 meshes differ from the one that is compiled alone')

finish()
