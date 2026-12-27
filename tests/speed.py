# The numbers in the README: python speed.py. The same surface as a .pvdb file, as MuJoCo's own SDF of a mesh and as MuJoCo's
# convex hull of that mesh. It isn't one of the groups of run.py, as it passes no judgement. Each model first runs for 5
# seconds, after which nearly all things lie still. Then the models take steps in turns. The times are CPU times, as other programs on the computer move a time by
# more than what is compared here.
import time
from common import *

V, REST, ROUNDS, STEPS = .005, 5, 15, 50
STEP = 1.03  # voxels between two samples of the mesh, so that it has about the detail of the file
KINDS = ['sphere" size=".04', 'capsule" size=".025 .04', 'ellipsoid" size=".05 .035 .025', 'cylinder" size=".03 .035', 'box" size=".03 .04 .025']
def thing(i, geom, x, y, z): return f'<body pos="{x} {y} {z}" quat="{numbers(np.random.default_rng(i).normal(size=4))}"><freejoint/><geom type="{geom}"/></body>'
turns = [(.06, 2.1 * i) if i < 3 else (.16, .7 * i) for i in range(12)]

# The name, the shape, the file, the things, and how far a point is from the true surface, in voxels.
SCENES = [
    ('12 balls in a bowl of 120 x 120 x 60 voxels', BOWL, bowl(), [thing(i, 'sphere" size=".04', r * np.cos(a), r * np.sin(a), .3) for i, (r, a) in enumerate(turns)],
        lambda p: 60 - np.linalg.norm(p - [0, 0, 80], axis=1)),
    ('20 things on uneven ground of 200 x 200 voxels', GROUND, landscape(), [thing(i, KINDS[i % 5], (i % 5 - 2) * .135, (i // 5 - 1.5) * .135, .16 + .1 * (i % 2)) for i in range(20)],
        above_landscape),
]

def loaded(make):
    start = time.process_time()
    m = make()
    return m, time.process_time() - start

for scene, shape, file, things, above in SCENES:
    things = ''.join(things)
    mesh = triangles(*shape[:3], STEP)
    for kind in ('sdf', 'mesh'): mesh.export(f'{WORK}/speed_{kind}.obj')  # a file for each, as MuJoCo remembers what it has read
    def of_mesh(kind): return mujoco.MjModel.from_xml_string(f'<mujoco><size memory="100M"/><asset><mesh name="g" file="{WORK}/speed_{kind}.obj" scale="{V} {V} {V}"/></asset><worldbody><geom type="{kind}" mesh="g"/>{things}</worldbody>{RUB}</mujoco>')
    models = {'.pvdb': loaded(lambda: model({'g': (file, V)}, SDF('g') + things, extra=RUB)), "MuJoCo's own SDF": loaded(lambda: of_mesh('sdf')), 'convex hull': loaded(lambda: of_mesh('mesh'))}
    data = {name: mujoco.MjData(m) for name, (m, _) in models.items()}
    for name, d in data.items(): steps(models[name][0], d, round(REST / models[name][0].opt.timestep))
    times = {name: [] for name in models}
    for _ in range(ROUNDS):
        for name, d in data.items():
            start = time.thread_time()
            steps(models[name][0], d, STEPS)
            times[name].append((time.thread_time() - start) / STEPS * 1e3)
    print(f'\n{scene}, as a mesh of {len(mesh.faces)} triangles:')
    for name, (m, load) in models.items():
        d = data[name]
        balls = [i for i in range(1, m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE]
        gaps = above(d.geom_xpos[balls] / V) * V - m.geom_size[balls, 0]
        moving = sum(np.linalg.norm(d.qvel.reshape(-1, 6)[:, :3], axis=1) > .005)
        print(f'  {name:17s}{np.median(times[name]):5.2f} ms a step ({np.median(np.array(times[".pvdb"]) / times[name]):.1f} times as long for the .pvdb), {load:4.1f} s to load, {mujoco.mj_sizeModel(m) / 1e6:3.0f} MB for each model. '
            f'Balls end {gaps.min() * 1e3:.2f} to {gaps.max() * 1e3:.2f} mm from the surface, and {moving} things still move')
