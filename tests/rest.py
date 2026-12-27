# Things fall on a field and come to rest there. Guards against: contacts that are missed (a thing sinks or falls
# through), a field that is moved by part of a voxel, contacts that push where nothing is, and things that never lie still.
from common import *

V = .005  # metres per voxel
SEEDS = 8

def mesh(name, t): return f'<mesh name="{name}" vertex="{numbers(t.vertices)}" face="{numbers(t.faces)}"/>'
shapes = {  # a geom, and points on its surface
    'sphere': ('<geom type="sphere" size=".04"/>', trimesh.creation.icosphere(4, .04)),
    'capsule': ('<geom type="capsule" size=".025 .04"/>', trimesh.creation.capsule(.08, .025, count=[64, 64])),
    'ellipsoid': ('<geom type="ellipsoid" size=".05 .035 .025"/>', trimesh.creation.icosphere(4, 1).apply_scale((.05, .035, .025))),
    'cylinder': ('<geom type="cylinder" size=".03 .035"/>', trimesh.creation.cylinder(.03, .07, sections=128)),
    'box': ('<geom type="box" size=".03 .04 .025"/>', trimesh.creation.box((.06, .08, .05)))}
points = {n: np.vstack([t.vertices, on_surface(t)]) for n, (_, t) in shapes.items()}
def placed(points, d, geom): return points @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]


# --- One thing of each kind in a bowl ---
# In a hollow ball the gap is exact: its radius, less that of the point that is furthest from the middle.
center, radius = np.array([0, 0, .4]), .3
ico = trimesh.creation.icosahedron().apply_scale(.04)
ell = trimesh.util.concatenate([trimesh.creation.box((.12, .03, .03)), trimesh.creation.box((.03, .03, .07)).apply_translation((.045, 0, .05))])
ring = field('ring', torus(8, 3), (-11, -11, -3), (11, 11, 3))
ring_mesh = trimesh.creation.torus(8 * V, 3 * V, major_sections=128, minor_sections=64)
brick = field('brick', lambda x, y, z: box((8, 6, 3))(x, y, z) - 2, (-10, -8, -5), (10, 8, 5))  # with round edges
corners = trimesh.creation.box((16, 12, 6)).vertices[:, None] + trimesh.creation.icosphere(4, 2).vertices
brick_mesh = trimesh.PointCloud(corners.reshape(-1, 3) * V).convex_hull
kinds = {n: (geom, points[n]) for n, (geom, _) in shapes.items()} | {
    'convex mesh': ('<geom type="mesh" mesh="ico"/>', None),
    'concave mesh': ('<geom type="mesh" mesh="ell"/>', None),
    'field of a ring': (inertial(ring_mesh, 1000) + SDF('ring'), ring_mesh.vertices),
    'field of a brick': (inertial(brick_mesh, 1000) + SDF('brick'), brick_mesh.vertices)}
for kind, (geom, surface) in kinds.items():
    m = model({'ground': (bowl(), V), 'ring': (ring, V), 'brick': (brick, V)}, SDF('ground') + f'<body><freejoint/>{geom}</body>', mesh('ico', ico) + mesh('ell', ell), extra=RUB)
    if surface is None:  # MuJoCo has turned and moved the points of a mesh
        i = m.geom_dataid[1]
        surface = m.mesh_vert[m.mesh_vertadr[i]:][:m.mesh_vertnum[i]]
    d = mujoco.MjData(m)
    gaps, moved = [], []
    for seed in range(SEEDS):
        r = np.random.default_rng(seed)
        q = r.normal(size=4)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = [*r.uniform(-.1, .1, 2), .35, *q / np.linalg.norm(q)]
        moved.append(settle(m, d) * 1e3)
        gaps.append((radius - np.linalg.norm(placed(surface, d, 1) - center, axis=1).max()) * 1e3)
    check(f'{kind} in a bowl', max(np.abs(gaps)) < 1 and max(moved) < 5, f'gap {min(gaps):.3f} to {max(gaps):.3f} mm (at most 1 either way), moves {max(moved):.1f} mm in the last half second (5)')


# --- Many things on uneven ground ---
names = [n for n in shapes for _ in range(4)]
m = model({'ground': (landscape(), V)}, SDF('ground') + ''.join(f'<body><freejoint/>{shapes[n][0]}</body>' for n in names), extra=RUB)
d = mujoco.MjData(m)
around = np.mgrid[-14:15:2, -14:15:2]
for seed in range(SEEDS):
    r = np.random.default_rng(seed)
    mujoco.mj_resetData(m, d)
    for i, k in enumerate(r.permutation(20)):  # no two touch at the start, and none touches the ground
        x, y = np.array([k % 5 - 2, k // 5 - 1.5]) * 27 + r.uniform(-4, 4, 2)
        z = height(x + around[0], y + around[1]).max() + 14 + 27 * ((k % 5 + k // 5) % 2)
        q = r.normal(size=4)
        d.qpos[7 * i:7 * i + 7] = [x * V, y * V, z * V, *q / np.linalg.norm(q)]
    moved = settle(m, d) * 1e3
    gaps = np.array([above_landscape(placed(points[n], d, i + 1) / V).min() for i, n in enumerate(names)])
    lost = int((d.xpos[1:, 2] < -.15).sum())
    check(f'20 things on uneven ground, seed {seed}', lost == 0 and abs(np.median(gaps)) < .05 and gaps.min() > -.3 and moved < 5,
        f'{lost} lost, gap median {np.median(gaps):.3f} (at most .05 either way), least {gaps.min():.3f} voxels (-.3, {names[gaps.argmin()]}), moves {moved:.1f} mm in the last half second (5)')

finish()
