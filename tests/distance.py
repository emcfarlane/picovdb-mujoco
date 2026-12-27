# The field itself, asked as MuJoCo asks it: the distance and the gradient of the plugin at many points. Guards against
# a wrong scale or frame, a distance that jumps where one level of the file hands over to the next, one that stops
# growing at the end of the band, one that is far too long near thin things, and a gradient that is zero or too long.
# MuJoCo drops places without a gradient, and misses contacts if the distance grows more than 1.5 times as fast as the way.
from common import *

V = .005
rng = np.random.default_rng(3)
shapes = {'a ball': (ball(30.3, (.3, -.2, .4)), [31, 31, 31]), 'a ring': (torus(40.3, 12.4), [53, 53, 13]), 'a box': (box((30.3, 20.2, 14.1)), [31, 21, 15])}
def ask(m, d, points):
    distance, gradient = look_up(m, d, 0, points * V)
    return distance / V, gradient
def slope(f, p, h=1e-3): return np.stack([(f(*(p + e).T) - f(*(p - e).T)) / (2 * h) for e in np.eye(3) * h], 1)

for name, (f, reach) in shapes.items():
    reach = np.array(reach)
    m = model({'g': (field(name.replace(' ', '_'), f, -reach, reach), V)}, SDF('g'))
    d = mujoco.MjData(m)
    # How far off, at points near, further away and far.
    p = np.vstack([rng.uniform(-reach - more, reach + more, (n, 3)) for more, n in ((4, 40000), (25, 40000), (300, 20000))])
    true = f(*p.T)
    got, gradient = ask(m, d, p)
    off, long = np.abs(got - true), np.linalg.norm(gradient, axis=1)
    near, middle, far = np.abs(true) < 1, (true > 3) & (true < 20), true >= 20
    if name != 'a box':  # voxels cut its edges
        check(f'{name}, up to 1 voxel from the surface', np.quantile(off[near], .99) < .05, f'99% are within {np.quantile(off[near], .99):.3f} voxels (.05), the worst is {off[near].max():.3f} off')
    share = np.quantile(off[middle] / true[middle], .99), np.quantile(off[far] / true[far], .99)
    check(f'{name}, 3 to 20 voxels away', share[0] < .25, f'99% are within {share[0] * 100:.0f}% of the true distance (25), half within {np.median(off[middle]):.2f} voxels')
    check(f'{name}, further away', share[1] < .4, f'99% are within {share[1] * 100:.0f}% of the true distance (40)')
    clear = np.abs(true) > 1
    check(f'{name}, inside is negative', (np.sign(got[clear]) == np.sign(true[clear])).all(), f'{(np.sign(got[clear]) != np.sign(true[clear])).sum()} of {clear.sum()} have the wrong sign')
    out = long[true > 0]
    check(f'{name}, slope outside', out.min() > .1 and np.quantile(out, .01) > .4 and out.max() < 1.5, f'99% are over {np.quantile(out, .01):.2f} (.4), the least is {out.min():.2f} (.1), the most {out.max():.2f} (1.5)')
    lean = np.degrees(np.arccos(np.clip((gradient * slope(f, p)).sum(1) / np.maximum(long, 1e-9), -1, 1)))[near]
    if name != 'a box': check(f'{name}, direction at the surface', np.quantile(lean, .99) < 5, f'99% are within {np.quantile(lean, .99):.1f} degrees (5)')

    # Lines that go straight out from the surface, in steps of .05 voxel.
    step, least, most = .05, 1, 0
    start = p[true > 1][:60]
    for q, way in zip(start - f(*start.T)[:, None] * slope(f, start), slope(f, start)):
        line = q + np.arange(0, 150, step)[:, None] * way
        rises = np.diff(ask(m, d, line)[0])[np.diff(f(*line.T)) > .9 * step]  # not where it comes near to the other side of the ring
        least, most = min(least, rises.min()), max(most, rises.max())
    check(f'{name}, lines outward', most < .15 and least > -.02, f'in a step of .05 voxel the distance changes by {least:.3f} (-.02) to {most:.3f} voxels (.15)')

# Large thin things are the hardest for the coarser levels. MuJoCo may skip a place that touches where the distance is over
# 1.5 times the true one, as it is here at a few points. In a trial with thin crossing bars that lost no contact.
R = turn([1, .7, .3], 25)
for name, half in (('a plate 2 voxels thick and 300 wide', [150, 150, 1]), ('a rod 3 voxels thick and 300 long', [150, 1.5, 1.5])):
    f, reach = turned(box(half), R), np.abs(R) @ half + 1
    m = model({'g': (field(f'thin_{name.split()[1]}', f, -reach, reach, step=.83), V)}, SDF('g'))
    p = rng.uniform(-reach - 30, reach + 30, (200000, 3))
    true = f(*p.T)
    p, true = p[true > 1], true[true > 1]
    share = look_up(m, mujoco.MjData(m), 0, p * V)[0] / V / true
    check(f'{name}, beyond 1 voxel', share.max() < 1.7, f'the distance is at most {share.max():.2f} times the true one (1.7), and over 1.5 times at {(share > 1.5).mean() * 100:.2f}% of the points')

# The same through mj_geomDistance, with a tiny ball and a geom that is moved and turned.
f, reach = shapes['a ring']
m = model({'g': (field('a_ring', f, np.negative(reach), reach), V)}, SDF('g', 'pos=".1 .2 .3" quat=".8 .1 .3 .2"') + '<body mocap="true"><geom type="sphere" size=".0005"/></body>')
d = mujoco.MjData(m)
p = rng.uniform(-60, 60, (3000, 3))
p = p[(f(*p.T) > 0) & (f(*p.T) < 20)][:150]
mujoco.mj_forward(m, d)
at, R = d.geom_xpos[0].copy(), d.geom_xmat[0].reshape(3, 3).copy()
got = []
for q in p:
    d.mocap_pos[0] = at + R @ q * V
    mujoco.mj_kinematics(m, d)
    got.append(mujoco.mj_geomDistance(m, d, 0, 1, 1, None) / V + .1)
off = np.abs(got - f(*p.T))
share = (off / f(*p.T)).max()
check('mj_geomDistance up to 20 voxels from a turned ring', np.quantile(off, .9) < .05 and share < .25, f'9 of 10 are within {np.quantile(off, .9):.3f} voxels (.05), the worst is {share * 100:.0f}% off (25)')

finish()
