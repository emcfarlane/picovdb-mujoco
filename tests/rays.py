# Rays (mj_ray, rangefinders) at a ball and into a bowl. They can't be trusted on any SDF, MuJoCo's own included: each goes
# up to 40 steps, as long as the distance is, and never back. So one that meets the surface at a flat angle ends before it,
# and one that meets it head-on steps over it where the distance is a little too long, and reports the far side. How many
# do is only written down here. The test guards against a ray that crashes or gives no number.
from common import *

V, N = .005, 4000
AWAY = 5, 20, 60, 200, 1000  # voxels from the start of a ray to the shape
rng = np.random.default_rng(1)
def unit(v): return v / np.linalg.norm(v, axis=1, keepdims=True)

def shoot(name, file, start, end, normal):
    """The rays go from their start through the place where they should end, and normal is that of the surface there."""
    m = model({'g': (file, V)}, SDF('g'))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    way, geom = unit(end - start), np.zeros(1, np.int32)
    hit = np.array([mujoco.mj_ray(m, d, a * V, w, None, 1, -1, geom) for a, w in zip(start, way)]) / V  # below 0 for a miss
    check(f'rays at {name}, give numbers', np.isfinite(hit).all(), f'{np.isfinite(hit).sum()} of {N}')
    miss, behind = hit < 0, hit > np.linalg.norm(end - start, axis=1) + 1
    angle = np.degrees(np.arccos(np.clip(-(normal * way).sum(1), 0, 1)))
    parts = [(f'{a} to {b} degrees', (angle >= a) & (angle < b)) for a, b in ((0, 90), (0, 15), (15, 30), (30, 60), (60, 75), (75, 90))]
    note(f'rays at {name}, in %, that miss / report a surface further back', ', '.join(f'{part} {miss[i].mean() * 100:.0f}/{behind[i].mean() * 100:.0f}' for part, i in parts))

# Evenly over the disc of the ball that is seen from the start.
R, center = 40, np.array([.3, -.2, .4])
out, far = unit(rng.normal(size=(N, 3))), R + rng.choice(AWAY, (N, 1))
side = unit(np.cross(out, rng.normal(size=(N, 3))))
sine = R / far * np.sqrt(rng.uniform(size=(N, 1))) * .9999
way = side * sine - out * np.sqrt(1 - sine ** 2)
start = center + out * far
end = start + way * (far * np.sqrt(1 - sine ** 2) - np.sqrt(R ** 2 - (far * sine) ** 2))
for width in (3, 12):
    shoot(f'a ball, band of {width}', field(f'ray_ball_{width}', ball(R, center), [-R] * 3, [R + 1] * 3, .83, width), start, end, unit(end - center))

# Through a point of the opening of the bowl to one of the hollow. The hollow is part of a ball, so nothing is in between.
middle, r, turns = np.array([0, 0, 80]), 60, rng.uniform(0, 2 * np.pi, (2, N))
low = rng.uniform(-r + 1, 59 - 80, N)
end = middle + np.stack([np.sqrt(r ** 2 - low ** 2) * np.cos(turns[0]), np.sqrt(r ** 2 - low ** 2) * np.sin(turns[0]), low], 1)
wide = 56 * np.sqrt(rng.uniform(size=N))
through = np.stack([wide * np.cos(turns[1]), wide * np.sin(turns[1]), np.full(N, 60)], 1)
start = through - unit(end - through) * rng.choice(AWAY, (N, 1))
for width, file in ((3, bowl()), (12, field('bowl_12', *BOWL, width=12))):
    shoot(f'a bowl, band of {width}', file, start, end, unit(middle - end))

finish()
