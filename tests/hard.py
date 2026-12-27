# Sharp, thin, deep and fast: where a contact search that is good on smooth ground loses things. Guards against:
# a search that starts from points on the thing and finds nothing at an edge or a needle, sheets that are thinner than
# its steps, and distances that end a few voxels below the surface.
from common import *


# --- A ball, a box and a capsule, put on something sharp ---
# They can only go up and down, so each must stay where it first touches. All in voxels of 5 mm.
V = .005
def needle(x, y, z):  # a round cone, 30 high, with a radius of 6 at the foot and of 1.5 at the tip
    a, b, h = 6, 1.5, 28.5
    q, s = np.sqrt(x * x + y * y), (a - b) / h
    c = np.sqrt(1 - s * s)
    k = c * z - s * q
    return np.where(k < 0, np.sqrt(q * q + z * z) - a, np.where(k > c * h, np.sqrt(q * q + (z - h) ** 2) - b, q * c + z * s - a))
foot = box((40, 40, 5), (0, 0, -5))
sharp = {
    'a blade of 3 voxels': both(foot, box((30, 1.5, 15), (0, 0, 15))),
    'a blade of 6 voxels': both(foot, box((30, 3, 15), (0, 0, 15))),
    'a needle': both(foot, needle),
    'an edge of 90 degrees': lambda x, y, z: np.maximum(np.maximum((np.abs(y) + z - 30) * np.sqrt(.5), -10 - z), np.maximum(np.abs(x) - 40, np.abs(y) - 40)),
    'a post of 8 voxels': both(foot, box((4, 4, 15), (0, 0, 15)))}
def dome(r, q): return np.sqrt(np.where(q <= r * r, r * r - q, np.nan))
movers = {  # a geom, and how far its underside is below its middle
    'ball': ('<geom type="sphere" size=".06" conaffinity="0"/>', lambda x, y: dome(12, x * x + y * y)),
    'box': ('<geom type="box" size=".06 .06 .06" conaffinity="0"/>', lambda x, y: np.where(np.maximum(np.abs(x), np.abs(y)) <= 12, 12, np.nan)),
    'capsule': ('<geom type="capsule" size=".03 .08" zaxis="1 0 0" conaffinity="0"/>', lambda x, y: dome(6, np.maximum(np.abs(x) - 16, 0) ** 2 + y * y))}
side = np.arange(-27, 27.1, .25, dtype=np.float32)
X, Y = np.meshgrid(side, side, indexing='ij')
up = np.arange(0, 31, .1, dtype=np.float32)
for name, f in sharp.items():
    file = field(name.replace(' ', '_'), f, (-41, -41, -11), (41, 41, 31))
    top = np.where(f(X[..., None], Y[..., None], up) < 0, up + .05, 0).max(axis=2)  # how high the shape is
    for mover, (geom, below) in movers.items():
        touch, bodies = [], ''
        for x, y, a in np.random.default_rng(0).uniform(-1, 1, (40, 3)) * [4, 4, np.pi]:
            c, s = np.cos(a), np.sin(a)
            touch.append(np.nanmax(top + below(c * (X - x) + s * (Y - y), c * (Y - y) - s * (X - x))) * V)
            bodies += f'<body pos="{x * V} {y * V} {touch[-1] + .01}" quat="{np.cos(a / 2)} 0 0 {np.sin(a / 2)}"><joint type="slide" axis="0 0 1"/>{geom}</body>'
        m = model({'g': (file, V)}, SDF('g', 'contype="0"') + bodies)
        d = mujoco.MjData(m)
        steps(m, d, 500)
        sinks = (touch - d.xpos[1:, 2]) * 1e3
        check(f'{mover} on {name}', sinks.max() < 10, f'sinks {np.median(sinks):.1f}, at most {sinks.max():.1f} mm (10); {(sinks > 10).sum()} of 40 are deeper')


# --- Sheets, slabs and a small steel ball, 2 mm wide, in voxels of 0.5 mm ---
V = .0005
STIFF = '<default><geom solref=".004 1"/></default>'
BALL = '<body pos="{}"><freejoint/><geom type="sphere" size=".001" density="7800" conaffinity="0"/></body>'
for tilt in (0, 20):
    R = turn([1, 0, .6], tilt)
    for thick in (1, 1.5, 2, 3):
        fell = []
        for offset in (.1, .6):  # where the middle of the sheet lies between two layers of voxels
            sheet = turned(box((40, thick / 2, 40)), R, (0, offset, 0))
            file = field(f'sheet{thick}_{tilt}_{offset}', sheet, -np.abs(R) @ [40, 3, 40], np.abs(R) @ [40, 3, 40])
            places = np.random.default_rng(1).uniform(-28, 28, (25, 3)) * [1, 0, 1] + [0, 6, 0]
            m = model({'g': (file, V)}, SDF('g', 'contype="0"') + ''.join(BALL.format(numbers(R @ p * V)) for p in places),
                option=f'timestep=".001" gravity="{numbers(-9.81 * R[:, 1])}"', extra=STIFF)  # straight at the sheet, so that nothing rolls away
            d = mujoco.MjData(m)
            steps(m, d, 400)
            across, high, along = (d.xpos[1:] @ R / V).T
            # On the thinnest ones a ball can roll over the edge, as the contacts lean by up to a degree or two.
            fell.append(int(((high < -2) & (np.maximum(np.abs(across), np.abs(along)) < 40)).sum()))
        check(f'balls on a sheet {thick} voxels thick, turned by {tilt} degrees', max(fell) == 0, f'{fell[0]} and {fell[1]} of 25 balls fell through')

def slab(thick): return field(f'slab{thick}', box((40, thick, 40), (.26, .34, .42)), (-40, -thick, -40), (41, thick + 1, 41))
def own_slab(thick): return f'<geom type="box" size=".02 {thick * V} .02" pos="{numbers(np.array([.26, .34, .42]) * V)}" contype="0"/>'
def drop(thick, own, places, speed, n):
    """How high the balls are above the middle of the slab after n steps, in voxels."""
    m = model({'g': (slab(thick), V)}, (own_slab(thick) if own else SDF('g', 'contype="0"')) + ''.join(BALL.format(numbers(np.array(p) * V)) for p in places), option='timestep=".001" gravity="0 -9.81 0"', extra=STIFF)
    d = mujoco.MjData(m)
    d.qvel[1::6] = -speed
    steps(m, d, n)
    return d.xpos[1:, 1] / V - .34

deep = [(x, 10.34 - 4, z) for x in (-20, .3, 17) for z in (-15, .7, 21)]
high = drop(10, False, deep, 0, 500)
check('balls that start 2 mm deep in a slab of 10 mm come out', high.min() > 11.5, f'the middle of the lowest is {(high.min() - 10) * V * 1e3:.2f} mm above the slab (1 is right)')

# As fast as MuJoCo's own box can stop, less a fifth, as the last bit depends on where in a step the ball arrives.
def passed(thick, own, speed): return int((drop(thick, own, [(2 * k - 20.2, thick + 16 + speed / V * .001 * k / 20, 1.4) for k in range(20)], speed, 60) < -thick).sum())
for thick in (10, 4, 2):
    speed = next(v for v in np.arange(1, 9, .25) if passed(thick, True, v + .25))
    count = passed(thick, False, .8 * speed)
    check(f'balls at {.8 * speed:.1f} m/s against a slab of {thick} mm', count == 0, f'{count} of 20 passed through. A box of MuJoCo holds them up to {speed:.2f} m/s')

finish()
