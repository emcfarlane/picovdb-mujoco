# Mass, centre and inertia of a field that moves. MuJoCo 4.2.0 gets them wrong for every SDF plugin: the centre is put at
# the origin of the file and the largest moment on the x axis. So models give them by hand, with <inertial>, and the
# plugin's package works them out. Guards against numbers for the wrong point, axes or units.
from common import *

V, DENSITY = .005, 700

# A plank far from the origin of its file is thrown onto the ground, and a box of MuJoCo beside it.
half, middle = np.array([20, 10, 5]), np.array([30, -7, 4])
R = turn([1, 2, 3], 40)  # turned in its file, so that its moments are not along the axes
reach = np.abs(R) @ half + 1
plank = field('plank', turned(box(half), R, middle), middle - reach, middle + reach)

def true_mass(half, voxel, density):
    size = 2 * np.array(half) * voxel
    return density * size.prod(), density * size.prod() / 12 * np.diag((size ** 2).sum() - size ** 2)

def thrown(shape):
    """Where the middle of a plank is, and how it is turned, 0.3 s after the throw and when it lies still."""
    m = model({'g': (plank, V)}, f'<geom type="plane" size="2 2 .1"/><body pos="0 0 .6"><freejoint/>{shape}</body>')
    d = mujoco.MjData(m)
    # The box starts where the plank does: its middle moves in the same way.
    d.qvel[3:] = [3, 1, .5]
    out = []
    for wait in (lambda: steps(m, d, 150), lambda: settle(m, d)):
        wait()
        out.append((d.xpos[1] + d.xmat[1].reshape(3, 3) @ middle * V, d.xmat[1].reshape(3, 3) @ R))
    return out

def follows(name, inertia):
    air, ground = thrown(inertia + SDF('g'))
    air_box, _ = thrown(f'<geom type="box" size="{numbers(half * V)}" pos="{numbers(middle * V)}" quat="{numbers(quat(R))}" density="{DENSITY}"/>')
    off = np.linalg.norm(air[0] - air_box[0]) * 1e3
    lean = np.degrees(np.arccos(np.clip(np.trace(air[1].T @ air_box[1]) / 2 - .5, -1, 1)))
    check(f'a thrown plank with {name} flies like the box of MuJoCo', off < 1 and lean < 1, f'{off:.2f} mm (1) and {lean:.2f} degrees (1) apart after 0.3 s')
    high, flat = ground[0][2] / V, abs(ground[1][2, 2])
    check(f'a thrown plank with {name} comes to lie flat on the ground', abs(high - half[2]) < .3 and flat > .999, f'its middle is {high:.2f} voxels high ({half[2]}, .3 either way), its short side is {np.degrees(np.arccos(min(flat, 1))):.1f} degrees from upright')

mass, I = true_mass(half, V, DENSITY)
follows('the true <inertial>', inertial_line(mass, middle * V, R @ I @ R.T))


# --- The project's own function ---
# picovdb_mujoco.mass(file, voxel, density) -> mass in kg, centre in metres, and 3 x 3 inertia in kg m^2 about that
# centre, both in the axes of the file. `voxel` is in metres, `density` in kg/m^3.
def right(name, file, voxel, density, true):
    mass, center, I = picovdb_mujoco.mass(file, voxel, density)
    off = abs(mass / true[0] - 1), np.linalg.norm(np.subtract(center, true[1])) / voxel, np.abs(np.subtract(I, true[2])).max() / np.max(true[2])
    check(f'mass of {name}', off[0] < .005 and off[1] < .05 and off[2] < .015, f'mass {off[0] * 100:.2f}% off (0.5), centre {off[1]:.3f} voxels (.05), inertia {off[2] * 100:.2f}% (1.5)')

r, at = 30.3, np.array([12.2, -25.1, 7.4])
file = field('mass_ball', ball(r, at), at - r, at + r)
for voxel, density in ((.005, 1000), (.0002, 7800)):  # large and light, small and heavy
    kg = density * 4 / 3 * np.pi * (r * voxel) ** 3
    right(f'a ball off the origin, voxels of {voxel * 1e3:g} mm', file, voxel, density, (kg, at * voxel, np.eye(3) * .4 * kg * (r * voxel) ** 2))

brick = [20.3, 16.2, 12.2]
kg, I = true_mass(brick, .001, 1000)
right('a box', field('mass_box', box(brick), np.negative(brick), brick), .001, 1000, (kg, np.zeros(3), I))
kg, I = true_mass([20, 10, 5], V, DENSITY)
right('the plank, turned and off the origin', plank, V, DENSITY, (kg, middle * V, R @ I @ R.T))
hollow = field('mass_hollow', without(ball(30.3), ball(20.3)), (-31, -31, -31), (31, 31, 31))
kg = [1000 * 4 / 3 * np.pi * (r * .001) ** 3 for r in (30.3, 20.3)]
right('a ball with a hollow inside', hollow, .001, 1000, (kg[0] - kg[1], np.zeros(3), np.eye(3) * .4 * (kg[0] * .0303 ** 2 - kg[1] * .0203 ** 2)))
follows('the numbers of picovdb_mujoco.mass', inertial_line(*picovdb_mujoco.mass(plank, V, DENSITY)))

finish()
