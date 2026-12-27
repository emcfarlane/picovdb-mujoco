# A .pvdb file as an asset of a model: file="bowl.pvdb?voxel=0.005&density=700". MuJoCo's documentation doesn't have this
# way, so a new version may close it. Guards against that, against paths that count from the wrong folder, against
# settings that are ignored or guessed, against a wrong mass, also by what else the model says, and against a file other
# than the one MuJoCo would take.
from common import *

V = .005
# The model of the README but for the folder of the file, and not turned, as in this file z is up.
MODEL = '''<mujoco>
  <asset>
    <model name="bowl" content_type="model/pvdb" file="shapes &amp; more/bowl.pvdb?voxel=0.005&amp;density=700"/>
  </asset>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 0.5"><freejoint/><attach model="bowl" body="shape" prefix="bowl_"/></body>
    <body pos="0 0 1"><freejoint/><geom type="sphere" size="0.03"/></body>
  </worldbody>
</mujoco>'''
home = WORK + '/asset'
os.makedirs(home + '/shapes & more', exist_ok=True)
FILE = home + '/shapes & more/bowl.pvdb'
shutil.copyfile(bowl(), FILE)
open(home + '/model.xml', 'w').write(MODEL)
# The bowl is a box with a part of a ball of 60 voxels cut out of it. The ball's middle is 80 voxels up, and the box 60 high.
depth = 40
cap = np.pi * depth ** 2 * (60 - depth / 3)
KG = 700 * (120 * 120 * 60 - cap) * V ** 3

def lies_in_the_bowl(name, m):
    d = mujoco.MjData(m)
    moved = settle(m, d)
    frame = d.body('bowl_shape')
    p = frame.xmat.reshape(3, 3).T @ (d.xpos[-1] - frame.xpos) / V  # in the file's voxels
    gap = 60 - 6 - np.linalg.norm(p - [0, 0, 80])
    check(f'the ball lies in the bowl, {name}', p[2] < 60 and abs(gap) < .1 and abs(frame.xpos[2]) < .001 and moved < .005,
        f'gap {gap:.3f} voxels (.1 either way), {p[2]:.1f} high (under 60), the bowl {frame.xpos[2] * 1e3:.2f} mm over the floor (1), moves {moved * 1e3:.1f} mm in the last half second (5)')

for name, folder, path in [('from the folder of the model', home, 'model.xml'), ('from another folder', WORK, 'asset/model.xml'), ('from another folder, by the full path', '/', home + '/model.xml')]:
    os.chdir(folder)
    m = mujoco.MjModel.from_xml_path(path)
    os.chdir('/')  # the simulation must not need the folder of the compiler
    lies_in_the_bowl(name, m)
os.chdir(home)
spec = mujoco.MjSpec.from_file('model.xml')
m = spec.compile()
os.chdir('/')
lies_in_the_bowl('with MjSpec.from_file', m)
text = spec.to_xml()
back = mujoco.MjModel.from_xml_string(text)
lies_in_the_bowl('after to_xml and back', back)
off = max(np.abs(getattr(back, n) - getattr(m, n)).max() / np.abs(getattr(m, n)).max() for n in ('body_mass', 'body_ipos', 'body_inertia'))
check('to_xml and back keeps the mass, its centre and the inertia', off < 1e-5, f'{off:.1e} off (1e-5, as MuJoCo writes 6 digits)')
kg = m.body('bowl_shape').mass[0]
check('the bowl has its mass', abs(kg / KG - 1) < .005, f'{kg:.2f} kg ({KG:.2f}, 0.5% either way)')


# --- The mass of a shape that is turned in its file and off its origin ---
def asset(file, name='a'): return f'<model name="{name}" content_type="model/pvdb" file="{file}"/>'
def use(name, more=''): return f'<body {more}><freejoint/><attach model="{name}" body="shape" prefix="{name}_"/></body>'
def compiled(assets, bodies, files=None): return mujoco.MjModel.from_xml_string(f'<mujoco><asset>{assets}</asset><worldbody>{bodies}</worldbody></mujoco>', assets=files)

half, middle, R = np.array([20, 10, 5]), np.array([30, -7, 4]), turn([1, 2, 3], 40)
reach = np.abs(R) @ half + 1
plank = field('plank', turned(box(half), R, middle), middle - reach, middle + reach)
# Without a density it is that of a geom, 1000. The third is a thing of 8 mm.
m = compiled(asset(f'{plank}?voxel=0.005') + asset(f'{plank}?density=700&amp;voxel=0.0025', 'b') + asset(f'{plank}?voxel=2e-4&amp;density=7800', 'c'), use('a') + use('b') + use('c'))
check('three sizes of one file', m.nplugin == 3 and m.nmesh == 3, f'{m.nplugin} instances, {m.nmesh} meshes')
for name, voxel, density in (('a', .005, 1000), ('b', .0025, 700), ('c', .0002, 7800)):
    b, size = m.body(f'{name}_shape'), 2 * half * voxel
    kg = density * size.prod()
    I = R @ np.diag((size ** 2).sum() - size ** 2) @ R.T * kg / 12
    off = abs(b.mass[0] / kg - 1), np.linalg.norm(b.ipos / voxel - middle), np.abs(inertia_of(m, b.id) - I).max() / I.max()
    reaches = m.geom_aabb[m.geom(f'{name}_shape').id, 3:] / voxel
    check(f'a plank with voxels of {voxel * 1e3:g} mm and {density} kg/m3', off[0] < .005 and off[1] < .05 and off[2] < .015 and np.abs(reaches - reach + 1).max() < 1,
        f'mass {off[0] * 100:.2f}% off (0.5), centre {off[1]:.3f} voxels (.05), inertia {off[2] * 100:.2f}% (1.5), the box reaches {reaches.round(1)} voxels ({(reach - 1).round(1)}, 1 either way)')


# --- What the rest of the model says ---
SAYS = '<compiler inertiafromgeom="true"/><default><geom quat="0 1 0 0" pos="0 0 1" mass="3" friction="2"/><mesh scale=".001 .001 .001"/></default>'
own, other = (mujoco.MjModel.from_xml_string(f'<mujoco>{more}<asset>{asset(plank + "?voxel=0.005")}</asset><worldbody>{use("a")}</worldbody></mujoco>') for more in ('', SAYS))
differ = [n for n in ('body_mass', 'body_ipos', 'body_iquat', 'body_inertia', 'geom_pos', 'geom_quat', 'geom_friction') if (getattr(own, n) != getattr(other, n)).any()]
check('the settings and defaults of the model change nothing in the shape', not differ, f'others are {differ}' if differ else 'the same place, mass and friction')


# --- What must be refused, and the words that say why ---
os.chdir(home)
damaged = WORK + '/asset_damaged.pvdb'
open(damaged, 'wb').write(open(FILE, 'rb').read()[:9999])
data = open(FILE, 'rb').read()
for name, file, words, files in [
    ('a missing file', 'nowhere.pvdb?voxel=0.005', ['nowhere.pvdb', 'no such file'], {}),
    ('a damaged file', damaged + '?voxel=0.005', ['asset_damaged.pvdb'], {}),
    ('no settings', FILE, ['voxel', '?voxel=0.005'], {}),
    ('a density but no voxel', FILE + '?density=700', ['voxel', '?voxel=0.005'], {}),
    *((f'voxel={v}', f'{FILE}?voxel={v}', ['voxel', 'metres'], {}) for v in ('', '0', '-0.005', '5 mm', 'abc', 'nan', 'inf')),
    ('density=0', FILE + '?voxel=0.005&density=0', ['density'], {}),
    ('density=heavy', FILE + '?voxel=0.005&density=heavy', ['density'], {}),
    ('an unknown setting', FILE + '?voxel=0.005&up=y', ["'up'", 'voxel and density'], {}),
    ('voxel twice', FILE + '?voxel=0.005&voxel=0.001', ["'voxel' twice"], {}),
    ('a setting without a value', FILE + '?voxel', ["'voxel' has no value"], {}),
    ("one of MuJoCo's virtual files", 'virtual.pvdb?voxel=0.005', ['virtual.pvdb', 'on the disk'], {'virtual.pvdb': data}),
    ('a virtual file with the name of one on the disk', FILE + '?voxel=0.005', ['on the disk'], {'bowl.pvdb': data})]:
    refused(name, words, lambda: compiled(asset(file.replace('&', '&amp;')), use('a'), files))
m = compiled(asset(FILE.replace('&', '&amp;') + '?voxel=0.005'), use('a'), {'other.pvdb': b''})
check('other virtual files do no harm', m.nplugin == 1, f'{m.nplugin} instance')

# As a mesh MuJoCo would move the shape and not the field, and things would fall through.
for name, more in (('', ''), (', with its content type and settings', '?voxel=0.005')):
    refused(f'a .pvdb as a mesh asset{name}', ['bowl.pvdb'], lambda: compiled(f'<mesh name="a" content_type="model/pvdb" file="{FILE.replace("&", "&amp;")}{more}"/>', '<geom type="mesh" mesh="a"/>'))

finish()
