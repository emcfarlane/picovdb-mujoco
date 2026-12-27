# The example in models/, and the first model of the README. Guards against one that no longer runs, and against a bowl
# that opens to the wrong side.
import re
from common import *

HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
m = mujoco.MjModel.from_xml_path(HOME + '/models/bowl.xml')
d = mujoco.MjData(m)
moved = settle(m, d) * 1e3
for name in ('ball 1', 'ball 2'):
    p = d.body(name).xpos
    # The inside of the bowl is a ball of 36 voxels around its middle, and the ball is 6 voxels large.
    away = np.linalg.norm(p - [0, 0, .22]) / .005
    check(f'{name} lies in the bowl', p[2] < .22 and away < 30.2 and moved < 5, f'{away:.2f} voxels from the middle (30 at the wall), {p[2] * 1e3:.0f} mm high (under 220), moves {moved:.1f} mm in the last half second (5)')

text = re.search('```xml\n(.*?)```', open(HOME + '/README.md', encoding='utf-8').read(), re.S)[1]
text = text.replace('"bowl.pvdb?', '"bowl_y.pvdb?')  # the tests have another bowl.pvdb there
shutil.copyfile(HOME + '/models/bowl.pvdb', WORK + '/bowl_y.pvdb')
open(WORK + '/readme.xml', 'w').write(text)
m = mujoco.MjModel.from_xml_path(WORK + '/readme.xml')
d = mujoco.MjData(m)
moved = settle(m, d) * 1e3
bowl, p = d.body('bowl_shape'), d.xpos[-1]
away, up = np.linalg.norm(p - bowl.xpos) / .005, bowl.xmat.reshape(3, 3)[2, 1]
check('the ball lies in the bowl of the README', away < 30.2 and up > .99 and moved < 5, f'{away:.2f} voxels from the middle (30 at the wall), the bowl is turned up by {up:.3f} (1), moves {moved:.1f} mm in the last half second (5)')
finish()
