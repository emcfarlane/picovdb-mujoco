# The installed package, as a user has it: `import mujoco` alone loads the plugin. Guards against a wheel without the
# library, and against an entry point that fails while MuJoCo or the package is only half imported, which depends on what
# is imported first. So each try is a new process, without the settings of the tests.
import importlib.metadata
from common import *
try: importlib.metadata.version('picovdb-mujoco')
except importlib.metadata.PackageNotFoundError:
    note('the installed package', "NOT TESTED, as picovdb-mujoco isn't installed")
    check('nothing to test', True)
    finish()

ENV = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
def python(*args):
    """For an entry point that fails MuJoCo only gives a warning, and with -W error nothing at all. So look for the warning."""
    r = subprocess.run([sys.executable, '-B', '-W', 'always::RuntimeWarning', *args], capture_output=True, text=True, timeout=600, env=ENV)
    return r.returncode == 0 and not r.stderr, r.stdout, ' '.join(r.stderr.split())[:500] or f'exit code {r.returncode}'

bowl()
MODEL = '''
m = mujoco.MjModel.from_xml_string("""<mujoco>
  <asset><model name="bowl" content_type="model/pvdb" file="bowl.pvdb?voxel=0.005&amp;density=700"/></asset>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 0.5"><freejoint/><attach model="bowl" body="shape" prefix="bowl_"/></body>
    <body pos="0 0 1"><freejoint/><geom type="sphere" size="0.03"/></body>
  </worldbody>
</mujoco>""")
d = mujoco.MjData(m)
while d.time < 3: mujoco.mj_step(m, d)
print(*d.xpos[3] - d.xpos[1])
'''
for imports in ('mujoco', 'mujoco, picovdb_mujoco', 'picovdb_mujoco, mujoco'):
    good, out, wrong = python('-c', f'import {imports}{MODEL}')
    at = np.array(out.split(), float) if good else None
    check(f'a ball lies in the bowl after "import {imports}"', good and np.abs(at - [0, 0, .13]).max() < .02, f'{at.round(3)} m from the origin of the bowl (0 0 0.13, 0.02 either way)' if good else wrong)
good, out, wrong = python('-m', 'picovdb_mujoco', 'bowl.pvdb', '--voxel', '0.005')
check('python -m picovdb_mujoco prints a model', good and '<body name="shape"' in out, f'{len(out)} letters' if good else wrong)
# As with a library for another MuJoCo, which finds none of its name.
good, out, wrong = python('-c', """
import mujoco, picovdb_mujoco.library as library
library.PATH = 'nowhere'
try: library.load()
except mujoco.FatalError as e: print(e)
""")
check("a library that can't be loaded names the version of MuJoCo", good and f'this one is {mujoco.mj_versionString()}' in out, ' '.join(out.split())[-200:] if good else wrong)
finish()
