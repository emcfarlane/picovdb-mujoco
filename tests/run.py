# Acceptance tests of the plugin: python run.py [group ...]
# Runs the groups three at a time, each in a process of its own. Prints one line for each, then every failure and note,
# then a total. The exit code is 1 if anything failed. A group also runs alone: python hard.py
#
# Needs Python with mujoco, numpy, trimesh and scikit-image, and these settings in the environment:
#   PYTHONPATH      zig-out, the folder with the package picovdb_mujoco. Leave it out if the package is installed
#   PICOVDB         the picovdb command, which makes the shapes (picovdb, from the PATH)
#   WORK            a folder for shapes and logs, which are used again by the next run (a temporary one). Empty it after a
#                   change of a formula in the tests or of the picovdb command
import os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = ['rest', 'hard', 'slide', 'threads', 'mass', 'bad', 'copies', 'distance', 'rays', 'example', 'asset', 'add', 'package']
MINUTES = 15  # a group that takes longer hangs. On a quiet computer each takes about one, or less

def run(group):
    start, code = time.time(), None
    with open(f'{os.environ["WORK"]}/{group}.log', 'w+') as log:
        try: code = subprocess.run([sys.executable, '-B', f'{HERE}/{group}.py'], stdout=log, stderr=subprocess.STDOUT, timeout=MINUTES * 60).returncode
        except subprocess.TimeoutExpired: pass
        log.seek(0)
        lines = log.read().splitlines()
    passed, failed = (sum(l.startswith(word) for l in lines) for word in ('pass  ', 'FAIL  '))
    more = [l for l in lines if l.startswith(('FAIL  ', 'note  '))]
    if not lines or not lines[-1].endswith(' failed'):  # the last line of every group
        failed += 1
        more += [f'FAIL  {group} ' + (f'did not end in {MINUTES} minutes' if code is None else f'stopped early with exit code {code}') + '. Its last lines:', *('      ' + l for l in lines[-12:])]
    good = code == 0 and not failed
    print(f'{"pass" if good else "FAIL"}  {group:9s}{passed:3d} passed, {failed:2d} failed {time.time() - start:5.0f} s', flush=True)
    return good, more

with tempfile.TemporaryDirectory(prefix='pvdb-tests-') as folder:
    os.environ['WORK'] = os.environ.get('WORK') or folder
    os.makedirs(os.environ['WORK'], exist_ok=True)
    with ThreadPoolExecutor(3) as pool: results = list(pool.map(run, sys.argv[1:] or GROUPS))
print(*(line for _, more in results for line in more), sep='\n')
good = sum(good for good, _ in results)
print(f'{good} of {len(results)} groups passed')
sys.exit(0 if good == len(results) else 1)
