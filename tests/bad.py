# Bad settings, damaged files, files that change, many files, and memory. Guards against: numbers and bytes that are
# used unchecked (a crash, or a model that is wrong without a word), messages that don't say what to mend, warnings where
# nothing is wrong, a table with a fixed number of files or without a lock, a file that is known by its name only, fields
# that are never freed or freed too early, and threads that wait for a file that they don't need.
# Each part runs in a process of its own, as a crash must not end the others: this file starts itself with arguments.
import gc, json, threading, time
from common import *

V = .005
def saying(result):
    print('RESULT ' + json.dumps(result))
    sys.exit(0)

def build(file, voxel, x=''):
    """Makes a model from what may be nonsense, and tries it."""
    ball_above = '<body pos="0 0 .3"><freejoint/><geom type="sphere" size=".03"/></body>'
    try:
        xml = f'<config key="file" value="{file}"/><config key="x" value="{x}"/>' + (f'<config key="voxel" value="{voxel}"/>' if voxel != 'missing' else '')
        m = mujoco.MjModel.from_xml_string(f'<mujoco><extension><plugin plugin="{NAME}"><instance name="g">{xml}</instance></plugin></extension><asset><mesh name="g"><plugin instance="g"/></mesh></asset><worldbody>{SDF("g")}{ball_above}</worldbody></mujoco>')
        steps(m, mujoco.MjData(m), 100)
    except Exception as e: return {'error': str(e)}
    return {'error': None}

def replaced():
    """A file is written anew, in place, while a model uses it."""
    file, other = WORK + '/bad_changing.pvdb', field('bad_ball', ball(12), (-12, -12, -12), (12, 12, 12))
    shutil.copyfile(field('bad_block', box((20, 6, 6)), (-20, -6, -6), (20, 6, 6)), file)
    def ask(m, d, x): return round(look_up(m, d, 0, [[x * V, 0, 0]])[0][0] / V, 1)
    before = model({'g': (file, V)}, SDF('g'))
    data = mujoco.MjData(before)
    first = ask(before, data, 19)
    shutil.copyfile(other, file)
    after = model({'g': (file, V)}, SDF('g'))
    return {'a voxel inside the end of the block': first, 'the same model after the change': ask(before, data, 19),
        'a new model a voxel inside the ball': ask(after, mujoco.MjData(after), 11), 'its half length': round(float(after.geom_aabb[0][3] / V), 1)}

def lost():
    """While MuJoCo samples a file for its mesh, the file is replaced and then closed. The shape is two balls far apart:
    samples that are lost from between them on leave no hole behind."""
    balls = field('bad_two_balls', both(ball(90, (-200, 0, 0)), ball(90, (200, 0, 0))), (-290, -90, -90), (290, 90, 90), step=1.7)
    file, small = WORK + '/bad_lost.pvdb', model({'g': (WORK + '/bad_block.pvdb', V)}, SDF('g'))
    shutil.copyfile(balls, file)
    start = time.perf_counter()
    model({'g': (file, V)}, SDF('g'))
    takes = time.perf_counter() - start
    def lose(wait, done):
        time.sleep(wait)
        shutil.copyfile(balls, file + '.new')
        os.replace(file + '.new', file)
        while not done.is_set():
            # The plate was used last, so it stays open. A new mjData closes what is too much with it, if it is not in use at
            # this moment, and so it takes some tries.
            picovdb_mujoco.mass(plate(), V)
            mujoco.MjData(small)
    out = {'right': 0, 'wrong': 0, 'errors': []}
    # Whether the file is closed at the right moment is a matter of luck, so go on until it was, for 5 minutes at most.
    i, end = 0, time.perf_counter() + 300
    while i < 16 or (not out['errors'] and time.perf_counter() < end):
        done = threading.Event()
        thread = threading.Thread(target=lose, args=[takes * (i % 16) / 16, done])
        i += 1
        thread.start()
        try: m = model({'g': (file, V)}, SDF('g'))
        except ValueError as e: out['errors'].append(' '.join(str(e).split()))
        else: out['right' if np.allclose(m.geom_aabb[0] / V, [0, 0, 0, 290, 90, 90], atol=3) else 'wrong'] += 1
        done.set()
        thread.join()
    return out

def faults():
    """What the plugin warns of when a mjData is made, for models that compile but are wrong, and for some that only look so.
    MuJoCo writes a warning to a file in the current folder."""
    os.makedirs(WORK + '/bad_faults', exist_ok=True)
    os.chdir(WORK + '/bad_faults')
    def said(m):
        if os.path.exists('MUJOCO_LOG.TXT'): os.remove('MUJOCO_LOG.TXT')
        mujoco.MjData(m)
        return ' '.join(open('MUJOCO_LOG.TXT').read().split()) if os.path.exists('MUJOCO_LOG.TXT') else ''
    def matrix(q): R = np.empty(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)
    PLANE, FREE = '<geom type="plane" size="1 1 .1" {}/>', '<freejoint/>'
    def world(files, bodies, assets='', mesh='', pair=''):
        """Files: name -> (file, the point of it, in metres, that is the origin of its geoms)."""
        config = lambda file, at: ''.join(f'<config key="{k}" value="{v}"/>' for k, v in {'file': file, 'voxel': V, **dict(zip('xyz', at))}.items())
        return mujoco.MjModel.from_xml_string(f'<mujoco><extension><plugin plugin="{NAME}">' + ''.join(f'<instance name="{n}">{config(*f)}</instance>' for n, f in files.items()) + '</plugin></extension><asset>'
            + ''.join(f'<mesh name="{n}" {mesh}><plugin instance="{n}"/></mesh>' for n in files) + f'{assets}</asset><worldbody>{bodies}</worldbody><contact>{pair}</contact></mujoco>')
    def shape(file, at=(0, 0, 0), pos=None, joint=FREE, plane=PLANE.format(''), mesh='', more='', frame='', pair=''):
        """One moving shape on a plane. Its geom is where the file has it, if it has no other pos."""
        geom = SDF('g', f'pos="{numbers(at if pos is None else pos)}" name="shape" {more}')
        return world({'g': (file, at)}, f'{plane}<body>{joint}<inertial pos="{numbers(at)}" mass="5" diaginertia=".2 .2 .2"/><frame {frame}>{geom}</frame></body>', mesh=mesh, pair=pair)

    block, file = box((20, 6, 6)), WORK + '/bad_stale.pvdb'
    shutil.copyfile(field('bad_block', block, (-20, -6, -6), (20, 6, 6)), file)
    m = shape(file)
    out = {'the same file': said(m)}
    shutil.copyfile(field('bad_block_bump', both(block, box((3, 3, 3), (10, 0, 7))), (-20, -6, -6), (20, 6, 10)), file)
    out['a file with a new bump'] = said(m)
    shutil.copyfile(field('bad_block_beside', both(block, box((4, 4, 4), (0, 20, 0))), (-20, -6, -6), (20, 24, 6)), file)
    out['a file with a new part beside the old ones'] = said(m)
    shutil.copyfile(field('bad_block_groove', without(block, box((4, 7, 4), (0, 0, 6))), (-20, -6, -6), (20, 6, 6)), file)
    out['a file with a new groove'] = said(m)
    out['refpos'] = said(shape(file, mesh='refpos=".05 0 0"'))
    # The box of the file is up to a voxel too large, which is much for a small shape.
    out['a ball of 6 voxels'] = said(shape(field('bad_small', ball(3, (.3, .2, .4)), (-3, -3, -3), (4, 4, 4)), np.array([.3, .2, .4]) * V))
    # The samples are some 7 voxels apart, and most miss the antenna.
    R = turn([1, 1, 0], 4)
    antenna = field('bad_antenna', turned(both(box((40, 30, 30)), box((1.2, 1.2, 500), (0, 0, 520))), R), (-50, -40, -40), (90, 40, 1030), step=1.13)
    out['a part that MuJoCo misses'] = said(shape(antenna, joint=''))
    two = {'g': (WORK + '/bad_block.pvdb', (0, 0, 0)), 'h': (bowl(), (0, 0, 0))}
    out['the mesh of another file on the second geom'] = said(world(two, SDF('g') + '<geom type="sdf" mesh="h"><plugin instance="g"/></geom>'))
    out['the right mesh on both'] = said(world(two, SDF('g') + SDF('h')))
    out['type="mesh"'] = said(world({'g': two['g']}, '<geom type="mesh" mesh="g"><plugin instance="g"/></geom>'))
    fields = ''.join(f'<hfield name="f{i}" nrow="2" ncol="2" size="1 1 1 1" elevation="0 0 0 1"/>' for i in range(300))
    out['a height field with the plugin'] = said(world({'g': two['g']}, '<geom type="hfield" hfield="f299"><plugin instance="g"/></geom>', assets=fields))

    # The bowl stands on the origin of its file. With that as the origin of the geom it sinks by some tenths of a mm, and
    # with a point under it by a centimetre.
    out['the origin at the foot'] = said(shape(bowl()))
    under = np.array([0, 0, -2 * V])
    foot = shape(bowl(), under)
    out['the origin under the foot'] = said(foot)
    def given(text):
        """The three points of the warning: x y z, how far to move the geom along its own axes, and its new pos."""
        return [np.array(text.split(words)[1].replace(',', ' ').split()[:3], float) for words in ('centre of mass, ', 'of this instance by ', 'of this one is then ')]
    at, _, pos = given(out['the origin under the foot'])
    good = shape(bowl(), at, pos)
    out['the origin that the warning gives'] = said(good)
    for name, m in (('sinks with the origin under the foot', foot), ('sinks with the origin that the warning gives', good)):
        d = mujoco.MjData(m)
        settle(m, d, 3)
        out[name] = round(-d.xpos[1, 2] * 1e3, 2)
    # The same for a geom with a place and a turn in its body, and for one in a frame too: the shape must stay there.
    place, more, out['moves the shape by'] = np.array([.3, .1, 0]), 'quat=".5 .5 .5 .5"', []
    for name, frame in (('with a pos and a quat', ''), ('in a frame', 'pos=".1 0 .2" quat=".9 .1 .3 0"')):
        m = shape(bowl(), under, place, more=more, frame=frame)
        out[f'under the foot, {name}'] = said(m)
        at, step, pos = given(out[f'under the foot, {name}'])
        if frame: pos = place + matrix([.5, .5, .5, .5]) @ step
        moved = shape(bowl(), at, pos, more=more, frame=frame)
        out[f'what the warning gives {name}'] = said(moved)
        start = [m.geom_pos[1] - matrix(m.geom_quat[1]) @ x for m, x in ((m, under), (moved, at))]
        out['moves the shape by'].append(float(np.abs(start[1] - start[0]).max() * 1e3))

    out['under the foot, but it stands still'] = said(shape(bowl(), under, joint=''))
    out['the foot, but moved by hand'] = said(world({'g': (bowl(), (0, 0, 0))}, PLANE.format('') + f'<body mocap="true">{SDF("g")}</body>'))
    out['under the foot, but there is no plane'] = said(shape(bowl(), under, plane=''))
    out['under the foot, but the plane touches nothing'] = said(shape(bowl(), under, plane=PLANE.format('contype="0" conaffinity="0"')))
    out['under the foot, but the shape touches nothing'] = said(shape(bowl(), under, more='contype="0" conaffinity="0"'))
    out['under the foot, and a pair with the plane'] = said(shape(bowl(), under, plane=PLANE.format('name="floor"'), more='contype="0" conaffinity="0"', pair='<pair geom1="floor" geom2="shape"/>'))
    # A thin mast on a wide plate: its centre of mass is 2% above the foot, and right all the same.
    mast = field('bad_mast', both(box((80, 80, 2)), box((1.5, 1.5, 60), (0, 0, 62))), (-80, -80, -2), (80, 80, 122), step=.83)
    out['a centre of mass close to the foot'] = said(shape(mast, [0, 0, 1080 * 62 / (102400 + 1080) * V]))
    column = field('bad_column', box((10, 10, 100), (0, 0, 98)), (-10, -10, -2), (10, 10, 198))
    out['the origin 2 voxels above the foot of a column'] = said(shape(column))
    return out

def many():
    """One model with 100 files, in 5 lengths."""
    lengths = [12, 20, 28, 36, 44]
    fields = {}
    for i in range(100):
        a = lengths[i % 5]
        fields[f'f{i}'] = (f'{WORK}/bad_many_{i}.pvdb', V)
        shutil.copyfile(field(f'rod{a}', box((a, 3, 3)), (-a, -3, -3), (a, 3, 3)), fields[f'f{i}'][0])
    try: m = model(fields, ''.join(SDF(n) for n in fields))
    except ValueError as e: return {'error': str(e)}
    d = mujoco.MjData(m)
    # A voxel inside the end of each rod: its own file must answer.
    off = [abs(look_up(m, d, i, [[(lengths[i % 5] - 1) * V, 0, 0]])[0][0] / V + 1) for i in range(100)]
    return {'error': None, 'wrong': int(sum(o > .2 for o in off)), 'wrong meshes': int((np.abs(m.geom_aabb[:, 3] / V - np.tile(lengths, 20)) > 1).sum())}

def plate(): return field('bad_plate', box((250, 250, 4)), (-250, -250, -4), (250, 250, 4), step=1.13)
def memory():
    """Models with a new file each, one after the other: how large the process is after each, in MB. The first eight are
    not counted, so a plugin may keep a few files open that nobody uses: the compiler never says when it is done with one."""
    sizes = []
    for i in range(24):
        file = f'{WORK}/bad_memory_{i}.pvdb'
        shutil.copyfile(plate(), file)
        m = model({'g': (file, V)}, SDF('g'))
        d = mujoco.MjData(m)
        mujoco.mj_step(m, d)
        del m, d
        gc.collect()
        os.remove(file)
        sizes.append(process_size())
    return sizes

def episodes():
    """A new mjData for each episode, and none in between, of a model with two files of 55 MB: how long each takes, in ms of
    CPU time. MuJoCo doesn't say that the model is still there, and more than 64 MB don't stay open without use."""
    files = {f'g{i}': (f'{WORK}/bad_episodes_{i}.pvdb', V) for i in range(2)}
    for file, _ in files.values(): shutil.copyfile(plate(), file)
    m = model(files, ''.join(SDF(n) for n in files))
    def make():
        start = time.thread_time()
        mujoco.MjData(m)
        return (time.thread_time() - start) * 1e3
    return [make() for _ in range(6)]

def waits():
    """Makes and deletes a mjData every 5 ms while another thread makes a model from a large file: how long that took, and
    the longest time to make one and to delete one, in ms."""
    m, file = model({'g': (bowl(), V)}, SDF('g')), WORK + '/bad_waits.pvdb'
    shutil.copyfile(plate(), file)
    d, longest = mujoco.MjData(m), [0, 0]
    thread, start = threading.Thread(target=model, args=({'g': (file, V)}, SDF('g'))), time.perf_counter()
    thread.start()
    while thread.is_alive():
        times = [time.perf_counter()]
        new = mujoco.MjData(m)
        times.append(time.perf_counter())
        del d
        times.append(time.perf_counter())
        d = new
        del new
        longest = np.maximum(longest, np.diff(times))
        time.sleep(.005)
    thread.join()
    return {'model': (time.perf_counter() - start) * 1e3, 'make': longest[0] * 1e3, 'delete': longest[1] * 1e3}

def read_only():
    """Reads 24 models with a file of 55 MB each and compiles none: how much larger the process is after that, in MB."""
    before = process_size()
    for i in range(24):
        file = f'{WORK}/bad_read_{i}.pvdb'
        shutil.copyfile(plate(), file)
        mujoco.MjSpec.from_string(f'<mujoco><asset><model name="a" content_type="model/pvdb" file="{file}?voxel=0.005"/></asset></mujoco>')
        os.remove(file)
    return process_size() - before

def gone(kind):
    """The file is deleted after the model is made. MuJoCo's batches go on when a plugin has no data."""
    file = WORK + '/bad_gone.pvdb'
    shutil.copyfile(bowl(), file)
    m = model({'g': (file, V)}, SDF('g') + '<body pos="0 0 .3"><freejoint/><geom type="sphere" size=".03"/></body>')
    os.remove(file)
    try:
        if kind == 'batch':
            from mujoco import batch
            b = batch.Batch(m, 2)
            for _ in range(100): b.step()
        else: mujoco.MjData(m)
    except Exception as e: return {'error': str(e)}
    return {'error': None}

if sys.argv[1:]: saying({'build': build, 'replaced': replaced, 'many': many, 'memory': memory, 'episodes': episodes, 'waits': waits, 'read_only': read_only, 'faults': faults, 'lost': lost, 'gone': gone}[sys.argv[1]](*sys.argv[2:]))


def child(*args):
    """What a part returned, or None if it crashed, and all it wrote."""
    r = subprocess.run([sys.executable, '-B', __file__, *args], capture_output=True, text=True, timeout=600)
    line = next((l for l in r.stdout.splitlines() if l.startswith('RESULT ')), None)
    return json.loads(line[7:]) if line and r.returncode == 0 else None, f'{r.stdout}\n{r.stderr}', f'the process died with {r.returncode}'

good = bowl()
result, _, died = child('build', good, str(V))
check('a good file makes a model', result == {'error': None}, result or died)

text, cut, empty = (f'{WORK}/bad_{n}.pvdb' for n in ('text', 'cut', 'empty'))
open(text, 'w').write('This is no .pvdb file.\n' * 100)
open(cut, 'wb').write(open(good, 'rb').read()[:os.path.getsize(good) // 2])
open(empty, 'wb').close()
for name, file, voxel in [
    ('a missing file', WORK + '/bad_nowhere.pvdb', V), ('a folder in place of a file', WORK, V), ('a file with text', text, V), ('half of a .pvdb', cut, V), ('an empty file', empty, V),
    ('voxel missing', good, 'missing'), ('voxel 0', good, 0), ('voxel -0.005', good, -.005), ('voxel abc', good, 'abc'), ('voxel "5 mm", which starts like a number', good, '5 mm'), ('voxel nan', good, 'nan'), ('voxel inf', good, 'inf')]:
    result, wrote, died = child('build', file, str(voxel))
    if result is None: check(name, False, died)
    elif result['error'] is None: check(name, False, 'made a model without a word')
    else:
        words = ['voxel'] if 'voxel' in name else ["'file'", os.path.basename(file)]
        named = any(w in wrote.replace('RESULT', '') for w in words)
        check(name, named, ('says ' if named else f'the message names none of {words}: ') + ' '.join(result['error'].split())[:150])

result, wrote, died = child('build', good, str(V), '1 m')
check('x "1 m"', result and result['error'] and "'x'" in wrote, f'says {result["error"]}' if result else died)

for kind, right in (('data', lambda e: e), ('batch', lambda e: not e)):
    result, wrote, died = child('gone', kind)
    check(f'a {kind} of a model whose file is gone', result and right(result['error']) and 'bad_gone.pvdb' in wrote, f'{result}, and it {"names" if "bad_gone.pvdb" in wrote else "does not name"} the file' if result else died)
result, _, died = child('replaced')
check('a file that is replaced on disk is read again, and older models keep theirs', result and list(result.values()) == [-1, -1, -1, 12], result or died)
result, _, died = child('many')
check('100 files in one model', result == {'error': None, 'wrong': 0, 'wrong meshes': 0}, result or died)
plate()  # made here, as what that takes would hide what the models take
result, _, died = child('memory')
grows = result and (np.mean(result[-4:]) - np.mean(result[8:12])) / 14
check('memory comes back when the models are gone', result and grows < 10, f'{grows:.1f} MB more for each model (10; the field alone takes about 55), {result[-1]:.0f} MB in the end' if result else died)
result, _, died = child('episodes')
check('a new mjData of a model with large files reads none again', result and max(result) < 50, f'{max(result):.1f} ms at most (50; to read one file takes over 200)' if result else died)
result, _, died = child('waits')
check('making and deleting a mjData does not wait while a file is read', result and max(result['make'], result['delete']) < .1 * result['model'], f'{result["make"]:.1f} and {result["delete"]:.1f} ms at most, while another thread made a model in {result["model"]:.0f} ms (a tenth of that)' if result else died)
result, _, died = child('read_only')
check('models that are read and never compiled keep at most 1 GB open', result and result < 1150, f'{result:.0f} MB more after 24 files of 55 MB (1150)' if result else died)

field('bad_block', box((20, 6, 6)), (-20, -6, -6), (20, 6, 6))
result, _, died = child('lost')
check('a file that is replaced and closed while MuJoCo makes its mesh gives an error, and no half a mesh', result and not result['wrong'] and result['errors'] and all('it was replaced' in e for e in result['errors']), f'{result["right"]} right, {result["wrong"]} wrong, {len(result["errors"])} refused: {sorted(set(result["errors"]))}'[:400] if result else died)

result, _, died = child('faults')
if not result: check('warnings of models that are wrong', False, died)
else:
    sinks = [result.pop('sinks with the origin under the foot'), result.pop('sinks with the origin that the warning gives')]
    check('the origin that the warning gives is right', sinks[1] < .5 < 2 < sinks[0], f'the bowl sinks by {sinks[1]} mm (.5) and not {sinks[0]}')
    moves = result.pop('moves the shape by')
    check('the pos that the warning gives leaves the shape where it is', max(moves) < .01, f'{max(moves):.5f} mm off (.01)')
    other = 'has another mesh'
    expected = {'a file with a new bump': other, 'a file with a new part beside the old ones': other, 'a file with a new groove': other, 'refpos': other, 'a part that MuJoCo misses': other, 'the mesh of another file on the second geom': other,
        'type="mesh"': 'Set type="sdf"', 'a height field with the plugin': 'Set type="sdf"', **dict.fromkeys(['the origin at the foot', 'the origin under the foot', 'under the foot, with a pos and a quat', 'under the foot, in a frame', 'under the foot, and a pair with the plane'], 'centre of mass')}
    for name, wrote in result.items():
        words = expected.get(name)
        check(f'{name}: ' + ('a warning' if words else 'no warning'), words in wrote and wrote.count('WARNING') == 1 if words else not wrote, wrote[:300] or 'silent')

finish()
