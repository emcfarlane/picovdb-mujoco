# A box without friction slides over a flat field that is turned away from the axes of the voxels, and should keep its
# speed. But MuJoCo 4.2.0 takes some normals from inside the box. They lean and brake, and half of the runs keep less than
# about 40% of the speed. So the number is only written down. The test is MuJoCo's own box, which must keep it all.
from common import *

V = .0005
# condim="1" is needed: with friction="0" and condim="3" MuJoCo uses a friction of 1e-5, and the result is a lottery.
BOX = '<body><freejoint/><geom type="box" size=".004 .004 .004" density="1200" friction="0 0 0" condim="1" priority="1"/></body>'
middle, half = np.array([.22, .14, .38]), (80, 12, 80)
kept = {'a field': [], "MuJoCo's own box": []}
for tilt in ((17, -23), (8, 5)):
    R = turn([1, 0, 0], tilt[0]) @ turn([0, 0, 1], tilt[1])
    reach = np.abs(R) @ half + 1
    file = field(f'slide_{tilt[0]}_{tilt[1]}', turned(box(half), R, middle), middle - reach, middle + reach)
    for ground, geom in {'a field': SDF('g'), "MuJoCo's own box": f'<geom type="box" size="{numbers(np.array(half) * V)}" pos="{numbers(middle * V)}" quat="{numbers(quat(R))}"/>'}.items():
        m = model({'g': (file, V)}, geom + BOX, option=f'timestep=".001" gravity="{numbers(-9.81 * R[:, 1])}"', extra='<default><geom solref=".004 1"/></default>')
        d = mujoco.MjData(m)
        for a in np.arange(8) * np.pi / 4 + .2:
            for speed in (.05, .13):
                way = R @ [np.cos(a), 0, np.sin(a)]
                mujoco.mj_resetData(m, d)
                d.qpos[:3] = (middle + R @ [0, half[1] + 8, 0] - way * 40) * V
                d.qpos[3:] = quat(R @ turn([0, 1, 0], np.degrees(a) * .4))
                steps(m, d, 200)  # comes to rest
                d.qvel[:] = [*way * speed, 0, 0, 0]
                steps(m, d, 300)
                kept[ground].append(np.linalg.norm(d.qvel[:3]) / speed)
for ground, share in kept.items():
    good = sum(.99 < s < 1.01 for s in share)
    detail = f'keeps {np.median(share):.3f} of its speed, at least {min(share):.3f}, at most {max(share):.3f}; {good} of 32 runs keep 99%'
    if ground != 'a field': check(f'a box without friction on {ground}', good == 32, detail)
    else: note(f'a box without friction on {ground}', detail)

finish()
