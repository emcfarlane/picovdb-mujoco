# Makes hull.png and field.png for the README: the same things at rest on the bowl of models/, first on MuJoCo's convex
# hull of it and then on the .pvdb. Run: PYTHONPATH=zig-out python docs/picture.py
import os
import mujoco, numpy as np, picovdb_mujoco
from PIL import Image

HERE, WIDTH, HEIGHT = os.path.dirname(os.path.abspath(__file__)), 800, 600
Geom = mujoco.mjtGeom
KINDS = [  # the colours differ in lightness too, for people who are colour blind
    dict(type=Geom.mjGEOM_SPHERE, size=[.03, 0, 0], rgba=[.13, .36, .62, 1]),
    dict(type=Geom.mjGEOM_BOX, size=[.024] * 3, rgba=[.8, .38, .18, 1]),
    dict(type=Geom.mjGEOM_CAPSULE, size=[.018, .024, 0], rgba=[.95, .82, .38, 1])]

spec = mujoco.MjSpec()
spec.option.noslip_iterations = 10  # without it the heap creeps by 1 to 2 mm a second
spec.visual.global_.offwidth, spec.visual.global_.offheight = 2 * WIDTH, 2 * HEIGHT
spec.visual.quality.shadowsize = 8192  # sharp shadows
light = spec.visual.headlight
light.ambient, light.diffuse, light.specular = [.35] * 3, [.25] * 3, [0] * 3  # soft, and no glare in the hollow
world = spec.worldbody
# From above, so that the shadows on the bowl show how far below the things it is.
world.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, 0, 1], dir=[.1, .1, -1], diffuse=[.6] * 3, specular=[.1] * 3)
world.add_geom(type=Geom.mjGEOM_PLANE, size=[3, 3, .1], rgba=[.5, .55, .6, 1])
bowl = world.add_body(pos=[0, 0, .22], quat=[1, 1, 0, 0])  # in the file y is up
field = picovdb_mujoco.add(spec, bowl, f'{HERE}/../models/bowl.pvdb', voxel=.005)
field.name, field.rgba = 'field', [.8, .78, .75, 1]
for i in range(12):  # 3 in the middle and a ring of 9, just above the rim
    radius, turn = (.055, np.radians(80 + 120 * i)) if i < 3 else (.14, np.radians(40 * i))
    c, s = np.cos(turn / 2), np.sin(turn / 2)
    body = world.add_body(pos=[radius * np.cos(turn), radius * np.sin(turn), .3], quat=[c, c, s, s])  # the capsules lie
    body.add_freejoint()
    body.add_geom(condim=6, friction=[.5, .01, .01], **KINDS[i % 3])  # with rolling friction, so that balls stop

# The other bowl is an ordinary mesh, of the triangles that MuJoCo made from the field. So both look the same.
model = spec.compile()
at = model.geom('field').id
spec.add_mesh(name='hull', uservert=model.mesh_vert.ravel(), userface=model.mesh_face.ravel())
bowl.add_geom(name='hull', type=Geom.mjGEOM_MESH, meshname='hull', pos=model.geom_pos[at], quat=model.geom_quat[at], rgba=field.rgba)
model = spec.compile()

camera = mujoco.MjvCamera()
camera.lookat, camera.distance, camera.azimuth, camera.elevation = [0, 0, .11], .68, 90, -52
for name, other in ('hull', 'field'), ('field', 'hull'):
    for geom, touches, group in (model.geom(name), 1, 0), (model.geom(other), 0, 3):  # MuJoCo doesn't draw group 3
        geom.contype, geom.conaffinity, geom.group = touches, touches, group
    data = mujoco.MjData(model)
    while data.time < 10: mujoco.mj_step(model, data)
    with mujoco.Renderer(model, 2 * HEIGHT, 2 * WIDTH) as renderer:
        renderer.update_scene(data, camera)
        Image.fromarray(renderer.render()).resize((WIDTH, HEIGHT), Image.LANCZOS).save(f'{HERE}/{name}.png', optimize=True)
