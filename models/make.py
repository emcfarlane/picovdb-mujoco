# Makes bowl.pvdb for bowl.xml: half of a hollow ball that opens along y. So the example shows how to turn a file with y up.
# Run: python models/make.py <the picovdb command>
import os, subprocess, sys, tempfile
import numpy as np, trimesh
from skimage.measure import marching_cubes

STEP = .41  # voxels between two samples of the formula. It doesn't divide 1, so that the triangles favour no voxel
axes = [np.arange(low, 48, STEP) for low in (-48, -48, -48)]
x, y, z = np.meshgrid(*axes, indexing='ij', sparse=True)
r = np.sqrt(x * x + z * z)
wall = np.where(y > 0, np.sqrt((r - 40) ** 2 + y * y), np.abs(np.sqrt(r * r + y * y) - 40)) - 4  # 8 thick, with a round rim
points, faces, _, _ = marching_cubes(wall, 0, spacing=(STEP,) * 3)
mesh = trimesh.Trimesh(points - 48, faces)
if mesh.volume < 0: mesh.invert()
with tempfile.TemporaryDirectory() as folder:
    mesh.export(f'{folder}/bowl.stl')
    subprocess.run([sys.argv[1], 'mesh', '--voxel', '1', '--width', '6', '--type', 'u16', f'{folder}/bowl.stl', os.path.join(os.path.dirname(__file__), 'bowl.pvdb')], check=True)
