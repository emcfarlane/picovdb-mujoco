"""Prints a .pvdb file as MJCF."""
import argparse, sys
from . import mjcf

parser = argparse.ArgumentParser('python -m picovdb_mujoco', description='Prints a model with a .pvdb file as the shape of a body, and with its mass, to copy the parts from.')
parser.add_argument('file', help='a .pvdb file with one solid')
parser.add_argument('--voxel', type=float, required=True, help='how many metres a voxel is wide, such as 0.005')
parser.add_argument('--density', type=float, default=1000, help='kg for each cubic metre (1000)')
try: print(mjcf(**vars(parser.parse_args())), end='')
except ValueError as e: sys.exit(str(e))
