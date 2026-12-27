"""Loads the plugin into MuJoCo. A module of its own, so that it can run while MuJoCo or this package is half imported."""
import os, sys

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libpicovdb_mujoco' + ('.dylib' if sys.platform == 'darwin' else '.so'))

def load():
    """Any number of times. But MuJoCo refuses a second copy of the file."""
    import mujoco
    try: mujoco.mj_loadPluginLibrary(PATH)
    except mujoco.FatalError as e:
        raise mujoco.FatalError(f'{e}. If MuJoCo was changed: picovdb-mujoco works only with the version that it was built for, and this one is {mujoco.mj_versionString()}') from None
