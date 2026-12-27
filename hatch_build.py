"""Builds the library with Zig and puts it into the wheel."""
import glob, importlib.util, os, platform, re, subprocess, sys, tempfile
from hatchling.builders.hooks.plugin.interface import BuildHookInterface

# The target for Zig and the tag of the wheel. Without a version of the system the library would only work on systems as
# new as this one. mujoco-core needs glibc 2.27 itself.
TARGETS = {
    'darwin-arm64': ('aarch64-macos.13.0', 'macosx_13_0_arm64'),
    'linux-x86_64': ('x86_64-linux-gnu.2.27', 'manylinux_2_27_x86_64'),
    'linux-aarch64': ('aarch64-linux-gnu.2.27', 'manylinux_2_27_aarch64'),
}

class Hook(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == 'editable': sys.exit("picovdb-mujoco can't be installed as editable, as its library has to be built. Use `zig build`, see docs/build.md")
        # A library for another MuJoCo than the one that pip installs would only fail at run time.
        named = {v for file in ('build.zig', 'pyproject.toml') for v in re.findall('(?:MUJOCO = "|mujoco-core==)([^"]+)', open(f'{self.root}/{file}', encoding='utf-8').read())}
        if len(named) != 1: sys.exit(f'build.zig and pyproject.toml must name the same version of MuJoCo, but they name {" and ".join(sorted(named))}')
        name = f'{sys.platform}-{platform.machine()}'
        if name not in TARGETS: sys.exit(f"picovdb-mujoco can't be built for {name}, only for {', '.join(TARGETS)}")
        target, tag = TARGETS[name]
        mujoco = importlib.util.find_spec('mujoco').submodule_search_locations[0]
        self.folder = tempfile.TemporaryDirectory()
        zig = [sys.executable, '-m', 'ziglang', 'build', '-Doptimize=ReleaseSafe', '-Dstrip', f'-Dtarget={target}', f'-Dmujoco={mujoco}', '--prefix', self.folder.name]
        if subprocess.run(zig, cwd=self.root).returncode: sys.exit('zig build failed')
        library, = glob.glob(f'{self.folder.name}/picovdb_mujoco/libpicovdb_mujoco.*')
        build_data['force_include'][library] = f'picovdb_mujoco/{os.path.basename(library)}'
        build_data['pure_python'], build_data['tag'] = False, f'py3-none-{tag}'

    def finalize(self, version, build_data, artifact_path): self.folder.cleanup()
