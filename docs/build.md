# Build and test

You need Zig 0.17.1, and a Python environment with `mujoco==4.2.0 numpy trimesh scikit-image`. The first build prints nothing for a minute or two.

## Build the library

```sh
zig build -Doptimize=ReleaseSafe -Dmujoco="$(python -c 'import mujoco, os; print(os.path.dirname(mujoco.__file__))')"
```

This command puts the Python package, with the library in it, into `zig-out/picovdb_mujoco`.

## Run the tests

1. Test the lookup and the table of files, without MuJoCo:

	```sh
	zig build test -Doptimize=ReleaseSafe
	```

2. Build the `picovdb` command, which makes the shapes for the other tests:

	```sh
	zig build command -Doptimize=ReleaseSafe
	```

3. Run the tests in MuJoCo, which take a few minutes:

	```sh
	export PYTHONPATH="$PWD/zig-out" PICOVDB="$PWD/zig-out/bin/picovdb"
	python tests/run.py
	```

4. Print the numbers of the README:

	```sh
	python tests/speed.py
	```

GitHub runs the tests for each push, but only on Linux. After a change to the plugin, run them on a Mac by hand too.

## Build a wheel

```sh
pip wheel . --no-deps -w dist
pip install --force-reinstall --no-deps dist/*.whl
```

`dist` must hold only one version. To test the installed package, run `unset PYTHONPATH` first.

## Change the version of MuJoCo

1. Change the version in `build.zig` and in both places in `pyproject.toml`. `pip wheel` stops if they differ.
2. Raise the version in `build.zig.zon`. Without that, pip keeps an installed plugin of the same version.
3. Run all tests, because MuJoCo changes how it treats SDFs between versions.
