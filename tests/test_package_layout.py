"""The test directory is a regular package, but never part of the distribution.

Local checks may select tests by their module names
(`python -m unittest tests.test_continuous_gpu`). That only resolves to this
directory while `tests` is a regular package: as a namespace package, an
installed `tests` package earlier on `sys.path` wins and the selector fails with
`ModuleNotFoundError`. `setup.py` and `MANIFEST.in` keep it out of the
distribution, so the import name costs nothing to the wheel.
"""

import pathlib

TESTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent


def test_tests_directory_is_a_regular_package():
    assert (TESTS_DIR / "__init__.py").is_file(), (
        "tests/__init__.py keeps `python -m unittest tests.test_x` resolving here; "
        "without it an installed `tests` package shadows this directory"
    )


def test_the_distribution_excludes_the_tests():
    setup_py = (REPO_ROOT / "setup.py").read_text()
    manifest = (REPO_ROOT / "MANIFEST.in").read_text()

    assert 'find_packages(exclude=["tests", "tests.*"])' in setup_py
    assert "prune tests" in manifest


def test_fixture_paths_are_portable():
    import json

    for name in ("test_model", "test_model2", "test_model_lm"):
        directory = TESTS_DIR / name
        for filename in ("vocab.json", "model.00.safetensors"):
            assert (directory / filename).is_file()
        config = json.loads((directory / "config.json").read_text())
        for corpus in config["data"].values():
            for field in ("path_src", "path_tgt"):
                path = pathlib.Path(corpus[field])
                assert not path.is_absolute()
                assert (REPO_ROOT / path).is_file()
