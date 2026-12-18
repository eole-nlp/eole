import json
import os
import subprocess
import sys
import tempfile
import unittest

from eole import compile_cache


class TestTritonCacheInitialization(unittest.TestCase):
    def import_eole(self, settings):
        env = os.environ.copy()
        for key in ("EOLE_TORCH_COMPILE", "TRITON_CACHE_DIR", "TRITON_HOME", "TORCHINDUCTOR_CACHE_DIR"):
            env.pop(key, None)
        env.update(settings)
        result = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import eole, json, os, sys; "
                "print(json.dumps([os.environ.get('TRITON_CACHE_DIR'), "
                "'triton' in sys.modules, 'torch' in sys.modules]))",
            ],
            env=env,
            text=True,
        )
        return json.loads(result)

    def test_compile_pins_the_eole_cache_before_optional_imports(self):
        """The cache must be pinned by importing eole, not by importing torch."""
        with tempfile.TemporaryDirectory() as root:
            expected = str(compile_cache.triton_cache_dir({"XDG_CACHE_HOME": root}))
            self.assertEqual(
                self.import_eole({"EOLE_TORCH_COMPILE": "1", "XDG_CACHE_HOME": root}),
                [expected, False, False],
            )

    def test_custom_triton_home(self):
        """TRITON_HOME keeps Triton where it already points, and is pinned there."""
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(
                self.import_eole({"EOLE_TORCH_COMPILE": "1", "TRITON_HOME": "/custom/home", "XDG_CACHE_HOME": root})[0],
                "/custom/home/.triton/cache",
            )

    def test_explicit_cache_is_preserved(self):
        for cache in ("/custom/cache", ""):
            with self.subTest(cache=cache):
                self.assertEqual(self.import_eole({"EOLE_TORCH_COMPILE": "1", "TRITON_CACHE_DIR": cache})[0], cache)

    def test_cache_is_pinned_without_compilation(self):
        """Eager decoding runs Triton kernels too, so the cache is not compile-only."""
        for settings in ({}, {"EOLE_TORCH_COMPILE": "0"}):
            with self.subTest(settings=settings), tempfile.TemporaryDirectory() as root:
                expected = str(compile_cache.triton_cache_dir({"XDG_CACHE_HOME": root}))
                self.assertEqual(
                    self.import_eole({**settings, "XDG_CACHE_HOME": root}),
                    [expected, False, False],
                )


if __name__ == "__main__":
    unittest.main()
