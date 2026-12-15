"""Exercise the release workflow without CUDA or a GitHub token."""

import os
from pathlib import Path
import subprocess
from unittest.mock import patch
import zipfile

from packaging.requirements import Requirement
import yaml

from tools import wheel_index


ROOT = Path(__file__).resolve().parents[1]


def test_wheel_workflow(tmp_path):
    workflow = yaml.safe_load((ROOT / ".github/workflows/build_wheels.yml").read_text())
    steps = {step["name"]: step.get("run") for step in workflow["jobs"]["build"]["steps"]}
    resolve = steps["Resolve variant tag"]
    for key, value in [("torch_version", "2.15.0"), ("cuda_version", "13.2.1")]:
        resolve = resolve.replace("${{ inputs." + key + " || '" + value + "' }}", value)
    env_file = tmp_path / "env"
    subprocess.run(["sh", "-ec", resolve], env=dict(os.environ, GITHUB_ENV=str(env_file)), check=True)
    env = dict(line.split("=", 1) for line in env_file.read_text().splitlines())
    assert Requirement("torch" + env["TORCH_PIN"]) == Requirement("torch==2.15.*")
    assert env["LOCAL_VERSION"] == "+cu132torch215"

    dist = tmp_path / "dist"
    dist.mkdir()
    version = "1.0" + env["LOCAL_VERSION"]
    with zipfile.ZipFile(dist / f"eole-{version}-cp312-cp312-linux_x86_64.whl", "w") as wheel:
        wheel.writestr("eole/_ops.so", b"")
        wheel.writestr("eole.dist-info/METADATA", f"Version: {version}\nRequires-Dist: torch==2.15.*\n")
    dump = tmp_path / "cuobjdump"
    dump.write_text("#!/bin/sh\necho 'ELF file 1: ops.sm_80.cubin'\necho 'ELF file 2: ops.sm_120.cubin'\n")
    dump.chmod(0o755)
    env.update(PATH=f"{tmp_path}:{os.environ['PATH']}", TORCH_CUDA_ARCH_LIST="8.0 12.0")
    subprocess.run(["sh", "-ec", steps["Verify the wheel"]], cwd=tmp_path, env=dict(os.environ, **env), check=True)


def test_wheel_index():
    asset = dict(name="eole-1.whl", created_at="2026", browser_download_url="https://example.org/eole-1.whl")
    releases = [{"draft": True, "assets": [asset]}, {"assets": [asset, {"name": "other.zip"}]}]
    with patch.object(wheel_index, "list_releases", return_value=releases):
        assert wheel_index.collect_wheels("owner/repo") == [asset]
    assert "eole-1.whl#sha256=abc" in wheel_index.wheel_fragment(dict(asset, digest="sha256:abc"))
