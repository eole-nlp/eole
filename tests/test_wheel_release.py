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


def test_native_key_tracks_build_inputs_only(tmp_path):
    from tools.wheel_ops import native_key

    source = tmp_path / "csrc"
    source.mkdir()
    header = source / "kernel.h"
    header.write_text("first")
    setup = tmp_path / "setup.py"
    setup.write_text("version = '1'\ndef get_ext_modules_and_cmdclass(): return '-O3'")
    key = native_key(tmp_path, "image", "8.0 12.0")
    setup.write_text(setup.read_text().replace("'1'", "'2'"))
    assert native_key(tmp_path, "image", "8.0 12.0") == key
    assert native_key(tmp_path, "new-image", "8.0 12.0") != key
    assert native_key(tmp_path, "image", "8.0") != key
    header.write_text("second")
    assert native_key(tmp_path, "image", "8.0 12.0") != key
    header.write_text("first")
    setup.write_text(setup.read_text().replace("-O3", "-O2"))
    assert native_key(tmp_path, "image", "8.0 12.0") != key


def test_native_reuse_requires_trusted_run(monkeypatch):
    from tools import wheel_ops

    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_SHA", "current")
    item = dict(name="cuda-wheel-key", expired=False, digest="sha256:abc", workflow_run={"id": 1})
    run = dict(
        path=".github/workflows/release.yml",
        conclusion="success",
        head_repository={"full_name": "owner/repo"},
        head_sha="prior",
        event="workflow_dispatch",
    )
    tree = {"tree": {"sha": "same"}}
    responses = {
        "actions/artifacts?name=cuda-wheel-key&per_page=20": {"artifacts": [item]},
        "actions/runs/1": run,
        "git/commits/current": tree,
        "git/commits/prior": tree,
    }
    monkeypatch.setattr(wheel_ops, "api", responses.__getitem__)
    assert wheel_ops.find_artifact(item["name"]) == item
    responses["git/commits/prior"] = {"tree": {"sha": "different"}}
    assert wheel_ops.find_artifact(item["name"]) is None
    run["event"] = "pull_request"
    assert wheel_ops.find_artifact(item["name"]) is None
    run["event"] = "release"
    assert wheel_ops.find_artifact(item["name"]) == item
    for field, value in [("conclusion", "failure"), ("path", "other.yml"), ("head_repository", {"full_name": "fork"})]:
        with patch.dict(run, {field: value}):
            assert wheel_ops.find_artifact(item["name"]) is None
    item["expired"] = True
    assert wheel_ops.find_artifact(item["name"]) is None


def test_native_restore_checks_digest_and_only_copies_extension(tmp_path, monkeypatch):
    import hashlib
    import io

    import pytest
    from tools import wheel_ops

    wheel = io.BytesIO()
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("eole/_ops.so", b"native")
        archive.writestr("eole/__init__.py", b"old version")
    artifact = io.BytesIO()
    with zipfile.ZipFile(artifact, "w") as archive:
        archive.writestr("eole-1.whl", wheel.getvalue())
    data = artifact.getvalue()
    monkeypatch.setattr(wheel_ops, "api", lambda path, binary: data)
    target = tmp_path / "_ops.so"
    with pytest.raises(ValueError, match="digest"):
        wheel_ops.restore({"id": 1, "digest": "wrong"}, target)
    assert not target.exists()
    wheel_ops.restore({"id": 1, "digest": "sha256:" + hashlib.sha256(data).hexdigest()}, target)
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"native"


def test_cache_failure_falls_back_to_compilation(tmp_path, monkeypatch):
    from tools import wheel_ops

    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("GITHUB_ENV", str(tmp_path / "env"))
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.0 12.0")
    monkeypatch.setenv("BUILD_IMAGE", "image")
    with patch.object(wheel_ops, "api", side_effect=subprocess.CalledProcessError(22, "curl")):
        wheel_ops.main()
    assert (tmp_path / "output").read_text().startswith("key=")
    assert not (tmp_path / "env").exists()
