"""Exercise the release workflow without CUDA or a GitHub token."""

import os
from pathlib import Path
import subprocess
from unittest.mock import patch
import zipfile

from packaging.requirements import Requirement
import pytest
import yaml

from tools import wheel_index

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("minor", [15, 16])
def test_wheel_workflow(tmp_path, minor):
    workflow = yaml.safe_load((ROOT / ".github/workflows/build_wheels.yml").read_text())
    steps = {step["name"]: step.get("run") for step in workflow["jobs"]["build"]["steps"]}
    resolve = steps["Resolve variant tag"]
    env_file = tmp_path / "env"
    env = dict(os.environ, GITHUB_ENV=str(env_file), EXPECTED_TORCH=f"2.{minor}.0", EXPECTED_CUDA="13.2.1")
    subprocess.run(["sh", "-ec", resolve], env=env, check=True)
    env = dict(line.split("=", 1) for line in env_file.read_text().splitlines())
    assert Requirement("torch" + env["TORCH_PIN"]) == Requirement(f"torch==2.{minor}.*")
    assert env["LOCAL_VERSION"] == f"+cu132torch2{minor}"

    dist = tmp_path / "dist"
    dist.mkdir()
    version = "1.0" + env["LOCAL_VERSION"]
    with zipfile.ZipFile(dist / f"eole-{version}-cp312-cp312-linux_x86_64.whl", "w") as wheel:
        wheel.writestr("eole/_ops.so", b"")
        wheel.writestr("eole.dist-info/METADATA", f"Version: {version}\nRequires-Dist: torch==2.{minor}.*\n")
    dump = tmp_path / "cuobjdump"
    dump.write_text("#!/bin/sh\necho 'ELF file 1: ops.sm_80.cubin'\necho 'ELF file 2: ops.sm_120.cubin'\n")
    dump.chmod(0o755)
    env.update(PATH=f"{tmp_path}:{os.environ['PATH']}", TORCH_CUDA_ARCH_LIST="8.0 12.0")
    subprocess.run(["sh", "-ec", steps["Verify the wheel"]], cwd=tmp_path, env=dict(os.environ, **env), check=True)


@pytest.mark.parametrize(
    "torch_version,cuda_version", [("2.15.0", "13.2.1"), ("2.16.0", "13.2.1"), ("2.16.0", "13.4.3")]
)
def test_cuda_build_image_matches_variant(tmp_path, torch_version, cuda_version):
    jobs = yaml.safe_load((ROOT / ".github/workflows/build_wheels.yml").read_text())["jobs"]
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        f'test "$4" = ghcr.io/eole-nlp/eole-base:torch{torch_version}-ubuntu24.04-cuda{cuda_version} || exit 1\n'
        f"echo Digest: sha256:{'a' * 64}\n"
    )
    docker.chmod(0o755)
    outputs = tmp_path / "outputs"
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        GITHUB_OUTPUT=str(outputs),
        TORCH_VERSION=torch_version,
        CUDA_VERSION=cuda_version,
    )
    subprocess.run(["bash", "-ec", jobs["image"]["steps"][0]["run"]], env=env, check=True)
    values = dict(line.split("=", 1) for line in outputs.read_text().splitlines())
    assert values == {"ref": "ghcr.io/eole-nlp/eole-base@sha256:" + "a" * 64}


def test_wheel_artifacts_are_specific_to_the_build(tmp_path):
    jobs = yaml.safe_load((ROOT / ".github/workflows/build_wheels.yml").read_text())["jobs"]
    steps = {step["name"]: step for step in jobs["build"]["steps"]}
    script = steps["Identify this variant's artifact"]["run"]
    for key, variant in [("", "+cu132torch215"), ("", "+cu132torch216"), ("digest", "+cu132torch216")]:
        outputs = tmp_path / "outputs"
        env = dict(os.environ, GITHUB_OUTPUT=str(outputs), LOCAL_VERSION=variant, CACHE_KEY=key)
        subprocess.run(["sh", "-ec", script], env=env, check=True)
        assert outputs.read_text().splitlines()[-1] == f"name=cuda-wheel-{key or variant}"
    download = next(step for step in jobs["validate-gpu"]["steps"] if step["name"] == "Download the wheel")
    assert download["with"]["name"] == "${{ needs.build.outputs.artifact }}"


def test_release_requires_both_wheels(tmp_path):
    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]
    check = jobs["check-wheels"]
    assert {"cuda-wheels", "cuda-wheels-216"} <= set(check["needs"])
    assert jobs["cuda-wheels-216"]["with"]["torch_version"] == "2.16.0"
    env = dict(
        os.environ, GITHUB_STEP_SUMMARY=str(tmp_path / "summary"), GPU_REQUIRED="true", DISTRIBUTED_REQUIRED="true"
    )
    for first, second in [("true", "true"), ("true", ""), ("", "true")]:
        env.update(GPU_VALIDATED=first, GPU_VALIDATED_216=second)
        result = subprocess.run(["bash", "-ec", check["steps"][0]["run"]], env=env)
        assert (result.returncode == 0) == bool(first and second)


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
