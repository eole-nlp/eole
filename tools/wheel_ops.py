"""Reuse only the native library from a matching, successful release workflow."""

import ast
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile
import zipfile


def native_key(root, image, arches):
    # The immutable image pins the compiler, CUDA toolkit and PyTorch ABI.
    # Exclude the package version and extras, which change independently of _ops.
    setup = ast.parse((root / "setup.py").read_text())
    build = next(node for node in setup.body if getattr(node, "name", "") == "get_ext_modules_and_cmdclass")
    inputs = [image, arches.split(), sysconfig.get_config_var("EXT_SUFFIX"), ast.dump(build)]
    for path in sorted((root / "csrc").rglob("*")):
        if path.is_file():
            inputs.append([str(path.relative_to(root)), hashlib.sha256(path.read_bytes()).hexdigest()])
    return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()


def api(path, binary=False):
    # curl strips Authorization on redirects to GitHub's artifact storage.
    url = f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/{path}"
    data = subprocess.check_output(
        ["curl", "-fsSL", "--max-time", "90", "-H", "@-", url],
        input=f"Authorization: Bearer {os.environ['GH_TOKEN']}\n".encode(),
    )
    return data if binary else json.loads(data)


def find_artifact(name):
    for item in api(f"actions/artifacts?name={name}&per_page=20")["artifacts"]:
        if item["expired"] or item["name"] != name or not item.get("digest"):
            continue
        run = api(f"actions/runs/{item['workflow_run']['id']}")
        if run["path"] != ".github/workflows/release.yml" or run["conclusion"] != "success":
            continue
        if run["head_repository"]["full_name"] != os.environ["GITHUB_REPOSITORY"]:
            continue
        if run["event"] == "release":
            return item
        # A dry run may seed its own release, including a squash merge with
        # the same tree. Never import code from an unrelated branch or PR.
        if run["event"] == "workflow_dispatch":
            current = api(f"git/commits/{os.environ['GITHUB_SHA']}")
            previous = api(f"git/commits/{run['head_sha']}")
            if current["tree"]["sha"] == previous["tree"]["sha"]:
                return item


def restore(item, target):
    data = api(f"actions/artifacts/{item['id']}/zip", binary=True)
    if "sha256:" + hashlib.sha256(data).hexdigest() != item["digest"]:
        raise ValueError("Artifact digest mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        (wheel,) = archive.namelist()
        if not wheel.endswith(".whl"):
            raise ValueError("Expected one wheel")
        with zipfile.ZipFile(io.BytesIO(archive.read(wheel))) as package:
            # Never extract paths or reuse Python code or metadata from the old wheel.
            target.write_bytes(package.read("eole/" + target.name))


def main():
    key = native_key(Path.cwd(), os.environ["BUILD_IMAGE"], os.environ["TORCH_CUDA_ARCH_LIST"])
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print(f"key={key}", file=out)
    try:
        item = find_artifact("cuda-wheel-" + key)
        if item:
            target = Path(tempfile.mkdtemp()) / ("_ops" + sysconfig.get_config_var("EXT_SUFFIX"))
            restore(item, target)
            with open(os.environ["GITHUB_ENV"], "a") as env:
                print(f"EOLE_PREBUILT_OPS={target}", file=env)
            print(f"Reusing eole._ops from workflow run {item['workflow_run']['id']}")
            return
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print(f"::warning::Native wheel cache unavailable ({type(exc).__name__})")
    print("Compiling eole._ops from source")


if __name__ == "__main__":
    main()
