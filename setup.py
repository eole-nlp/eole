#!/usr/bin/env python
"""
setup.py for eole.

csrc/ is fully self-contained.

"""

from os import path, environ
from setuptools import setup, find_packages

this_directory = path.abspath(path.dirname(__file__))
with open(path.join(this_directory, "README.md"), encoding="utf-8") as f:
    long_description = f.read()

EOLE_CSRC = path.join(this_directory, "csrc")

# Variant wheels for one PyTorch / CUDA combination carry a local version tag
# so they coexist with the pure-Python PyPI wheel of the same release, for
# example "0.7.1+cu132torch215". PyPI and source installs leave it empty. The
# same build can pin the torch requirement to the ABI it compiled against;
# the default keeps the documented torch window.
_VERSION = "0.7.5" + environ.get("EOLE_WHEEL_LOCAL_VERSION", "")
_TORCH_REQUIREMENT = environ.get("EOLE_WHEEL_TORCH_REQUIREMENT", ">=2.15.0,<2.17")


def get_ext_modules_and_cmdclass():
    try:
        import torch
    except ImportError:
        return [], {}

    if environ.get("EOLE_SKIP_CUDA_BUILD") == "1":
        return [], {}
    explicit_arches = environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if not explicit_arches and not torch.cuda.is_available():
        return [], {}

    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    # Manual flags override TORCH_CUDA_ARCH_LIST, so only detect visible
    # devices when no explicit cross-compilation targets were supplied.
    flags = []
    if not explicit_arches:
        capabilities = set()
        for device in range(torch.cuda.device_count()):
            try:
                capabilities.add(torch.cuda.get_device_capability(device))
            except Exception as error:
                raise RuntimeError(f"Cannot determine CUDA architecture for visible GPU {device}") from error
        for major, minor in sorted(capabilities):
            arch = major * 10 + minor
            flags.extend(
                [
                    f"-gencode=arch=compute_{arch},code=sm_{arch}",
                    f"-gencode=arch=compute_{arch},code=compute_{arch}",
                ]
            )

    # ── Core sources (always compiled) ───────────────────────────────────────
    core_sources = [
        "csrc/rms_norm.cu",
        "csrc/rotary_embedding.cu",
        "csrc/activation_kernels.cu",
        "csrc/quantization/marlin/moe_align.cu",
        "csrc/quantization/marlin/marlin_repack.cu",
        "csrc/quantization/marlin/marlin_dense.cu",
        "csrc/quantization/marlin/marlin_moe_wna16.cu",
        "csrc/quantization/dynamic/fp8.cu",
        "csrc/quantization/dynamic/int8.cu",
        "csrc/bindings.cpp",
    ]

    include_dirs = [EOLE_CSRC]

    # BuildExtension selects the C++ standard required by the installed PyTorch.
    cxx_args = ["-O3"]
    nvcc_args = [
        "-O3",
        "--use_fast_math",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-maxrregcount=64",
    ] + flags

    ext_modules = [
        CUDAExtension(
            name="eole._ops",
            sources=core_sources,
            include_dirs=include_dirs,
            extra_compile_args={"cxx": cxx_args, "nvcc": nvcc_args},
        )
    ]
    # Release builds can supply the verified extension from an identical
    # native build. Keep CUDAExtension so the wheel retains its ABI/platform tags.
    prebuilt = environ.get("EOLE_PREBUILT_OPS")
    if prebuilt:
        import shutil

        class CopyExtension(BuildExtension):
            def build_extensions(self):
                destination = self.get_ext_fullpath("eole._ops")
                self.mkpath(path.dirname(destination))
                shutil.copyfile(prebuilt, destination)

        return ext_modules, {"build_ext": CopyExtension}
    return ext_modules, {"build_ext": BuildExtension}


ext_modules, cmdclass = get_ext_modules_and_cmdclass()

# Optional dependency stacks: each extra restores one optional feature, and
# "all" installs every stack at once, derived so it cannot drift from them.
OPTIONAL_STACKS = {
    "fla": ["fla-core==0.6.2"],
    "train": ["datasets", "tensorboard>=2.18.0"],
    "transforms": ["spacy", "pyahocorasick", "fasttext-wheel", "rapidfuzz"],
    "ct2": ["ctranslate2>=4,<5"],
    "audio": ["torchcodec"],
    "nvfp4": ["flashinfer-python>=0.7.2,<0.8"],
    "ui": ["nvidia-ml-py>=12.0.0", "psutil>=5.9.0"],
    "translation": ["pypdf>=5.0.0"],
    "ocr": ["PyMuPDF>=1.24.0"],
    "rag": [
        "sentence-transformers[image]>=6.1,<7",
        "transformers>=5.20,<6",
        "langchain-community>=0.4,<0.5",
        "langchain-text-splitters>=1.1,<2",
        "langchain-chroma>=1.1,<2",
        "pypdf>=5.0.0",
    ],
    "wer": ["jiwer>=3.0", "whisper-normalizer>=0.1"],
    "trackio": [
        "trackio>=0.38.1,<0.48.0",
        "nvidia-ml-py>=12.0.0; sys_platform != 'darwin'",
        "psutil>=5.9.0",
    ],
}
OPTIONAL_ALL = sorted({dependency for stack in OPTIONAL_STACKS.values() for dependency in stack})

setup(
    name="eole",
    description="Open language modeling toolkit based on PyTorch",
    long_description=long_description,
    long_description_content_type="text/markdown",
    version=_VERSION,
    packages=find_packages(exclude=["tests", "tests.*"]),
    license_files=["LICENSE.md", "licenses/dflash-MIT.txt", "licenses/vllm-Apache-2.0.txt"],
    package_data={"eole.server": ["web/*"]},
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    project_urls={"Source": "https://github.com/eole-nlp/eole/"},
    python_requires=">=3.11",
    install_requires=[
        "configargparse",
        "fastapi",
        "huggingface_hub",
        "httpx>=0.27,<1",
        "numpy>=2.0",
        # The generated sentencepiece_model_pb2.py loads across the protobuf 7.x
        # line (verified from 7.36.2 up); accept the range instead of an exact
        # pin so Eole does not fight other packages in the environment.
        "protobuf>=7.36.2,<8",
        'pyonmttok>=1.38.1,<2; python_version < "3.13"',
        'pyonmttok>=1.39.0,<2; python_version >= "3.13"',
        "pyyaml",
        "rich",
        "sacrebleu",
        "safetensors",
        "sentencepiece>=0.1.94,<=0.2.3",
        "subword-nmt>=0.3.7",
        # 1.0 removed Tokenizer.encode, decode and enable_truncation.
        # Tokenizers 1.0 removes Encoding.offsets, required by COMET span scoring.
        "tokenizers<1",
        f"torch{_TORCH_REQUIREMENT}",
        "torch-optimi",
        "uvicorn",
        "waitress",
        "packaging",
        "pydantic",
    ],
    extras_require={
        # The optional stacks defined above, plus their union as "all".
        **OPTIONAL_STACKS,
        "all": OPTIONAL_ALL,
    },
    entry_points={"console_scripts": ["eole=eole.bin.main:main"]},
)
