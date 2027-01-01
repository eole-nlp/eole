# Contributors

You can contribute a recipe, report a model compatibility issue, improve the
docs, or change the toolkit. For a question about setup or usage, start a
[discussion](https://github.com/eole-nlp/eole/discussions). For a reproducible
bug, [open an issue](https://github.com/eole-nlp/eole/issues/new/choose) with
the Eole version, command or config, and error output.

## Your first pull request

- **Docs or recipes** · Update the Markdown beside the config or example it
  describes. Follow the [documentation build guide](docs/README.md)
  to preview the site and check links.
- **Toolkit or workspace code** · Use the [architecture map](docs/ARCHITECTURE.md)
  to find where a model, backend, or endpoint belongs. Run the contributor checks
  below before opening your PR.

## Guidelines

### Run the contributor checks

CI runs the shared check on Linux x86-64 with Python 3.11 and 3.12.
Install FFmpeg first (for example, `sudo apt-get install ffmpeg` on Ubuntu).
For a fresh CPU environment, run these commands from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.15.0,<2.17" torchcodec
EOLE_SKIP_CUDA_BUILD=1 python -m pip install -e ".[train,transforms,ct2,audio]" -r requirements.dev.txt
bash tests/check.sh
```

The same `bash tests/check.sh` command runs in CI. It checks formatting with Black, lints with
flake8, runs pytest with GPUs hidden, and validates recipe configs. The end-to-end CPU journeys
are part of the suite: the WMT17 quickstart (BPE, vocabulary, a 600-step smoke training,
prediction, and sacrebleu scoring, `tests/test_quickstart.py`), the tiny training matrix
(architecture and position-encoding variants, decoder-only language modelling, and `train_from`
resumes with a grown vocabulary, `tests/test_training_journeys.py`), and the prediction journeys
over the checked-in test models, including the py and ctranslate2 inference engines
(`tests/test_prediction_journeys.py`, `tests/test_inference_engines.py`), and the tool journeys
over the checkpoint utilities (`tests/test_tools_journeys.py`). They are marked `cpu_journey`
so the GPU suite skips them. Add tests under `tests/` alongside changes to the
behavior they cover.

The [PR workflow](.github/workflows/push.yml) also runs the minimal-install check and builds
the documentation website; its test job runs no hand-written shell steps anymore, everything
goes through `bash tests/check.sh`. See
[GPU CI](.github/workflows/continuous_gpu.yml) for CUDA-specific checks.

### Run GPU checks for a reviewed PR

The [Continuous decoder GPU tests workflow](.github/workflows/continuous_gpu.yml)
requires a self-hosted Linux x64 runner labelled `gpu`, a CUDA toolkit, and a
Python environment with matching PyTorch, FlashAttention and FLA. Set the
repository variable `EOLE_GPU_CI=true` to enable automatic runs for eligible
same-repository PRs and pushes to main. Fork PRs use manual dispatch after maintainer review.

From the upstream repository's **Actions** tab, choose **Continuous decoder GPU
tests**, select **Run workflow** on the default branch, and enter the upstream
PR number and the exact 40-character SHA you reviewed. With GitHub CLI, use
`--ref main` for the workflow definition and `source_ref` for the code to test:

```bash
gh workflow run continuous_gpu.yml --repo eole-nlp/eole --ref main \
  -f pull_request_number="$pr_number" -f source_ref="$reviewed_sha"
```

The workflow checks the PR head against the reviewed SHA before building native
ops or running tests. If the PR head changed, review the new commit before
dispatching again. The run summary records the checked-out SHA, visible GPUs,
PyTorch and CUDA build versions, and the GPU suite outcome. Mark single-GPU
tests with `pytest.mark.gpu`. With `EOLE_REQUIRE_GPU_TESTS=1`, skips fail
unless explicitly marked `gpu_optional` for hardware or backend constraints.
Mark two-GPU tests with `pytest.mark.distributed` and add their node IDs
to `tests/run_distributed_gpu.sh`. See the [Triton parity matrix](eole/triton/README.md) for what
the kernel checks exercise and which cases require Blackwell.

### Run distributed GPU regressions

The [distributed workflow](.github/workflows/distributed_gpu.yml) requires a
self-hosted Linux x64 runner labelled both `gpu` and `multi-gpu`. Use the GPU
environment above with two visible CUDA devices, PyTorch with NCCL and Gloo,
and a CUDA toolkit supporting both GPU architectures. The workflow builds the
native ops for all visible devices.

Run **Distributed GPU regressions** manually on a trusted branch in Actions.
Set the repository variable `EOLE_DISTRIBUTED_CI=true` to enable automatic
checks for matching same-repository PRs. This is independent of `EOLE_GPU_CI`.
Fork PRs never run automatically.

Locally, build Eole with both GPUs visible and run
`bash tests/run_distributed_gpu.sh` from the repository root. Set `TEST_PYTHON`
to select a Python executable. The suite treats skipped cases as failures.
It covers data- and tensor-parallel inference against a single GPU, translation,
worker failures and cleanup, graph replay and failures, and Marlin projections.
Training compares resumed and uninterrupted checkpoints with dropout disabled
and repeated samples so the check isolates weight and optimizer restoration.
It does not check the position of the data iterator after resume.

### Validate a release without publishing

Run [the release workflow](.github/workflows/release.yml) manually on the candidate
branch. Only a published release triggers uploads to PyPI, deployment of docs and
attachment of wheels to the release. Both CUDA wheels (PyTorch 2.15 and 2.16) must pass metadata and
architecture checks. With `EOLE_GPU_CI=true`, each installed GPU smoke test must
also pass. Otherwise the workflow emits a warning and skips the GPU tests.
Each build uses its matching published CUDA 13.2 base image for PyTorch 2.15
or 2.16. The workflow pins the image digest for native cache lookup and checks
the PyTorch and CUDA versions before compiling or reusing the extension.

Each release packages the current Python sources. To save compilation time,
the workflow can copy `eole._ops` from a successful release in this repository
or a successful manual release check with the same Git tree. The artifact digest,
native sources, extension build recipe, Python ABI, GPU targets and pinned build
image must match. An expired or missing artifact triggers a source build.
The standalone [CUDA wheel workflow](.github/workflows/build_wheels.yml) and
weekly checks always build from source.

### Code changes

- When adding/modifying class constructor, please make the arguments as same naming style as its superclass in PyTorch.
- If your change is based on a paper, please include a clear comment and reference in the code (more on that below).

### Docstrings
Above all, try to follow the Google docstring format
([Napoleon example](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html),
[Google styleguide](http://google.github.io/styleguide/pyguide.html)).
This makes it easy to include your contributions in the Sphinx documentation. And, do feel free
to autodoc your contributions in the API ``.rst`` files in the `docs/source` folder! If you do, check that
your additions look right.

```bash
cd docs
# install some dependencies if necessary:
pip install -r requirements.txt
make html
firefox build/html/main.html  # or your browser of choice
```

Some particular advice:
- Try to follow Python 3 [``typing`` module](https://docs.python.org/3/library/typing.html) conventions when documenting types.
    - Exception: use "or" instead of unions for more readability
    - For external types, use the full "import name". Common abbreviations (e.g. ``np``) are acceptable.
      For ``torch.Tensor`` types, the ``torch.`` is optional.
    - Please don't use tics like `` (`str`) `` or rst directives like `` (:obj:`str`) ``. Napoleon handles types
      very well without additional help, so avoid the clutter.
- [Google docstrings don't support multiple returns](https://stackoverflow.com/questions/29221551/can-sphinx-napoleon-document-function-returning-multiple-arguments).
For multiple returns, the following works well with Sphinx and is still very readable.
  ```python
  def foo(a, b):
      """This is my docstring.

      Args:
          a (object): Something.
          b (class): Another thing.

      Returns:
          (object, class):

          * a: Something or rather with a long
            description that spills over.
          * b: And another thing.
      """

      return a, b
  ```
- When citing a paper, avoid directly linking in the docstring! Add a Bibtex entry to `docs/source/refs.bib`.
E.g., to cite "Attention Is All You Need", visit [arXiv](https://arxiv.org/abs/1706.03762), choose the
[bibtext](https://dblp.uni-trier.de/rec/bibtex/journals/corr/VaswaniSPUJGKP17) link, search `docs/source/refs.bib`
using `CTRL-F` for `DBLP:journals/corr/VaswaniSPUJGKP17`, and if you do not find it then copy-paste the
citation into `refs.bib`. Then, in your docstring, use ``:cite:`DBLP:journals/corr/VaswaniSPUJGKP17` ``.
    - However, a link is better than nothing.
- Please document tensor shapes. Prefer the format
  ``` ``(a, b, c)`` ```. This style is easy to read, allows using ``x`` for multplication, and is common
  (PyTorch uses a few variations on the parentheses format, AllenNLP uses exactly this format, Fairseq uses
  the parentheses format with single ticks).
    - Again, a different style is better than no shape documentation.
- Please avoid unnecessary space characters, try to capitalize, and try to punctuate.

  For multi-line docstrings, add a blank line after the closing ``"""``.
  Don't use a blank line before the closing quotes.

  ``""" not this """`` ``"""This."""``

  ```python
  """
      Not this.
  """
  ```
  ```python
  """This."""
  ```

  This note is the least important. Focus on content first, but remember that consistent docs look good.
- Be sensible about the first line. Generally, one stand-alone summary line (per the Google guidelines) is good.
  Sometimes, it's better to cut directly to the args or an extended description. It's always acceptable to have a
  "trailing" citation.
