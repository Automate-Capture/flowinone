# Installation

The Python package is `sketch2dream`, under `src/` in the repository named `flowinone`. There is no package on PyPI that was checked, so work from a clone.

## From a clone

```bash
git clone https://github.com/Automate-Capture/flowinone.git
cd flowinone
pip install -e ".[dev]"
```

This installs the `sketch2dream` package and its dependencies (PyTorch, torchvision, Pillow, PyTorch Lightning, NumPy and others listed in `pyproject.toml`), plus `pytest` and `ruff`. On a machine without a GPU, install the CPU build of PyTorch first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Without installing

```bash
pip install torch torchvision pillow numpy pytorch-lightning
export PYTHONPATH=$PWD/src
```

## Run the tests

```bash
python -m pytest
```

The suite takes about five minutes on a CPU, mostly in the tests that build the 512 by 512 encoder. Four tests that need a working U-Net are marked as expected failures.

## Requirements

- Python 3.10 or later (CI runs 3.10 and 3.12).
- No GPU is needed for the rasterizer or the tests.
