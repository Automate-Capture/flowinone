# FlowInOne

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10 or later">
  <a href="https://automate-capture.github.io/flowinone/"><img src="https://img.shields.io/badge/docs-site-blue.svg" alt="Documentation"></a>
</p>

FlowInOne is PyTorch code for generating images from sketch-like inputs by first drawing every input, including symbols and text, as a picture and then running a flow-matching image generator on that picture.

**Status:** an experimental implementation, run from a clone of the repository. It has no trained weights, no dataset and no recorded results, so nothing has been generated with it here. In the code, the generator ignores the encoded picture it is given (details below). The paper in `paper/` reports a result; the repository does not contain what would be needed to check it.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/sketch-to-image-dark.svg">
    <img src="docs/assets/figures/sketch-to-image-light.svg" alt="The sketch2dream package turns a list of symbols such as a tree, an arrow and a checked box into a drawn picture with SketchRasterizer, encodes the picture with VisualPromptEncoder, and generates an image from noise with VectorVelocityUNet in 50 flow-matching steps. The encoder output is passed to the U-Net, which does not use it, and no trained weights are included." width="792">
  </picture>
</p>

Most image generators take text, sketches and layouts through different encoders. The idea here is to give them all one form, an image, so that a single generator can work from any of them. For example, the instruction "remove grass" would be drawn as a checked box with a label, and the sketch of a tree and an arrow as shapes on the same canvas. The generator is a flow-matching model: it learns a velocity that moves a noise image toward a clean image, and at generation time it takes 50 small steps (`x = x - v / 50`) from noise.

The code is in `src/sketch2dream/`:

| Part | Where | What it does |
|---|---|---|
| `SketchRasterizer` | `modules.py` | Draws a list of symbols (`rectangle`, `arrow`, `checkbox`, each with a `bbox` of `[x, y, w, h]` and optional `text`) onto a white 512 by 512 canvas. Text is drawn as a blank rectangle under the shape, not as letters |
| `VisualPromptEncoder` | `modules.py` | A small convolutional and transformer network that turns the picture into a feature grid (batch, height, width, 256) |
| `VectorVelocityUNet` | `modules.py` | A U-Net that takes a noisy image, a time and a condition and returns a velocity image |
| `FlowConditioningInjector` | `modules.py` | A layer that would scale and shift features using the condition. It is created in `api.py` but called nowhere |
| `ProbabilityPathTracer`, `FlowMatchingLoss` | `modules.py`, `losses.py` | The straight path `x_t = (1 - t) * x0 + t * noise` and the squared error against its velocity, `noise - x0` |
| `RealSketchLoader` | `datasets.py` | Loads the images in a folder with a flip and a small rotation |
| `Sketch2ImageGenerator`, `train`, `predict` | `api.py` | A PyTorch Lightning module and two functions around it |
| `generate` | `cli.py` | Reads a sketch image, samples with a fresh model and writes a PNG |

## Try it

There is nothing to download or train to see the first step. Run from a clone with `src/` on the path. `import sketch2dream` also imports PyTorch Lightning, torchvision and Pillow, which `pyproject.toml` does not list, so install them with the declared dependencies:

```bash
git clone https://github.com/Automate-Capture/flowinone.git
cd flowinone
pip install torch torchvision pillow numpy pytorch-lightning
export PYTHONPATH=$PWD/src
```

The repository is `flowinone`; the Python package under `src/` is `sketch2dream`. `pyproject.toml` names the project `flowinone` but there is no `flowinone` package directory, so installing the repository with `pip` was not checked.

Draw symbols as a picture:

```python
from sketch2dream.modules import SketchRasterizer

symbols = [[
    {"type": "rectangle", "bbox": [100, 50, 200, 150], "text": "tree"},
    {"type": "arrow", "bbox": [220, 100, 20, 60]},
]]
image = SketchRasterizer()(symbols)   # torch tensor, shape (1, 3, 512, 512), values 0 to 1
```

This ran on the CPU and returned a tensor of that shape. A `checkbox` larger than 10 pixels in both directions currently fails with an `IndexError`: the loop that draws the check mark reuses the name `b`, which is also the batch index (`modules.py`, near line 155). The sample in `api.py` contains such a checkbox.

The training and sampling entry points exist but are untested here, because they need a GPU or a long run:

```python
from sketch2dream import train

train({"data_dir": "./images", "batch_size": 8, "max_epochs": 10, "accelerator": "cpu"})
```

`train()` reads `data_dir` (required), `batch_size` (required), `lr` (default 1e-4), `max_epochs` (default 100) and `accelerator` (default `"gpu"`). It trains on the images in the folder as targets and as inputs to the encoder.

```bash
python -m sketch2dream.cli --input_sketch sketch.png --output_image out.png
```

`--ckpt` is accepted but the checkpoint is never loaded: `generate()` and `predict()` build new, untrained networks, so their output is not a trained model's.

## What is and is not working

- **The condition is not used.** `VectorVelocityUNet.forward(x, t, cond)` does not read `cond`, and `FlowConditioningInjector` is never called. As written, training and sampling are unconditional: the encoder receives no gradient and the sketch cannot affect the output.
- **No weights, no data, no evaluation code.** Nothing in the repository trains or scores a model. The paper (`paper/FlowInOne-Young2026.pdf`, source `paper/main.tex`) reports an FID of 18.7 on a synthetic multimodal dataset; no dataset, checkpoint or FID script is in the repository, so that number is not reproduced here.
- **Two code trees.** `src/` also holds an earlier set of modules (`vpe.py`, `cmvm.py`, `visual_codec.py`, `fmg.py`, `unified_vision.py`, `joint_training_orchestrator.py`, `layout_parser.py`, `differentiable_rasterizer.py`, `dataset_pipeline.py`, `cli.py`). They are not connected to `sketch2dream`: `UnifiedModel` in `unified_vision.py` sets its encoder and generator to `None`, and the `train_cli` in `src/cli.py` prints that its training loop is a placeholder. The `bin/` scripts and `setup.py` refer to a `unified_vision.cli` module that does not exist.
- `tests/` holds 33 test functions across six files. Whether they pass was not checked.

## Background

The repository's own write-up is the paper above; the [research page](https://automate-capture.github.io/flowinone/research/) has the longer argument. The repository does not name an external paper that it implements. For the method the code uses, see [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (Lipman et al.) and [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) (Rombach et al.) as general background; the code is not an implementation of either.

This is one of the organisation's experimental implementations. Published code alone does not establish independent reproduction or production readiness.

The `.worktrees/` folder holds checked-in, partial copies of files from issue-numbered work branches; it is not part of the code described above.

## Contributing

Open an issue or a pull request on [GitHub](https://github.com/Automate-Capture/flowinone). See also [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

```bibtex
@software{young_flowinone_2024,
  author = {Young, Andrew},
  title = {FlowInOne: Unified Image-to-Image Generation via Multimodal Flow Matching},
  url = {https://github.com/Automate-Capture/flowinone},
  year = {2024},
  publisher = {Automate Capture Research}
}
```

## License

MIT. See [LICENSE](LICENSE).
