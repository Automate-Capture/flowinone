# Architecture

The code in `src/sketch2dream/` is organised as one pipeline: draw, encode, generate.

```mermaid
graph LR
    A["Symbols (type, bbox, text)"] -->|SketchRasterizer| B["Picture (1, 3, 512, 512)"]
    B -->|VisualPromptEncoder| C["Feature grid (1, 512, 512, 256)"]
    N["Noise image"] --> U["VectorVelocityUNet"]
    C -.->|"passed in, never read"| U
    U -->|"velocity, 50 steps"| O["Output image"]
```

## Parts

| Part | File | What it does |
|---|---|---|
| `SketchRasterizer` | `modules.py` | Draws `rectangle`, `arrow` and `checkbox` symbols on a white canvas using soft line masks. Text becomes a blank rectangle below the shape |
| `VisualPromptEncoder` | `modules.py` | Convolutional residual blocks, a projection to 256 channels and a six-layer transformer encoder, then bilinear upsampling back to the input size |
| `VectorVelocityUNet` | `modules.py` | Takes a noisy image, a time and a condition and returns a velocity image. It does not read the condition, and its forward pass currently raises `RuntimeError` |
| `FlowConditioningInjector` | `modules.py` | A layer that would scale and shift features with the condition. It is created in `api.py` and never called |
| `ProbabilityPathTracer`, `FlowMatchingLoss` | `modules.py`, `losses.py` | The straight path `x_t = (1 - t) * x0 + t * noise` and the squared error against its velocity `noise - x0` |
| `RealSketchLoader` | `datasets.py` | Loads the images in a folder with a flip and a small rotation |
| `Sketch2ImageGenerator`, `train`, `predict` | `api.py` | A PyTorch Lightning module and two functions around it |
| `generate` | `cli.py` | Reads a sketch image, samples with a fresh model, writes a PNG |

`TextRenderer` and `VisualReprogrammer` also exist in `modules.py`; `TextRenderer` is an untrained decoder, and `VisualReprogrammer` wraps the rasterizer.

## Known defects

- `VectorVelocityUNet`: the time embedding has `in_channels` (3) channels but is added to wider feature maps, and the decoder upsamples although the encoder never downsamples. The forward pass fails.
- The condition `cond` is not used, so even a working network would be unconditional.
- `generate()` and `predict()` build new networks and never load a checkpoint.

## The older code tree

`src/` also holds an earlier set of modules (`vpe.py`, `cmvm.py`, `visual_codec.py`, `fmg.py`, `unified_vision.py`, `joint_training_orchestrator.py`, `layout_parser.py`, `differentiable_rasterizer.py`, `dataset_pipeline.py`, `cli.py`). They are not connected to `sketch2dream`. `UnifiedModel` in `unified_vision.py` sets its encoder and generator to `None`, and the training command in `src/cli.py` prints that its training loop is a placeholder.
