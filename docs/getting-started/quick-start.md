# Quick Start

The one step that runs end to end is drawing symbols as a picture. Run it from a clone after [installing](installation.md).

```python
from sketch2dream.modules import SketchRasterizer

symbols = [[
    {"type": "rectangle", "bbox": [100, 50, 200, 150], "text": "tree"},
    {"type": "arrow", "bbox": [220, 100, 20, 60]},
    {"type": "checkbox", "bbox": [20, 20, 40, 40]},
]]
image = SketchRasterizer()(symbols)
print(image.shape)  # torch.Size([1, 3, 512, 512]), values from 0 to 1
```

Each symbol has a `type`, a `bbox` of `[x, y, w, h]` and optional `text`. `text` is drawn as a blank rectangle under the shape, not as letters. The outer list is the batch.

Encode the picture into a feature grid:

```python
from sketch2dream.modules import VisualPromptEncoder

features = VisualPromptEncoder()(image)
print(features.shape)  # torch.Size([1, 512, 512, 256])
```

## What does not run

The generator network raises `RuntimeError` when called, so these entry points fail at their first sampling or training step:

```python
from sketch2dream import train, predict   # train(config) and predict(image)
```

```bash
python -m sketch2dream.cli --input_sketch sketch.png --output_image out.png
```

`--ckpt` is accepted but never loaded. Even with a working network these functions build new, untrained models, so their output would not come from trained weights.

## Next steps

The code does not implement them yet: a U-Net whose time embedding and down/up-sampling are consistent, conditioning that uses the encoder output, a dataset, a training run and an evaluation.
