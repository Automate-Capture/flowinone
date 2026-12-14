# API Reference

Everything below is in the `sketch2dream` package (`src/sketch2dream/`). Status notes come from running the code.

## `sketch2dream.modules`

### `SketchRasterizer(image_size=512, num_channels=3)`
`forward(symbols)` takes a list of lists of dicts (a batch of symbol lists) and returns a `(B, 3, 512, 512)` tensor on a white background. A symbol is `{"type": "rectangle" | "arrow" | "checkbox", "bbox": [x, y, w, h], "text": optional str}`. A dict with a `label` key is also drawn as a rectangle. `text` is drawn as a blank rectangle below the symbol.

### `VisualPromptEncoder(out_features=256, image_size=512)`
`forward(x)` takes `(B, 3, H, W)` and returns `(B, H, W, 256)`.

### `VectorVelocityUNet(in_channels=3, out_channels=3, base_channels=128, num_scales=4)`
`forward(x, t, cond)` is meant to return a velocity image of the shape of `x`. It does not read `cond`, and it currently raises `RuntimeError` (see [Architecture](architecture.md#known-defects)).

### `FlowConditioningInjector(num_channels)`
`forward(x, cond)` returns `x * (1 + gamma) + beta`, with `gamma` and `beta` computed from `cond` of shape `(B, H, W, 256)`. Nothing calls it.

### `ProbabilityPathTracer`
`forward(x0, x1, t)` returns `(1 - t) * x0 + t * x1`.

### `TextRenderer`, `VisualReprogrammer`
`TextRenderer(style_dim=256)` is an untrained decoder that turns characters into 64 by 512 images. `VisualReprogrammer` passes symbols to a `SketchRasterizer`.

## `sketch2dream.losses`

### `FlowMatchingLoss(num_steps=1000)`
`forward(model, x0, cond)` draws noise `x1` and a random time `t`, builds `x_t`, and returns the mean squared error between `model(x_t, t, cond)` and `x1 - x0`.

## `sketch2dream.datasets`

### `RealSketchLoader(root_dir, image_size=256, seed=42)`
A dataset over the `.png`, `.jpg`, `.jpeg`, `.bmp` and `.tiff` files directly inside `root_dir`. Items are `(3, image_size, image_size)` float tensors with a random flip and a rotation of up to 5 degrees. The seed is reset on every item, so the augmentation is the same each time.

### `DualPathAugmentor`
A placeholder that alternates between a real dataset and a generator function.

## `sketch2dream.api`

### `Sketch2ImageGenerator(lr=1e-4, image_size=512, batch_size=16)`
A PyTorch Lightning module holding the encoder, U-Net, injector and loss. `training_step` encodes the batch and calls the loss; it fails because the U-Net fails.

### `train(config)`
`config` keys: `data_dir` (required), `batch_size` (required), `lr` (default `1e-4`), `max_epochs` (default 100), `accelerator` (default `"gpu"`). It builds a `RealSketchLoader` on `data_dir` and fits the module with a Lightning `Trainer`.

### `predict(image)`
Takes an `(H, W, 3)` array and returns a float array in `[0, 1]`. It builds a new untrained model on each call.

## `sketch2dream.cli`

### `generate(input_sketch, output_image, ckpt_path="last.ckpt", image_size=512)`
Run as `python -m sketch2dream.cli --input_sketch IN --output_image OUT [--ckpt PATH]`. `--ckpt` is accepted but never loaded.
