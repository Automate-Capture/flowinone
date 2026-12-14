---
title: FlowInOne
description: Experimental PyTorch code that draws symbols and text as a picture and gives the picture to a flow-matching image generator.
---

# FlowInOne

FlowInOne is PyTorch code for generating images from sketch-like inputs. Every input, including symbols and text, is first drawn as a picture, and a flow-matching image generator then works from that picture.

!!! warning "Status"
    This is an experimental implementation, run from a clone of the repository. It has no trained weights, no dataset and no recorded results, so nothing has been generated with it. In the current code the generator network (`VectorVelocityUNet`) raises a `RuntimeError` in its forward pass, so training, sampling, `predict` and the command-line tool do not run. The paper in `paper/` reports a result that the repository cannot reproduce.

![The sketch2dream package turns a list of symbols into a drawn picture with SketchRasterizer, encodes it with VisualPromptEncoder, and generates an image from noise with VectorVelocityUNet in 50 flow-matching steps.](assets/figures/sketch-to-image-light.svg){ width="792" }

## What exists

| Part | Status |
|---|---|
| `SketchRasterizer` draws `rectangle`, `arrow` and `checkbox` symbols on a white 512 by 512 canvas | Runs on the CPU. Text is drawn as a blank rectangle, not as letters |
| `VisualPromptEncoder` turns the picture into a feature grid | Runs |
| `VectorVelocityUNet` predicts a velocity image | Fails in its forward pass; it also ignores the condition |
| Training (`train`), sampling (`predict`, the CLI) | Cannot run until the U-Net is fixed; no checkpoint is ever loaded |

See [Architecture](architecture.md) for how the parts connect, [Installation](getting-started/installation.md) and [Quick Start](getting-started/quick-start.md) to run the part that works, and [Research](research.md) for the idea and its limits.
