#!/usr/bin/env python3
# ruff: noqa: E501
"""Figures for the README. Run: python3 figures.py  (writes into the folder above)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figkit import Fig  # noqa: E402

OUT = Path(__file__).resolve().parent.parent


def sketch_to_image() -> Fig:
    f = Fig(
        760, 300,
        "The sketch2dream package turns a list of symbols such as a tree, an arrow and a checked "
        "box into a drawn picture with SketchRasterizer, encodes the picture with "
        "VisualPromptEncoder, and generates an image from noise with VectorVelocityUNet in 50 "
        "flow-matching steps. The encoder output is passed to the U-Net, which does not use it, "
        "and no trained weights are included.",
    )
    f.tag(24, 22, "Sketch to image, as wired in src/sketch2dream")
    y, h = 54, 64
    f.box(24, y, 140, h, "symbols", "tree, arrow, checkbox", id="sym")
    f.box(188, y, 150, h, "SketchRasterizer", "draws them as a picture", kind="accent", id="ras")
    f.box(362, y, 170, h, "VisualPromptEncoder", "picture to a feature grid", id="enc")
    f.box(556, y, 180, h, "VectorVelocityUNet", "predicts a velocity", id="unet")
    f.link("sym", "ras")
    f.link("ras", "enc")
    f.link("enc", "unet")
    f.arrow((447, 118), (600, 118), via=[(447, 158), (600, 158)], dashed=True, _ends=("enc", "unet"))
    f.box(556, 190, 180, 56, "image", "from noise, 50 Euler steps", id="out")
    f.arrow((646, 118), (646, 190), _ends=("unet", "out"))
    f.text(24, 168, "Dashed: the encoder's output is passed to the U-Net as", "note")
    f.text(24, 185, "cond. The U-Net accepts it and does not use it.", "note")
    f.text(24, 284, "No trained weights are included: this shows the wiring, not a result.", "say")
    return f


if __name__ == "__main__":
    sketch_to_image().save(OUT / "sketch-to-image")
