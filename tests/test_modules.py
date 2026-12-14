from torch import nn
import torch

def test_skeleton_modules_smoke():
    # Just import and instantiate placeholders to ensure files exist
    from sketch2dream.modules import SketchRasterizer, TextRenderer, VisualReprogrammer, VisualPromptEncoder, FlowConditioningInjector, VectorVelocityUNet
    assert isinstance(SketchRasterizer(), nn.Module)
    assert isinstance(TextRenderer(), nn.Module)
    assert isinstance(VisualReprogrammer(), nn.Module)
    assert isinstance(VisualPromptEncoder(), nn.Module)
    assert isinstance(FlowConditioningInjector(128), nn.Module)
    assert isinstance(VectorVelocityUNet(), nn.Module)


def test_checkbox_with_check_mark_renders():
    """A checkbox larger than 10 px used to raise IndexError (loop variable shadowed the batch index)."""
    from sketch2dream.modules import SketchRasterizer

    out = SketchRasterizer()([[{"type": "checkbox", "bbox": [20, 20, 40, 40]}]])
    assert out.shape == (1, 3, 512, 512)
    assert out.min() < 1.0  # something was drawn


def test_train_builds_dataset_from_data_dir(tmp_path):
    """train() passed data_dir= to RealSketchLoader, whose argument is root_dir (TypeError)."""
    from unittest import mock

    from PIL import Image

    from sketch2dream import api

    Image.new("RGB", (16, 16), "white").save(tmp_path / "a.png")
    with mock.patch.object(api.pl, "Trainer") as trainer:
        api.train({"data_dir": str(tmp_path), "batch_size": 1, "max_epochs": 1, "accelerator": "cpu"})
    loader = trainer.return_value.fit.call_args[0][1]
    assert len(loader.dataset) == 1
