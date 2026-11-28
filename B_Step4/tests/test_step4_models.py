"""Check STEP4-specific configuration and checkpoint architecture loading."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.step2 import ProjectError
from ml.history_training import FT_CONFIG
from ml.step2 import MODEL_CONFIG, load_model
from ml.step4_models import build_model, resolve_base_config, resolve_ft_config


@pytest.mark.parametrize("variant", ["B0", "B1", "B2"])
def test_variant_checkpoint_preserves_features_and_predictions(tmp_path, variant):
    config = resolve_base_config({"step4": True, "model_variant": variant}, MODEL_CONFIG)
    original = build_model(config).eval()
    checkpoint = tmp_path / "base.pt"
    torch.save({"model_config": config, "model_state_dict": original.state_dict()}, checkpoint)
    reloaded, _ = load_model(checkpoint)
    images = torch.zeros(2, 3, 32, 32)
    with torch.inference_mode():
        assert reloaded.extract_features(images).shape == (2, 128)
        assert reloaded(images).shape == (2, 10)
        torch.testing.assert_close(reloaded(images), original(images))
    assert config["architecture"] == ("TutorialCNN128" if variant == "B0" else "BaseCNN")


def test_base_regularization_is_the_only_b2_override():
    config = {"step4": True, "model_variant": "B2", "model_config": {"weight_decay": 1e-3}}
    assert resolve_base_config(config, MODEL_CONFIG) == {**MODEL_CONFIG, "weight_decay": 1e-3}
    for invalid in ({"weight_decay": 0.0}, {"epochs": 6}, {"architecture": "TutorialCNN128"}):
        with pytest.raises(ProjectError):
            resolve_base_config({**config, "model_config": invalid}, MODEL_CONFIG)


def test_only_b3_accepts_modified_fine_tuning_rate():
    config = {"step4": True, "model_variant": "B3", "method_params": {"learning_rate": 5e-5}}
    assert resolve_ft_config(config, FT_CONFIG) == {**FT_CONFIG, "learning_rate": 5e-5}
    with pytest.raises(ProjectError):
        resolve_ft_config({**config, "model_variant": "B2"}, FT_CONFIG)
    with pytest.raises(ProjectError):
        resolve_ft_config({**config, "method_params": {"learning_rate": 1e-4}}, FT_CONFIG)
    with pytest.raises(ProjectError):
        resolve_ft_config({**config, "method_params": {"learning_rate": 5e-5, "steps": 25}}, FT_CONFIG)
