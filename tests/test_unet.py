import tomllib

import numpy as np
import pytest
import torch

from gems.features import FeatureStack
from gems.model import build_model
from gems.raster import read_feature_bands, read_labels
from gems.runner import load_config, run_experiment
from gems.submission import validate_submission
from gems.unet import UNetModel, _loss, quantile_normalize

TINY = {
    "base_channels": 8,
    "depth": 2,
    "patch_size": 32,
    "batch_size": 8,
    "steps": 150,
    "learning_rate": 1e-2,
    "predict_tile": 64,
    "predict_margin": 8,
    "device": "cpu",
    "log_every": 0,
}


def _stack(synthetic) -> tuple[FeatureStack, np.ndarray, np.ndarray]:
    bands, names = read_feature_bands(synthetic.features)
    known_faults, study_area = read_labels(synthetic.labels)
    values = bands[:, study_area]
    return FeatureStack(values, names, study_area), known_faults, study_area


def test_quantile_normalize_is_monotone_in_minus_one_to_one_and_keeps_nan():
    rng = np.random.default_rng(0)
    row = np.concatenate([rng.lognormal(0, 5, 1000), [np.nan], np.zeros(500)]).astype(np.float32)
    out = quantile_normalize(row[None], n_quantiles=100)[0]

    assert np.isnan(out[1000]) and np.isfinite(np.delete(out, 1000)).all()
    assert out[np.isfinite(out)].min() >= -1 and out[np.isfinite(out)].max() <= 1
    order = np.argsort(row[:1000])
    assert np.all(np.diff(out[:1000][order]) >= 0)
    assert np.unique(out[1001:]).size == 1  # ties share one value


def test_unet_predicts_probabilities_only_where_asked_and_finds_the_fault_band(synthetic):
    features, known_faults, study_area = _stack(synthetic)
    model = build_model({"kind": "unet", **TINY}).fit(features, known_faults, study_area)
    where = study_area.copy()
    where[:, :40] = False

    p = model.predict(features, where)

    assert p.dtype == np.float32 and p.shape == where.shape
    assert np.array_equal(np.isfinite(p), where)
    assert p[where].min() >= 0 and p[where].max() <= 1
    # The synthetic fault band is raised on known faults; the network should find it.
    assert p[where & known_faults].mean() > 2 * p[where & ~known_faults].mean()


def test_unet_loss_ignores_pixels_outside_the_training_mask():
    logits = torch.zeros((1, 1, 4, 4), requires_grad=True)
    target = torch.zeros((1, 1, 4, 4))
    target[..., 0, 0] = 1
    mask = torch.ones((1, 1, 4, 4))
    mask[..., 3, 3] = 0

    _loss(logits, target, mask, torch.tensor(10.0), 1.0, 1.0).backward()

    assert logits.grad[0, 0, 3, 3] == 0
    assert logits.grad[0, 0, 0, 0] < 0  # raise the fault pixel
    assert logits.grad[0, 0, 1, 1] > 0  # lower a non-fault pixel


def test_unknown_unet_settings_are_rejected():
    with pytest.raises(ValueError, match="no_such"):
        UNetModel(no_such=1)
    with pytest.raises(ValueError, match="kind"):
        build_model({"kind": "forest"})


def test_unet_config_gets_unet_defaults_not_gradient_boosting_ones(synthetic):
    cfg = load_config({"model": {"kind": "unet", "steps": 5}})

    assert cfg["model"]["kind"] == "unet" and cfg["model"]["steps"] == 5
    assert "max_iter" not in cfg["model"] and "patch_size" in cfg["model"]
    assert load_config({})["model"]["kind"] == "gbt"


def test_a_unet_run_produces_a_valid_submission(synthetic):
    with open(synthetic.config, "rb") as f:
        config = tomllib.load(f)
    config["model"] = {"kind": "unet", **TINY, "steps": 20}
    config["sampling"] = {"negative_ratio": 1e9}

    result = run_experiment(config)

    assert validate_submission(result.submission_path, synthetic.features, synthetic.labels) == []
    assert result.scores["mean_withheld_score_postprocessed"] >= result.scores["mean_withheld_score_raw"]
