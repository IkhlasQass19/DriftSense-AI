import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from driftsense.data import MEASUREMENTS, SENSORS, split_units
from driftsense.deep import (ae_scores, evaluate, fit, load_deep, predict_deep,
                             save_deep, temporal_arrays, window_indices)


def trajectory():
    records = []
    for unit in range(1, 11):
        for c in range(1, 10):
            row = {"unit": unit, "cycle": c, **{s: float(j + 1) for j, s in enumerate(MEASUREMENTS)}}
            row["s2"] = 3 * unit + c
            row["s3"] = np.nan if 4 <= c <= 8 else unit - .5 * c
            records.append(row)
    return pd.DataFrame(records)


def test_windows_restart_on_unit_change_or_gap():
    frame = pd.DataFrame({"unit": [1, 1, 1, 2, 2], "cycle": [1, 2, 4, 1, 2]})
    assert window_indices(frame, 3).tolist() == [[0, 0, 0], [0, 0, 1], [2, 2, 2],
                                                  [3, 3, 3], [3, 3, 4]]


def test_forecast_masks_roundtrip_and_online_equivalence(tmp_path):
    parts = split_units(trajectory(), 42)
    cfg = dict(seed=42, window=3, hidden=8, bottleneck=2, healthy_cycles=3,
               healthy_quantile=.99, horizon=2, rul_scale=10, autoencoder_epochs=1,
               temporal_epochs=1, forecast_loss_weight=.5, batch_size=16,
               learning_rate=.002, cpu_threads=1)
    model = fit(parts["train"], cfg, {})
    test = parts["test"]
    results = evaluate(model, parts["calibration"], test)
    assert results["scored_forecast_origins"] == 16
    test = test[test.unit == test.unit.iloc[0]].reset_index(drop=True)
    x, current, target, valid = temporal_arrays(test, model.metadata)
    assert not valid[-1].any()  # The terminal row has no forecast target.
    assert valid[2].tolist() == [True, False]  # Next-cycle missing s3 is unscored.
    assert torch.isfinite(target).all()
    save_deep(model, tmp_path / "checkpoint.pt")
    restored = load_deep(tmp_path)
    with torch.inference_mode():
        life, z = restored.temporal(x, current)
    for row in range(len(test)):
        history = test.iloc[:row + 1]
        scored = predict_deep(restored, history.tail(cfg["window"] + 1))
        assert scored == predict_deep(restored, history)
        assert scored["forecast_cycle"] == row + 2
        assert set(scored["forecast"]) == set(SENSORS)
        assert scored["temporal_rul"] == pytest.approx(float(life[row]) * cfg["rul_scale"], rel=1e-5)
        assert scored["autoencoder_score"] == pytest.approx(float(ae_scores(restored, test)[row]), abs=1e-5)
        scale = model.metadata["temporal_scale"]
        i = scale["columns"].index("s2")
        assert scored["forecast"]["s2"] == pytest.approx(float(z[row, 0]) * scale["sd"][i] + scale["mean"][i])
        assert scored["forecast"]["s1"] == test.s1.iloc[row]
