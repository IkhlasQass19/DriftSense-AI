import numpy as np
import pandas as pd
import pytest

from driftsense.detection import JointMonitor
from driftsense.evaluation import interval_radius, remaining_life, warning_metrics


def test_warning_window_and_earliest_alert_are_distinct():
    frame = pd.DataFrame({"unit": [7]*5 + [11]*5, "cycle": [1, 2, 3, 4, 5]*2})
    scores = [9, 0, 2, 0, 0, 0, 0, 0, 0, 2]
    result = warning_metrics(frame, scores, threshold=2, horizon=2)
    np.testing.assert_array_equal(remaining_life(frame), [4, 3, 2, 1, 0]*2)
    assert result["detected_units"] == 1
    assert result["first_alert_too_early_units"] == 1
    assert result["median_lead_cycles"] == 2
    assert result["false_alarm_rate"] == 0.25
    assert result["missed_advance_warning_units"] == 1
    assert result["first_alert_in_window_units"] == 0


def test_conformal_engine_scores_and_finite_rank():
    frame = pd.DataFrame({"unit": [1, 1, 1, 2, 3, 4], "cycle": [1, 2, 3, 1, 1, 1]})
    err = np.array([100, 100, 100, 2, 3, 4])
    assert interval_radius(frame, err, coverage=.60, seed=2) == 4
    with pytest.raises(ValueError, match="Too few"):
        interval_radius(frame, err, coverage=.90, seed=2)


def test_joint_monitor_detects_marginally_normal_broken_correlation():
    rng = np.random.default_rng(2387)
    latent = rng.normal(size=1200)
    healthy = np.stack([latent, latent + rng.normal(0, .025, 1200), np.ones(1200)], axis=1)
    monitor = JointMonitor().fit(healthy[:900])
    independent_reference = monitor.scores(healthy[900:])
    limits = [np.quantile(s, .99, method="higher") for s in independent_reference]
    marginal, joint = monitor.scores([[.8, -.8, 1.]])
    assert marginal[0] < limits[0] and joint[0] > limits[1]
