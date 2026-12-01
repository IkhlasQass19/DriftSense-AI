"""Metrics on complete, held-out run-to-failure trajectories."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score


def remaining_life(frame):
    """Ground truth. Use only for supervised targets and offline evaluation."""
    return (frame.groupby("unit")["cycle"].transform("max") - frame["cycle"]).to_numpy()


def regression_metrics(y, prediction):
    errors = np.asarray(prediction) - np.asarray(y)
    return {"mae": float(np.mean(np.abs(errors))), "rmse": float(np.sqrt(np.mean(errors**2)))}


def warning_metrics(frame, scores, threshold, horizon=30):
    """Every row is eligible for risk metrics; an advance warning must precede failure."""
    rul = remaining_life(frame)
    score = np.asarray(scores, dtype=float)
    if len(score) != len(frame) or not np.isfinite(score).all():
        raise ValueError("Supply a finite score for each evaluation row")
    target = rul <= horizon
    alarm = score >= threshold
    early = ~target
    false_count = int((alarm & early).sum())
    advance = (rul > 0) & target & alarm
    sample = pd.DataFrame({"unit": frame["unit"].to_numpy(), "rul": rul, "alarm": alarm})
    per_unit = sample.loc[advance].groupby("unit")["rul"].max()
    first = sample.loc[alarm].groupby("unit")["rul"].max()
    units = int(frame["unit"].nunique())
    return {
        "precision": float(precision_score(target, alarm, zero_division=0)),
        "recall": float(recall_score(target, alarm, zero_division=0)),
        "f1": float(f1_score(target, alarm, zero_division=0)),
        "pr_auc": float(average_precision_score(target, score)) if target.any() else None,
        "threshold": float(threshold), "positive_prevalence": float(target.mean()),
        "false_alarm_rate": false_count / int(early.sum()) if early.any() else None,
        "false_alarm_cycles": false_count, "negative_cycles": int(early.sum()),
        "failure_units": units, "detected_units": int(len(per_unit)),
        "median_lead_cycles": float(per_unit.median()) if len(per_unit) else None,
        "first_alert_too_early_units": int((first > horizon).sum()),
        "first_alert_in_window_units": int(((first > 0) & (first <= horizon)).sum()),
        "missed_advance_warning_units": units - int(len(per_unit)),
    }


def interval_radius(calibration, errors, coverage, seed):
    """Split conformal using one uniform cycle per independent calibration engine."""
    if not 0 < coverage < 1:
        raise ValueError("Coverage must be between zero and one")
    rng = np.random.default_rng(seed)
    group_scores = []
    for _, indices in calibration.groupby("unit", sort=True).indices.items():
        group_scores.append(abs(float(errors[rng.choice(indices)])))
    rank = int(np.ceil((len(group_scores) + 1) * coverage))
    if rank > len(group_scores):
        raise ValueError("Too few calibration engines for the requested finite conformal interval")
    return float(np.sort(group_scores)[rank - 1])
