"""Classical deployment bundle and inference. Load only project-owned trusted artifacts."""
import hashlib
import os
from pathlib import Path

import joblib
import numpy as np
import shap

from driftsense.data import SENSORS


def load_bundle(artifact_dir):
    path = Path(artifact_dir)
    bundle = joblib.load(path / "bundle.joblib")
    if bundle.get("schema_version") != 1:
        raise ValueError("Unsupported model bundle")
    bundle["_explainer"] = shap.TreeExplainer(bundle["rul_model"], feature_perturbation="tree_path_dependent")
    override = os.getenv("DEEP_ARTIFACT_DIR")
    deep_dir = Path(override) if override else path.parent / "deep"
    if override and not (deep_dir / "checkpoint.pt").is_file():
        raise FileNotFoundError(f"No deep checkpoint in {deep_dir}")
    if (deep_dir / "checkpoint.pt").is_file():
        from driftsense.deep import load_deep
        deep = load_deep(deep_dir)
        for key in ("data_sha256", "split_units", "window"):
            if deep.metadata[key] != bundle[key]:
                raise ValueError(f"Deep checkpoint is incompatible with classical model ({key})")
        bundle["_deep"] = deep
        deep_hash = hashlib.sha256((deep_dir / "checkpoint.pt").read_bytes()).hexdigest()[:10]
        bundle["model_version"] += f"-deep-{deep_hash}"
    return bundle


def shap_values(bundle, features):
    if "_explainer" not in bundle:
        bundle["_explainer"] = shap.TreeExplainer(bundle["rul_model"], feature_perturbation="tree_path_dependent")
    explainer = bundle["_explainer"]
    values = np.asarray(explainer.shap_values(features))
    return values, float(np.asarray(explainer.expected_value).item())


def grouped_shap(columns, values):
    sensors = {name: 0.0 for name in SENSORS}
    context = 0.0
    for name, value in zip(columns, values, strict=True):
        original = name.split("_")[0]
        if original in sensors:
            sensors[original] += float(value)
        else:
            context += float(value)
    return sensors, context


def predict_history(bundle, frame):
    """Predict for the latest cycle of one engine; all input rows must be historical."""
    if frame.empty or frame.unit.nunique() != 1:
        raise ValueError("Provide a nonempty history belonging to one engine")
    frame = frame.sort_values("cycle")
    latest = bundle["features"].transform(frame).iloc[[-1]]
    marginal, joint = bundle["monitor"].scores(latest[SENSORS])
    base_score, score = float(marginal[0]), float(joint[0])
    risk = float(bundle["risk_model"].predict_proba(latest)[0, 1])
    rul = float(bundle["rul_model"].predict(latest)[0])
    forecast = bundle["forecast_model"].predict(latest)[0]
    values, base = shap_values(bundle, latest)
    explanation, context = grouped_shap(latest.columns, values[0])
    radius = bundle["interval_radius"]
    prediction = {
        "risk": risk, "rul": rul, "rul_lower": max(0.0, rul - radius), "rul_upper": rul + radius,
        "risk_threshold": bundle["risk_threshold"],
        "risk_horizon": bundle["horizon"], "interval_coverage": bundle["interval_coverage"],
        "anomaly_score": score, "anomaly": bool(score >= bundle["joint_threshold"]),
        "anomaly_threshold": bundle["joint_threshold"],
        "baseline_score": base_score, "baseline_threshold": bundle["marginal_threshold"],
        "baseline_alert": bool(base_score >= bundle["marginal_threshold"]),
        "forecast": dict(zip(SENSORS, map(float, forecast), strict=True)), "forecast_source": "ridge",
        "explanation": explanation, "explanation_base": base, "explanation_context": context,
        "explanation_target": "rf_rul_cycles",
    }
    if "_deep" in bundle:
        from driftsense.deep import predict_deep
        prediction.update(predict_deep(bundle["_deep"], frame))
        prediction["forecast_source"] = "lstm"
    return prediction
