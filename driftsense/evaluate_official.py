"""Evaluate frozen RUL estimators at the last observed cycle of each official test engine."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from xgboost import XGBRegressor

from driftsense.data import CHECKSUMS, load_frame
from driftsense.evaluation import regression_metrics
from driftsense.model import load_bundle
from driftsense.train import json_file


def evaluate(data_dir, artifact_dir):
    for name in ("test_FD001.txt", "RUL_FD001.txt"):
        if hashlib.sha256((data_dir / name).read_bytes()).hexdigest() != CHECKSUMS[name]:
            raise ValueError(f"{name} did not match the published project manifest")
    sample = load_frame(data_dir / "test_FD001.txt")
    target = np.loadtxt(data_dir / "RUL_FD001.txt")
    bundle = load_bundle(artifact_dir)
    if bundle["data_sha256"] != CHECKSUMS["train_FD001.txt"]:
        raise ValueError("This protocol requires the FD001 run-to-failure training source")
    last = sample.groupby("unit", sort=True).tail(1)
    if not np.array_equal(last.unit, np.arange(1, len(target) + 1)):
        raise ValueError("Official endpoint identifiers and target order must agree")
    features = bundle["features"].transform(sample).loc[last.index]
    estimates = bundle["rul_model"].predict(features)
    models = {"rf_rul": regression_metrics(target, estimates)}
    if (artifact_dir / "xgb_rul.ubj").exists():
        xgb = XGBRegressor()
        xgb.load_model(artifact_dir / "xgb_rul.ubj")
        models["xgb_rul"] = regression_metrics(target, np.maximum(0, xgb.predict(features)))
    if "_deep" in bundle:
        from driftsense.deep import predict_deep
        temporal = [predict_deep(bundle["_deep"], history)["temporal_rul"]
                    for _, history in sample.groupby("unit", sort=True)]
        models["lstm_rul"] = regression_metrics(target, temporal)
    return {"protocol": "one final snapshot per official truncated test engine, uncapped targets in cycles",
            "training_engines": len(bundle["split_units"]["train"]),
            "model_version": bundle["model_version"], "endpoints": len(target),
            "source_sha256": CHECKSUMS, "models": models,
            "rf_interval_coverage": float((np.abs(estimates - target) <= bundle["interval_radius"]).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/classical"))
    parser.add_argument("--out", type=Path, default=Path("reports/official_endpoints.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_file(args.out, evaluate(args.data_dir, args.artifacts))


if __name__ == "__main__":
    main()
