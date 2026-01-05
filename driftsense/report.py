"""Assemble the dashboard comparison only for experiments with identical test engines."""
import argparse
import json
from pathlib import Path

LABELS = {
    "threshold": "Individual sensor thresholds", "mahalanobis": "Joint sensor distance",
    "isolation_forest": "Isolation Forest", "rf_risk": "Random Forest risk",
    "xgb_risk": "XGBoost risk", "autoencoder": "Autoencoder",
    "deployed_alert": "Deployed combined alert", "combined_alert": "Deployed combined alert",
    "age_rul": "Median lifetime minus age", "rf_rul": "Random Forest RUL",
    "xgb_rul": "XGBoost RUL", "lstm_rul": "LSTM RUL",
    "ridge_forecast": "Ridge forecast", "persistence": "Last reading carried forward",
    "lstm_forecast": "LSTM forecast",
}


def combine(directory: Path):
    def read(name):
        return json.loads((directory / name).read_text())
    classic, deep = read("classical.json"), read("deep.json")
    if (classic["splits"], classic["data_sha256"]) != (deep["splits"], deep["data_sha256"]):
        raise ValueError("Model experiments use different engines or source data")
    if classic["config"]["horizon"] != deep["config"]["horizon"]:
        raise ValueError("Incompatible failure horizons")
    models = {}
    for source in [classic, deep]:
        for key, metrics in source["models"].items():
            task = "warning" if "f1" in metrics else "rul" if "mae" in metrics else "forecast"
            models.setdefault(key, {"label": LABELS.get(key, key.replace("_", " ").title()), "task": task}).update(metrics)
    result = {key: classic[key] for key in ["splits", "rows", "signature", "interval", "explanations", "data_sha256"]}
    result.update(schema_version=1, dataset="NASA C-MAPSS FD001", horizon_cycles=classic["config"]["horizon"],
                  classical_version=classic["model_version"], deep_version=deep["version"], models=models,
                  forecast_scored_origins=deep["scored_forecast_origins"])
    out = directory / "comparison.json"
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    print(combine(parser.parse_args().reports))
