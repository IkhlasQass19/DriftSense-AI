"""Reproduce a separate machine-failure classification experiment on UCI AI4I."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SOURCE = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
DIGEST = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
MEASURES = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
            "Torque [Nm]", "Tool wear [min]"]
INPUTS = ["Type", *MEASURES]
LABEL = "Machine failure"


def fetch(path: Path) -> None:
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST:
        return
    with urllib.request.urlopen(SOURCE, timeout=90) as response:
        archive = response.read(1_000_001)
    if len(archive) > 1_000_000:
        raise ValueError("Unexpected UCI archive size")
    with zipfile.ZipFile(io.BytesIO(archive)) as source:
        if source.getinfo("ai4i2020.csv").file_size > 1_000_000:
            raise ValueError("Unexpected CSV size")
        data = source.read("ai4i2020.csv")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("AI4I CSV failed SHA-256 verification")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        output.write(data)
    os.replace(output.name, path)


def features():
    return ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), MEASURES),
        ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ])


def operating_point(y, scores):
    p, r, cutoffs = precision_recall_curve(y, scores)
    return float(cutoffs[np.argmax(2 * p[:-1] * r[:-1] / np.maximum(1e-12, p[:-1] + r[:-1]))])


def evaluate(path: Path, config: dict, artifacts: Path, report: Path) -> dict:
    fetch(path)
    df = pd.read_csv(path).sort_values("UDI")
    train = df[df.UDI <= config["train_last_udi"]]
    valid = df[df.UDI.between(config["train_last_udi"] + 1, config["calibration_last_udi"])]
    test = df[df.UDI > config["calibration_last_udi"]]
    result = {
        "dataset": "UCI AI4I 2020", "source_csv_sha256": DIGEST, "config": config,
        "target": "failure at current observation", "input_columns": INPUTS,
        "splits": {k: {"rows": len(d), "failures": int(d[LABEL].sum())}
                   for k, d in [("train", train), ("calibration", valid), ("test", test)]},
        "models": {},
    }
    artifacts.mkdir(parents=True, exist_ok=True)
    for key, estimator in {
        "logistic": LogisticRegression(max_iter=1000, random_state=config["seed"]),
        "forest": RandomForestClassifier(random_state=config["seed"], **config["forest"]),
    }.items():
        pipeline = make_pipeline(features(), estimator).fit(train[INPUTS], train[LABEL])
        threshold = operating_point(valid[LABEL], pipeline.predict_proba(valid[INPUTS])[:, 1])
        scores = pipeline.predict_proba(test[INPUTS])[:, 1]
        alarms = scores >= threshold
        p, r, f1, _ = precision_recall_fscore_support(test[LABEL], alarms, average="binary", zero_division=0)
        tn, fp, fn, tp = confusion_matrix(test[LABEL], alarms, labels=[0, 1]).ravel()
        result["models"][key] = {"threshold": threshold, "precision": float(p), "recall": float(r),
                                 "f1": float(f1), "pr_auc": float(average_precision_score(test[LABEL], scores)),
                                 "false_alarm_rate": float(fp / (tn + fp)),
                                 "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}
        joblib.dump({"pipeline": pipeline, "threshold": threshold}, artifacts / f"{key}.joblib", compress=3)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/raw/ai4i2020.csv"))
    cli.add_argument("--config", type=Path, default=Path("configs/ai4i-v1.json"))
    cli.add_argument("--artifacts", type=Path, default=Path("artifacts/ai4i"))
    cli.add_argument("--report", type=Path, default=Path("reports/ai4i.json"))
    args = cli.parse_args()
    print(json.dumps(evaluate(args.data, json.loads(args.config.read_text()), args.artifacts, args.report), indent=2))
