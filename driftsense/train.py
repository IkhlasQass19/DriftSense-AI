"""Train, calibrate, and evaluate classical models on disjoint complete engine lives."""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score

from driftsense.data import SENSORS, load_frame, split_units
from driftsense.detection import JointMonitor
from driftsense.evaluation import interval_radius, regression_metrics, remaining_life, warning_metrics
from driftsense.features import CausalFeatures
from driftsense.model import grouped_shap, shap_values

LOG = logging.getLogger(__name__)


def step(stage, **fields):
    LOG.info(json.dumps({"stage": stage, **fields}))


def risk_params(config, train, require_full):
    try:
        import optuna
    except ImportError:
        if require_full:
            raise
        return {"min_samples_leaf": 5, "max_features": 0.5}, {"status": "optuna_unavailable"}

    # Fit preprocessing again on the inner training equipment, before evaluating candidates.
    seed = config["seed"]
    ids = np.random.default_rng(seed + 1).permutation(np.sort(train.unit.unique()))
    held = ids[:max(1, len(ids) // 5)]
    inner_tr = train[~train.unit.isin(held)]
    inner_val = train[train.unit.isin(held)]
    feat = CausalFeatures(config["window"]).fit(inner_tr)
    x1, x2 = feat.transform(inner_tr), feat.transform(inner_val)
    y1, y2 = (remaining_life(f) <= config["horizon"] for f in (inner_tr, inner_val))
    def objective(trial):
        model = RandomForestClassifier(
            n_estimators=config["forest_trees"], max_depth=config["forest_depth"],
            random_state=seed, n_jobs=1,
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 3, 14),
            max_features=trial.suggest_categorical("max_features", [0.35, 0.5, 0.7]),
        ).fit(x1, y1)
        return float(average_precision_score(y2, model.predict_proba(x2)[:, 1]))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=config["optuna_trials"])
    return study.best_params, {"status": "completed", "inner_validation_engines": sorted(map(int, held)),
                              "best_inner_average_precision": study.best_value, "trials": [
                                  {"parameters": t.params, "average_precision": t.value} for t in study.trials]}


def fit_forecast(bundle, train, test, x_train, x_test, alpha):
    """Train on actual one-cycle transitions. A gap or missing next target is excluded."""
    def pairs(frame):
        nxt = frame.groupby("unit")[SENSORS].shift(-1)
        adjacent = frame.groupby("unit")["cycle"].shift(-1).eq(frame.cycle + 1)
        return nxt, adjacent & nxt.notna().all(axis=1)

    target, valid = pairs(train)
    model = Ridge(alpha=alpha).fit(x_train.loc[valid], target.loc[valid])
    bundle["forecast_model"] = model
    future, valid = pairs(test)
    forecast = model.predict(x_test.loc[valid])
    current = (x_test.loc[valid, SENSORS] * bundle["features"].scales_[SENSORS]
               + bundle["features"].means_[SENSORS]).to_numpy()
    actual = future.loc[valid].to_numpy()
    results = {}
    for name, prediction in (("ridge_forecast", forecast), ("persistence", current)):
        results[name] = {"transitions": int(valid.sum()), "per_sensor": {
            sensor: regression_metrics(actual[:, i], prediction[:, i]) for i, sensor in enumerate(SENSORS)}}
    return results


def json_file(path, payload):
    content = json.dumps(payload, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        temp.write(content + "\n")
    os.chmod(temp.name, 0o644)
    Path(temp.name).replace(path)


def save_model(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        joblib.dump(obj, temp, compress=3)
    os.chmod(temp.name, 0o644)
    Path(temp.name).replace(path)


def train_models(data_path, config, artifacts, reports, require_full=False):
    artifacts.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    if "test_fd" in data_path.name.lower():
        raise ValueError("Training/evaluation needs complete run-to-failure lives")
    split = split_units(load_frame(data_path), config["seed"])
    tr, ca, te = (split[name] for name in ("train", "calibration", "test"))
    splits = {k: sorted(map(int, f.unit.unique())) for k, f in split.items()}
    seed, horizon = config["seed"], config["horizon"]
    params, tuning = risk_params(config, tr, require_full)
    fe = CausalFeatures(config["window"]).fit(tr)
    xt, xc, xe = (fe.transform(frame) for frame in (tr, ca, te))
    yt, yc, ye = (remaining_life(frame) for frame in (tr, ca, te))
    models, skipped = {}, []
    step("fit", train_rows=len(tr), test_rows=len(te))
    healthy = tr.cycle <= config["healthy_cycles"]
    monitor = JointMonitor().fit(xt.loc[healthy, SENSORS])
    iso = IsolationForest(n_estimators=config["isolation_trees"], random_state=seed, n_jobs=1).fit(
        xt.loc[healthy, SENSORS])
    hc = ca.cycle <= config["healthy_cycles"]
    mz, md = monitor.scores(xc.loc[hc, SENSORS])
    iz = -iso.score_samples(xc.loc[hc, SENSORS])
    limits = [float(np.quantile(arr, config["healthy_quantile"], method="higher")) for arr in (mz, md, iz)]
    ez, ed = monitor.scores(xe[SENSORS])
    for name, score, limit in zip(("threshold", "mahalanobis", "isolation_forest"),
                                  (ez, ed, -iso.score_samples(xe[SENSORS])), limits, strict=True):
        models[name] = warning_metrics(te, score, limit, horizon)
    forest = {"n_estimators": config["forest_trees"], "max_depth": config["forest_depth"],
              "random_state": seed, "n_jobs": 1}
    risk = RandomForestClassifier(**forest, **params).fit(xt, yt <= horizon)
    rul = RandomForestRegressor(**forest, max_features=0.7, min_samples_leaf=5).fit(xt, yt)
    risk_scores = risk.predict_proba(xe)[:, 1]
    models["rf_risk"] = warning_metrics(te, risk_scores, config["risk_threshold"], horizon)
    # At a cutoff of 1 this continuous score exactly reproduces the deployed OR rule.
    combined = np.maximum(ed / limits[1], risk_scores / config["risk_threshold"])
    models["combined_alert"] = warning_metrics(te, combined, 1.0, horizon)
    pred = rul.predict(xe)
    models["rf_rul"] = regression_metrics(ye, pred)
    expected_life = float(tr.groupby("unit").cycle.max().median())
    models["age_rul"] = regression_metrics(ye, np.maximum(0, expected_life - te.cycle))
    try:
        from xgboost import XGBClassifier, XGBRegressor
    except ImportError:
        if require_full:
            raise
        skipped.append("xgboost_unavailable")
    else:
        kw = {"n_estimators": config["xgb_trees"], "max_depth": 3, "learning_rate": 0.07,
              "random_state": seed, "n_jobs": 1, "tree_method": "hist"}
        clf = XGBClassifier(**kw).fit(xt, yt <= horizon)
        reg = XGBRegressor(**kw).fit(xt, yt)
        models["xgb_risk"] = warning_metrics(te, clf.predict_proba(xe)[:, 1], config["risk_threshold"], horizon)
        models["xgb_rul"] = regression_metrics(ye, np.maximum(0.0, reg.predict(xe)))
        clf.save_model(artifacts / "xgb_risk.ubj")
        reg.save_model(artifacts / "xgb_rul.ubj")

    coverage = config["interval_coverage"]
    radius = interval_radius(ca, yc - rul.predict(xc), coverage, seed)
    covered = np.abs(pred - ye) <= radius
    rng = np.random.default_rng(seed + 2)
    uniform_rows = [rng.choice(pos) for pos in te.groupby("unit", sort=True).indices.values()]
    sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    versions = {pkg: importlib.metadata.version(pkg) for pkg in ["numpy", "pandas", "scikit-learn", "shap", "joblib"]}
    for pkg in ("xgboost", "xgboost-cpu", "optuna"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    version_hash = hashlib.sha256()
    for module in ("train.py", "model.py", "data.py", "features.py", "detection.py", "evaluation.py"):
        version_hash.update(Path(__file__).with_name(module).read_bytes())
    version_hash.update(json.dumps([config, sha, versions], sort_keys=True).encode())
    tag = f'{config["version"]}-{version_hash.hexdigest()[:12]}'
    bundle = {
        "schema_version": 1, "model_version": tag, "data_sha256": sha, "window": config["window"],
        "split_units": splits, "features": fe, "monitor": monitor, "isolation_forest": iso,
        "risk_model": risk, "rul_model": rul, "risk_threshold": float(config["risk_threshold"]),
        "horizon": horizon, "interval_radius": radius, "interval_coverage": coverage,
        "marginal_threshold": limits[0], "joint_threshold": limits[1], "iforest_threshold": limits[2],
    }
    models.update(fit_forecast(bundle, tr, te, xt, xe, config["ridge_alpha"]))
    # Enforce the individual in-band condition against exactly the deployed marginal detector.
    joint_only = (ed >= limits[1]) & (ez < limits[0])
    useful = joint_only & (ye > 0) & (ye <= horizon)
    examples = te.loc[useful, ["unit", "cycle"]].copy()
    examples["remaining_life"] = ye[useful]
    examples["joint_score"] = ed[useful]
    examples["largest_abs_z"] = ez[useful]
    examples = examples.groupby("unit", sort=True).head(1).head(10)
    signature = {"joint_only_cycles": int(joint_only.sum()), "joint_only_pre_failure_cycles": int(useful.sum()),
                 "joint_only_negative_cycles": int((joint_only & (ye > horizon)).sum()),
                 "joint_only_pre_failure_units": int(te.loc[useful, "unit"].nunique()),
                 "marginal_threshold": limits[0], "joint_threshold": limits[1],
                 "examples": examples.to_dict(orient="records")}
    sample_ids = rng.choice(len(xe), size=min(config["explanation_examples"], len(xe)), replace=False)
    values, base = shap_values(bundle, xe.iloc[sample_ids])
    groups = [grouped_shap(xe.columns, row) for row in values]
    importance = {sensor: float(np.mean([abs(vals[sensor]) for vals, _ in groups])) for sensor in SENSORS}
    explanations = {"sample_rows": len(values), "target": "RF predicted remaining cycles",
                    "method": "SHAP TreeExplainer, tree_path_dependent",
                    "base": base, "mean_absolute_grouped_sensor_shap": importance,
                    "maximum_additivity_error": float(np.max(np.abs(pred[sample_ids] - (base + values.sum(axis=1)))))}
    del bundle["_explainer"]
    save_model(artifacts / "bundle.joblib", bundle)
    report = {"model_version": tag, "data_file": data_path.name, "data_sha256": sha, "config": config,
              "python": platform.python_version(), "package_versions": versions, "splits": splits,
              "rows": {k: len(f) for k, f in split.items()}, "models": models, "signature": signature,
              "interval": {"nominal": coverage, "radius_cycles": radius, "cycle_pooled_coverage": float(covered.mean()),
                           "one_cycle_per_engine_coverage": float(covered[uniform_rows].mean()),
                           "mean_width_cycles": float(np.mean(pred + radius - np.maximum(0., pred-radius)))},
              "explanations": explanations, "tuning": tuning, "skipped": skipped}
    json_file(reports / "classical.json", report)
    (reports / "classical.md").write_text(render_report(report))
    step("complete", model_version=tag, bundle=str(artifacts / "bundle.joblib"))
    return report


def fmt(value):
    return f"{value:.3f}" if value is not None else "—"


def render_report(report):
    m = report["models"]
    lines = ["# Classical experiments", "", f'Run `{report["model_version"]}`, dataset `{report["data_file"]}`.',
             "", "## Warnings on held-out complete engines", "",
             "| Model | Precision | Recall | F1 | Average precision | False alarm rate | Engines warned | Median advance (cycles) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in m.items():
        if "f1" in result:
            cells = [fmt(result[key]) for key in ("precision","recall","f1","pr_auc","false_alarm_rate")]
            lines.append("| " + " | ".join([name, *cells, f'{result["detected_units"]}/{result["failure_units"]}',
                                          fmt(result["median_lead_cycles"])]) + " |")
    lines += ["", "Precision and recall count cycles at or inside the configured failure horizon. Average precision is the step-weighted area under the precision–recall curve. False alarm rate divides alerted negative cycles by all negative cycles. The median lead uses the earliest alert strictly before failure within the horizon on detected engines. The JSON also counts misses and engines whose first alert came too early.", "",
              "## Remaining useful life", "", "| Model | MAE (cycles) | RMSE (cycles) |", "|---|---:|---:|"]
    for name, result in m.items():
        if "mae" in result:
            lines.append(f'| {name} | {fmt(result["mae"])} | {fmt(result["rmse"])} |')
    sig, inter = report["signature"], report["interval"]
    lines += ["", f'The joint detector alerted on {sig["joint_only_cycles"]} cycles with all monitored channels inside their marginal thresholds. These included {sig["joint_only_pre_failure_cycles"]} advance-warning cycles across {sig["joint_only_pre_failure_units"]} engines and {sig["joint_only_negative_cycles"]} cycles outside the horizon.', "",
              f'Random-forest RUL interval half-width was {inter["radius_cycles"]:.2f} cycles. Test coverage was {inter["cycle_pooled_coverage"]:.1%} over all rows and {inter["one_cycle_per_engine_coverage"]:.1%} on one randomly selected cycle per engine.', "",
              "Per-sensor next-cycle forecast errors, SHAP importance, sampled in-band warnings, fitted thresholds, optimization trials and engine membership are available in [classical.json](classical.json).", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/classical-v1.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/classical"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--require-full", action="store_true", help="Require XGBoost and Optuna as well")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train_models(args.data, json.loads(args.config.read_text()), args.artifacts, args.reports, args.require_full)


if __name__ == "__main__":
    main()
