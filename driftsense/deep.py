"""CPU-reproducible normal-reference autoencoder and multi-task temporal regression."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .data import MEASUREMENTS, SENSORS, canonical_frame, load_frame, split_units
from .evaluation import regression_metrics, remaining_life, warning_metrics

LOG = logging.getLogger("driftsense.deep")


def ordered(frame):
    return canonical_frame(frame).sort_values(["unit", "cycle"], ignore_index=True)


def segments(frame):
    """A new engine or a gap starts a fresh sequence."""
    units = frame["unit"].to_numpy()
    cycles = frame["cycle"].to_numpy()
    return np.r_[True, (units[1:] != units[:-1]) | (np.diff(cycles) != 1)]


def fit_scale(frame, columns):
    """Training-only median, mean and population SD. Exclude training constants."""
    values = frame[columns]
    median = values.median().fillna(0)
    filled = values.fillna(median)
    mean = filled.mean()
    sd = filled.std(ddof=0)
    active = (sd > np.maximum(1e-8, 1e-9 * mean.abs())) & values.notna().any()
    return {"columns": list(columns), "median": median.tolist(), "mean": mean.tolist(),
            "sd": sd.where(active, 1.0).tolist(), "active": active.tolist()}


def scale_values(frame, scale):
    data = frame[scale["columns"]]
    data = data.groupby(np.cumsum(segments(frame)), sort=False).ffill(limit=1)
    raw = np.where(data.isna(), scale["median"], data.to_numpy())
    return ((raw - scale["mean"]) / scale["sd"]).astype("float32")


def window_indices(frame, window):
    """Right-aligned trailing windows. Left-pad short runs with their first reading."""
    row = np.arange(len(frame))
    starts = np.maximum.accumulate(np.where(segments(frame), row, 0))
    return np.maximum(starts[:, None], row[:, None] - np.arange(window - 1, -1, -1))


def temporal_arrays(frame, metadata):
    scale = metadata["temporal_scale"]
    z = scale_values(frame, scale)
    active = np.asarray(scale["active"], dtype=bool)
    cols = np.asarray(scale["columns"])
    target_idx = np.where(active & np.isin(cols, SENSORS))[0]
    if not len(target_idx):
        raise ValueError("Temporal training needs at least one varying sensor")
    features = np.column_stack((z[:, active], frame["cycle"] / metadata["age_scale"])).astype("float32")
    windows = torch.from_numpy(features[window_indices(frame, metadata["window"])])
    current = z[:, target_idx]
    target = np.roll(current, -1, axis=0).copy()
    observed = np.isfinite(frame[cols[target_idx]].to_numpy())
    valid = np.roll(observed, -1, axis=0)
    valid &= np.r_[~segments(frame)[1:], False][:, None]
    return windows, torch.from_numpy(current), torch.from_numpy(target), torch.from_numpy(valid)


class Autoencoder(nn.Module):
    def __init__(self, size, hidden, bottleneck):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(size, hidden), nn.Tanh(), nn.Linear(hidden, bottleneck),
                                 nn.Linear(bottleneck, hidden), nn.Tanh(), nn.Linear(hidden, size))

    def forward(self, x):
        return self.net(x)


class TemporalModel(nn.Module):
    def __init__(self, inputs, sensors, hidden):
        super().__init__()
        self.encoder = nn.LSTM(inputs, hidden, batch_first=True)
        self.life = nn.Linear(hidden, 1)
        self.change = nn.Linear(hidden, sensors)
        nn.init.zeros_(self.change.weight)
        nn.init.zeros_(self.change.bias)

    def forward(self, windows, current):
        _, (h, _) = self.encoder(windows)
        return F.softplus(self.life(h[-1]).squeeze(-1)), current + self.change(h[-1])


@dataclass
class DeepModels:
    autoencoder: Autoencoder
    temporal: TemporalModel
    metadata: dict


def build_models(meta):
    ae_size = sum(meta["healthy_scale"]["active"])
    active = meta["temporal_scale"]["active"]
    config = meta["config"]
    if not ae_size:
        raise ValueError("Healthy reference data has no varying sensors")
    return DeepModels(Autoencoder(ae_size, config["hidden"], config["bottleneck"]),
                      TemporalModel(sum(active) + 1, sum(a for c, a in zip(MEASUREMENTS, active)
                                                         if c in SENSORS), config["hidden"]), meta)


def ae_input(frame, meta):
    scale = meta["healthy_scale"]
    return torch.from_numpy(scale_values(frame, scale)[:, scale["active"]])


def optimize(net, rows, epochs, cfg, compute_loss):
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    net.train()
    for epoch in range(epochs):
        total = 0.
        for indices in torch.randperm(rows, generator=generator).split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = compute_loss(indices)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
            total += loss.item() * len(indices)
        LOG.info(json.dumps({"event": "epoch", "model": type(net).__name__,
                             "epoch": epoch + 1, "mean_loss": total / rows}))
    net.eval()


def fit(train, cfg, meta):
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    normal = train.loc[train.cycle <= cfg["healthy_cycles"]]
    if normal.empty:
        raise ValueError("No early-life samples available to fit the healthy reference")
    meta.update(config=cfg, window=cfg["window"], healthy_scale=fit_scale(normal, SENSORS),
                temporal_scale=fit_scale(train, MEASUREMENTS), age_scale=float(train["cycle"].max()))
    models = build_models(meta)
    healthy_x = ae_input(normal, meta)
    optimize(models.autoencoder, len(normal), cfg["autoencoder_epochs"], cfg,
             lambda idx: F.mse_loss(models.autoencoder(healthy_x[idx]), healthy_x[idx]))
    x, current, target, valid = temporal_arrays(train, meta)
    y = torch.tensor(remaining_life(train) / cfg["rul_scale"], dtype=torch.float32)

    def temporal_loss(idx):
        life, forecast = models.temporal(x[idx], current[idx])
        forecast_loss = ((forecast - target[idx]).square() * valid[idx]).sum() / valid[idx].sum().clamp_min(1)
        return F.smooth_l1_loss(life, y[idx]) + cfg["forecast_loss_weight"] * forecast_loss

    optimize(models.temporal, len(train), cfg["temporal_epochs"], cfg, temporal_loss)
    return models


@torch.inference_mode()
def ae_scores(models, frame):
    x = ae_input(frame, models.metadata)
    return (models.autoencoder(x) - x).square().mean(dim=1).numpy()


@torch.inference_mode()
def evaluate(models, calibration, test):
    meta = models.metadata
    cfg = meta["config"]
    healthy = calibration.loc[calibration.cycle <= cfg["healthy_cycles"]]
    if healthy.empty:
        raise ValueError("Calibration split contains no early-life samples")
    meta["ae_threshold"] = float(np.quantile(ae_scores(models, healthy), cfg["healthy_quantile"], method="higher"))
    x, current, next_z, valid = temporal_arrays(test, meta)
    predicted = [models.temporal(a, b) for a, b in zip(x.split(512), current.split(512))]
    life = torch.cat([y[0] for y in predicted]).numpy() * cfg["rul_scale"]
    forecast = torch.cat([y[1] for y in predicted])
    scale = meta["temporal_scale"]
    idx = [i for i, c in enumerate(scale["columns"]) if c in SENSORS and scale["active"][i]]
    fc = {}
    for model_name, estimates in (("lstm_forecast", forecast), ("persistence", current)):
        stats = regression_metrics(next_z[valid].numpy(), estimates[valid].numpy())
        per_sensor = {}
        for i, col in enumerate(idx):
            mask = valid[:, i]
            if mask.any():
                real = next_z[mask, i].numpy() * scale["sd"][col] + scale["mean"][col]
                pred = estimates[mask, i].numpy() * scale["sd"][col] + scale["mean"][col]
                per_sensor[scale["columns"][col]] = regression_metrics(real, pred)
        fc[model_name] = {"normalized_mae": stats["mae"], "normalized_rmse": stats["rmse"],
                          "sensor_metrics_native_units": per_sensor}
    return {"models": {"autoencoder": warning_metrics(test, ae_scores(models, test),
                                                      meta["ae_threshold"], cfg["horizon"]),
                       "lstm_rul": regression_metrics(remaining_life(test), life), **fc},
            "scored_sensor_values": int(valid.sum()), "scored_forecast_origins": int(valid.any(1).sum())}


def save_deep(models, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"format": 1, "metadata": models.metadata, "ae": models.autoencoder.state_dict(),
                "temporal": models.temporal.state_dict()}, tmp)
    tmp.replace(path)


def load_deep(artifact_dir):
    payload = torch.load(Path(artifact_dir) / "checkpoint.pt", weights_only=True, map_location="cpu")
    if payload["format"] != 1:
        raise ValueError("Unrecognized temporal checkpoint format")
    result = build_models(payload["metadata"])
    result.autoencoder.load_state_dict(payload["ae"])
    result.temporal.load_state_dict(payload["temporal"])
    result.autoencoder.eval()
    result.temporal.eval()
    return result


@torch.inference_mode()
def predict_deep(models, frame):
    """Score the last reading in a single-engine history; all passing inputs are past observations."""
    frame = ordered(frame)
    if frame["unit"].nunique() != 1:
        raise ValueError("Supply the history of just one engine")
    meta = models.metadata
    # One predecessor of the model window supplies the single-cycle forward fill.
    frame = frame.tail(meta["window"] + 1)
    x, current, _, _ = temporal_arrays(frame, meta)
    life, forecast = models.temporal(x[-1:], current[-1:])
    scale = meta["temporal_scale"]
    idx = [i for i, c in enumerate(scale["columns"]) if c in SENSORS and scale["active"][i]]
    last = scale_values(frame, scale)[-1]
    last[idx] = forecast[0].numpy()
    native = last.astype("float64") * scale["sd"] + scale["mean"]
    sensor_forecast = {c: float(native[i]) for i, c in enumerate(scale["columns"]) if c in SENSORS}
    score = float(ae_scores(models, frame)[-1])
    return {"forecast": sensor_forecast, "forecast_cycle": int(frame.cycle.iloc[-1] + 1),
            "temporal_rul": float(life.item() * meta["config"]["rul_scale"]),
            "autoencoder_score": score, "autoencoder_alert": bool(score >= meta["ae_threshold"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train_FD001.txt"))
    parser.add_argument("--config", type=Path, default=Path("configs/deep-v1.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/deep"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = json.loads(args.config.read_text())
    parts = split_units(load_frame(args.data), cfg["seed"])
    meta = {"data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
            "split_units": {k: sorted(map(int, df["unit"].unique())) for k, df in parts.items()}}
    model = fit(parts["train"], cfg, meta)
    report = evaluate(model, parts["calibration"], parts["test"])
    report.update(version=cfg["version"], seed=cfg["seed"], data_sha256=meta["data_sha256"],
                  splits=meta["split_units"], config=cfg, torch_version=str(torch.__version__))
    save_deep(model, args.artifacts / "checkpoint.pt")
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "deep.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
