"""HTTP event schema and adapters between typed readings and the training frame."""
from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from .data import COLUMNS, MEASUREMENTS

PositiveID = Annotated[int, Field(strict=True, gt=0, le=2147483647)]
Settings = Annotated[list[FiniteFloat | None], Field(min_length=3, max_length=3)]
Sensors = Annotated[list[FiniteFloat | None], Field(min_length=21, max_length=21)]



class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    unit: PositiveID
    cycle: PositiveID
    settings: Settings
    sensors: Sensors

    @model_validator(mode="after")
    def observed_sensor(self):
        if all(value is None for value in self.sensors):
            raise ValueError("at least one sensor measurement is required")
        return self


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    events: list[Reading] = Field(min_length=1, max_length=128)


class Prediction(Reading):
    model_config = ConfigDict(extra="allow", strict=True)
    model_version: str
    risk: Annotated[FiniteFloat, Field(ge=0, le=1)]
    rul: Annotated[FiniteFloat, Field(ge=0)]
    rul_lower: Annotated[FiniteFloat, Field(ge=0)]
    rul_upper: Annotated[FiniteFloat, Field(ge=0)]
    anomaly_score: FiniteFloat
    anomaly: bool
    baseline_alert: bool
    forecast: dict[str, FiniteFloat]
    explanation: dict[str, FiniteFloat]
    alert: bool
    risk_threshold: Annotated[FiniteFloat, Field(ge=0, le=1)]

    @model_validator(mode="after")
    def valid_interval(self):
        if not self.rul_lower <= self.rul <= self.rul_upper:
            raise ValueError("RUL estimate must lie inside its interval")
        return self


def frame_from_events(readings):
    rows = [[r["unit"], r["cycle"], *r["settings"], *r["sensors"]] for r in readings]
    return pd.DataFrame(rows, columns=COLUMNS, dtype=float).astype({"unit": int, "cycle": int})


def events_from_frame(frame):
    ordered = frame.loc[:, COLUMNS].sort_values(["unit", "cycle"])
    for unit, cycle, *values in ordered.itertuples(index=False, name=None):
        measurements = [float(x) if pd.notna(x) and np.isfinite(x) else None for x in values]
        yield Reading(unit=int(unit), cycle=int(cycle), settings=measurements[:3], sensors=measurements[3:])


def numeric_limits(bundle):
    """Intersect the finite numeric ranges of the loaded feature and deep scalers."""
    # Leave room for both residuals and accumulation across every channel in float32.
    span = np.sqrt(float(np.finfo(np.float32).max) / (4 * len(MEASUREMENTS)))
    lower = np.full(len(MEASUREMENTS), -float(np.finfo(np.float32).max))
    upper = -lower
    index = {column: i for i, column in enumerate(MEASUREMENTS)}

    def include(columns, means, scales):
        idx = [index[column] for column in columns]
        widths = np.asarray(scales) * span
        lower[idx] = np.maximum(lower[idx], np.asarray(means) - widths)
        upper[idx] = np.minimum(upper[idx], np.asarray(means) + widths)

    if "features" in bundle:
        features = bundle["features"]
        include(MEASUREMENTS, features.means_[MEASUREMENTS], features.scales_[MEASUREMENTS])
    if "_deep" in bundle:
        for name in ("temporal_scale", "healthy_scale"):
            scaler = bundle["_deep"].metadata[name]
            include(scaler["columns"], scaler["mean"], scaler["sd"])
    return lower, upper
