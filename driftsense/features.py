"""Fitted preprocessing shared by experiments and online inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from driftsense.data import MEASUREMENTS, SENSORS, canonical_frame


class CausalFeatures:
    """Use current and trailing measurements within uninterrupted engine histories."""

    def __init__(self, window: int = 8):
        if not isinstance(window, int) or window < 2:
            raise ValueError("window must be an integer of at least two")
        self.window = window

    def fit(self, frame: pd.DataFrame) -> CausalFeatures:
        values = canonical_frame(frame)[MEASUREMENTS]
        self.medians_ = values.median()
        absent = self.medians_.index[self.medians_.isna()].tolist()
        if absent:
            raise ValueError(f"Entire training columns missing: {absent}")
        self.means_ = values.mean()
        stdev = values.std(ddof=0)
        negligible = stdev <= np.maximum(self.means_.abs(), 1) * 1e-10
        self.scales_ = stdev.mask(negligible, 1.0)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "means_"):
            raise ValueError("Fit the transformer on training engines first")
        ordered = canonical_frame(frame).reset_index(drop=True).sort_values(["unit", "cycle"])
        # A skipped cycle breaks both the rolling window and forward imputation.
        segment = (ordered.unit.ne(ordered.unit.shift()) | ordered.cycle.diff().ne(1)).cumsum()
        filled = ordered[MEASUREMENTS].groupby(segment, sort=False).ffill(limit=1).fillna(self.medians_)
        current = (filled - self.means_) / self.scales_
        groups = current[SENSORS].groupby(segment, sort=False)
        rolling = groups.rolling(self.window, min_periods=1)
        mean = rolling.mean().droplevel(0).add_suffix("_mean")
        std = rolling.std(ddof=0).droplevel(0).add_suffix("_std")
        delta = groups.diff().fillna(0).add_suffix("_delta")
        result = pd.concat([ordered[["cycle"]], current, mean, std, delta], axis=1).sort_index()
        result.index = frame.index
        return result
