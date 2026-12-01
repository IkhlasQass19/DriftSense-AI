import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from driftsense.model import grouped_shap, shap_values


def test_treeshap_sensor_aggregation_preserves_local_additivity():
    rng = np.random.default_rng(24)
    frame = pd.DataFrame(rng.normal(size=(80,4)), columns=["s2", "s2_mean", "setting1", "cycle"])
    labels = 100 + 2*frame.s2 + frame.s2_mean + frame.cycle
    reg = RandomForestRegressor(n_estimators=5, max_depth=4, random_state=2).fit(frame, labels)
    values, base = shap_values({"rul_model": reg}, frame.iloc[:3])
    for value, prediction in zip(values, reg.predict(frame.iloc[:3])):
        sensors, context = grouped_shap(frame.columns, value)
        assert sensors["s2"] == pytest.approx(value[0] + value[1])
        assert base + sum(sensors.values()) + context == pytest.approx(prediction)
