import numpy as np

from driftsense.ai4i import INPUTS, operating_point


def test_uci_schema_excludes_failure_modes_and_identifiers():
    assert len(INPUTS) == 6
    assert set(INPUTS).isdisjoint({"UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", "Machine failure"})


def test_calibration_threshold_uses_positive_score_direction():
    scores = np.array([0.04, 0.1, 0.7, 0.9])
    assert operating_point([0, 0, 1, 1], scores) == 0.7
