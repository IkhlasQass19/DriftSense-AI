import hashlib
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from driftsense import data
from driftsense.features import CausalFeatures


def fleet():
    records = [
        {"unit": unit, "cycle": t, **{key: unit + t for key in data.MEASUREMENTS}}
        for unit in range(1, 11) for t in range(1, 12)
    ]
    return pd.DataFrame(records).astype({key: float for key in data.MEASUREMENTS})


def test_equipment_split_is_disjoint_and_order_independent():
    f = fleet()
    first = data.split_units(f, 42)
    second = data.split_units(f.sample(frac=1, random_state=12), 42)
    units = {name: set(rows.unit) for name, rows in first.items()}
    assert list(map(len, units.values())) == [6, 2, 2]
    assert sum(map(len, units.values())) == len(set.union(*units.values()))
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
        assert (first[name].groupby("unit").size() == 11).all()


def test_causal_features_keep_input_alignment_and_one_step_imputation():
    f = fleet()
    x = CausalFeatures(window=3).fit(f)
    f.loc[[1, 2], "s1"] = [np.nan, np.inf]
    subset = f.iloc[:5]
    expected = x.transform(subset)
    shuffled = subset.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(expected, x.transform(shuffled).sort_index())
    np.testing.assert_allclose(expected.loc[1, "s1"], expected.loc[0, "s1"])
    np.testing.assert_allclose(expected.loc[2, "s1"], (x.medians_.s1-x.means_.s1)/x.scales_.s1)
    # An appended extreme reading cannot alter features at earlier cycles.
    f.loc[5:, "s1"] = 10000
    pd.testing.assert_frame_equal(x.transform(f).iloc[:5], expected)
    # At most one extra observation is needed to impute the oldest value in the window.
    np.testing.assert_allclose(x.transform(f.iloc[7:11]).iloc[-1], x.transform(f).iloc[10], atol=1e-7)


def test_gaps_and_engine_boundaries_end_windows():
    train = fleet()
    f = train.iloc[[0, 2, 11]].copy()
    f.loc[[2, 11], "s2"] = None
    transformer = CausalFeatures().fit(train)
    output = transformer.transform(f)
    np.testing.assert_array_equal(output.s2_delta, 0)
    np.testing.assert_array_equal(output.s2_std, 0)
    np.testing.assert_allclose(output.s2, output.s2_mean)
    np.testing.assert_allclose(output.loc[[2, 11], "s2"], (transformer.medians_.s2-transformer.means_.s2)/transformer.scales_.s2)


def test_ingestion_validation_and_nonnumeric_channel(tmp_path):
    raw = fleet().astype({"s1": object})
    raw.loc[0, "s1"] = "offline"
    path = tmp_path / "with-errors.csv"
    raw.to_csv(path, index=False)
    loaded = data.load_frame(path)
    assert pd.isna(loaded.iloc[0].s1)
    assert np.isfinite(CausalFeatures().fit(loaded).transform(loaded)).all().all()
    with pytest.raises(ValueError, match="Duplicate"):
        data.canonical_frame(pd.concat([raw, raw.iloc[[0]]]))
    with pytest.raises(ValueError, match="positive integers"):
        data.canonical_frame(raw.assign(cycle=2.5))
    path = tmp_path / "bad.txt"
    path.write_text("1 2 3\n")
    with pytest.raises(ValueError, match="26 columns"):
        data.load_frame(path)


def test_verified_ingestion_is_idempotent_and_rejects_corruption(tmp_path, monkeypatch):
    expected = {"train_FD001.txt": b"original training data", "RUL_FD001.txt": b"original offsets"}
    hashes = {n: hashlib.sha256(b).hexdigest() for n, b in expected.items()}
    monkeypatch.setattr(data, "CHECKSUMS", hashes)
    archive = tmp_path / "dataset.zip"
    out = tmp_path / "out"

    def write_zip(files):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as inner:
            for name, value in files.items():
                inner.writestr(name, value)
        with zipfile.ZipFile(archive, "w") as outer:
            outer.writestr("nested/CMAPSSData.zip", buffer.getvalue())

    write_zip(expected)
    assert data.fetch_fd001(out, archive) == hashes
    archive.unlink()
    assert data.fetch_fd001(out, archive) == hashes
    write_zip({**expected, "RUL_FD001.txt": b"damaged"})
    (out / "RUL_FD001.txt").unlink()
    with pytest.raises(ValueError, match="Checksum mismatch"):
        data.fetch_fd001(out, archive)
    assert (out / "train_FD001.txt").read_bytes() == expected["train_FD001.txt"]
    assert not (out / "RUL_FD001.txt").exists()
