"""C-MAPSS FD001 acquisition, schema validation and equipment-level partitioning."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SENSORS = [f"s{i}" for i in range(1, 22)]
SETTINGS = [f"setting{i}" for i in range(1, 4)]
MEASUREMENTS = SETTINGS + SENSORS
COLUMNS = ["unit", "cycle", *MEASUREMENTS]

SOURCE = ("https://phm-datasets.s3.amazonaws.com/NASA/"
          "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip")
CHECKSUMS = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}


def fetch_fd001(out: Path, archive: Path | None = None) -> dict[str, str]:
    """Verify all three members before publishing any of them, using atomic renames."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if all((out / name).is_file() and
           hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
           for name, digest in CHECKSUMS.items()):
        return dict(CHECKSUMS)
    if archive is None:
        with urllib.request.urlopen(SOURCE, timeout=90) as response:
            contents = response.read(16_000_001)
        if len(contents) > 16_000_000:
            raise ValueError("Unexpectedly large C-MAPSS archive")
    else:
        contents = Path(archive).read_bytes()
    with zipfile.ZipFile(io.BytesIO(contents)) as outer:
        members = [i for i in outer.infolist() if Path(i.filename).name == "CMAPSSData.zip"]
        if members:
            if len(members) != 1 or members[0].file_size > 16_000_000:
                raise ValueError("Unexpected inner C-MAPSS archive")
            contents = outer.read(members[0])
    with zipfile.ZipFile(io.BytesIO(contents)) as inner, tempfile.TemporaryDirectory(dir=out) as temp:
        for name, expected in CHECKSUMS.items():
            info = inner.getinfo(name)
            if info.file_size > 8_000_000:
                raise ValueError(f"Unexpected member size for {name}")
            data = inner.read(info)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            (Path(temp) / name).write_bytes(data)
        for name in CHECKSUMS:
            (Path(temp) / name).replace(out / name)
    return dict(CHECKSUMS)


def canonical_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize scalar types without sorting, imputing or deriving failure labels."""
    missing = set(COLUMNS).difference(frame.columns)
    if missing or frame.empty or frame.columns.has_duplicates:
        raise ValueError(f"Expected nonempty data with unique C-MAPSS columns; missing {sorted(missing)}")
    canonical = frame.loc[:, COLUMNS].copy()
    for key in ("unit", "cycle"):
        values = pd.to_numeric(canonical[key], errors="raise")
        if not (np.isfinite(values) & (values >= 1) & (values % 1 == 0)).all():
            raise ValueError(f"{key} must contain positive integers")
        canonical[key] = values.astype("int64")
    if canonical.duplicated(["unit", "cycle"]).any():
        raise ValueError("Duplicate (unit, cycle) readings are ambiguous")
    canonical[MEASUREMENTS] = (canonical[MEASUREMENTS].apply(pd.to_numeric, errors="coerce")
                               .astype(float).replace([np.inf, -np.inf], np.nan))
    return canonical


def load_frame(path: str | Path) -> pd.DataFrame:
    """Read a 26-column NASA whitespace file or a canonical CSV, including gzip CSVs."""
    path = Path(path)
    if ".csv" in path.suffixes:
        raw = pd.read_csv(path)
    else:
        raw = pd.read_csv(path, sep=r"\s+", header=None)
        if raw.shape[1] != len(COLUMNS):
            raise ValueError(f"Expected 26 columns, found {raw.shape[1]}")
        raw.columns = COLUMNS
    return canonical_frame(raw).sort_values(["unit", "cycle"], ignore_index=True)


def split_units(frame: pd.DataFrame, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Split complete engine lives in a reproducible 60/20/20 partition."""
    units = np.random.default_rng(seed).permutation(np.sort(frame["unit"].unique()))
    if len(units) < 3:
        raise ValueError("Equipment-level split requires at least three engines")
    heldout = max(1, len(units) // 5)
    assignment = {"train": units[2 * heldout:], "calibration": units[heldout:2 * heldout],
                  "test": units[:heldout]}
    return {name: frame[frame["unit"].isin(ids)].sort_values(["unit", "cycle"]).reset_index(drop=True)
            for name, ids in assignment.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="Fetch or verify the three FD001 files")
    fetch.add_argument("--out", "--output", type=Path, default=Path("data/raw"))
    fetch.add_argument("--archive", type=Path, help="Previously downloaded NASA ZIP (inner or outer)")
    args = parser.parse_args()
    print(json.dumps(fetch_fd001(args.out, args.archive), indent=2))


if __name__ == "__main__":
    main()
