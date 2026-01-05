"""Materialize an ordered historical replay from the held-out engines with a documented comparison example."""
import argparse
import json
from pathlib import Path

from .data import fetch_fd001, load_frame, split_units


def prepare(raw: Path, out: Path, config: Path, count: int, report: Path):
    if count < 1:
        raise ValueError("count must be positive")
    fetch_fd001(raw)
    frame = load_frame(raw / "train_FD001.txt")
    seed = json.loads(config.read_text())["seed"]
    test = split_units(frame, seed)["test"]
    units = list(sorted(test.unit.unique())[:count])
    # This is an explicitly selected illustration. Aggregate metrics use every held-out engine.
    if report.is_file():
        result = json.loads(report.read_text())
        if sorted(result["splits"]["test"]) != sorted(map(int, test.unit.unique())):
            raise ValueError("Replay split differs from the trained experiment")
        examples = result["signature"]["examples"]
        if examples and examples[0]["unit"] not in units:
            units[-1] = int(examples[0]["unit"])
    data = test[test.unit.isin(units)]
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".tmp")
    data.to_csv(temp, index=False)
    temp.replace(out)
    return {"replay_path": str(out), "units": list(map(int, units)), "readings": len(data)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=Path("data/raw"))
    cli.add_argument("--out", type=Path, default=Path("data/demo.csv"))
    cli.add_argument("--config", type=Path, default=Path("configs/classical-v1.json"))
    cli.add_argument("--report", type=Path, default=Path("reports/classical.json"))
    cli.add_argument("--count", type=int, default=4)
    args = cli.parse_args()
    print(json.dumps(prepare(args.raw, args.out, args.config, args.count, args.report)))
