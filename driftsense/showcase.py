"""Warm the dashboard with a measured, replayed joint-only warning on an empty fleet."""
import argparse
import json
import urllib.request
from pathlib import Path


def warmup(url: str, report: Path):
    def call(path, method="GET"):
        req = urllib.request.Request(url.rstrip("/") + path, method=method)
        with urllib.request.urlopen(req, timeout=180) as response:
            return json.load(response)

    examples = json.loads(report.read_text())["signature"]["examples"]
    if not examples:
        return {"status": "no_in_band_warning_example"}
    unit, goal = int(examples[0]["unit"]), int(examples[0]["cycle"])
    fleet = call("/units")["units"]
    # A previously interrupted warmup can resume. Preserve other active streams.
    if fleet and not all(row["unit"] == unit for row in fleet):
        return {"status": "existing_fleet", "units": len(fleet)}
    cycle = fleet[0]["latest"]["cycle"] if fleet else 0
    while cycle < goal:
        step = min(12, goal - cycle)
        response = call(f"/replay/{unit}/next?count={step}", "POST")
        if not response["events"]:
            raise RuntimeError("Replay ended before the documented warning")
        cycle = response["events"][-1]["cycle"]
    return {"status": "ready", "unit": unit, "cycle": cycle, "example_cycle": goal}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--report", type=Path, default=Path("reports/classical.json"))
    args = parser.parse_args()
    print(json.dumps(warmup(args.url, args.report)))
