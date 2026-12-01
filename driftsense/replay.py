"""Send canonical NASA historical readings to a running service, in cycle order."""
import argparse
import json
import time
import urllib.error
import urllib.request

from .data import load_frame
from .events import events_from_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--unit", type=int, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--interval", type=float, default=0.2, help="seconds between events")
    parser.add_argument("--limit", type=int)
    opts = parser.parse_args()
    if opts.interval < 0 or (opts.limit is not None and opts.limit < 1):
        parser.error("--interval must be nonnegative and --limit positive")
    data = load_frame(opts.data)
    data = data[data["unit"] == opts.unit]
    if data.empty:
        parser.error(f"unit {opts.unit} is absent")
    if opts.limit is not None:
        data = data.head(opts.limit)
    for event in events_from_frame(data):
        request = urllib.request.Request(
            f"{opts.url.rstrip('/')}/events", data=event.model_dump_json().encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                prediction = json.load(response)
        except urllib.error.HTTPError as exc:
            raise SystemExit(f"HTTP {exc.code} at cycle {event.cycle}: {exc.read().decode()}") from exc
        print(json.dumps({key: prediction[key] for key in ("unit", "cycle", "risk", "rul", "alert", "model_version")}),
              flush=True)
        if opts.interval:
            time.sleep(opts.interval)


if __name__ == "__main__":
    main()
