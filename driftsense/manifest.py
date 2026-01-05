"""Record or check the hashes of a trained release, its configs and evaluation outputs."""
import argparse
import hashlib
import json
from pathlib import Path

REPORTS = ("classical.json", "deep.json", "official_endpoints.json", "ai4i.json", "comparison.json")


def fingerprints(root):
    paths = sorted([*root.glob("artifacts/*/*"), *root.glob("configs/*.json"),
                    *(root / "reports" / name for name in REPORTS)])
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Record the currently trained release")
    args = parser.parse_args()
    root = Path.cwd()
    manifest = root / "reports" / "manifest.json"
    actual = fingerprints(root)
    if args.write:
        required = ["artifacts/classical/bundle.joblib", "artifacts/classical/xgb_rul.ubj",
                    "artifacts/classical/xgb_risk.ubj", "artifacts/deep/checkpoint.pt",
                    "artifacts/ai4i/forest.joblib", "artifacts/ai4i/logistic.joblib",
                    *(f"reports/{name}" for name in REPORTS)]
        missing = sorted(set(required) - actual.keys())
        if missing:
            parser.exit(1, f"Incomplete release: {missing}\n")
        manifest.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
    elif actual != json.loads(manifest.read_text()):
        parser.exit(1, "Release differs from reports/manifest.json\n")
    print(f"{len(actual)} release files verified" if not args.write else f"Recorded {len(actual)} release files")


if __name__ == "__main__":
    main()
