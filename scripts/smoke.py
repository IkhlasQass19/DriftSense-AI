"""Exercise a running deployment and its real historical replay using the standard library."""
import argparse
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen


def request(origin, path, method="GET", payload=None, html=False):
    body = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if body else {}
    req = Request(origin.rstrip("/") + path, method=method, data=body, headers=headers)
    with urlopen(req, timeout=120) as response:
        return response.read().decode() if html else json.load(response)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def evidence(row, final_cycle):
    recovered = row["explanation_base"] + row["explanation_context"] + sum(row["explanation"].values())
    return {
        "cycle": row["cycle"], "observed_cycles_to_failure": final_cycle - row["cycle"],
        "joint_score": row["anomaly_score"], "joint_threshold": row["anomaly_threshold"],
        "max_abs_sensor_z": row["baseline_score"], "max_abs_sensor_z_threshold": row["baseline_threshold"],
        "risk_horizon_cycles": row["risk_horizon"], "model_risk_score": row["risk"],
        "rul_cycles": row["rul"], "rul_interval_cycles": [row["rul_lower"], row["rul_upper"]],
        "shap_reconstructed_rul_cycles": recovered,
        "shap_absolute_additivity_error": abs(recovered - row["rul"]),
        "largest_abs_sensor_contribution": max(row["explanation"], key=lambda key: abs(row["explanation"][key])),
        "forecast_source": row["forecast_source"], "forecast_channels": len(row["forecast"]),
    }


def warning_events(rows):
    """Group adjacent flagged cycles into inclusive warning intervals."""
    events = []
    for row in rows:
        cycle = row["cycle"]
        if events and cycle == events[-1]["last_cycle"] + 1:
            events[-1]["last_cycle"] = cycle
        else:
            events.append({"first_cycle": cycle, "last_cycle": cycle})
    return events


def read_history(api, unit):
    rows, cursor = [], ""
    while True:
        page = request(api, f"/history/{unit}?limit=500{cursor}")["history"]
        if not page:
            break
        rows = page + rows
        if len(page) < 500:
            break
        cursor = f"&before={page[0]['cycle']}"
    return rows


def smoke(api, ui, unit, full):
    health = request(api, "/health")
    require(health["status"] == "ok", "API is unhealthy")
    require("DriftSense" in request(ui, "/", html=True), "Dashboard title did not render")
    require(request(ui, "/api/health") == health, "Dashboard health proxy disagrees with API")
    models = request(ui, "/api/models")
    require(models["model_version"] == health["model_version"], "Model version differs across routes")
    require(bool(models["report"]["models"]), "No evaluated models returned")
    catalog = request(ui, "/api/replay")["units"]
    candidates = [s for s in catalog if unit in (None, s["unit"])]
    require(candidates, "No matching replay engine")
    source = candidates[0]
    unit, final_cycle = source["unit"], source["last_cycle"]
    previous = read_history(api, unit)
    start = previous[-1]["cycle"] if previous else 0
    target = final_cycle if full else min(start + 3, final_cycle)
    count = start
    while count < target:
        batch = min(16, target - count)
        result = request(ui, f"/api/replay/{unit}/next?count={batch}", "POST")
        cycles = [r["cycle"] for r in result["events"]]
        require(cycles == list(range(count + 1, count + batch + 1)), "Replay skipped or repeated a cycle")
        count = cycles[-1]
        require(result["done"] == (count == final_cycle), "Incorrect end-of-stream flag")
    rows = read_history(api, unit)
    require([r["cycle"] for r in rows] == list(range(1, target + 1)), "Stored chronology is incomplete")
    latest = rows[-1]
    fleet = request(ui, "/api/units")["units"]
    require(next(r["latest"] for r in fleet if r["unit"] == unit) == latest, "Fleet view is stale")
    event = {k: latest[k] for k in ("unit", "cycle", "settings", "sensors")}
    require(request(api, "/events", "POST", event) == latest, "Retry changed a prediction")
    require(request(api, "/batch", "POST", {"events": [event]})["events"] == [latest], "Batch retry differs")
    if target == final_cycle:
        end = request(ui, f"/api/replay/{unit}/next?count=1", "POST")
        require(end["done"] and end["events"] == [], "Completed stream emitted a duplicate")
    require(read_history(api, unit) == rows, "Readings changed after retry")
    expected_sensors = {f"s{i}" for i in range(1, 22)}
    for row in rows:
        require(row["rul_lower"] <= row["rul"] <= row["rul_upper"], "Inverted RUL interval")
        require(0 <= row["risk"] <= 1, "Invalid risk score")
        require(set(row["forecast"]) == expected_sensors, "Missing forecast channels")
        require(all(math.isfinite(v) for v in row["forecast"].values()), "Non-finite forecast")
        require(set(row["explanation"]) == expected_sensors, "Missing sensor contributions")
        require(evidence(row, final_cycle)["shap_absolute_additivity_error"] < 1e-3,
                "Local explanation does not reconstruct predicted RUL")
    joint_only = [row for row in rows if row["anomaly"] and not row["baseline_alert"]
                  and 0 < final_cycle - row["cycle"] <= row["risk_horizon"]]
    return {
        "model_version": health["model_version"], "replay_unit": unit,
        "initial_cycles": start, "stored_cycles": len(rows), "source_final_cycle": final_cycle,
        "completed_life": target == final_cycle, "model_count_in_dashboard": len(models["report"]["models"]),
        "checked_endpoints": ["health", "dashboard", "dashboard proxy", "models", "replay", "units",
                              "history", "events retry", "batch retry"],
        "checked_every_row": ["forecast channel completeness and finiteness", "RUL interval ordering",
                              "risk range", "sensor SHAP plus context and base reconstructs RF RUL"],
        "first_joint_only_advance_warning_in_horizon": evidence(joint_only[0], final_cycle) if joint_only else None,
        "joint_only_advance_warning_cycles": len(joint_only),
        "joint_only_advance_warning_events": warning_events(joint_only),
        "latest_prediction": evidence(latest, final_cycle),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--dashboard", default="http://127.0.0.1:3000")
    parser.add_argument("--unit", type=int, help="Replay equipment ID, defaults to first available")
    parser.add_argument("--full", action="store_true", help="Replay through observed simulator failure")
    parser.add_argument("--out", type=Path, help="Save a JSON receipt without raw sensor readings")
    args = parser.parse_args()
    result = smoke(args.api, args.dashboard, args.unit, args.full)
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
