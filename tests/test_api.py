from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from driftsense.api import Settings, create_app
from driftsense.events import Reading


def reading(unit=7, cycle=1, value=0.2):
    return {"unit": unit, "cycle": cycle, "settings": [0.0] * 3, "sensors": [value] + [None] * 20}


def predict(bundle, history):
    assert history["unit"].nunique() == 1
    assert history["cycle"].tolist() == list(range(1, len(history) + 1))
    sensor = float(history["s1"].iloc[-1])
    if sensor < 0:
        raise RuntimeError("fixture model failure")
    return {"risk": sensor, "rul": 12., "rul_lower": 8., "rul_upper": 16.,
            "anomaly_score": 2., "anomaly": False, "baseline_alert": False,
            "forecast": {"s1": sensor}, "explanation": {"s1": 0.5}}


def make_client(url):
    config = Settings(url, Path("."), Path("."), Path("."), 0.7)
    app = create_app(
        settings=config,
        bundle={"model_version": "test", "risk_threshold": .5, "window": 8},
        predictor=predict, report={"rows": []},
        replay_events=[Reading(**reading(cycle=j)) for j in range(1, 5)],
    )
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def client(tmp_path):
    with make_client(f"sqlite:///{tmp_path}/events.db") as c:
        yield c


def test_history_idempotency_and_paging(client):
    a = client.post("/events", json=reading()).json()
    assert a["cycle"] == 1 and a["alert"] is False
    events = [reading(cycle=1), reading(cycle=2, value=.8)]
    res = client.post("/batch", json={"events": events})
    assert res.status_code == 200, res.text
    assert res.json()["events"][0] == a
    assert res.json()["events"][1]["alert"] is True
    assert client.post("/events", json=reading(cycle=1, value=.8)).status_code == 409
    assert client.post("/events", json=reading(cycle=4)).status_code == 409
    assert client.get("/history/7?before=2&limit=1").json()["history"] == [a]
    assert client.get("/units").json()["units"][0]["latest"]["cycle"] == 2
    assert client.get("/health").json() == {"status": "ok", "model_version": "test"}
    assert client.get("/models").json()["report"] == {"rows": []}


def test_all_or_nothing(client):
    events = [reading(), reading(unit=9), reading(cycle=3)]
    assert client.post("/batch", json={"events": events}).status_code == 409
    assert client.get("/units").json() == {"units": []}
    events = [reading(), reading(cycle=2, value=-1.)]
    assert client.post("/batch", json={"events": events}).status_code == 500
    assert client.get("/history/7").json()["history"] == []


@pytest.mark.parametrize("bad", [
    {"sensors": [1.] * 20}, {"sensors": [None] * 21}, {"sensors": ["1"] * 21},
    {"unit": True}, {"cycle": 0}, {"label": 1}, {"settings": [0.0, 0.0]},
])
def test_schema(client, bad):
    assert client.post("/events", json={**reading(), **bad}).status_code == 422


def test_nonfinite(client):
    response = client.post("/events", content=Reading(**reading()).model_dump_json().replace("0.2", "NaN"),
                           headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_extreme_numeric_input_rolls_back(client):
    response = client.post("/batch", json={"events": [reading(), reading(cycle=2, value=1e300)]})
    assert response.status_code == 422
    assert client.get("/history/7").json()["history"] == []


def test_replay_cursor_and_provenance(client):
    assert client.get("/replay").json()["units"][0]["cycles"] == 4
    assert client.post("/replay/999/next").status_code == 404
    assert not client.post("/replay/7/next?count=3").json()["done"]
    assert client.post("/replay/7/next?count=3").json()["done"]
    assert client.post("/replay/7/next").json() == {"unit": 7, "events": [], "done": True}


def test_replay_conflict(client):
    client.post("/events", json=reading(value=0.4)).raise_for_status()
    assert client.post("/replay/7/next").status_code == 409


def test_concurrent_retry(client):
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda _: client.post("/events", json=reading()), range(8)))
    assert all(r.status_code == 200 for r in responses)
    assert len(client.get("/history/7").json()["history"]) == 1


def test_persistence_across_restart(tmp_path):
    url = f"sqlite:///{tmp_path}/restart.db"
    with make_client(url) as writer:
        event = writer.post("/events", json=reading()).json()
    with make_client(url) as reader:
        assert reader.get("/history/7").json()["history"] == [event]


def test_postgres_serialization_and_rollback():
    """Set TEST_POSTGRES_URL to a disposable PostgreSQL database with CREATE SCHEMA."""
    import os
    import uuid
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

    url = os.getenv("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("TEST_POSTGRES_URL is unset")
    import psycopg
    from psycopg import sql

    schema = "test_driftsense_" + uuid.uuid4().hex
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            parts = urlsplit(url)
            query = dict(parse_qsl(parts.query))
            query["options"] = f"-csearch_path={schema}"
            isolated = urlunsplit(parts._replace(query=urlencode(query)))
            with make_client(isolated) as client:
                test_concurrent_retry(client)
                assert client.post("/batch", json={"events": [
                    reading(unit=9), reading(cycle=3)
                ]}).status_code == 409
                assert client.get("/history/9").json()["history"] == []
                with ThreadPoolExecutor(max_workers=2) as pool:
                    responses = list(pool.map(
                        lambda _: client.post("/replay/7/next"), range(2)
                    ))
                assert sorted(r.json()["events"][0]["cycle"] for r in responses) == [2, 3]
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_bounded_inference_with_missing_history_and_restart(tmp_path):
    import numpy as np

    from driftsense.data import MEASUREMENTS
    from driftsense.events import frame_from_events
    from driftsense.model import load_bundle, predict_history

    root = Path(__file__).resolve().parents[1]
    config = Settings(f"sqlite:///{tmp_path}/real.db", root / "artifacts/classical",
                      tmp_path / "report.json", tmp_path / "replay.csv")
    bundle = load_bundle(config.artifacts)
    assert "_deep" in bundle
    rng = np.random.default_rng(987)
    medians = bundle["features"].medians_[MEASUREMENTS].to_numpy()
    scales = bundle["features"].scales_[MEASUREMENTS].to_numpy()
    events = []
    for cycle in range(1, 2 * bundle["window"] + 3):
        measurements = (medians + .1 * scales * rng.standard_normal(len(medians))).tolist()
        if cycle > 2:
            measurements[4] = None  # long outage begins before the stored tail
        if cycle % 5 == 0:
            measurements[5] = None
        events.append({"unit": 87, "cycle": cycle, "settings": measurements[:3], "sensors": measurements[3:]})
    lengths = []

    def track_window(model, frame):
        lengths.append(len(frame))
        return predict_history(model, frame)

    def service(model):
        return TestClient(create_app(settings=config, bundle=model, predictor=track_window,
                                     report={}, replay_events=[]))

    with service(bundle) as api:
        response = api.post("/batch", json={"events": events[:-1]})
        response.raise_for_status()
    with service(load_bundle(config.artifacts)) as api:
        api.post("/events", json=events[0]).raise_for_status()  # retry beyond the cached window
        response = api.post("/events", json=events[-1])
        response.raise_for_status()
        online = response.json()
    assert max(lengths) == bundle["window"] + 1
    offline = predict_history(bundle, frame_from_events(events))
    for field in ("risk", "rul", "rul_lower", "rul_upper", "anomaly_score", "baseline_score",
                  "autoencoder_score", "temporal_rul", "explanation_context"):
        np.testing.assert_allclose(online[field], offline[field], atol=1e-8)
    assert all(online[k] == offline[k] for k in ("anomaly", "baseline_alert", "autoencoder_alert"))
    for field in ("forecast", "explanation"):
        for sensor, value in offline[field].items():
            np.testing.assert_allclose(online[field][sensor], value, atol=1e-8)
