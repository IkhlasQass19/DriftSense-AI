"""FastAPI inference and historical replay service."""
from __future__ import annotations

import json
import logging
import math
import os
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .events import Batch, Prediction, Reading, events_from_frame, frame_from_events, numeric_limits
from .store import Store

log = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class Settings:
    database_url: str
    artifacts: Path
    report: Path
    replay: Path
    risk_threshold: float | None = None

    @classmethod
    def from_env(cls):
        value = os.getenv("RISK_THRESHOLD")
        return cls(
            os.getenv("DATABASE_URL", "sqlite:///./driftsense.db"),
            Path(os.getenv("ARTIFACT_DIR", "artifacts/classical")),
            Path(os.getenv("REPORT_PATH", "reports/comparison.json")),
            Path(os.getenv("REPLAY_PATH", "data/demo.csv")),
            float(value) if value is not None else None,
        )


class HistoryResponse(BaseModel):
    unit: int
    history: list[Prediction]


class PredictionsResponse(BaseModel):
    events: list[Prediction]


class ReplayResponse(PredictionsResponse):
    unit: int
    done: bool


class Runtime:
    def __init__(self, settings, bundle, predict, replay, report):
        self.store = Store(settings.database_url)
        self.bundle = bundle
        self.predict = predict
        self.version = bundle["model_version"]
        # load_bundle verifies that the classical and temporal window lengths match.
        self.history_rows = bundle["window"] + 1
        self.numeric_min, self.numeric_max = numeric_limits(bundle)
        self.threshold = bundle.get("risk_threshold", 0.5) if settings.risk_threshold is None else settings.risk_threshold
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("risk threshold must be in [0,1]")
        self.report = report
        self.replay = {}
        for event in replay:
            self.replay.setdefault(event.unit, []).append(event.model_dump(mode="json"))
        for unit, series in self.replay.items():
            if any(row["cycle"] != cycle for cycle, row in enumerate(series, 1)):
                raise ValueError(f"Replay unit {unit} needs consecutive cycles starting at 1")

    def append(self, conn, event, timeline):
        unit, cycle = event["unit"], event["cycle"]
        latest = timeline[-1]["cycle"] if timeline else 0
        if cycle <= latest:
            stored_input, stored_prediction = self.store.existing_event(conn, unit, cycle)
            if stored_input != event:
                raise HTTPException(409, f"Unit {unit} already has a different reading for cycle {cycle}")
            return stored_prediction
        if cycle != latest + 1:
            raise HTTPException(409, f"Unit {unit} expects cycle {latest + 1}")
        values = np.array(event["settings"] + event["sensors"], dtype=float)
        if ((values < self.numeric_min) | (values > self.numeric_max)).any():
            raise HTTPException(422, "Reading exceeds the model's finite numerical range after scaling")
        timeline.append(event)
        output = self.predict(self.bundle, frame_from_events(timeline))
        record = Prediction.model_validate({
            **output, **event, "model_version": self.version, "risk_threshold": self.threshold,
            "alert": bool(output["risk"] >= self.threshold or output["anomaly"]),
        }).model_dump(mode="json")
        self.store.insert(conn, event, record)
        return record

    def ingest(self, events):
        with self.store.transaction(write=True) as conn:
            units = {event.unit for event in events}
            self.store.lock_units(conn, units)
            timelines = {
                unit: deque(self.store.timeline(conn, unit, self.history_rows), maxlen=self.history_rows)
                for unit in units
            }
            rows = [self.append(conn, r.model_dump(mode="json"), timelines[r.unit]) for r in events]
        log.info(json.dumps({"event": "batch_committed", "events": len(rows), "units": len(units),
                             "model_version": self.version}))
        return rows


def create_app(*, settings=None, bundle=None, predictor=None, replay_events=None, report=None):
    @asynccontextmanager
    async def lifespan(application):
        config = settings if settings is not None else Settings.from_env()
        if bundle is None or predictor is None:
            from .model import load_bundle, predict_history
        loaded = load_bundle(config.artifacts) if bundle is None else bundle
        infer = predict_history if predictor is None else predictor
        replay = replay_events
        if replay is None and config.replay.is_file():
            from .data import load_frame
            replay = events_from_frame(load_frame(config.replay))
        comparison = report
        if comparison is None and config.report.is_file():
            comparison = json.loads(config.report.read_text(encoding="utf-8"))
        runtime = Runtime(config, loaded, infer, replay or [], comparison)
        runtime.store.initialize()
        application.state.runtime = runtime
        log.info(json.dumps({"event": "ready", "model_version": runtime.version, "replay_units": len(runtime.replay)}))
        yield

    api = FastAPI(title="DriftSense AI", version="1.0", lifespan=lifespan)

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Nonfinite JSON values and raw sensor payloads should never be echoed.
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": err["loc"], "msg": err["msg"], "type": err["type"]} for err in exc.errors()
        ]})

    @api.get("/health")
    def health():
        rt = api.state.runtime
        with rt.store.transaction() as conn:
            conn.execute("SELECT 1")
        return {"status": "ok", "model_version": rt.version}

    @api.post("/events", response_model=Prediction)
    def submit(reading: Reading):
        return api.state.runtime.ingest([reading])[0]

    @api.post("/batch", response_model=PredictionsResponse)
    def submit_batch(batch: Batch):
        return {"events": api.state.runtime.ingest(batch.events)}

    @api.get("/units")
    def units():
        return {"units": api.state.runtime.store.units()}

    @api.get("/history/{unit}", response_model=HistoryResponse)
    def history(unit: int, limit: int = Query(500, ge=1, le=2000), before: int | None = Query(None, ge=1)):
        return {"unit": unit, "history": api.state.runtime.store.history(unit, limit, before)}

    @api.get("/models")
    def models():
        rt = api.state.runtime
        if rt.report is None:
            raise HTTPException(503, "Evaluation report unavailable. Set REPORT_PATH to the training report.")
        return {"model_version": rt.version, "report": rt.report}

    @api.get("/replay")
    def replay_catalog():
        return {"units": [
            {"unit": unit, "cycles": len(series), "first_cycle": series[0]["cycle"], "last_cycle": series[-1]["cycle"]}
            for unit, series in sorted(api.state.runtime.replay.items())
        ]}

    @api.post("/replay/{unit}/next", response_model=ReplayResponse)
    def replay_next(unit: int, count: int = Query(1, ge=1, le=128)):
        rt = api.state.runtime
        series = rt.replay.get(unit)
        if series is None:
            raise HTTPException(404, "Unit absent from configured replay source")
        with rt.store.transaction(write=True) as conn:
            rt.store.lock_units(conn, [unit])
            timeline = rt.store.timeline(conn, unit)
            if series[:len(timeline)] != timeline:
                raise HTTPException(409, "Stored events differ from this unit's replay source")
            pending = series[len(timeline):len(timeline) + count]
            recent = deque(timeline, maxlen=rt.history_rows)
            rows = [rt.append(conn, row, recent) for row in pending]
        log.info(json.dumps({"event": "replay_committed", "unit": unit, "count": len(rows)}))
        return {"unit": unit, "events": rows, "done": len(timeline) + len(pending) == len(series)}

    return api


app = create_app()
