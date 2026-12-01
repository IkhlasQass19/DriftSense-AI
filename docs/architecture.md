# Platform architecture

DriftSense has an offline training path and an online event path. Both use the same causal sensor transformations and versioned model artifacts. A prediction can be traced to an engine, a cycle, a model build and the thresholds used when the event arrived.

```mermaid
flowchart TD
    A["NASA FD001 files"] --> B["Verify hashes and validate readings"]
    B --> C["Split whole engine lives"]
    C --> D["Fit on training engines"]
    C --> E["Calibrate thresholds and intervals"]
    D --> E
    E --> F["Freeze models"]
    F --> G["Evaluate on held-out engines"]
    G --> H["Comparison report"]
    B --> I["Replay selected historical engines"]
    I --> J["FastAPI event processor"]
    F --> J
    J --> K["PostgreSQL prediction history"]
    K --> L["Next.js and Plotly console"]
    H --> L
```

## Event contract

An observation supplies a positive integer equipment ID, a cycle, three ordered settings and 21 ordered sensor readings. Missing values use JSON null. The service validates the event before opening the writing transaction. Events for each engine begin at cycle one and advance consecutively. A reading cannot overwrite another reading at the same key.

1. The API locks affected equipment rows in sorted order. It loads recent readings and evaluates a new event using only the prefix available at that cycle.
2. The joint detector evaluates the current cross-sensor vector. The forest estimates a 30-cycle failure score, uncapped RUL and a calibrated interval. TreeSHAP attributes the forest's RUL estimate to sensor groups, age and settings. The compatible PyTorch checkpoint supplies an additional RUL estimate, a reconstruction score and next-cycle forecasts.
3. The transaction records raw inputs and the complete prediction, including the composite version and thresholds. A batch commits as a unit. Re-delivery of an identical event returns the recorded prediction even if the service has restarted.
4. The console reads history through a same-origin Next.js proxy. An operator can advance an archived stream in groups or let it play. Each replayed row enters the same inference path as an external reading. See [API contracts, storage and ordering](api.md).

The prebuilt deployment uses a fixed Random Forest for the headline risk and RUL outputs. The dashboard compares it with the other trained families. A future promotion would require repeating calibration and compiling compatible artifacts, conventional thresholds and the report from the same release.

## Runtime services

| Service | Responsibility | Persistence |
|---|---|---|
| replay-data | Verify or fetch FD001, then select held-out histories from the experiment report | Named readings volume |
| postgres | Serialize writes per engine and retain readings, predictions and versions | Named database volume |
| api | Load trusted artifacts, verify classical/deep compatibility, serve inference and history | SQL ledger |
| showcase | Replay the historical prefix to the first documented within-horizon, joint-only example at first launch | Uses the same API and SQL ledger |
| dashboard | Render charts and relay allowed API reads and replay actions | Uses the API |
 
Docker Compose binds the console and inference API to loopback. The database stays on the Compose network. Data preparation and illustration warmup run once per startup and can reuse existing data. The independent UCI experiment records contemporaneous process-failure classification results and has its own data, features and artifacts.

## Operational boundaries

This deployment targets a local machine or a trusted private development environment. An internet-facing or multi-tenant installation needs an identity boundary, tenant-level authorization, encrypted transport, database backup/restore, release controls, and a retention policy suited to the plant. The service executes synchronous CPU inference under an equipment lock and retains complete event records. Capacity, p95 latency, failure recovery and retention costs require measurement against the intended fleet.

The Python API expects trusted local bundles and treats new unit IDs as new lifetimes. A replacement part or newly installed engine requires a new stream identity. Changing the risk threshold affects future predictions. The evaluated default alert policy is recorded in the classical report. Follow-up labeling on representative machinery is necessary to establish calibration, operating limits and the costs of missed or nuisance alarms. FD001 covers one simulated operating condition and one degradation mode.
