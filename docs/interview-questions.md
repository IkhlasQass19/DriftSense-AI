# DriftSense AI Technical Interview Questions

These 50 questions explore DriftSense's architecture, implementation tradeoffs, and path from a local demonstration to a production equipment-monitoring service. For each answer, trace the relevant code, explain the current behavior, and justify any proposed change with its costs and failure modes. Production extensions below are design exercises rather than existing capabilities.

## Architecture and service boundaries

Start with [the architecture](architecture.md), [the API implementation](../driftsense/api.py), and [the Compose configuration](../compose.yaml).

1. Trace one reading from `POST /events` through validation, feature construction, inference, persistence, and dashboard display. Where are the trust and transaction boundaries?
2. Why does DriftSense separate offline training from online inference through frozen artifacts? What consistency problems would arise if the API retrained its models during normal operation?
3. What do the separate `replay-data` and `showcase` startup jobs accomplish, and how should startup behave if either job fails or runs again against existing volumes?
4. Why do archived readings enter the ordinary inference path? What does this demonstrate about serving behavior, and which properties of real equipment ingestion does historical replay leave untested?
5. How does the Next.js same-origin proxy shape the boundary between the browser and FastAPI? What tradeoffs would follow from letting the browser call FastAPI directly?
6. FastAPI loads model artifacts during application lifespan startup. How would adding multiple worker processes affect startup time, memory use, and model consistency?
7. Under what workload would you separate ingestion from inference with a durable queue? How would you preserve per-engine ordering, retries, and visibility into prediction lag?
8. The runtime treats a new unit ID as a new engine lifetime. How would you model sites, equipment identities, and component replacements while preserving historical predictions?
9. The service combines a Random Forest risk score with a joint anomaly flag using an OR policy. What architectural benefits and operational costs come from combining these signals at serving time?
10. How would you version the event and prediction contracts so an older dashboard, a newer API, and equipment clients could coexist during a rolling release?

## Persistence and concurrency

Use [the event contract](api.md), [the ledger implementation](../driftsense/store.py), and [the API tests](../tests/test_api.py).

11. How does `(unit, cycle)` support idempotent ingestion? Walk through a client timeout after a successful database commit and the subsequent retry.
12. Why does an identical retry return the stored prediction instead of running the currently loaded model? How should this behave after a model upgrade or threshold change?
13. How do PostgreSQL equipment-row locks prevent two requests from appending the same next cycle? Describe the transaction sequence when both requests introduce a previously unseen unit.
14. Why are equipment rows locked in sorted order for a batch containing multiple units? Construct a deadlock scenario that inconsistent lock ordering could permit.
15. Compare SQLite's `BEGIN IMMEDIATE` with PostgreSQL's per-unit row locking. Which concurrency limitations make SQLite appropriate for a local demonstration but restrictive for a busy fleet?
16. A batch commits atomically and processes readings in input order. What happens when its final reading conflicts with stored data, and what are the tradeoffs against partial batch acceptance?
17. The API rejects gaps and conflicting rewrites. How would you support delayed, out-of-order telemetry without silently changing the meaning of predictions already returned?
18. Inference runs while the database transaction and equipment locks remain open. How would you reduce lock duration while ensuring the history used for a prediction still matches the committed stream?
19. The live path fetches a bounded recent history, while replay checks the stored prefix against its archive. How do these choices affect latency as engine histories grow, and how could replay collision checking be optimized safely?
20. The fleet query finds the maximum cycle for every unit, and history uses a cycle cursor. How would you evaluate query plans and decide between additional indexes, a latest-prediction table, and caching as the ledger grows?

## Models and implementation tradeoffs

Use [the modeling protocol](modeling.md), [the temporal models](temporal-models.md), [feature construction](../driftsense/features.py), and [model serving](../driftsense/model.py).

21. Why are whole engine lives assigned to training, calibration, and test splits? Which forms of leakage would occur if adjacent cycles were split randomly?
22. How do trailing features avoid access to future measurements? What checks would catch leakage introduced by sorting, rolling aggregation, or preprocessing changes?
23. Why does online inference load the configured window plus one predecessor? Demonstrate how one-cycle forward filling could otherwise differ between training and serving after a restart.
24. What assumptions are embedded in filling missing measurements forward once and then using training medians? How would you represent long sensor outages and distinguish them from healthy constant readings?
25. Why use a shrinkage covariance estimate for Mahalanobis distance? Explain how correlated sensor movement can trigger the joint detector while all marginal sensor checks remain below their cutoffs.
26. A detector uses the empirical 99th percentile of early-life calibration scores. Why does that fail to guarantee a 1% false-alarm rate across complete equipment lifetimes, and how would you recalibrate for multiple operating regimes?
27. The Random Forest risk score is vote-derived and has no established probability calibration. How would you validate and calibrate it before interpreting a value such as 0.8 as an 80% failure probability?
28. The reported Random Forest RUL MAE is worse than the age-only baseline on internal held-out cycles. What evidence would justify retaining the forest, and which additional comparisons would influence promotion?
29. Compare the classical causal-window representation with the multitask LSTM. How do temporal capacity, training cost, serving latency, missing data, and explainability affect the choice?
30. Why does the LSTM predict sensor changes relative to the current reading and share its representation with a RUL head? How would you test whether the forecast loss improves RUL estimation or creates harmful task interference?

## Evaluation and operator experience

Use [the results](../reports/results.md), [the console implementation](../dashboard/app/page.tsx), and [the dashboard proxy](../dashboard/app/api/%5B...path%5D/route.ts).

31. How do cycle-weighted RUL metrics differ from one-prediction-per-engine endpoint metrics? Which sampling scheme best represents a proposed maintenance workflow?
32. What does the split-conformal RUL interval guarantee under its stated assumptions? Why do repeated monitoring, alarm-triggered review, and a small calibration set complicate its interpretation?
33. DriftSense aggregates feature-level SHAP values into sensor contributions. What does a positive contribution mean, and why should an operator avoid treating it as proof of a physical failure cause?
34. Why is median warning lead time insufficient by itself? Design an evaluation that also captures missed failures, alarms outside the warning horizon, and repeated alarms from the same episode.
35. How would you choose the risk threshold and anomaly policy when the costs of downtime, inspection, and missed failure differ by equipment class?
36. What evidence would you require before transferring findings from simulated NASA FD001 histories to real machinery with different operating conditions and failure modes?
37. The dashboard starts at a selected joint-only warning example. How would you present that example alongside aggregate results so users can assess both its explanatory value and its selection bias?
38. Concurrent viewers share a replay cursor. What user-visible races can result, and when would you choose independent viewer sessions instead of a shared equipment stream?
39. How should the console handle a slow inference request, an HTTP 409 conflict, and an unavailable evaluation report? Explain retry rules and how the UI should communicate data freshness.
40. As histories and fleets grow, how would you balance history pagination, chart downsampling, polling, and push updates while preserving brief but operationally significant anomalies?

## Production deployment and reliability

Use [the operational boundaries](architecture.md#operational-boundaries), [CI](../.github/workflows/ci.yml), [release publishing](../.github/workflows/release.yml), and [artifact verification](../driftsense/manifest.py).

41. What identity, authorization, and tenant-isolation changes are needed before exposing the dashboard and API to multiple organizations? Where must equipment access be checked on reads, ingestion, and replay actions?
42. The proxy allowlists routes and checks the origin on replay POST requests. What threats do those controls address, and what authentication and request-forgery controls would a shared deployment still need?
43. The API validates finite inputs and checks model-dependent numerical bounds. How would you combine these safeguards with request-size limits, rate limits, and admission control to prevent CPU or memory exhaustion?
44. Model loading includes `joblib` deserialization and optional PyTorch artifacts. How would you establish artifact provenance, control write access, and verify integrity before loading a release?
45. How would you release and roll back a compatible set of classical models, deep weights, preprocessing, thresholds, and reports while keeping persisted predictions auditable?
46. The database initializes its schema at startup. How would you introduce versioned migrations and backward-compatible schema changes when old and new API workers run simultaneously?
47. Design a capacity test for a fleet with many independent engines and a few very active streams. Which latency, lock-wait, CPU, memory, and database metrics would determine worker counts, batch limits, and connection-pooling choices?
48. The current `/health` endpoint checks database connectivity and returns the loaded model version. How would you separate liveness, readiness, and ongoing inference-quality monitoring, including drift and calibration degradation?
49. How would you define and verify recovery objectives for the prediction ledger? Explain backup restoration, replay or redelivery, retention, and the risk that deleting old readings changes retry or restart behavior.
50. CI runs backend tests, artifact checks, frontend builds, and a Compose smoke test before tagged image publication. Which additional failure-injection and rollout checks would you require to catch concurrency regressions, dependency outages, and incompatible model releases?
