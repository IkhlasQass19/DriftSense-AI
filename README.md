# DriftSense AI

[2027 roadmap](ROADMAP.md)

Can a group of sensors reveal a fault while every individual reading is still within its usual range? DriftSense replays simulated turbofan telemetry one cycle at a time. A FastAPI service estimates remaining useful life (RUL), forecasts the next readings and records which sensors contributed to each forest estimate.

On **engine 28 at cycle 137**, the joint sensor distance crossed its warning threshold **28 cycles before simulated failure**. All individual sensors were still inside their calibrated bands. Across 20 held-out engines, this happened on 39 pre-failure cycles across five engines. The joint detector also raised 80 alarms outside the 30-cycle warning horizon. The dashboard opens on engine 28 so you can inspect the readings behind that tradeoff. [Experiment report (PDF)](reports/DriftSense-Results.pdf) · [Results by detector](reports/results.md)

## Demo preview

![Engine 28 historical replay with sensor telemetry, remaining-life estimates and SHAP prediction drivers.](docs/monitor.png)

Engine 28 historical replay with sensor telemetry, remaining-life estimates and SHAP prediction drivers. [Desktop and mobile gallery](docs/screenshots.md).

## Run the example

From the project root, use Docker Compose v2 and Python 3. The first command generates a local database password if you do not already have a `.env` file.

```bash
test -f .env || (umask 077 && python3 -c 'import secrets; print("POSTGRES_PASSWORD=" + secrets.token_hex(24))' > .env)
docker compose up --build -d
```

Open the [dashboard](http://localhost:3000) or [API explorer](http://localhost:8000/docs). The first build downloads dependencies, and the startup job fetches and verifies public NASA data. The bundled models score the archived engine through the same API as new readings. Use `docker compose logs -f showcase api` to follow startup.

In **Monitor**, select sensor traces at cycle 137 and compare the forest’s RUL interval with its sensor contributions. Use **Step** or **Play** to advance the replay. **Fleet** shows the latest prediction for each engine, and **Experiments** compares forecast errors across model families. Three other held-out engines are available from cycle one.

To check a complete historical replay against the running service, run `python3 scripts/smoke.py --unit 28 --full`. Stop the services with `docker compose down` to preserve the data volumes.

## What the experiments measured

| Task | Evaluation | Measured outcome |
|---|---|---|
| 30-cycle early warning | 20 complete held-out FD001 engine lives | Combined policy F1 **0.755**, false-alarm rate **8.66%**. Individual thresholds F1 **0.682**, false-alarm rate **7.70%**. |
| RUL | Uncapped RUL on held-out cycles | Random Forest MAE **22.98 cycles**. A median-lifetime-minus-age baseline achieved **22.20 cycles**. |
| RUL on official test endpoints | One prediction for each of 100 truncated NASA engines | Random Forest MAE **23.47**, RMSE **32.19 cycles**. |
| Next-cycle sensor forecast | 15 varying channels, errors standardized using training scales | LSTM RMSE **0.550** versus **0.747** for persistence. |
| Current process failure | Final 2,000 UCI AI4I observations in source order | Random Forest average precision **0.689**, with 39 positive records. |

The NASA early-warning split uses 60 training, 20 calibration and 20 test engines. The threshold comparator and joint distance use the same healthy reference and matched calibration quantile. RUL intervals have nominal 90% coverage and covered **84.1%** of internal test cycles. SHAP contributions explain the forest's output in cycles. Both datasets are simulations. [Evaluation protocol](docs/modeling.md) · [Held-out results](reports/results.md)

## Reproduce training and evaluation

Use CPython 3.12. The bundled checkpoints were built with the package versions pinned in `requirements.txt`. The Linux Docker configuration uses CPU builds. On macOS, a native XGBoost installation can require the OpenMP runtime available through `brew install libomp`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
make verify                       # check the supplied artifacts and report hashes
make fetch                        # checksum-pinned NASA download
make classical                    # classical training, calibration, held-out evaluation
make deep                         # train autoencoder and multitask LSTM
make ai4i                         # checksum-pinned second benchmark, classification
make evaluate-official            # frozen models on official NASA test endpoints
make report replay                # regenerate dashboard report and held-out replay CSV
python -m pytest
```

`make reproduce` executes the stages in order and records a fresh artifact manifest. The seed, feature window, tuning budget, failure horizon, interval level and neural training hyperparameters live in versioned JSON configs. Optuna tunes the classifier within the 60 training engines. Feature windows end at the current reading, and fitted preprocessing parameters come solely from the training engines. Instructions for using a previously downloaded NASA ZIP are in the dataset card. The executed notebooks can be opened directly in Jupyter or an editor with notebook support. [FD001 exploration](notebooks/01_fd001_exploration.ipynb) · [AI4I exploration](notebooks/02_ai4i_exploration.ipynb)

## Run without containers

After installing the Python dependencies, run the following from the project root. The service uses SQLite by default. Set `DATABASE_URL` to a PostgreSQL connection string to use a dedicated server.

```bash
make replay
python -m uvicorn driftsense.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, use the same virtual environment. The frontend requires Node.js 22.12 or later and uses the lockfile in `dashboard/`.

```bash
python -m driftsense.showcase
cd dashboard
npm ci
npm run dev
```

The standalone replay CLI also accepts a canonical CSV or the original NASA file. It sends one validated event per cycle and prints the predictions as they arrive.

```bash
python -m driftsense.replay --data data/demo.csv --unit 3 --interval 0.2 --limit 20
```

## Project guide

| Resource | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Training/serving flow, transaction boundaries, local deployment and production integration limits |
| [Technical interview questions](docs/interview-questions.md) | 50 project-specific questions on architecture, implementation tradeoffs, evaluation and production operations |
| [FD001 data card](docs/data.md) · [AI4I data card](docs/ai4i.md) | Source attribution, licensing, checksums, cleaning and target semantics |
| [Classical models](docs/modeling.md) · [Temporal models](docs/temporal-models.md) | Leakage controls, mathematical choices, calibration, missing data, metrics and SHAP |
| [API and storage](docs/api.md) | Event contract, batch writes, retries, status codes, stream simulation and settings |
| [Measured results](reports/results.md) · [End-to-end receipt](reports/smoke.json) | Held-out and official test outcomes, model limitations and a complete PostgreSQL replay |
| `artifacts/`, `configs/`, `reports/` | Trained pipelines and CPU weights, reproducible configs and machine-readable reports |
| `driftsense/`, `dashboard/`, `tests/`, `.github/workflows/` | Python pipeline and API, Next.js/TypeScript/Plotly console, tests and delivery workflows |

CI exercises Python tests with PostgreSQL, checks the artifact manifest, builds the frontend and runs a Compose smoke test. A version tag runs validation before publishing API and dashboard images to GHCR. This distribution was tested with PostgreSQL 16.2 and the production Next.js build running as local processes. Docker Compose configuration was validated separately. Database migrations beyond the initial schema, fleet-specific calibration, deployment identity and access controls, and production load testing remain deployment responsibilities.

**Data credits.** A. Saxena and K. Goebel, NASA Ames Prognostics Center of Excellence, 2008. The NASA catalog lists the dataset license as unspecified, so raw FD001 files are acquired on demand. AI4I 2020, UCI Machine Learning Repository, DOI 10.24432/C5HS5C, CC BY 4.0. [NASA catalog](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) · [UCI catalog](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
