# Dataset card · NASA C-MAPSS FD001

## Provenance and scope

A. Saxena and K. Goebel (2008), *Turbofan Engine Degradation Simulation Data Set*, NASA Prognostics Data Repository, NASA Ames Research Center. The simulation design is described in A. Saxena, K. Goebel, D. Simon and N. Eklund, *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM 2008. The NASA PCoE repository links directly to the PHM-hosted ZIP used here. The catalog identifies the access level as public and lists **“License not specified.”** Obtain a separate rights review for redistribution or commercial reuse. This project provides a verified fetcher. [NASA catalog](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) · [NASA PCoE archive and citation, item 6](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

FD001 simulates one nominal sea-level regime with high-pressure compressor degradation. The fleet exhibits sensor noise, different initial wear and different lifetimes. Calendar times, maintenance interventions, reliable operating costs, accident outcomes, and labels for the exact fault onset are unavailable. FD002–FD004 add other conditions or fault modes. The included FD001 experiment does not measure transfer to them or to operating machinery.

| File | Coverage | Interpretation |
|---|---:|---|
| train_FD001.txt | 20,631 cycles, 100 engines | Each life runs to failure. Lifetimes range from 128 to 362 cycles. |
| test_FD001.txt | 13,096 cycles, 100 different engines | Truncated trajectories. An engine's last observed cycle is earlier than its failure. |
| RUL_FD001.txt | 100 nonnegative offsets | Row *i* is the true RUL at the last observed cycle of test engine *i*. |

The official partitions reuse engine IDs 1–100. Treat the pair of partition name and engine ID as an engine identity if loading both. The early-warning experiment splits **train_FD001.txt** by engine to retain observed failure events. Its held-out results are a custom run-to-failure evaluation. Scoring the official challenge requires predicting each test engine's final observed RUL and matching its offset.

## Reproducing ingestion

From the project root, run either command. The download is approximately 12.4 MB.

```bash
python -m driftsense.data fetch --out data/raw
python -m driftsense.data fetch --out data/raw --archive /path/to/CMAPSSData.zip
```

The reader accepts NASA's outer archive or its inner ZIP. It checks the uncompressed file bytes before promoting them into the output directory. A verified cache can be reused offline. A canonical CSV with headers can be passed directly to the training CLI. The seed configuration is versioned in `configs/classical-v1.json`.

| Verified member | SHA-256 |
|---|---|
| train_FD001.txt | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` |
| test_FD001.txt | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| RUL_FD001.txt | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |

## Row schema and preprocessing

| Field | Input | Handling |
|---|---|---|
| unit | Positive integer engine identifier | Group key. Each unit contributes to exactly one partition. |
| cycle | Positive integer operating cycle | Deduplicate upstream by event identity. Ambiguous duplicate pairs are rejected. Cycle is available as an age feature. |
| setting1–setting3 | Three engine operating setpoints | Numeric conversion, training medians and training scaling. |
| s1–s21 | 21 simultaneous sensor readings, in native sensor units | Numeric conversion, scaling and trailing statistics. |

A malformed, null or infinite measurement becomes missing. The transformer carries a reading forward for at most one contiguous cycle, then uses the corresponding training median. Entirely unobserved training channels require a source-data correction. With finite valid training inputs, scaling uses the observed training mean and population standard deviation. Numerically constant channels use a unit divisor. No data-driven outlier clipping removes a potential alarm. Input sanitation handles incorrectly typed or absent values but cannot identify physically impossible finite values without instrument specifications.

For each sensor the feature transformer computes the standardized current reading, trailing mean, population standard deviation and one-cycle difference. The initial difference and single-point standard deviation are zero. Each window ends at the current reading and restarts after a gap or engine change. An eight-point window needs up to nine raw readings to reproduce the oldest imputation in online scoring. Training and prediction use the same transformer. Longer carrying or backward interpolation would change signal dynamics.

Failure cycle is used only to derive retrospective outcomes on complete trajectories. RUL at cycle t equals the last cycle of that engine minus t. Consequently RUL is zero at failure. There is no cap in this definition. A 30-cycle horizon gives a positive warning label when RUL is at most 30, including the terminal observation for descriptive prevalence. See the evaluation's metric definitions for pre-failure alert timing.

## Exploratory findings

The executed notebook shows sensor histograms, a rank-correlation matrix, smoothed degradation traces and the geometry of joint vs. marginal reference regions. With seed 42, 60 training engines contribute 12,915 observations; 20 calibration engines contribute 3,864 and the remaining 20 contribute 3,852. The 60 training lifetimes have median 202 cycles. No measurement is missing in the original complete-life file. Six sensors (s1, s5, s10, s16, s18 and s19) are constant among the training engines. Setting3 remains 100 and the first two settings fluctuate around zero. The training subset contains 1,860 readings (14.4%) at RUL ≤30. These counts describe simulated operating cycles. Correlation within each trajectory makes cycle-level alarms statistically dependent. [Executed exploratory analysis](../notebooks/01_fd001_exploration.ipynb)
