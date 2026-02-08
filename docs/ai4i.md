# AI4I 2020 · secondary benchmark

The UCI AI4I 2020 Predictive Maintenance Dataset (2020, DOI 10.24432/C5HS5C) contains 10,000 simulated production observations. Temperature, speed, torque, wear and product grade help explain the recorded machine-failure label. The data are licensed under CC BY 4.0. The experiment downloads the original file and checks the extracted CSV against a recorded SHA-256 digest. [UCI record and file](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Run `python -m driftsense.ai4i` from the project directory. It writes the estimates and split counts to [ai4i.json](../reports/ai4i.json) and both fitted pipelines to `artifacts/ai4i`.

We preserve published production order (UDI). IDs 1–6000 train each model, 6001–8000 select its operating threshold and 8001–10000 form the untouched test block. The two identifiers and all five failure-mode flags are excluded from the inputs. Each pipeline learns its preprocessing on the training block. Each operating threshold maximizes calibration F1. The threshold-free summary is average precision, the sum of precision weighted by increments in recall. Failure prevalence supplies the reference level for random ranking.

These labels describe the *current* process observation. The dataset lacks engine-life trajectories and timestamps needed to estimate failure lead time or RUL. The paper describes a simulator that generates failure labels partly from rules over sensors. Success on this task measures recovery of those associations in a later contiguous block. It does not validate an anticipatory warning policy on industrial equipment. The dashboard and replay use the separately trained FD001 models.
