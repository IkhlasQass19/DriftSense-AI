# DriftSense AI · experimental results

**Question.** Can a multivariate monitor identify an impending simulated engine failure while every individual sensor remains inside its conventional alarm band? On NASA C-MAPSS FD001, the joint detector found **39 such pre-failure cycles on five held-out engines**. It also raised **80 joint-only alarms outside the warning horizon**. Several cycles can belong to the same failure.

The development data contain 100 complete engine lives. Sixty engines fit model parameters, 20 calibrate thresholds and intervals, and 20 provide the primary test. The test contains 3,852 cycles and 20 observed simulated failures. An additional 100 separately supplied truncated engines evaluate final-snapshot RUL. The independent UCI benchmark evaluates a current-process failure label.

## A warning to inspect

The archived readings for engine 28 reached cycle 137 with 28 cycles until the recorded failure. The largest absolute sensor z-score was **3.18** against a **4.28** marginal alarm threshold. The squared joint distance was **44.36** against **41.05**. The failure classifier assigned a score of only **0.0066** to its 30-cycle horizon. The joint detector therefore raised the service alert on its own. This engine was selected from the test report to illustrate a joint-only detection. All aggregate results below include every held-out engine.

The deployed forest estimated **52.78 cycles** of remaining life at that reading, with interval **[2.42, 103.14]**. Sensor 9 had the largest absolute sensor contribution to that estimate. The SHAP base, grouped sensor effects and context effects reconstructed 52.78 cycles. Those contributions describe the RUL estimate. They do not establish what physically caused the anomaly. [Historical replay receipt](smoke.json)

## Warning performance

The positive label is RUL ≤ 30, including the terminal cycle. Of the test cycles, 620 are positive and 3,232 fall outside that horizon. AP is step-weighted area under the precision–recall curve. False-alarm rate is the fraction of outside-horizon cycles alerted. Lead is the earliest warning strictly before failure and inside the horizon, summarized over detected engines. All seven methods warned all 20 engines at least once in that window.

| Detector | Precision | Recall | F1 | AP | False-alarm rate | Median lead, cycles | Engines first alerted too early |
|---|---:|---:|---:|---:|---:|---:|---:|
| Individual thresholds | .644 | .726 | .682 | .792 | 7.70% | 29.5 | 17/20 |
| Joint sensor distance | .625 | .679 | .651 | .771 | 7.83% | 30 | 15/20 |
| Isolation Forest | .633 | .963 | .764 | .930 | 10.71% | 30 | 16/20 |
| Autoencoder | .680 | .906 | .777 | .888 | 8.17% | 30 | 15/20 |
| Random Forest risk | .922 | .835 | .876 | .956 | 1.36% | 29 | 7/20 |
| XGBoost risk | .908 | .829 | .867 | .954 | 1.61% | 29 | 9/20 |
| Deployed risk OR joint rule | .661 | .881 | .755 | .855 | 8.66% | 30 | 16/20 |

At default thresholds, the combined policy recovered more near-failure cycles than individual limits and produced more out-of-window alerts. The forest alone had the highest measured F1 and fewest false-alarm cycles. The joint detector alone had lower overall F1 than the marginal baseline despite its additional in-band detections. Under this labeling rule, an alert at RUL 31 counts as false. In a plant, the appropriate horizon and tolerance for repeated alerts depend on intervention time and cost. [Scores, thresholds and split IDs](comparison.json)

## Remaining useful life and uncertainty

| Model | Complete held-out lives MAE | Complete held-out lives RMSE | Official final snapshots MAE | Official final snapshots RMSE |
|---|---:|---:|---:|---:|
| Training median lifetime minus age | 22.20 | 29.80 | — | — |
| Random Forest | 22.98 | 32.04 | 23.47 | 32.19 |
| XGBoost | 22.83 | 31.23 | 23.15 | 30.59 |
| LSTM | 26.30 | 37.44 | 26.50 | 37.46 |

All errors are in cycles. The comparison uses uncapped RUL. The age-only baseline had the lowest error on the internal complete-life test. This limits claims about the incremental value of sensor features for predicting absolute lifetime on this split. The RF is the prespecified served regressor and supplies the dashboard's explainable RUL estimate. The official protocol uses one final reading from each truncated trajectory, with the supplied true RUL offset. [Official endpoint report](official_endpoints.json)

The forest interval targets 90% marginal coverage for one uniformly sampled cycle on a new exchangeable engine. Its calibrated half-width was 50.36 cycles before lower-bound clipping. Observed coverage was **84.1%** over the internal test cycles, **15/20** on one sampled cycle per engine, and **90/100** on the official endpoints. The official endpoints have a different selection rule. The small calibration set, within-engine dependence and varying sampling rules limit interpretation.

## Forecasting and the secondary benchmark

The LSTM achieved a one-cycle forecast RMSE of **0.550** training standard deviations versus **0.747** for carrying the latest observation forward. The evaluation pooled 57,480 observed next-cycle sensor values from 3,832 transitions across the 15 varying channels. Native-unit errors for each sensor and a separate ridge forecast are also included. [Temporal metrics](deep.json) · [Classical metrics](classical.json)

On UCI AI4I, the final 2,000 production-order records contained **39** contemporaneous failures. The Random Forest detected **25**, missed **14**, and gave **8** false positives. Its average precision was **0.689** with F1 **0.694**, compared with average precision **0.403** and F1 **0.222** for logistic regression. Both operating thresholds were selected on the preceding 2,000 calibration records. This experiment uses a different label and has no observed engine-failure lead times. [AI4I results](ai4i.json)

Both sources are simulated. FD001 covers one operating condition and one fault mode. No physical-fleet accuracy, field lead time, causal diagnosis or cost savings have been established.
