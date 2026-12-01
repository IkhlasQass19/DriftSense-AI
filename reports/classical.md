# Classical experiments

Run `fd001-classical-v1-bb72b32ba292`, dataset `train_FD001.txt`.

## Warnings on held-out complete engines

| Model | Precision | Recall | F1 | Average precision | False alarm rate | Engines warned | Median advance (cycles) |
|---|---:|---:|---:|---:|---:|---:|---:|
| threshold | 0.644 | 0.726 | 0.682 | 0.792 | 0.077 | 20/20 | 29.500 |
| mahalanobis | 0.625 | 0.679 | 0.651 | 0.771 | 0.078 | 20/20 | 30.000 |
| isolation_forest | 0.633 | 0.963 | 0.764 | 0.930 | 0.107 | 20/20 | 30.000 |
| rf_risk | 0.922 | 0.835 | 0.876 | 0.956 | 0.014 | 20/20 | 29.000 |
| combined_alert | 0.661 | 0.881 | 0.755 | 0.855 | 0.087 | 20/20 | 30.000 |
| xgb_risk | 0.908 | 0.829 | 0.867 | 0.954 | 0.016 | 20/20 | 29.000 |

Precision and recall count cycles at or inside the configured failure horizon. Average precision is the step-weighted area under the precision–recall curve. False alarm rate divides alerted negative cycles by all negative cycles. The median lead uses the earliest alert strictly before failure within the horizon on detected engines. The JSON also counts misses and engines whose first alert came too early.

## Remaining useful life

| Model | MAE (cycles) | RMSE (cycles) |
|---|---:|---:|
| rf_rul | 22.978 | 32.035 |
| age_rul | 22.198 | 29.800 |
| xgb_rul | 22.830 | 31.227 |

The joint detector alerted on 119 cycles with all monitored channels inside their marginal thresholds. These included 39 advance-warning cycles across 5 engines and 80 cycles outside the horizon.

Random-forest RUL interval half-width was 50.36 cycles. Test coverage was 84.1% over all rows and 75.0% on one randomly selected cycle per engine.

Per-sensor next-cycle forecast errors, SHAP importance, sampled in-band warnings, fitted thresholds, optimization trials and engine membership are available in [classical.json](classical.json).
