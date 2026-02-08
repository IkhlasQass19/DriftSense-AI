# Temporal and reconstruction models

## Training protocol

The versioned training command reads complete FD001 engine trajectories. It derives each cycle's supervised target as the terminal cycle of that engine minus the current cycle. Equal seeds and sorted unit identifiers reproduce the classical 60 / 20 / 20 split. The fixed epoch counts and loss weights are in `configs/deep-v1.json`. Calibration determines the autoencoder alert cutoff after model fitting. Evaluation uses the remaining 20 engines.

```bash
python -m driftsense.deep --data data/raw/train_FD001.txt --config configs/deep-v1.json
```

The command writes CPU weights and fitted preprocessing parameters to `artifacts/deep/checkpoint.pt`. It also writes `reports/deep.json`, which records the source SHA-256, unit assignments, training config, PyTorch version and measured metrics.

## Reconstruction as an early warning

A bottleneck autoencoder learns to reconstruct the simultaneous sensor vector during the first 20 cycles of each training engine. This defines an operational proxy for normal behavior. Incipient faults can already exist at that age. Each varying channel uses its early-training mean and standard deviation to put temperature, speed and pressure on comparable scales. For a standardized reading $z$ with $p$ channels, its anomaly score is the mean squared reconstruction error, $a(z)=\|z-g(f(z))\|_2^2/p$. Compression forces the model to learn shared structure. An unusual combination can carry high error while all individual sensors stay inside their marginal bands.

The alert cutoff is the upper empirical 99th percentile of the early readings on the calibration engines. The measured false-alarm rate over full test trajectories can exceed 1% because the monitored population ages. The error reflects a statistical deviation. Confirming the failure mechanism requires independent engineering evidence.

## Temporal regression

The LSTM consumes eight consecutive cycles of standardized sensors, operating settings and scaled current age. Its hidden state feeds two heads.

- A softplus head yields a nonnegative, uncapped RUL estimate. Optimizing smooth L1 loss after dividing RUL by 125 keeps the objective numerically stable while limiting the influence of large residuals. The divisor sets the training scale. It places no upper bound on RUL.
- A linear head predicts a change from the current reading for each varying training sensor. The change target lets a zero initial prediction reproduce a persistence forecast. The training objective adds 0.5 times the mean squared one-cycle forecast error to the RUL loss. Missing next-cycle targets, gaps and terminal rows contribute no forecast error. Training-constant channels use persistence at serving time.

All normalization parameters come from training. Missing input values carry forward by one cycle within the same contiguous trajectory and then use the training median. Separate train-only statistics reflect the different populations used by the two models. Early windows repeat the first available reading on the left. Engine changes and cycle gaps restart the window. Online inference needs eight readings plus one predecessor to reproduce the earliest input's imputation state.

## Held-out measurements

| Measurement | Result |
|---|---:|
| Autoencoder average precision | 0.8884 |
| Autoencoder precision / recall / F1 at calibrated cutoff | 0.6804 / 0.9065 / 0.7773 |
| False alarms on cycles more than 30 cycles from failure | 264 of 3,232 (8.17%) |
| Engines with an advance warning inside the 30-cycle horizon | 20 of 20 |
| Median lead among detected engines, counting only warnings inside horizon | 30 cycles |
| Engines whose *first* alert fell before the 30-cycle horizon | 15 of 20 |
| LSTM RUL MAE / RMSE, all held-out cycles | 26.30 / 37.44 cycles |
| LSTM one-cycle forecast standardized MAE / RMSE | 0.3838 / 0.5498 |
| Persistence standardized MAE / RMSE | 0.4999 / 0.7475 |

The 3,832 valid forecast origins contain 57,480 observed targets across 15 varying sensors. Each scored error is in units of that sensor's training standard deviation before pooling. Per-sensor MAE and RMSE in recorded units appear in `reports/deep.json`. The reported lead-time median reaches the label horizon. Reading it alongside the first-alert counts captures the operational cost of earlier alarms. Whole-trajectory RUL metrics weight each observed cycle equally, giving longer trajectories more weight. These estimates apply to one simulator configuration and one fixed equipment split.
