# Modeling and evaluation protocol

## Observation and target

One row is one engine cycle. On complete training trajectories the failure cycle `Tᵢ` is the final observed cycle of engine `i`. Supervised targets are remaining life `Tᵢ − t` and failure within the next 30 cycles, including the current cycle. The RF regressor learns uncapped remaining life. The binary classifier's score is a vote-derived model probability estimate. The experiments do not establish probability calibration. No failure-cycle information enters predictors.

The seed-42 split assigns 60 complete engines to model fitting, 20 to threshold and interval calibration, and 20 to evaluation. Randomly distributing adjacent rows from each trajectory across splits would leak persistent engine characteristics and overlapping windows. Within the fitting split, Optuna selects RF classification hyperparameters using 12 held-out engines and average precision. The final forest refits on all 60 training engines. Parameters, inner validation IDs, and all outer IDs appear in the JSON report. Other model families use fixed configuration. The deployed primary classifier and regressor are the preselected RF models.

The primary evaluation weights cycles equally, so longer runs contribute more observations. The separate [official endpoint protocol](../driftsense/evaluate_official.py) uses exactly one row per engine from the NASA truncated test file, paired with its supplied RUL offset. These endpoints represent a different sampling scheme. The 100 official test engines do not determine any model parameter. Their integer IDs can repeat those in the independent training file.

## Causal representation and baselines

All centering, scaling, and missing-value defaults are learned on fitting engines. Features combine current measurements, cycle age, trailing eight-cycle means and standard deviations, and first differences. Windows stop at unit boundaries and discontinuities. The age-only regression baseline subtracts current age from the median fitting-engine lifetime and clips at zero.

Early-life cycles 1 through 20 provide a proxy healthy reference. For each varying sensor the two detectors use the same early-life mean and standard deviation. The marginal detector scores the largest absolute standardized deviation. Channels with negligible healthy-reference variance are excluded from both scores. The joint score is squared Mahalanobis distance.

```math
D^2(x) = (z-\mu)^\top \widehat\Sigma^{-1}(z-\mu)
```

Ledoit–Wolf shrinkage stabilizes the inverse covariance when sensors move together. Moving away from a normal correlation can therefore increase the joint score while individual measurements stay within their marginal limits. The marginal detector, joint detector and Isolation Forest each receive their own empirical 99th percentile cutoff from early-life readings on calibration engines. Thresholds apply inclusively at equality, so ties and later degradation can raise alert frequency above 1%. Isolation Forest uses the negative of the fitted normality score so larger values mean more unusual. The joint model is a single operating-condition model for FD001.

The combined production alert fires when the calibrated joint detector or the RF risk threshold fires. Its continuous evaluation score is the maximum of the two scores divided by their thresholds. Its decision threshold is 1.0. This supplies a ranking for average precision and reproduces the default service's OR decision. Runtime threshold overrides require separate evaluation.

## Warning metrics and competing errors

Positive cycles have RUL from 0 through 30. Average precision uses the step-weighted precision–recall curve. Positive-class prevalence is the reference expected for a random ranking. Precision, recall, and F1 use the specified operating threshold. A false alarm is an alerted cycle more than 30 cycles before failure. The false alarm rate denominator is all such negative cycles. Consecutive alarm cycles count separately.

An advance warning must occur at RUL from 1 through 30. Median lead is the median of the earliest *within-window* warning on engines that have one. This statistic alone can reward frequent alarms, so the machine-readable report includes missed engines and engines whose first alarm occurred too early. In-band examples require joint score at or above its threshold and maximum absolute marginal z below its threshold. Joint-only negatives are reported alongside joint-only advance warnings. These records establish that some combinations are detected by the joint channel. The full comparison measures the false alarm cost.

## Uncertainty

Cycle errors within one engine are dependent. To form the RUL interval, select one cycle uniformly per calibration engine, compute absolute residuals, and take the order statistic of rank `ceil((n+1) × 0.90)`. Clip the lower prediction limit to zero. Under exchangeable engine trajectories and uniform per-engine cycle sampling this is a marginal split-conformal interval. It gives no engine-specific guarantee, simultaneous trajectory coverage, or coverage guarantee during repeated alarm-triggered sampling. The test report includes row-pooled coverage, one-cycle-per-engine coverage, average width, and the fitted radius. Only 20 calibration engines determine the tail quantile.

## Forecasts and explanations

Persistence carries each current measurement forward one cycle. Ridge uses current and causal window features and predicts the next vector in original units. Only adjacent, same-engine pairs with observed next targets enter the native-unit forecast evaluation. The deep model provides another next-cycle forecast. Per-sensor errors preserve units and avoid allowing a large-scale measurement to dominate a combined score.

SHAP TreeExplainer explains each RF RUL output in cycles using the tree-path-dependent background. Each sensor's attribution sums its current, mean, deviation, and delta features. The base value, sensor contributions, and remaining age/settings contribution add to the prediction. The global ranking averages the absolute value of the signed per-sensor sums over a reproducible test sample. A positive attribution raises the estimate relative to the forest baseline. Correlated channels can share or exchange attribution. Neither individual contributions nor rank establish a causal failure mechanism.
