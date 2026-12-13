# Metrics

Generated from `metriq.api.registry`; do not edit by hand.

Scalar metrics are methods of the object returned by `metriq.metrics(...)`.

## Scalar metrics

| Metric | Short-sample result |
|---|---|
| `cagr` | finite |
| `mean` | finite |
| `volatility` | finite |
| `sharpe` | finite |
| `sortino` | finite |
| `calmar` | finite |
| `max_drawdown` | finite |
| `total_return` | finite |
| `skew` | finite |
| `kurtosis` | finite |
| `best` | finite |
| `worst` | finite |
| `win_rate` | finite |
| `profit_factor` | finite |
| `var` | finite |
| `cvar` | finite |
| `downside_risk` | finite |
| `stability` | finite |
| `evar` | finite |
| `edar` | finite |
| `dar` | finite |
| `cdar` | finite |
| `gini` | finite |
| `mad` | finite |
| `entropic_risk` | finite |
| `first_lower_partial_moment` | finite |
| `fourth_lower_partial_moment` | finite |
| `probabilistic_sharpe_ratio` | finite |
| `adjusted_sortino` | finite |
| `omega` | finite |
| `gain_to_pain_ratio` | finite |
| `avg_up_return` | finite |
| `avg_down_return` | finite |
| `avg_win_return` | finite |
| `avg_loss_return` | finite |
| `payoff_ratio` | finite |
| `win_loss_ratio` | finite |
| `tail_ratio` | finite |
| `outlier_win_ratio` | finite |
| `outlier_loss_ratio` | finite |
| `common_sense_ratio` | finite |
| `cpc_index` | finite |
| `recovery_factor` | finite |
| `ulcer_index` | finite |
| `pain_index` | finite |
| `pain_ratio` | finite |
| `sterling_ratio` | finite |
| `burke_ratio` | finite |
| `kappa_ratio` | finite |
| `serenity_index` | finite |
| `expected_return` | finite |
| `profit_ratio` | finite |
| `risk_return_ratio` | finite |
| `ulcer_performance_index` | finite |
| `risk_adjusted_return` | finite |
| `kelly_criterion` | finite |
| `risk_of_ruin` | finite |
| `consecutive_wins` | finite |
| `consecutive_losses` | finite |
| `autocorr_penalty` | finite |
| `window_return` | finite |
| `window_cagr` | finite |
| `anchored_cagr` | nan |
| `twelve_month_win_rate` | nan |
| `positive_share` | finite |
| `exposure` | finite |
| `avg_nonzero_return` | finite |
| `win_year_rate` | finite |

## Benchmark metrics

Available through `metrics.compare(benchmark)`.

- `active_premium`
- `alpha`
- `alpha_beta`
- `annualized_information_ratio`
- `appraisal_ratio`
- `batting_average`
- `bear_beta`
- `beta`
- `beta_fragility_heuristic`
- `bull_beta`
- `capture`
- `correlation`
- `down_alpha_beta`
- `down_capture`
- `information_ratio`
- `m_squared`
- `r_squared`
- `risk_decomposition`
- `rolling_alpha`
- `rolling_alpha_beta`
- `rolling_beta`
- `rolling_capture`
- `rolling_correlation`
- `rolling_down_capture`
- `rolling_excess_sharpe`
- `rolling_up_capture`
- `rolling_up_down_capture`
- `specific_risk`
- `systematic_risk`
- `timing_ratio`
- `total_risk`
- `tracking_error`
- `treynor_ratio`
- `up_alpha_beta`
- `up_capture`
- `up_down_capture`

## Rolling metrics

- `rolling_cagr`
- `rolling_downside_risk`
- `rolling_max_drawdown`
- `rolling_sharpe`
- `rolling_sortino`
- `rolling_volatility`

## Drawdown metrics

- `avg_drawdown`
- `avg_length_days`
- `avg_recovery_days`
- `avg_time_to_trough_days`
- `avg_underwater_days`
- `details`
- `duration`
- `longest_length_days`
- `longest_underwater_days`
- `max_recovery_days`
- `summary`

## Inference

- `minimum_track_record_length`
- `sharpe_confidence_interval`
- `deflated_sharpe_ratio`
- `expected_max_sharpe_ratio`
- `sharpe_difference_test`
- `MinimumTrackRecordLength`
- `SharpeConfidenceInterval`
- `SharpeDifferenceTest`
