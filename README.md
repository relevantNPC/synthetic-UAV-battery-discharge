# Synthetic UAV Battery Discharge Dataset

A synthetic battery discharge dataset for machine-learning prediction of
time-to-depletion (TTD) in UAV/drone applications, generated with
[PyBaMM](https://www.pybamm.org/) (SPM model, Chen2020 parameter set).

## Contents
- 1,500 randomised variable-load discharge episodes
- 1 Hz sampling, 5,602,603 rows, 12 columns
- Each episode ends at the 3.0 V cutoff voltage

## Randomised conditions per episode
| Parameter | Range |
|---|---|
| Base load | 0.2-1.5 C |
| Gust noise (std) | 0.05-0.25 C, smoothed |
| Climb bursts | 2-5 bursts of +0.3-0.7 C for 30-60 s |
| Initial state of charge | 0.5-1.0 |
| Temperature | 278.15-313.15 K (5-40 C) |

Load current is clipped to 0.1-2.5 C. Voltage noise (sigma = 5 mV) is
added to simulate a real sensor.

## Columns
| Column | Meaning |
|---|---|
| `Episode_id` | Discharge episode identifier |
| `time` | Seconds since episode start |
| `voltage` | True cell voltage (V) |
| `voltage_noisy` | Voltage with sensor noise (V) |
| `current` | Load current (A) |
| `soc` | State of charge (ground truth) |
| `temperature_k` | Temperature (K) |
| `initial_soc` | Initial state of charge |
| `base_c` | Base load (C-rate) |
| `gust_std` | Gust noise standard deviation (C) |
| `n_bursts` | Number of climb bursts |
| `time_left_s` | Label: seconds until 3.0 V cutoff |

## Baseline result
HistGradientBoostingRegressor on measurable features only (noisy voltage,
current, temperature, 60 s rolling statistics), split by episode
(1,000 train / 200 calibration / 300 test):
- Test MAE: 287.2 s overall, ~2 min when under 10 min remain
- Split conformal 90% interval: coverage 87.6%, width 1,312 s

## Usage notes
- Split train/test by `Episode_id`, never by row, to avoid leakage.
- `soc`, `voltage`, `base_c`, `gust_std`, `n_bursts` are ground-truth /
  generation settings; exclude them from features for a realistic model.

## Limitations
Synthetic data only. No battery ageing/health variation. Not validated
against real flight telemetry.

## License
MIT
