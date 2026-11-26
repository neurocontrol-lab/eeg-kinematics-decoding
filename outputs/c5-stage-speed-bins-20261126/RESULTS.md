# C_5 — Stage and speed-bin comparisons

Fresh within-participant fits across P1–P12. The same four C_5 architectures, 256 ms EEG windows, 2 ms lead, training scalers and fitting settings are used.

## Evaluation

Slow, Middle and Fast use each participant’s training-speed tertiles across eligible pure-stage targets. The boundaries apply across stages and to test series 8–9. Observed speed is a retrospective label using the existing centered 41-sample derivative.

Each stage/bin training mean averages only training targets in that stage and bin. Scores give trials equal weight within participant and participants equal weight within stage/bin. All architectures and controls use identical held-out targets and matched participant support. Coverage counts include sparse and unavailable cells.

## Cohort MSE by stage and speed bin

| Stage | Speed bin | Participants | Decoder | Specialist | Full pooled | Stage/bin mean | Specialist minus mean |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Preparation | Slow | 12 | ridge | 0.0917 | 1.7485 | 0.0486 | +0.0431 |
| Preparation | Slow | 12 | cnn_elu | 0.5068 | 1.3253 | 0.0486 | +0.4582 |
| Preparation | Slow | 12 | eegnet_regression | 0.3950 | 1.3403 | 0.0486 | +0.3464 |
| Preparation | Slow | 12 | cnn_bilstm | 0.1762 | 1.1775 | 0.0486 | +0.1276 |
| Preparation | Middle | 12 | ridge | 0.1176 | 1.5341 | 0.1119 | +0.0057 |
| Preparation | Middle | 12 | cnn_elu | 0.5019 | 1.1270 | 0.1119 | +0.3901 |
| Preparation | Middle | 12 | eegnet_regression | 0.4048 | 1.1431 | 0.1119 | +0.2929 |
| Preparation | Middle | 12 | cnn_bilstm | 0.1831 | 1.0114 | 0.1119 | +0.0713 |
| Reach | Slow | 2 | ridge | 0.1753 | 0.3699 | 0.0324 | +0.1429 |
| Reach | Slow | 2 | cnn_elu | 0.4014 | 0.3385 | 0.0324 | +0.3691 |
| Reach | Slow | 2 | eegnet_regression | 0.2421 | 0.3980 | 0.0324 | +0.2097 |
| Reach | Slow | 2 | cnn_bilstm | 0.1370 | 0.4274 | 0.0324 | +0.1046 |
| Reach | Middle | 12 | ridge | 0.1714 | 0.3066 | 0.0243 | +0.1471 |
| Reach | Middle | 12 | cnn_elu | 0.4916 | 0.3580 | 0.0243 | +0.4673 |
| Reach | Middle | 12 | eegnet_regression | 0.3171 | 0.3786 | 0.0243 | +0.2928 |
| Reach | Middle | 12 | cnn_bilstm | 0.1929 | 0.4206 | 0.0243 | +0.1685 |
| Reach | Fast | 12 | ridge | 0.1815 | 0.2363 | 0.1912 | -0.0097 |
| Reach | Fast | 12 | cnn_elu | 0.3168 | 0.3799 | 0.1912 | +0.1256 |
| Reach | Fast | 12 | eegnet_regression | 0.2247 | 0.3298 | 0.1912 | +0.0335 |
| Reach | Fast | 12 | cnn_bilstm | 0.2134 | 0.3773 | 0.1912 | +0.0222 |
| Loading | Slow | 10 | ridge | 0.0164 | 0.3622 | 0.0151 | +0.0013 |
| Loading | Slow | 10 | cnn_elu | 0.7835 | 0.3576 | 0.0151 | +0.7683 |
| Loading | Slow | 10 | eegnet_regression | 0.7683 | 0.3812 | 0.0151 | +0.7531 |
| Loading | Slow | 10 | cnn_bilstm | 0.2292 | 0.4053 | 0.0151 | +0.2140 |
| Loading | Middle | 11 | ridge | 0.0148 | 0.3833 | 0.0152 | -0.0004 |
| Loading | Middle | 11 | cnn_elu | 0.8275 | 0.3897 | 0.0152 | +0.8123 |
| Loading | Middle | 11 | eegnet_regression | 0.8134 | 0.3905 | 0.0152 | +0.7982 |
| Loading | Middle | 11 | cnn_bilstm | 0.2470 | 0.4829 | 0.0152 | +0.2318 |
| Lift/hold | Slow | 12 | ridge | 0.0255 | 0.2200 | 0.0161 | +0.0093 |
| Lift/hold | Slow | 12 | cnn_elu | 0.1352 | 0.2424 | 0.0161 | +0.1191 |
| Lift/hold | Slow | 12 | eegnet_regression | 0.0435 | 0.2255 | 0.0161 | +0.0274 |
| Lift/hold | Slow | 12 | cnn_bilstm | 0.0339 | 0.3044 | 0.0161 | +0.0178 |
| Lift/hold | Middle | 12 | ridge | 0.0303 | 0.2034 | 0.0315 | -0.0012 |
| Lift/hold | Middle | 12 | cnn_elu | 0.1219 | 0.2245 | 0.0315 | +0.0904 |
| Lift/hold | Middle | 12 | eegnet_regression | 0.0426 | 0.2048 | 0.0315 | +0.0111 |
| Lift/hold | Middle | 12 | cnn_bilstm | 0.0359 | 0.2942 | 0.0315 | +0.0044 |
| Lift/hold | Fast | 12 | ridge | 0.0793 | 0.1649 | 0.0343 | +0.0450 |
| Lift/hold | Fast | 12 | cnn_elu | 0.0857 | 0.1747 | 0.0343 | +0.0514 |
| Lift/hold | Fast | 12 | eegnet_regression | 0.0762 | 0.1731 | 0.0343 | +0.0419 |
| Lift/hold | Fast | 12 | cnn_bilstm | 0.0785 | 0.2284 | 0.0343 | +0.0442 |
| Lowering | Slow | 6 | ridge | 0.1705 | 0.2484 | 0.0462 | +0.1243 |
| Lowering | Slow | 6 | cnn_elu | 0.8978 | 0.2571 | 0.0462 | +0.8516 |
| Lowering | Slow | 6 | eegnet_regression | 0.4178 | 0.2259 | 0.0462 | +0.3717 |
| Lowering | Slow | 6 | cnn_bilstm | 0.2176 | 0.2864 | 0.0462 | +0.1714 |
| Lowering | Middle | 12 | ridge | 0.1241 | 0.2936 | 0.1499 | -0.0258 |
| Lowering | Middle | 12 | cnn_elu | 0.5505 | 0.3165 | 0.1499 | +0.4006 |
| Lowering | Middle | 12 | eegnet_regression | 0.2961 | 0.3084 | 0.1499 | +0.1462 |
| Lowering | Middle | 12 | cnn_bilstm | 0.1362 | 0.4036 | 0.1499 | -0.0137 |
| Lowering | Fast | 12 | ridge | 0.0674 | 0.1935 | 0.0609 | +0.0065 |
| Lowering | Fast | 12 | cnn_elu | 0.5799 | 0.2198 | 0.0609 | +0.5191 |
| Lowering | Fast | 12 | eegnet_regression | 0.2660 | 0.2168 | 0.0609 | +0.2052 |
| Lowering | Fast | 12 | cnn_bilstm | 0.0871 | 0.3095 | 0.0609 | +0.0263 |
| Release | Slow | 1 | ridge | 0.0202 | 0.4131 | 0.0366 | -0.0164 |
| Release | Slow | 1 | cnn_elu | 0.8780 | 0.5678 | 0.0366 | +0.8414 |
| Release | Slow | 1 | eegnet_regression | 0.9071 | 0.4356 | 0.0366 | +0.8704 |
| Release | Slow | 1 | cnn_bilstm | 0.4495 | 0.4857 | 0.0366 | +0.4129 |
| Release | Middle | 8 | ridge | 0.0205 | 0.3845 | 0.0183 | +0.0023 |
| Release | Middle | 8 | cnn_elu | 0.8673 | 0.3956 | 0.0183 | +0.8491 |
| Release | Middle | 8 | eegnet_regression | 0.8952 | 0.4144 | 0.0183 | +0.8769 |
| Release | Middle | 8 | cnn_bilstm | 0.3788 | 0.4751 | 0.0183 | +0.3605 |
| Return | Slow | 2 | ridge | 0.6465 | 0.2744 | 0.0122 | +0.6343 |
| Return | Slow | 2 | cnn_elu | 0.8388 | 0.3234 | 0.0122 | +0.8267 |
| Return | Slow | 2 | eegnet_regression | 0.6916 | 0.3153 | 0.0122 | +0.6795 |
| Return | Slow | 2 | cnn_bilstm | 0.4002 | 0.3917 | 0.0122 | +0.3880 |
| Return | Middle | 4 | ridge | 0.5489 | 0.3322 | 0.0138 | +0.5351 |
| Return | Middle | 4 | cnn_elu | 0.7743 | 0.3736 | 0.0138 | +0.7605 |
| Return | Middle | 4 | eegnet_regression | 0.6692 | 0.3562 | 0.0138 | +0.6555 |
| Return | Middle | 4 | cnn_bilstm | 0.4303 | 0.4016 | 0.0138 | +0.4166 |
| Return | Fast | 12 | ridge | 0.2841 | 0.6686 | 0.2547 | +0.0294 |
| Return | Fast | 12 | cnn_elu | 0.2809 | 0.6421 | 0.2547 | +0.0263 |
| Return | Fast | 12 | eegnet_regression | 0.2593 | 0.5891 | 0.2547 | +0.0047 |
| Return | Fast | 12 | cnn_bilstm | 0.2882 | 0.7018 | 0.2547 | +0.0335 |

## Interpretation and provenance

MSE is in training-standardized wrist coordinates. R² uses the trial-weighted held-out mean within each participant, stage, speed bin and axis and is reported in the score tables. The EEG decoders use EEG history. The event and observed-speed labels supply retrospective groups.

The original C_5 archive lacked individual predictions. These results come from new seeded fits. Numerical differences from archived scores are retained for every fitted model and evaluation stage. The stage-only interactive view uses the original verified archive. The speed-bin view uses the independently verified fresh predictions.

Verified 384 fitted checkpoints and 1804 participant score rows.

[Protocol](PROTOCOL.md) · [Scores](comparison_scores.csv) · [Coverage](coverage.csv) · [Archive comparison](archived_score_comparison.csv) · [Independent verification](independent_verification.json) · [Runtime versions](runtime_versions.json)
