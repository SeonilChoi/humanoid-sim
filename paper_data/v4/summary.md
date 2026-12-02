# paper_data v4 summary (all numbers written by the scripts; settings and caveats in README.md)

Item 1 (identification arrays) has no result table: see `ident_check/FORMAT.md` and README item 1 (sim falls / 128: A0 0, A5 0, B0 4, B2 13, B0lin 5).

## Item 2: noise x compliance grid (Runs 1-3 replays, 384 per cell = 128 x seeds 0-2)

Fall rate k/384 [Wilson 95 % CI]; rows s = compliance scale (identified values x s, hip pitch 0), columns g = noise scale on (1.5, 2.0, 1.0) N·m.

| s \ g | 0.0 | 0.5 | 1.0 | 1.5 |
|---|---|---|---|---|
| 0 | 0/384 = 0.0% [0.0%, 1.0%] | 0/384 = 0.0% [0.0%, 1.0%] | 5/384 = 1.3% [0.6%, 3.0%] | 48/384 = 12.5% [9.6%, 16.2%] |
| 0.5 | 0/384 = 0.0% [0.0%, 1.0%] | 3/384 = 0.8% [0.3%, 2.3%] | 17/384 = 4.4% [2.8%, 7.0%] | 115/384 = 29.9% [25.6%, 34.7%] |
| 1.0 | 9/384 = 2.3% [1.2%, 4.4%] | 34/384 = 8.9% [6.4%, 12.1%] | 142/384 = 37.0% [32.3%, 41.9%] | 250/384 = 65.1% [60.2%, 69.7%] |
| 1.5 | 160/384 = 41.7% [36.8%, 46.7%] | 219/384 = 57.0% [52.0%, 61.9%] | 308/384 = 80.2% [75.9%, 83.9%] | 346/384 = 90.1% [86.7%, 92.7%] |

Torso roll / pitch rate std (rad/s), all walking pooled, mean over seeds. Real (Runs 1-3): 0.42 / 0.51

| s \ g | 0.0 | 0.5 | 1.0 | 1.5 |
|---|---|---|---|---|
| 0 | 0.34 / 0.38 | 0.36 / 0.41 | 0.40 / 0.50 | 0.46 / 0.63 |
| 0.5 | 0.33 / 0.44 | 0.35 / 0.47 | 0.40 / 0.54 | 0.45 / 0.64 |
| 1.0 | 0.33 / 0.50 | 0.35 / 0.52 | 0.41 / 0.58 | 0.47 / 0.67 |
| 1.5 | 0.35 / 0.55 | 0.37 / 0.57 | 0.42 / 0.61 | 0.47 / 0.67 |

Same, in-place segments (v2 metric). Real: 0.42 / 0.51

| s \ g | 0.0 | 0.5 | 1.0 | 1.5 |
|---|---|---|---|---|
| 0 | 0.34 / 0.36 | 0.36 / 0.40 | 0.40 / 0.49 | 0.45 / 0.60 |
| 0.5 | 0.34 / 0.43 | 0.35 / 0.46 | 0.40 / 0.53 | 0.44 / 0.59 |
| 1.0 | 0.34 / 0.48 | 0.36 / 0.50 | 0.40 / 0.55 | 0.44 / 0.59 |
| 1.5 | 0.36 / 0.53 | 0.38 / 0.55 | 0.40 / 0.56 | 0.43 / 0.58 |

Re-run check: s = 1.0, g = 0, seed 0 re-run with the v4 grid script vs the reused v2 `replay_present_s0`: per-env falls and gyro sums identical = True

## Item 3: short-horizon prediction error (Runs 1-5, 2 s grid starts, 8 envs, no torso noise)

RMS over the window (0, h], mean over envs and starts [block-bootstrap 95 % CI]; joint angles = encoder, RMS over 12 joints.

| metric | h (s) | rigid | identified | n starts (rigid / identified) |
|---|---|---|---|---|
| roll_deg | 0.1 | 1.781 [1.647, 1.920] | 1.402 [1.260, 1.554] | 316 / 316 |
| roll_deg | 0.2 | 1.850 [1.698, 1.995] | 1.802 [1.613, 2.011] | 316 / 316 |
| roll_deg | 0.5 | 2.376 [2.230, 2.535] | 2.918 [2.695, 3.167] | 314 / 314 |
| roll_deg | 1.0 | 3.001 [2.848, 3.164] | 4.304 [4.057, 4.548] | 313 / 313 |
| pitch_deg | 0.1 | 1.545 [1.450, 1.641] | 2.336 [2.213, 2.477] | 316 / 316 |
| pitch_deg | 0.2 | 2.045 [1.931, 2.162] | 2.767 [2.615, 2.937] | 316 / 316 |
| pitch_deg | 0.5 | 2.761 [2.647, 2.894] | 3.407 [3.244, 3.600] | 314 / 314 |
| pitch_deg | 1.0 | 3.626 [3.514, 3.741] | 4.384 [4.169, 4.633] | 313 / 313 |
| roll_rate_rad_s | 0.1 | 0.429 [0.410, 0.449] | 0.497 [0.474, 0.523] | 316 / 316 |
| roll_rate_rad_s | 0.2 | 0.384 [0.370, 0.399] | 0.482 [0.456, 0.510] | 316 / 316 |
| roll_rate_rad_s | 0.5 | 0.437 [0.426, 0.448] | 0.533 [0.510, 0.561] | 314 / 314 |
| roll_rate_rad_s | 1.0 | 0.463 [0.454, 0.472] | 0.615 [0.590, 0.641] | 313 / 313 |
| pitch_rate_rad_s | 0.1 | 0.589 [0.558, 0.618] | 0.664 [0.637, 0.691] | 316 / 316 |
| pitch_rate_rad_s | 0.2 | 0.536 [0.509, 0.562] | 0.593 [0.571, 0.618] | 316 / 316 |
| pitch_rate_rad_s | 0.5 | 0.577 [0.557, 0.599] | 0.626 [0.604, 0.649] | 314 / 314 |
| pitch_rate_rad_s | 1.0 | 0.583 [0.570, 0.597] | 0.634 [0.618, 0.652] | 313 / 313 |
| joints_enc_deg | 0.1 | 1.615 [1.562, 1.671] | 1.495 [1.423, 1.571] | 316 / 316 |
| joints_enc_deg | 0.2 | 1.767 [1.724, 1.815] | 1.808 [1.740, 1.878] | 316 / 316 |
| joints_enc_deg | 0.5 | 2.017 [1.960, 2.083] | 2.351 [2.253, 2.454] | 314 / 314 |
| joints_enc_deg | 1.0 | 2.431 [2.376, 2.490] | 2.724 [2.610, 2.853] | 313 / 313 |

Error at time h (RMS over envs, mean over starts) is in `short_horizon.csv` (statistic = err_at_h), per joint type too.

Per run (RMS window, h = 0.5 s), rigid / identified:

| run | n | roll deg | pitch deg | roll rate | pitch rate | joints deg |
|---|---|---|---|---|---|---|
| Run1 | 26 | 1.97 / 1.77 | 3.06 / 3.08 | 0.41 / 0.38 | 0.64 / 0.62 | 1.91 / 1.89 |
| Run2 | 38 | 2.76 / 3.52 | 3.22 / 4.09 | 0.46 / 0.54 | 0.65 / 0.72 | 2.18 / 2.50 |
| Run3 | 36 | 2.74 / 2.58 | 3.26 / 3.86 | 0.45 / 0.42 | 0.65 / 0.68 | 2.01 / 2.19 |
| Run4 | 119 | 2.38 / 3.22 | 2.52 / 3.32 | 0.42 / 0.59 | 0.52 / 0.59 | 1.94 / 2.42 |
| Run5 | 95 | 2.19 / 2.75 | 2.61 / 3.16 | 0.45 / 0.54 | 0.57 / 0.61 | 2.09 / 2.40 |

### Time to fall, starts within 3 s before a real fall (tilt > 30 deg; sim horizon 3 s)

| condition | starts | env-starts | sim fell (≤ 3 s) | median sim − real time to fall (s), fallen envs | IQR |
|---|---|---|---|---|---|
| rigid | 30 | 240 | 4 (1.7%) | +0.190 | +0.030 … +0.635 |
| present | 30 | 240 | 38 (15.8%) | -0.080 | -0.620 … +0.985 |

By real time to fall (bins of 0.5 s): sim fall fraction rigid / identified

| real time to fall (s) | starts | rigid | identified |
|---|---|---|---|
| (0.0, 0.5] | 1 | 12.5% | 50.0% |
| (0.5, 1.0] | 4 | 0.0% | 6.2% |
| (1.0, 1.5] | 5 | 5.0% | 20.0% |
| (1.5, 2.0] | 7 | 1.8% | 23.2% |
| (2.0, 2.5] | 7 | 0.0% | 7.1% |
| (2.5, 3.0] | 6 | 0.0% | 14.6% |

## Item 4: paired fall scene (Run 5, 64 paired envs per start; rows rigid, columns present)

| start | t0 (s) | both fell | rigid only | present only | neither | rigid k/64 | present k/64 | exact McNemar p (two-sided) |
|---|---|---|---|---|---|---|---|---|
| -1.50 s | 218.2225 | 0 | 1 | 7 | 56 | 1 | 7 | 0.0703 |
| -1.25 s | 218.4613 | 0 | 0 | 6 | 58 | 0 | 6 | 0.0312 |
| -1.00 s | 218.7225 | 9 | 0 | 34 | 21 | 9 | 43 | 1.16e-10 |

Fall times relative to the real fall (s): median (min … max)

- -1.50 rigid: n 1, median -0.222 (-0.222 … -0.222)
- -1.50 present: n 7, median +0.196 (-0.531 … +0.936)
- -1.25 rigid: none
- -1.25 present: n 6, median +0.094 (-0.325 … +0.223)
- -1.00 rigid: n 9, median +0.251 (+0.181 … +1.038)
- -1.00 present: n 43, median +0.253 (+0.189 … +1.061)
