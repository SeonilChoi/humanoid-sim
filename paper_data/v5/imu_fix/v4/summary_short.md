## Item 3: short-horizon prediction error (Runs 1-5, 2 s grid starts, 8 envs, no torso noise)

RMS over the window (0, h], mean over envs and starts [block-bootstrap 95 % CI]; joint angles = encoder, RMS over 12 joints.

| metric | h (s) | rigid | identified | n starts (rigid / identified) |
|---|---|---|---|---|
| roll_deg | 0.1 | 1.780 [1.647, 1.920] | 1.393 [1.251, 1.548] | 316 / 316 |
| roll_deg | 0.2 | 1.848 [1.696, 1.994] | 1.782 [1.596, 1.993] | 316 / 316 |
| roll_deg | 0.5 | 2.353 [2.208, 2.508] | 2.897 [2.679, 3.138] | 314 / 314 |
| roll_deg | 1.0 | 3.008 [2.856, 3.169] | 4.309 [4.079, 4.544] | 313 / 313 |
| pitch_deg | 0.1 | 1.556 [1.460, 1.652] | 2.345 [2.225, 2.489] | 316 / 316 |
| pitch_deg | 0.2 | 2.033 [1.922, 2.147] | 2.740 [2.585, 2.914] | 316 / 316 |
| pitch_deg | 0.5 | 2.727 [2.617, 2.859] | 3.333 [3.171, 3.523] | 314 / 314 |
| pitch_deg | 1.0 | 3.611 [3.504, 3.723] | 4.343 [4.126, 4.585] | 313 / 313 |
| roll_rate_rad_s | 0.1 | 0.427 [0.409, 0.448] | 0.489 [0.465, 0.515] | 316 / 316 |
| roll_rate_rad_s | 0.2 | 0.383 [0.369, 0.398] | 0.478 [0.451, 0.505] | 316 / 316 |
| roll_rate_rad_s | 0.5 | 0.438 [0.426, 0.449] | 0.528 [0.505, 0.555] | 314 / 314 |
| roll_rate_rad_s | 1.0 | 0.466 [0.457, 0.475] | 0.617 [0.592, 0.641] | 313 / 313 |
| pitch_rate_rad_s | 0.1 | 0.595 [0.564, 0.624] | 0.666 [0.639, 0.694] | 316 / 316 |
| pitch_rate_rad_s | 0.2 | 0.538 [0.511, 0.564] | 0.593 [0.571, 0.619] | 316 / 316 |
| pitch_rate_rad_s | 0.5 | 0.577 [0.557, 0.600] | 0.623 [0.602, 0.645] | 314 / 314 |
| pitch_rate_rad_s | 1.0 | 0.585 [0.573, 0.598] | 0.634 [0.619, 0.651] | 313 / 313 |
| joints_enc_deg | 0.1 | 1.625 [1.569, 1.683] | 1.506 [1.433, 1.584] | 316 / 316 |
| joints_enc_deg | 0.2 | 1.801 [1.757, 1.847] | 1.863 [1.795, 1.935] | 316 / 316 |
| joints_enc_deg | 0.5 | 2.023 [1.967, 2.087] | 2.380 [2.286, 2.483] | 314 / 314 |
| joints_enc_deg | 1.0 | 2.436 [2.382, 2.495] | 2.729 [2.619, 2.862] | 313 / 313 |

Error at time h (RMS over envs, mean over starts) is in `short_horizon.csv` (statistic = err_at_h), per joint type too.

Per run (RMS window, h = 0.5 s), rigid / identified:

| run | n | roll deg | pitch deg | roll rate | pitch rate | joints deg |
|---|---|---|---|---|---|---|
| Run1 | 26 | 1.97 / 1.76 | 3.03 / 2.98 | 0.41 / 0.38 | 0.64 / 0.61 | 1.89 / 1.90 |
| Run2 | 38 | 2.75 / 3.52 | 3.18 / 4.06 | 0.46 / 0.54 | 0.65 / 0.71 | 2.18 / 2.51 |
| Run3 | 36 | 2.75 / 2.63 | 3.21 / 3.83 | 0.45 / 0.42 | 0.65 / 0.68 | 2.01 / 2.23 |
| Run4 | 119 | 2.34 / 3.16 | 2.52 / 3.24 | 0.41 / 0.58 | 0.52 / 0.59 | 1.95 / 2.44 |
| Run5 | 95 | 2.16 / 2.73 | 2.54 / 3.06 | 0.46 / 0.54 | 0.57 / 0.61 | 2.10 / 2.44 |

### Time to fall, starts within 3 s before a real fall (tilt > 30 deg; sim horizon 3 s)

| condition | starts | env-starts | sim fell (≤ 3 s) | median sim − real time to fall (s), fallen envs | IQR |
|---|---|---|---|---|---|
| rigid | 30 | 240 | 8 (3.3%) | +0.220 | +0.200 … +0.450 |
| present | 30 | 240 | 42 (17.5%) | -0.200 | -0.705 … +0.280 |

By real time to fall (bins of 0.5 s): sim fall fraction rigid / identified

| real time to fall (s) | starts | rigid | identified |
|---|---|---|---|
| (0.0, 0.5] | 1 | 25.0% | 37.5% |
| (0.5, 1.0] | 4 | 0.0% | 3.1% |
| (1.0, 1.5] | 5 | 10.0% | 20.0% |
| (1.5, 2.0] | 7 | 3.6% | 26.8% |
| (2.0, 2.5] | 7 | 0.0% | 12.5% |
| (2.5, 3.0] | 6 | 0.0% | 16.7% |
