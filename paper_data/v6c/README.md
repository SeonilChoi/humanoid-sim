# paper_data v6c: real-state starts, C0–C3, as-is vs fixed foot placement (f)

Request of 12-03: re-run every real-state start of v6 / v6b with the start fix (f) of v6b for all four conditions C0–C3, with one
pairing setting for all four, and report as-is and fix side by side. The replays (v6 item 1) are not real-state starts and are
not part of this.

Results: `summary.md` (tables), `checks.md` (pairing and reproduction checks). Numbers as computed, nothing tuned.

## Conditions (rad/(N·m); hip_pitch 0 in all; compliance scale fixed at 1.0)

| | hip_roll | ankle_roll | knee | ankle_pitch |
|---|---|---|---|---|
| C0 (rigid) | 0 | 0 | 0 | 0 |
| C1 | 0.0130 | 0.0057 | 0.0079 | 0.0134 |
| C2 | 0.00951 | 0.00989 | 0.0079 | 0.0134 |
| C3 | 0.00146 | 0.01946 | 0.0079 | 0.0134 |

## Settings used (`scripts/one_v6c.sh`)

- Code: `scripts/paper_state_v6b.py`, a byte copy of `paper_data/v6b/scripts/paper_state_v6b.py` (md5 `55acb389…`). That file is the
  v5 imu_fix `paper_state_v4.py` plus the start fix (`FIX_FEET=1`) and read-only diagnostics (contact sensor). Sim: arti_h1_olaf 52f82f6
  worktree. Policy: walk_10 `agent_480000.pt`.
- **as-is** = the original placement (the lower foot's sole centre 1 mm above the ground). **fix** = (f): the torso is lowered until
  the lowest vertex of both feet's collision hulls is 1 mm above the ground. Each env uses its own written pose. C0–C3 are handled
  the same way.
- **Pairing:**
  - Every run sets `PAIR=1`, `FALL_SCENE_NO_RESET=1` and `cfg.est_z_offset_range=None`.
  - `PAIR=1` acts only in C0: its resets draw the compliance scale like C1–C3 do. In C1–C3 it changes nothing.
  - With the same seed, env k therefore draws the same DR values and torso noise in all four conditions and in both placements.
  - The RNG digests after reset and at the end are identical across C0–C3 for every run (`checks.md`, 26 run groups).
- **Starts:**

| Item | Starts | Envs | Seeds | Horizon | Torso noise | Fall definition |
|---|---|---|---|---|---|---|
| Run 5 | 218.22 / 218.47 / 218.72 s (−1.50 / −1.25 / −1.00 s before the real fall at 219.7214 s) | 64 | 0 | 2.5 s | none | tilt > 30° in the 600 Hz record |
| Run 4 | 298.0814 / 298.5814 / 299.0814 s (real fall 300.0814 s − 1.5 s ± 0.5 s, as v3 / v6) | 8 | 0 | 2.5 s | none | tilt > 30° in the 600 Hz record |
| Table VI pre-fall | Runs 1–5, 0.5–3.0 s before each real fall, every 0.5 s (30 starts) | 8 | 0, 1, 2 | 3 s | none, and tt = (2.0, 2.5, 2.0) N·m as the v1 / v2 state starts and v6b | env termination within 3 s |
| Short horizon | every 2 s of the walk segments of Runs 1–5, plus the pre-fall grid (356 starts) | 8 | 0 | 3 s | none | metrics and block bootstrap of v4 item 3 |

- McNemar: exact two-sided test on the paired env outcomes, for C1–C0, C2–C0, C3–C0, C2–C1 and C3–C1.

## Reproduction checks (`checks.md`, all passed)

- **as-is vs v6 items 2 and 4:** Run 5, Run 4 and short horizon, C0–C3. The 600 Hz pelvis quaternion and the short-horizon traces
  are identical (max |Δ| = 0). So adding the contact sensor does not change the dynamics, and the v6 C2 / C3 numbers stand as as-is.
- **C0 / C1 vs v6b item 2 (rigid / present), both placements:** Run 5 quaternions, Table VI per-env outcomes (all seeds, both noises)
  and short-horizon traces are identical.
  - The already-run v6b (f) results for Run 5 −1.00 s C0 / C1 match these settings exactly, so they are the same numbers.
  - They were still re-run here in the same batch.

## Results (details in `summary.md`)

- **Start impulse:**
  - With the fix, the first-step contact force is 0 N at every start of every condition.
  - The median |1.7 ms pelvis rate − logged gyro| is 0.06–0.09 rad/s. As-is it is 4.1–17.9 rad/s.
  - The two Table VI starts with a residual (v6b: 0.83 and 1.19 rad/s at 095641 91.96 s and 182228 218.62 s) have the same residual in every
    condition. Not investigated.
- **Run 5, fallen envs /64 (C0 / C1 / C2 / C3), as-is → fix:**
  - −1.50 s: 1/5/2/2 → 0/7/5/1
  - −1.25 s: 0/6/6/3 → 1/6/6/5
  - −1.00 s: 8/39/12/38 → 1/15/6/5
- **Run 5 −1.00 s, McNemar p, as-is → fix:**
  - C1–C0: 9.3e-10 → 1.2e-4
  - C2–C0: 0.42 → 0.063
  - C3–C0: 1.5e-8 → 0.125
  - C2–C1: 1.1e-7 → 0.0039
  - C3–C1: 1 → 0.0020
- **Run 4 (/8):** at most 2 falls in any cell. No McNemar p is below 0.5.
- **Table VI pre-fall (720 env-starts per cell; C0 / C1 / C2 / C3):**
  - no noise: as-is 0.1 / 12.2 / 8.1 / 9.2 %, fix 0.3 / 12.4 / 9.3 / 8.5 %
  - tt: as-is 0.7 / 18.5 / 16.9 / 15.3 %, fix 1.4 / 17.8 / 16.4 / 14.7 %
- **Short horizon:**
  - With the fix, the roll RMS goes down in all conditions at every horizon.
  - The pitch RMS goes down in C1 / C2 and goes up in C0 / C3 at h ≤ 0.2 s (+0.14 / +0.27 to +0.30°).
  - Tables and paired CIs are in `summary.md` section 3.
- **Fig. 10:**
  - 600 Hz attitude for Run 5 −1.00 s with the fix, in the v4/paired format: `runs/paired/fix/run5_s-1.00_{C0,C1,C2,C3}.npz`.
    - Key `root_quat_xyzw_600hz` (Isaac Lab x, y, z, w), shape 1501 × 64.
    - Also stored: `dt_600hz` and `start_t`.
  - The as-is versions are in `runs/paired/asis/`.
  - The first 100 ms per physics step are in `…_diag.npz`, keys `first100ms_*`.
- **Other foot with the fix, at starts the log marks double support (median / p90 / max, mm):**

| Starts | C0 | C1 | C2 | C3 |
|---|---|---|---|---|
| Short horizon (319 starts) | 5.5 / 9.6 / 21.1 | 3.0 / 6.0 / 15.1 | 3.5 / 6.3 / 15.3 | 5.2 / 7.6 / 15.7 |
| Table VI (10 starts) | 3.6 / 10.1 / 15.4 | 3.8 / 10.3 / 10.9 | 4.3 / 9.6 / 11.0 | 4.5 / 8.2 / 11.1 |
| Run 5, 2 starts (max) | 13.4 | 9.4 | 10.2 | 12.4 |
| Run 4, 1 start | 18.3 | 14.2 | 14.7 | 15.6 |

## Deviations and notes

- **Table VI** is the v6b re-run with v4 / imu_fix code, PAIR and no reset, and Runs 1–5. It is not the manuscript's v1 / v2 numbers,
  which use Runs 1–3 and older code.
  - The Table VI real-fall times come from the start script's segment fall time (Run 4 300.02 s, Run 5 219.12 s).
  - The Run 5 / Run 4 start rows use the v3 / v6 times (219.7214 s, 300.0814 s). Both are as in the earlier versions.
- **Encoder zero offsets:** C2 / C3 use the "with compliance" zero offsets estimated with the C1 values, as in v6. They were not
  re-estimated.
- **Run4 C0 as-is +0.5 s:**
  - Isaac Kit hung at shutdown after all four outputs were written (07:02). The process was killed at 07:29, so the log says exit 143.
  - Its outputs pass the reproduction check against v6 (identical).
  - `scripts/watchdog_v6c.sh` was then started to kill such hangs automatically. It did not fire again (`runs/watchdog_v6c.out`).
- **Run on the local GPU** next to the v6 replays (3 at a time) and one v5 training, one v6c job at a time. Time: 06:04–08:02.
- **Not committed (size):**
  - `runs/short/*/short_*_rec.npz`, `runs/short/*/*.pkl` and `runs/tab6/*/*_rec.npz` are 737 MB together and stay on the dev PC
    under `paper_data/v6c/runs/`.
  - The per-start tables built from them are committed.
