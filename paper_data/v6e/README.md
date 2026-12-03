# paper_data v6e: encoder zero offsets per condition, and the short-horizon start set

Request of 12-03 (two checks on v6 / v6c). Earlier versions are not modified. Numbers as computed, nothing tuned. Tables: `summary.md`;
checks: `rerun_checks.md`. Sim code: `arti_h1_olaf` 52f82f6 worktree (clean), policy walk_10 `agent_480000.pt`, as v6c.
humanoid_sim commit at the start of this work: `0767ce7`.

## 1. Encoder zero offsets of C2 / C3

### 1.1 How they are estimated and where they enter

**Estimation** (`scripts/real2sim/walk_replay/foot_flat.py`, written 11-22 in arti_h1_olaf 52f82f6, byte copy
`scripts/foot_flat_52f82f6.py`):
- Rows of the three 11-21 hard-floor logs (095329, 095641, 100031) in standing double support (`olaf_walk == 0`, both contacts),
  85 per log, `random_state=0`: 255 samples.
- The sim robot is put kinematically in each logged pose: MTi-3 attitude, and joint angles = encoder − c · τ_logged when a
  compliance c is used.
- The script measures the tilt of each sole relative to the ground (pitch and roll in the torso heading frame). On a flat floor
  both soles are flat in double support, so the mean tilt is read as an ankle zero error.
- The offset of each ankle joint is the joint-angle increment that makes the mean tilt 0:
  - left pitch = −pitchL, right pitch = +pitchR;
  - left roll = −rollL, right roll = +rollR;
  - the left and right joint axes are mirrored.
- Only the four ankle joints get an offset; all other joints are 0.
- **Check of the procedure:** adding the stored offsets as joint increments (`DQ`) brings the four mean tilts to |tilt| ≤ 0.03°
  (`runs/foot_flat/dq_*.log`).

**What the stored sets were estimated with** (reproduced here):
- **"Without compliance" set (C0), 3.23 / 1.97 / 0.52 / 0.79°:** the procedure with c = 0. It reproduces to ≤ 5e-5 rad.
- **"With compliance" set, 2.62 / 2.59 / 2.36 / 1.56°, used for C1, C2 and C3 in v6 / v6b / v6c:** it was estimated with the
  52f82f6 **default** compliance: hip_roll 0.0211, ankle_pitch 0.0164, hip_pitch 0.0063, knee 0.0057, ankle_roll 0.0028 rad/(N·m).
  - It reproduces to ≤ 0.00043 rad. The left / right pitch differ by 0.02°; the cause is not traced.
  - **It was not estimated with the C1 values.** The v6 and v6c READMEs say it was "estimated with the C1 values"; that statement is
    wrong. They are left unchanged here.

**Where the offsets enter.** They enter only the real-state starts: the paper_state scripts of v3–v6c (Run 5 / Run 4 starts,
Table VI pre-fall and short horizon). There, with `true = encoder + ZERO − c·τ`:
1. **Initial joint positions:** the logged encoder angles + ZERO − c·τ_logged.
2. **Encoder model for the whole run:** `u.joint_obs_offset = −ZERO`, so the policy observes `true − ZERO` (+ c·τ). Its targets
   are in the encoder frame and are sent to the joints as `target + ZERO`. This replaces the env's own random per-episode
   joint-offset draw in every env.
3. **Actuator delay line warm-up:** the delay line is pre-filled with the real q_des history of the last 50 control steps, shifted
   by +ZERO (true frame).

**The replays (v6 item 1) do not use ZERO.** `paper_replay_v6.py` never sets `joint_obs_offset`, so every env keeps the env's own
random offset draw (`joint_obs_offset_range_by_type`: ankle pitch ±0.20 rad, ankle roll ±0.06 rad, …). With PAIR the draw is the
same in all four conditions.

### 1.2 Re-estimate (`zero_offsets.csv`, `scripts/zero_offsets_v6e.py`, runs `runs/foot_flat/`)

The procedure above was run with C0 (c = 0), the 52f82f6 default compliance, C1, C2 and C3 (hip_pitch 0 in C1–C3). Same samples
in every run. Scripts:
- `scripts/foot_flat_v6e.py`: the 52f82f6 script plus an npz dump of the per-sample tilts and of the compliance applied. No other
  change.
- `scripts/ff_run.sh`: runs it.

Re-estimated offsets (deg; rad in `zero_offsets.csv` / `summary.md`):

| joint | stored C0 | stored C1–C3 | C0 | 52f82f6 cfg | C1 | C2 | C3 |
|---|---|---|---|---|---|---|---|
| left_ankle_pitch | 3.23 | 2.62 | 3.231 | 2.603 | 2.290 | 2.292 | 2.299 |
| right_ankle_pitch | 1.97 | 2.59 | 1.968 | 2.565 | 2.093 | 2.097 | 2.105 |
| left_ankle_roll | 0.52 | 2.36 | 0.522 | 2.358 | 1.798 | 1.669 | 1.366 |
| right_ankle_roll | 0.79 | 1.56 | 0.793 | 1.555 | 1.219 | 1.046 | 0.649 |

- **Largest |re-estimate − stored| (rad):**
  - C0: 0.00005
  - C1: 0.0098 (left ankle roll)
  - C2: 0.0121
  - C3: 0.0173
- **Between conditions:**
  - C2 − C1: −0.0023 / −0.0030 rad (left / right ankle roll)
  - C3 − C1: −0.0075 / −0.0099 rad
  - the ankle pitch differs by ≤ 0.0002 rad
- The sampling SE of each mean tilt is 0.05–0.06°.
- **Every condition with compliance differs by more than 0.002 rad**, so the re-runs were made.

### 1.3 Re-runs

Code changes:
- `scripts/paper_state_v6e.py` = v6c's `paper_state_v6b.py` plus two lines: `ZERO_DEG` (JSON, deg) replaces the hard-coded set, and
  the set used is printed.
- `scripts/one_v6e.sh` is v6c's `one_v6c.sh` with the condition's own set. Everything else is unchanged: fix placement (f),
  `PAIR=1`, no reset, est_z off, the same seeds, horizons and fall definitions.
- Jobs: `scripts/jobs_v6e.txt` (29). Runners: `run_all_v6e.sh` and `watchdog_v6e.sh` (the watchdog did not fire). Time: 19:33–19:45.

What was run:
- **Run 5 starts −1.50 / −1.25 / −1.00 s:** 64 envs, seed 0, no noise, horizon 2.5 s; fall = tilt > 30° in the 600 Hz record.
  C1, C2 and C3 with their own sets.
- **Table VI pre-fall starts:** none and tt, seeds 0–2, C1, C2 and C3 with their own sets.
  - **Deviation:** the request names Runs 1–3. The jobs were run with all of Runs 1–5, as in v6c, so that env k draws exactly the
    same random numbers as in v6c; with a different start list the batch layout and the draws would change.
  - The tables give Runs 1–3 (the request) and Runs 1–5.
- **C1 was also re-run (beyond the request):**
  - Its stored set is not its own either (§ 1.1).
  - Without the re-run, C2 / C3 with their own offsets would be compared with a C1 that has the wrong ones.
  - The tables give McNemar against C1 stored and against C1 own.
- **C0 was not re-run:** its re-estimate equals the stored set, so the v6c C0 runs are its own-offset runs.
- **Not re-run:**
  - the v6 item 1 replays: they do not use the offsets (§ 1.1); re-running them would give the same result, since nothing in their
    code path changes;
  - the Run 4 starts, the short-horizon starts and all as-is runs: not requested. They also used the stored set for C1–C3.

Checks (`rerun_checks.md`):
- With the stored set, `paper_state_v6e.py` reproduces v6c exactly:
  - Run 5 −1.00 s C2: max |Δq| = 0 over 1501 × 64;
  - Table VI C2 none seed 0: identical per-env outcomes.
- The RNG digests after reset and at the end of every own-offset run are identical to the v6c run of the same condition, so the
  pairing holds.

Results (`summary.md`, `rerun_falls.csv`, per env `rerun_per_env_run5.csv`, `rerun_per_env_tab6.csv`). Falls / n, stored → own:

| item | C0 | C1 | C2 | C3 |
|---|---|---|---|---|
| Run 5 −1.50 s (/64) | 0 | 7 → 7 | 5 → 4 | 1 → 2 |
| Run 5 −1.25 s (/64) | 1 | 6 → 5 | 6 → 5 | 5 → 4 |
| Run 5 −1.00 s (/64) | 1 | 15 → 14 | 6 → 6 | 5 → 8 |
| Table VI Runs 1–3, none (/432) | 1 | 48 → 37 | 41 → 30 | 43 → 32 |
| Table VI Runs 1–3, tt (/432) | 2 | 75 → 69 | 69 → 67 | 59 → 58 |
| Table VI Runs 1–5, none (/720) | 2 | 89 → 73 | 67 → 59 | 61 → 53 |
| Table VI Runs 1–5, tt (/720) | 10 | 128 → 118 | 118 → 110 | 106 → 100 |

- **Run 5 −1.00 s, McNemar p (own offsets):**
  - C1–C0: 2.4e-4
  - C2–C0: 0.063
  - C3–C0: 0.016 (stored: 0.125)
  - C2–C1 own: 0.0078
  - C3–C1 own: 0.15 (stored C3 vs stored C1: 0.0020)
- **Own vs stored within a condition (paired):**
  - Table VI Runs 1–3, none: C1 1/12 (p 0.0034), C2 2/13 (p 0.0074), C3 5/16 (p 0.027).
  - Table VI Runs 1–5, none: C1 4/20 (p 0.0015).
  - All other cells: p ≥ 0.12.
  - Here "a/b" = envs that fell only with own / only with stored offsets.
- The Wilson intervals count env-starts as independent, but the 8 envs of one start share the start state, so the intervals are
  nominal.
- Fall times relative to the real fall, and the per-real-fall counts, are in `summary.md`.

## 2. Short-horizon starts

The answers are in `short_horizon_composition.md` (also in `summary.md`) and `short_horizon_starts.csv` (one row per start). They
come from `scripts/make_short_v6e.py`, which:
- reads the v6c trajectories;
- reruns v6c's section-3 code unchanged;
- first reproduces v6c's `short_horizon.csv`: 512 / 512 rows, max |Δ| 5e-5, the CSV's `%.5g` rounding.

**Composition.** The 356 starts are the same in all eight v6c short runs:

| run | 2 s grid: steady | 2 s grid: late | pre-fall grid | total |
|---|---|---|---|---|
| Run 1 | 24 | 2 | 8 | 34 |
| Run 2 | 36 | 2 | 8 | 46 |
| Run 3 | 36 | 1 | 8 | 45 |
| Run 4 | 117 | 2 | 8 | 127 |
| Run 5 | 94 | 2 | 8 | 104 |
| all | 307 | 9 | 40 | 356 |

- **2 s grid:** every 2 s of each walk segment from 2 s on. A start is "late" if a real fall follows within 4 s; it is still a 2 s
  grid start.
- **Pre-fall grid:** every 0.5 s in the 4 s before each real fall (0.5 … 4.0 s).

**Why the table has 313–316 starts:**
1. **The pre-fall grid (40 starts) is excluded at every h.** The v6c code skips any start whose kind is not steady or late. It is
   used only for the time-to-fall table. So n = 316 is the whole 2 s grid.
2. **A start enters horizon h only if its window ends inside the walk segment** (`row + h / 0.02 ≤ seg_end_row`):
   - h = 0.5 s drops Run 3 63.58 s and Run 5 174.22 s (segment ends 0.38 / 0.36 s later): 314;
   - h = 1.0 s also drops Run 2 92.32 s (late, segment ends 0.78 s later): 313.
3. The log's `SUMMARY` lines ("steady 308, pre-fall 38") use another grouping: whether the real robot fell within the 3 s horizon.
   They are not the table's n.

**2 s grid only, fix placement** (`short_horizon_grid_only.csv`):
- Since the table already excludes the pre-fall grid, the 2 s grid table **is the current v6c table**.
- Recomputed with the same random stream, it is identical: 256 / 256 fix rows, max |Δ| 0.
- **Also given:** the 2 s grid without the 9 late starts ("steady only", 307 / 305 starts; fresh bootstrap stream, seed 0). It is
  in the same CSV and in `summary.md`.

## Deviations and notes

- **Table VI run set:** all of Runs 1–5 were run, and Runs 1–3 are reported as a subset (§ 1.3), to keep the random draws paired
  with v6c.
- **Extra condition:** C1 was re-run with its own offsets (§ 1.3).
- **foot_flat npz:** the first pass saved `u.compl_base` (the env default) as the "compliance used", not the `COMPL_SET` override
  that the tilts were computed with.
  - The field was changed to the compliance actually applied, and all five runs were redone.
  - The tilts are identical (checked for C2).
- **Short horizon** still uses the stored offsets for C1–C3 (not requested to re-run).
- **The v5 training ran on the same GPU** (rigid s1, restarted 19:27). It does not change the results: the re-runs reproduce
  bit-identically.
- **Not committed (size):** `runs/tab6/*/*_rec.npz` (93 MB). They stay on the dev PC under `paper_data/v6e/runs/`.
