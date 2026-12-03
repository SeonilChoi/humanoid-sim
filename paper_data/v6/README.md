# paper_data v6: does the sim result depend on where the roll compliance is placed? (C0–C3)

Started 2026-12-02 23:25 KST. v1–v5 were not modified. Results: **`summary.md`** (all tables, written by
`scripts/make_tables_v6.py`); this README gives the provenance, settings and deviations. Every number comes from the runs in
`runs/` and the scripts in `scripts/`; nothing was tuned.

## Conditions (rad/(N·m), both legs, fixed: scale range (1, 1))

| id | hip_roll | ankle_roll | knee | ankle_pitch | hip_pitch | origin |
|---|---|---|---|---|---|---|
| C0 rigid | 0 | 0 | 0 | 0 | 0 | baseline |
| C1 present | 0.0130 | 0.0057 | 0.0079 | 0.0134 | 0 | main walking fit (v2–v5 "present") |
| C2 prior | 0.00951 | 0.00989 | 0.0079 | 0.0134 | 0 | walking fit with the mean static hip-roll value 1.46 mrad/(N·m) as a prior (sd 0.5) |
| C3 static-fixed | 0.00146 | 0.01946 | 0.0079 | 0.0134 | 0 | hip roll fixed to the mean static value of both legs, ankle roll refitted |

Values from the request (static tests: right 1.18, left 1.74 mrad/(N·m), mean 1.46). hip_yaw is 0 in every condition.

**Values changed once during the work.** The first version of the request had C2 = (hip_roll 0.00942, ankle_roll 0.00999) and
C3 = (0.00118, 0.01979) (right-leg static value only). The C2 / C3 pre-fall, Run 4 and short-horizon runs made with those values
(23:22–23:32) were discarded and re-run with the values above; no replay had been run for C2 / C3. C0 / C1 runs were not
affected (same values in both versions) and were kept. Every C2 / C3 result in this folder uses the values in the table
(asserted from the saved cfg in `make_tables_v6.py` for the replays; logged in each run's log for the state starts). The compliance model is the built-in quasi-static series spring of the env (v4 README item 0.3).

## Provenance

| Item | Value |
|---|---|
| Simulation code | `arti_h1_olaf` commit `52f82f6d2325b604eaa1cd99cb6a2bebf0f79994` (worktree `/opt/isaac/projects/arti_h1_olaf_52f82f6`, clean), the sim of v1–v5 paper results; every script asserts the import path |
| humanoid_sim commit when run | `302fade` (contains the IMU delay-line fix of the state-start scripts, `paper_data/v5/imu_fix/`); v6 is added by the commit carrying this README |
| IMU delay-line fix | `scripts/paper_state_v6.py` is a byte copy of `paper_data/v5/imu_fix/v4/scripts/paper_state_v4.py` (md5 `6ab1cc4e…`): after the real state is written, the MTi-3 orientation / gyro buffers and `accel_buf` are filled with the start-row values |
| Quaternion order | Isaac Lab 3.x x, y, z, w everywhere; tilts computed from components 0, 1; the raw arrays use the key `quat_xyzw` |
| Policy | walk_10 `logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt` (md5 `335c11d1…`), as v2. The robot file `agent_olaf_walk_smooth_480000.onnx` (md5 `08303941…`) is its export: ONNX = clip(checkpoint, −1, 1) to 7.5e-7 on real observations (v3 README); the env clamps actions to ±1, so it is the same function |
| Real logs | Runs 1–3 `data/real_logs/arti_h1_olaf_run_20261121_{095329,095641,100031}.csv`, Run 4 / Run 5 `…_20261201_{180211,182228}.csv` |
| Stack | Isaac Sim 6.2.0.0, Isaac Lab 3.0.0, PhysX GPU (TGS), physics 600 Hz, policy 50 Hz |
| Common settings | start DR level, pushes off, `cfg.est_z_offset_range=None`, episode 200 s (v2 / v4 settings); torso noise "_tt" = (1.5, 2.0, 1.0) N·m, bands 3–12 / 3–12 / 0.5–5 Hz, per-episode scale U(0.5, 1.75); "none" = std 0 |
| Run scripts | `scripts/one_v6.sh <kind> <cond> …` (one job), `scripts/jobs_v6.txt` (all 52 jobs), `scripts/run_all_v6.sh` (2 jobs at a time, then the tables) |

## Pairing across C0–C3

Same seed, env count, starts and replayed commands in all conditions, and the same random stream:

- **C0 draws like C1–C3.** With compliance on, the env draws one per-env compliance scale at every reset (v4 README 0.5); with
  compliance off it does not, which shifts every later draw. C0 runs with `PAIR=1`: during `_reset_idx` the env pretends
  compliance is on and draws the scale (0 × U = 0); everywhere else the rigid code path is unchanged (as v4 item 4 `rigid_paired`).
- **Replays: no reset inside a segment.** In v2 a fallen env was reset at once, which draws random numbers and shifts the
  stream of all envs after the first fall, so conditions with different falls lose the pairing. In v6 (`paper_replay_v6.py`)
  a fallen env keeps lying until the next segment's reset. The fall is the first termination and the steps after it are
  masked, as in v2, so the fall rate definition is unchanged. The per-step draws (IMU, observation, torso noise) are for all
  envs every step, so with this the whole stream is independent of the falls.
- **Checked, not assumed:** the replays record torch CPU + CUDA RNG digests before / after every segment reset and at every
  segment end, and the per-env episode draws `tt_scale` and `temp_amb`; `make_tables_v6.py` reports whether they are identical
  across C0–C3 for every seed / noise setting. The state starts save the RNG digests after reset and at the end (`*_rng.npz`).
  Smoke test before the runs (Run 3, seed 0, _tt, C0 vs C1): all digests and per-env draws identical.
- Physics differs between conditions (that is the point), so env k's trajectory differs; only the random inputs are shared.

## 1. Replays (`replay_grid.csv`, `replay_paired.csv`)

`scripts/paper_replay_v6.py` = the v1 / v2 replay script + the pairing changes above + raw-array output. Recorded commands of
every walk segment of Runs 1–5 (from the stand → walk switch), 32 envs per segment, segments one after another in one process
(Runs 1–3 first, then Run 4, Run 5), seeds 0, 1, 2. Fall = env termination (trunk point < 0.2 m or tilt > 0.8 rad), as v2.

**Deviation: replay count.** The request asks for Runs 1–5 and 128 replays per seed (384 per cell). 128 per seed is the v2 set
(Runs 1–3 = 4 walk segments × 32 envs); Runs 1–5 have 7 walk segments (Run 1: 1, Run 2: 1, Run 3: 2, Run 4: 1, Run 5: 2), so
32 envs per segment gives 224 per seed, **672 per cell**. Both are reported: "Runs1-5" (672) and "Runs1-3" (384, the v2 set;
because Runs 1–3 come first in the process, these replays are exactly what a Runs-1–3-only run gives).

**Fix during the work: the 200 s time-out is not a fall.** The v1 / v2 replay script ends an env's alive mask on
`term | trunc`. Runs 1–3 segments are ≤ 77 s, so v1 / v2 never hit the 200 s episode time-out, but the Run 4 segment is
239.4 s: in the first replays (C0 / C1 / C2 none s0, 12-03 00:30–01:42) every env that survived to 200 s was counted as a
fall at 199.96 s (Run 4 32/32 in every condition). `paper_replay_v6.py` now uses `alive &= ~term` (termination =
`_get_dones` "died": trunk point < 0.2 m or tilt > 0.8 rad; the time-out flag is separate). Physics and the random stream
are unchanged (the reset after a time-out was already a no-op), so the fix only changes the alive mask. All replay outputs
made before the fix (3 finished, 3 stopped while running) were set aside, and every replay was run again with the fixed script.

**Walk segments (from the stand → walk switch to the last walk row; length = rows × 0.02 s, the replay length):**

| run | log | segment | start (s) | end (s) | length (s) | > 200 s | real fall (tilt > 30°) |
|---|---|---|---|---|---|---|---|
| 1 | 20261121_095329 | 1 | 9.3831 | 63.0017 | 53.64 | no | 62.98 |
| 2 | 20261121_095641 | 1 | 16.3231 | 93.1017 | 76.80 | no | 92.54 |
| 3 | 20261121_100031 | 1 | 1.5831 | 63.9617 | 62.40 | no | — (switched to stand) |
| 3 | 20261121_100031 | 2 | 70.1231 | 84.1817 | 14.08 | no | 84.16 |
| 4 | 20261201_180211 | 1 | 61.1428 | 300.5214 | **239.40** | **yes** | 300.08 (238.9 s into the segment) |
| 5 | 20261201_182228 | 1 | 8.2228 | 174.5814 | 166.38 | no | — (switched to stand) |
| 5 | 20261201_182228 | 2 | 192.2027 | 219.7613 | 27.58 | no | 219.72 |

Run 5: the real fall at 219.7214 s is in the second walk segment (192.2027–219.7613 s, 27.58 s; the robot stood from
174.60 to 192.20 s). Neither Run 5 segment reaches 200 s; only the Run 4 segment does. With the old mask, Run 4 replays
ended at 200 s, 38.9 s before the real fall.

**Earlier replays checked (no recount needed).** The replays used in the manuscript replay only Runs 1–3: v1 / v2 replay
(`paper_data/runs`, `v2/runs`, 27 + 27 json), v4 noise grid (`v4/runs`, 36 json; `grid_one.sh` passes the three 11-21 logs).
Every segment in these files is one of the four Runs 1–3 segments (≤ 76.8 s), and no recorded fall time is ≥ 199.9 s. The v5
imu_fix re-run has no replays (state starts only; its README). The v5 policy evaluation (`v5/scripts/eval_replay_v5.py`)
replays Runs 1–5 but sets `episode_length_s = max(300, …)`, so the Run 4 segment (239.4 s) is below its time-out. Not checked
by a run: the per-env fall times beyond the first 10 per segment are not stored in the v1 / v2 json, but every segment is
shorter than 200 s, so the time-out cannot occur.

Torso roll / pitch rate std: true body x / y angular velocity, all surviving walking steps pooled per seed (cut 0.5 s before a
fall, as v2), mean over seeds. Paired 2 × 2 tables C1 vs C2 and C1 vs C3 (requested, _tt), plus the "none" cells and Cx vs C0;
exact McNemar.

## 2. Pre-fall starts (`prefall_paired.csv`)

`scripts/paper_state_v6.py` (imu_fix version of v4 `paper_state_v4.py`), seed 0, no torso noise, horizon 2.5 s,
`FALL_SCENE_NO_RESET=1`, fall = pelvis tilt > 30° in the 600 Hz record (v3 / v3c / v4 definition).

- Run 5: starts at the log rows nearest 218.22 / 218.47 / 218.72 s (−1.50 / −1.25 / −1.00 s before the real fall at 219.7214 s),
  64 envs (as v3c / v4 item 4).
- Run 4: starts 298.0814 / 298.5814 / 299.0814 s (real fall 300.0814 s − 1.5 s ± 0.5 s, the v3 starts), 8 envs (as v3).
- Reported: fall counts, exact McNemar p for C1 vs C2, C1 vs C3 and each vs C0, fall times relative to the real fall.
- Note: the state starts correct the joint encoder zero errors with offsets estimated earlier (`foot_flat.py`, v1 script, unchanged):
  one set with the compliance model and one without (`paper_state_v6.py` `ZERO`). C1–C3 all use the "with compliance" set,
  which was estimated with the C1 values; it was not re-estimated for C2 / C3.

**Caution (found 12-03, `paper_data/v6b/`):** the state-start code places the feet's collision meshes 0.4–10 mm below the
ground, and the first physics step gives a torso-rate impulse (Run 5 −1.00 s: about 11 rad/s roll present, 17 rigid). The
size of the impulse differs between conditions, because the compliance correction changes the foot pose. Items 2 and 4
here use that start code unchanged. See the v6b README for the cause and the fix.

## 3. ident_check (`ident_check/C2`, `ident_check/C3`; format `ident_check/FORMAT.md`)

The seed-0, no-noise replays of item 1 save envs 0–3 of Runs 1–3 (4 segments) at 50 Hz: q_e, q_link, reported torque, torso
quaternion (x, y, z, w), body gyro, gait phase, contact, alive. C2 and C3 as requested; C0 and C1 are saved the same way for
reference. **Deviation:** the request's "4 envs per segment" is met by saving 4 envs of a 32-env replay (as v4 `ident_check`),
not by a 4-env run.

## 4. Short horizon (`short_horizon.csv`, `short_horizon_diff.csv`, `short_horizon_per_start.csv`)

As v4 item 3 (imu_fix version): starts every 2 s of each walk segment of Runs 1–5 (+ the 0.5 s pre-fall grid, used only for the
time-to-fall table), 8 envs, seed 0, horizon 3 s, no torso noise, C0–C3. RMS error of torso roll / pitch angle and rate and of
the encoder angles at h = 0.1, 0.2, 0.5, 1.0 s; block bootstrap over starts (blocks of 5 consecutive starts within a segment,
2000 resamples). `scripts/make_short_v6.py` = v4 `make_short_v4.py` for four conditions, plus paired differences (C2 − C1,
C3 − C1, Cx − C0) bootstrapped with the same block resampling. C0 runs with `PAIR=1` here too (v4's rigid short-horizon run did
not), so the four conditions share the random stream.

## Results (12-03 12:23; full tables in `summary.md`)

**Replays: falls / 672 per cell** (Runs 1–5, 7 segments × 32 envs × 3 seeds; Wilson 95 % CI in `summary.md`):

| torso noise | C0 | C1 | C2 | C3 |
|---|---|---|---|---|
| none | 0 (0.0 %) | 58 (8.6 %) | 37 (5.5 %) | 36 (5.4 %) |
| tt | 32 (4.8 %) | 318 (47.3 %) | 267 (39.7 %) | 207 (30.8 %) |
| none, Runs 1–3 only (/384) | 0 | 9 (2.3 %) | 1 (0.3 %) | 4 (1.0 %) |
| tt, Runs 1–3 only (/384) | 3 (0.8 %) | 143 (37.2 %) | 109 (28.4 %) | 75 (19.5 %) |

- Exact McNemar p, Runs 1–5:
  - tt: C1 vs C2 2.8e-5, C1 vs C3 5.9e-18.
  - none: C1 vs C2 0.0038, C1 vs C3 0.0072.
  - Every Cx vs C0: p ≤ 3e-11.
- Run 4 (239.4 s segment) carries most of the no-noise falls: C1 41 / 96, C2 34 / 96, C3 30 / 96, C0 0 / 96.
- Pairing: the RNG digests are identical across C0–C3 for every seed and noise setting, before and after every segment reset and at
  every segment end. The per-env `tt_scale` and `temp_amb` are identical too.
- Consistency with the set-aside first replays (C0 / C1 none s0, made before the time-out fix): every segment count is identical
  except Run 4 (32 → 0 for C0, 32 → 16 for C1). This is what the alive-mask fix should change and nothing else.

**Items 2 and 4 with the start fix:** the as-is numbers above are reproduced bit for bit and re-run with the v6b fix (f) for C0–C3
in `paper_data/v6c/`, together with the Table VI pre-fall starts. Use v6c for the real-state starts.

## Runtime note

Run on the local GPU next to the v5 training: 12-02 23:25–12-03 00:12 two trainings and 2 v6 jobs at a time; from 00:12 one training
(on request) and 3 v6 jobs at a time (`scripts/pool_v6.sh`). The replays were restarted at 01:56 after the time-out fix.

## Files not committed (kept on the dev PC under `paper_data/v6/runs/`)

- `runs/short/short_C*_rec.npz` and `short_C*.pkl` (about 250 MB): the per-start tables built from them are committed.
- `runs/prefall/*.npz` and `runs/run4/*.npz` (except `*_rng.npz`): byte-for-byte the same arrays as `paper_data/v6c/runs/paired/asis/run5_*`
  and `v6c/runs/run4/asis/run4_*` (checked 12-03, all keys equal). Use the v6c copies.
