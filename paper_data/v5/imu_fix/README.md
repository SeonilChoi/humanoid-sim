# imu_fix: every real-state-start result of v1–v4 re-run with the IMU delay lines filled at the start

Generated 2026-12-02 (runs 17:55–18:44 KST, renders 18:37–18:50 KST). v1–v4 were not modified; this folder mirrors their layout
(`v1/`, `v2/`, `v3/`, `v3c/`, `v4/`). Before / after tables: **`compare.md`** (`compare_imu_fix.py`; per-env rows in
`compare_*.csv`).

## What was wrong

The real-state start scripts (v1 `paper_state_start.py`; v2 `paper_fall_scene.py`; v3 / v3c `paper_fall_scene_v3.py`; v4
`paper_state_v4.py`) reset the env (robot in the stance), then write the real state from the log row. The IMU delay lines
were not touched, so they still held the stance samples:

- MTi-3 model orientation buffer (latency 20 ms = 1 control step) and gyro buffer (1 step + 0 / 1 random step),
- the env's accelerometer buffer `accel_buf` (1 step).

The estimator restarts at the start and initialises its attitude from the delayed IMU attitude (`_estimate`: the IMU attitude
is "only used to start the filter"), so in the original runs it started from the stance attitude (upright, the reset
heading) instead of the real one, with stance gyro / accelerometer samples in the first 20–40 ms.

Not affected: all replays (`paper_replay.py`, `paper_replay_v4.py`: v1 / v2 B, E, the v2 sweeps, the v4 grid and ident
arrays). They start from the env reset itself and write no state afterwards, so the delay lines are consistent with the
state (checked: no `write_*_to_sim` call in the replay scripts).

## Fix

`*/scripts/paper_*.py` = the original scripts plus 4 lines after the real state is written (diff = these lines and the
docstring note):

```python
_im = u.mti3_imu; _im.orientation_buffer[:] = quat[:, None]; _im.angular_velocity_buffer[:] = vel[:, None, 3:]
u.accel_buf[:] = pad(rep([[r.imu_ax, r.imu_ay, r.imu_az] for r in rows]))[:, None]
```

i.e. the start-row IMU quaternion, the start-row angular rate (world frame) and the start-row logged specific force. No
random number is drawn, so env k before and after has the same DR draws: per-env outcomes are directly comparable.
Everything else (code 52f82f6, policy walk_10, seeds, env counts, starts, horizons, criteria) is as in the original runs; the
run / table / render scripts are copies with the output paths changed.

## Re-run scope

| version | what | runs |
|---|---|---|
| v1 | C: pre-fall state starts, 5 conditions × 3 seeds (incl. the manuscript's 33 % condition `orig1122_compl`) | 15 |
| v2 | C: state starts, 4 conditions × 3 seeds; D: Run 2 fall scene (095641, 90.96 s), rigid / present | 12 + 2 |
| v3 | Run 5 / Run 4 starts, 3 starts × 4 conditions × 2 runs | 24 |
| v3c | Run 5, −1.50 / −1.25 / −1.00 s, rigid / present, 64 envs | 6 |
| v4 | item 4 paired (present / rigid / rigid_paired × 3 starts), item 3 short horizon (rigid / identified) | 9 + 2 |

One v3 run (Run 4 p0.5 present_tt) crashed in Kit start-up (X display / telemetry, exit 139, before the simulation) and was
re-run unchanged. The v2 state starts were first not executed (a variable named `PS1` was overwritten by the venv
activation) and were run after the fix of the run script.

Renders: `render_fix.sh` with the original render scripts and selection rules (v3: Run 5 main, env 0; v3c: envs from
`v3c/render_select.json`; v2 D: present = the env that falls first, rigid = the same index).

## Results (full tables in `compare.md`)

- v1 C, manuscript condition `orig1122_compl` (c × U(0.7, 1.3), noise (2.0, 2.5, 2.0)): 173/528 = 32.8 % → 151/528 = 28.6 %.
  Other v1 / v2 C conditions change by −2.4 … +0.2 points; 4–150 of 528 envs flip per condition, in both directions.
- v2 D (Run 2, 8 envs): rigid 0/8 → 0/8; present 2/8 (envs 0, 5 at 1.80 / 2.52 s) → 1/8 (env 5 at 1.86 s). Env 0, the
  env of the v2 renders, no longer falls; by the v2 rule the re-render shows env 5 (`v2/render/`).
- v3: 5 of 192 envs change, all in Run 5 (no Run 4 env changes).
- v3c: the rendered env 0 keeps its outcome (present falls at −1.50 / −1.00 s, rigid does not); counts −1.50 s rigid 2 → 1,
  present 7 → 5; −1.00 s rigid 8 → 7, present 43 → 39.
- v4 paired McNemar: −1.50 s p 0.070 → 0.125; −1.25 s 0.031 → 0.031; −1.00 s 1.2e-10 → 9.3e-10.
- v4 short horizon: all window errors change by ≤ 0.074 (deg, rad/s); every original value lies inside the re-run 95 % CI.
