# paper_data v5: walking policy trained with the identified series compliance (P_comp) vs an equally trained rigid policy (P_rigid)

**Status (2026-12-02, draft written before any training run finished): training in progress; no results yet.** The
evaluation rules below (test simulators, seeds, metrics, hardware-seed rule) were fixed on 2026-12-02 before the first
checkpoint existed. Simulation results are a precondition for the hardware test, not evidence that the sim-to-real gap is
reduced.

## 0. Before starting

### 0.1 Quaternion order (v2 `replay_raw`, v4 `ident_check`)

- The torso quaternion saved under the key `quat_wxyz` in `paper_data/v2/replay_raw/*.npz` and `paper_data/v4/ident_check/*/*.npz`
  is the Isaac Lab 3.x quaternion, **x, y, z, w** (checked: components 0 and 1 are the small ones, mean |.| 0.015 / 0.020 vs
  0.69 / 0.59 for components 2 / 3 in A0 Run 1). The data are right, the key name is wrong.
- Consequence in v4: `make_ident_v4.py` read it as w, x, y, z, so the **A1 and B1 IMU noise was added to the wrong angles**;
  A1 / B1 in v4 are wrong. A0, A2, A3, A5, B0, B2 contain the correct (x, y, z, w) values under the wrong key name.
  v4 was not modified; corrected A1 / B1 (same recipe and noise realisation, key `quat_xyzw`) are in `v4_fix/ident_check/`
  (`scripts/fix_v4_ident.py`; check: rebuilt roll / pitch minus original = the noise to 9e-16 rad, yaw unchanged).
- Not affected: every fall criterion and tilt in v3 / v3c / v4 (`make_tables_v3.py`, `make_tables_v3c.py`, `make_paired_v4.py`
  read `root_quat_xyzw` as x, y, z, w; `paper_state_v4.py` uses Isaac Lab's `matrix_from_quat`), the v1 / v2 env terminations
  (inside the env), the grid and short-horizon tables. Any analysis outside these scripts that read `quat_wxyz` as w-first is affected.
- v5 scripts: the 600 Hz tilt (`eval_prefall_v5.py`) reads `root_link_quat_w` as x, y, z, w (tilt from components 0 and 1);
  replays use the env termination. Nothing in v5 stores a quaternion under a w-first name.

### 0.2 IMU delay lines in the real-state starts (affects v1 C, v2 C / D, v3, v3c, v4 items 3 / 4) — re-run in `imu_fix/`

- In every real-state start script (v1 `paper_state_start.py`, v2 `paper_fall_scene.py`, v3 / v3c `paper_fall_scene_v3.py`,
  v4 `paper_state_v4.py`) the IMU delay lines still held the samples of the env reset (the stance) when the real state was
  written: the MTi-3 model's orientation and gyro buffers (latency 1 control step, gyro 0–1 more) and the env's accelerometer
  buffer `accel_buf`. So the first delayed IMU sample(s) after the start were the stance values. This matters because the
  estimator restarts at the start and initialises its attitude from that delayed IMU attitude (`_estimate`: R_imu "only used to
  start the filter"), so it started from the stance attitude instead of the real one. Replays (`paper_replay*.py`) start from
  the env reset itself (no state written afterwards) and are not affected.
- Fix (`imu_fix/*/scripts/`, 3 added lines, nothing else changed): after the real state is written, the orientation buffer is
  filled with the start-row IMU quaternion, the gyro buffer with the start-row angular rate (world frame), `accel_buf` with the
  start-row logged specific force `imu_ax..az`. v5 `eval_prefall_v5.py` has the same fill.
- Found because T4 (40 ms) has two stale samples: walk_10 at two pre-fall starts, T4 without the fill 8/8 falls within 1.5 s,
  with the orientation / gyro fill 4/8 (T2 5/8).
- Before / after comparison of every affected result: `imu_fix/README.md`.

### 0.3 Code, config and the differences from walk_10

| Item | Value |
|---|---|
| Code | humanoid_sim commit `6b9cb38` (training: env + `train_v5.sh`); not arti_h1_olaf 52f82f6 (the v1–v4 sim) — chosen so the observation path matches the robot (b_g,z frozen) |
| Start | walk_09 `logs/skrl/olaf_walk/2026-11-18_09-03-50_ppo_torch/checkpoints/agent_1944000.pt` (md5 `c0af6528…`), as walk_10 |
| Recipe (both) | 480 000 steps, 4096 envs, agent cfg identical to walk_10's `params/agent.yaml` (only directory / name / timesteps differ); `curriculum_step_offset` 2.4M, `w_leg_action_rate` 15, `w_leg_action_acc` 3, `walk_zero_command_fraction` 0.1, `episode_length_s` 20 |
| Training seeds | 1, 2, 3 per policy (local: comp 1, rigid 1, comp 3; server: rigid 2, comp 2, rigid 3; all at 4096 envs) |
| P_comp joint model | `joint_series_compliance` hip_roll 0.0130, ankle_pitch 0.0134, knee 0.0079, ankle_roll 0.0057, hip_pitch 0 rad/(N m), `joint_series_compliance_per_joint_scale=True`, scale U(0.6, 1.4) per joint (12 independent draws) and episode |
| P_rigid joint model | same dict and per-joint flag, scale range (0, 0) → c = 0 (rigid), with the same random draws as P_comp |

Differences of the v5 training config from walk_10's `params/env.yaml` (both policies; walk_10 was trained on 11-20 in
arti_h1_olaf, before the 11-21/22 real2sim additions):

| key | walk_10 | v5 (both policies) |
|---|---|---|
| actuator_delay_ms | 3–4 ms | 18–19 ms |
| actuator_delay_extra_ms hip_roll / ankle_pitch | 25 / 12 | 10 / 8 |
| dr_start_kp | (1.05, 1.2) | (0.8, 0.95) |
| events.actuator_gains stiffness DR | (0.85, 1.3) | (0.7, 1.2) |
| torso torque noise | none | (1.5, 2.0, 1.0) N m, bands 3–12 / 3–12 / 0.5–5 Hz, scale U(0.5, 1.75) |
| est_z offset / drift DR | none | (−0.12, 0.01) m / (−0.002, 0.0005) m/s |
| ekf_freeze_gyro_bias_z | (absent = free) | True |
| w_yaw_drift, w_ang_vel_hf | (absent) | 0, 0 (new rewards off) |
| series compliance | (absent) | see above (the only difference between the two policies) |
| package / asset paths | arti_h1_olaf | humanoid_sim (reference npz identical, md5 `0c7fa9b2…`) |

New env option (commit `6b9cb38`): `joint_series_compliance_per_joint_scale` (default False = previous behaviour).

## 1. Training — not yet finished

Launchers: `scripts/train_v5.sh <rigid|comp> <seed>`, `scripts/local_v5.sh` (local: comp 1 from 12-02 17:07 and rigid 1 in
parallel, then comp 3; rigid 1 was first started at 17:17, stopped at ~27k steps at 18:36 to free GPU memory for the imu_fix
renders and restarted from scratch at 18:44 — the stopped run is kept in `logs/skrl/olaf_walk_v5_discarded/`, not used). On 12-03 00:10 the restarted rigid 1 (~120k steps) was stopped too, on request (local training one run at a time, to free the GPU for v6) and moved to the same folder; `scripts/local_v5_seq.sh` then runs comp 1 (continuing) → rigid 1 (from scratch) → comp 3, one at a time. `scripts/server_v5.sh`. Run directories `logs/skrl/olaf_walk_v5/<time>_ppo_torch_v5_<pol>_s<seed>/`.
Training curves: `train_curves.csv` (mean total reward, mean episode length, survival reward term, tracking errors, policy std).
**The termination rate is not logged by the training code**; the mean episode length (time-outs at 1000 steps) is the
closest logged quantity.

ONNX: `scripts/export_v5.sh` = `scripts/export_onnx.py` (the robot pipeline: actions clamped to [−1, 1], `q_des` output,
ONNX == torch check). Check: walk_10 exported this way is byte-identical to the robot's `agent_olaf_walk_smooth_480000.onnx`
(md5 `08303941…`). md5 of the v5 files: `onnx/md5.txt`.

## 2. Evaluation (rules fixed before the results)

Test simulators (`scripts/eval_replay_v5.py`, `scripts/eval_prefall_v5.py`; start DR level, pushes off, est_z offset off as v2):

| test | joint model | torso noise | IMU |
|---|---|---|---|
| T1 | rigid | none | nominal (20 ms) |
| T2 | identified, scale 1 | (1.5, 2.0, 1.0) N m × U(0.5, 1.75) | nominal |
| T3 | identified × 1.5 | as T2 | nominal |
| T4 | identified + backlash ±0.5° (hip roll, ankle pitch) | as T2 | **40 ms** instead of 20 ms (see below) |
| T5 | left / right values: hip roll 0.0162 / 0.0124, ankle roll 0.0083 / 0.0014, ankle pitch 0.0147 / 0.0129, knee 0.0079 both, hip pitch 0 | as T2 | nominal |

IMU delay, exactly: the IMU model is sampled once per control step (20 ms) and delays by `imu_latency_s` / 20 ms whole
control steps. Nominal (T1–T3, T5, and training) `imu_latency_s` = 0.02 → orientation and accelerometer 1 step = **20 ms**,
gyro 1 step + a per-step random 0 or 1 extra step (`imu_gyro_extra_delay_steps` 1, redrawn every step) = **20 or 40 ms**.
T4 `imu_latency_s` = 0.04 → orientation and accelerometer **40 ms**, gyro **40 or 60 ms**: +20 ms on every IMU channel.

T4 model (wrapper on the link PD target, env compliance off): e = u − q, τ = (kp·sign(e)·max(|e| − b, 0) − kd q̇)/(1 + kp c),
encoder = q + c τ + clip(e, −b, b). Choices of this script (T4 noise level, knee value in T5) are not in the request and are stated here.

- **Replays** ("same command sequence", not a reproduction of the real runs): all 7 walking segments of Runs 1–5 run at once,
  32 envs each = **224 replays per policy × test**, one evaluation seed (1001) for every policy. How 224 was set: the v2 replays
  used 32 envs per walk segment, and Runs 1–3 have 4 walk segments, which is where "128 replays per seed" comes from. Runs 1–5
  have 7 walk segments (Run 1: 1, Run 2: 1, Run 3: 2, Run 4: 1, Run 5: 2), so keeping 32 envs per segment gives 7 × 32 = 224.
  One run of 224 envs replaces the request's "128 per seed" (more replays, one seed); the 7 segments run in parallel in one
  process (env group j replays segment j) to save time, which is a different DR draw layout from v2 (v2 ran the segments
  one after another with the same 32 envs). Fall = env termination (trunk point < 0.2 m or tilt > 45.8°). Wilson 95 % CI.
- **Pre-fall starts**: the 5 real falls of Runs 1–5 (first row with IMU tilt > 30°), starts 3.0, 2.5, …, 0.5 s before each
  (30 starts), 64 envs each, seed 2001, horizon 3.5 s, `FALL_SCENE_NO_RESET`. Sim fall = pelvis tilt > 30° at any 600 Hz state.
  Paired across policies: same test, seed, starts, env count → the same DR / noise draws for env k (asserted from the saved
  per-env compliance and torso-noise scales); 2 × 2 tables P_rigid seed k vs P_comp seed k, exact McNemar.
- **Command tracking**: forward velocity (pelvis link origin, yaw frame) − commanded vx; world yaw rate − commanded yaw rate;
  RMS and mean over all walking steps (instantaneous, includes the gait oscillation), last 0.5 s before a fall dropped.
- **Torso motion**: std of the true body x / y angular velocity (robot 0.42 / 0.51 rad/s, Runs 1–3).
- **Joint load**: RMS and peak PD torque per joint type, fraction of steps with |τ| ≥ 0.99 × effort limit or |q̇| ≥ 0.99 ×
  velocity limit, peak |q̇|, minimum margin to the soft position limits.

## 3. Hardware readiness (selected seed per policy)

- **Seed rule (fixed 2026-12-02 before any run finished):** per policy, among the three seeds, the one whose final training
  reward (mean of "Reward / Total reward (mean)" over the last 10 logged points) is the median. Written by
  `make_tables_v5.py` to `runs/readiness_select.txt`.
- Action change RMS, peak joint velocity / torque, limit margins: from the T2 replays.
- Stand → walk → stand: `scripts/eval_switch_v5.py` (= `scripts/eval_switch.py` + T2 overrides on both stages), stand policy
  stand_07 `agent_72000.pt` (the robot's `stand_model_file`), 256 envs, seed 4001, Play-task final DR (as `eval_switch.py`).
- 10-minute run in T2: 64 envs, random commands (piecewise constant, hold U(2, 6) s; with p 0.2 zero, else vx U(0, 0.1) m/s,
  vy 0, yaw rate U(−0.4, 0.4) rad/s), seed 3001.

## Files

`scripts/` (all of the above, `run_eval_v5.sh`, `eval_watch_v5.sh` = runs the evaluation as runs finish, `make_tables_v5.py`),
`v4_fix/`, later `train_curves.csv`, `eval_matrix.csv`, `prefall_paired.csv`, `readiness.md`, `onnx/`, `runs/eval/`.
