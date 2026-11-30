# paper_data: simulation data for the JAMDSM technical note (series compliance, ARTI-H1)

Generated 2026-11-30. Every number comes from the runs listed here; nothing was estimated or copied by hand.
`summary.md` sets the results against the manuscript (Sec. 3.4) and against the original 11-22 runs.

## 1. Provenance

| Item | Value |
|---|---|
| Simulation code | `arti_h1_olaf` commit `52f82f6d2325b604eaa1cd99cb6a2bebf0f79994` (2026-11-22 17:08 KST, "Real2sim v2 …") |
| How it is run | git worktree at `/opt/isaac/projects/arti_h1_olaf_52f82f6` (`git -C /opt/isaac/projects/arti_h1_olaf worktree add --detach <dir> 52f82f6`), imported through `PYTHONPATH=<worktree>/source/arti_h1_olaf`. Each script asserts at start-up that `arti_h1_olaf` is imported from the worktree |
| Why this commit | The cited 11-22 analysis was made in `arti_h1_olaf` with this code: replays at 16:37–17:02 KST and state starts at 16:19–16:26 KST, before the commit at 17:08. `humanoid_sim` (this repo) was created on 11-24, and its DR and estimator settings changed afterwards |
| This repo | `humanoid_sim` at `03d1e10`; `paper_data/` is added on top of it (only data and scripts, no change to the simulation) |
| Policy | walk_10, `logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt` (md5 `335c11d1176fa2a2095a5b7511d9e63b`, identical in `arti_h1_olaf` and `humanoid_sim`). It is the policy that ran on the robot in the 11-21 recordings and in the 11-22 analysis |
| Real logs | `data/real_logs/arti_h1_olaf_run_20261121_{095329,095641,100031}.csv`, byte-identical to the originals in the controller history (commits `613c02b`, `18f9b51`, `e7ab4fe` of `humanoid_controller`). Four walk segments (095329: 1, 095641: 1, 100031: 2); 3 of the 4 end in a real fall |
| Controller config at the time of the logs | `humanoid_controller` commit `fc353ed` (2026-11-21 09:40 KST) |
| Software | Isaac Sim 6.2.0.0, Isaac Lab 3.0.0 (IsaacLab-main `0ca25c56e`; the pip metadata of the `isaaclab` package reads 42.2.0), PhysX (`physics=isaacsim_physx`), torch 2.11.0+cu130, numpy 2.5.1, Pinocchio (`pin`) 4.1.0, one RTX 5070 Ti |
| Seeds | `cfg.seed` = 0, 1, 2 for every condition (Isaac Lab seeds torch / numpy / random at environment creation). The scripts also call `torch.manual_seed` and `np.random.seed`. A rerun with the same seed reproduced the falls, fall times and gyro sums exactly (checked with seed 7, 4 envs). The 11-22 runs had **no** seed (`cfg.seed = None`) |

## 2. Conditions

Every run uses the 52f82f6 replay setup:
- start DR level (`dr_widen_steps` not reached), pushes off, 200 s episodes, every episode started from the stand pose;
- torso torque noise scale U(0.5, 1.75) per episode when the noise is on;
- `cfg.est_z_offset_range=None`. The estimator-height DR entered the code at 08:03 UTC on 11-22, after all cited runs; in 52f82f6 it is on by default, so it is switched off here.

| Name | `R2S` (exec'd on the env cfg) | Meaning |
|---|---|---|
| `rigid` | `joint_series_compliance={}`, `torso_torque_noise_std=(0,0,0)` | rigid joints, no torso noise (= 11-22 `sig_rigid`) |
| `comp1` | `joint_series_compliance_scale_range=(1.0,1.0)`, noise 0 | c × 1 exactly |
| `comp1_tt` | scale (1.0, 1.0), noise (1.5, 2.0, 1.0) Nm | c × 1 + torso noise (= 11-22 `sig_c100tt`) |
| `comp075_tt` | scale (0.75, 0.75), noise (1.5, 2.0, 1.0) Nm | c × 0.75 + torso noise (= 11-22 `sig_c75tt`) |
| `orig1122_compl` | scale (0.7, 1.3), noise 0 | **exact** 11-22 `sig_compl` (the manuscript's "29 of 128"): c × U(0.7, 1.3) per episode, not c × 1 |
| `sweep_c{0.0,0.5,0.75,1.25}` | scale (s, s), noise 0 | E; s = 1.0 is `comp1` |
| state start `rigid_tt` | `joint_series_compliance={}`, noise (2.0, 2.5, 2.0) Nm | as the 11-22 rigid state start (1.7 %), which ran before the compliance code existed, with the noise default of that time |
| state start `comp1_tt` | scale (1.0, 1.0), noise (2.0, 2.5, 2.0) Nm | c × 1 + that noise |
| state start `rigid`, `comp1` | as above, noise 0 | noise off |
| state start `orig1122_compl` | scale (0.7, 1.3), noise (2.0, 2.5, 2.0) Nm | **exact** 11-22 `cl_compl` (the manuscript's 33 %) |

Compliance c (rad/Nm): hip_roll 0.0211, ankle_pitch 0.0164, hip_pitch 0.0063, knee 0.0057, ankle_roll 0.0028.
More simulation parameters are in `robot_specs.md`.

## 3. Commands

All runs: `bash paper_data/scripts/run_all.sh` (from `/opt/isaac/projects/humanoid_sim`; it skips runs whose JSON exists). Per run it executes, with `OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf`, from the worktree:

```bash
# replay (A, B, E): 32 envs replay the real g sequence of each of the 4 walk segments
R2S="cfg.est_z_offset_range=None; <condition R2S>" python paper_data/scripts/paper_replay.py \
  --checkpoint $CK --num_envs 32 --tag replay_<cond>_s<seed> --cond <cond> --seed <seed> --out_dir paper_data/runs \
  [--raw] --logs data/real_logs/arti_h1_olaf_run_20261121_{095329,095641,100031}.csv --headless
# state start (C): defaults of the 11-22 script (horizon 3 s, 8 envs per start, a start every 2 s plus every 0.5 s in
# the 4 s before each real fall)
R2S="cfg.est_z_offset_range=None; <condition R2S>" python paper_data/scripts/paper_state_start.py \
  --checkpoint $CK --tag ss_<cond>_s<seed> --cond <cond> --seed <seed> --out paper_data/runs/ss_<cond>_s<seed>.json --headless
# tables
/opt/isaac/IsaacLab-main/.venv/bin/python paper_data/scripts/make_tables.py
```

`paper_replay.py` and `paper_state_start.py` are copies of the 52f82f6 `walk_replay.py` / `state_start.py` with the
simulation unchanged. They add:
- `--seed`, the output paths and `--cond`;
- per-env result rows;
- for the replay, per-env gyro moments and, with `--raw`, the arrays of section 4.

## 4. Files

| File | Content |
|---|---|
| `replay_raw/{run}_{rigid,comp1}.npz` (A) | seed 0, 32 envs. Keys `seg<k>_<name>` per walk segment k of that log. Contents: `t` (T,) s; `phase` (T,N); `quat_wxyz` (T,N,4) torso (pelvis) orientation, world; `q_encoder` (T,N,12) encoder angle = link + c·τ; `q_link` (T,N,12) link angle; `tau_link` (T,N,12) joint torque of the last physics substep, Nm; `contact` (T,N,2) left / right sole contact (true sole height < threshold); `alive` (T,N); `gyro_body` (T,N,3) torso angular rate, body frame, rad/s; `roll_pitch_deg` (T,N,2); `g` (T,3) the replayed command; `joint_names` (12,); `compl_scale` (N,). Samples at the 50 Hz control rate, after each step. For `rigid`, `q_encoder` = `q_link` |
| `fall_stats.csv` (B) | condition, run, segment, seed, env, fell, time_to_fall_s (from the segment start), fall_after_turn, s_since_turn_end, turning_at_fall, compl_scale |
| `state_start.csv` (C) | condition, real_fall_id (`<log>_t<real fall time in the log>`), start_offset_s (time from the start to the real fall), start_t, seed, env, fell. Only starts whose real fall lies within the 3 s horizon (the "pre-fall" group of the 11-22 summary) |
| `gyro_std.csv` (D) | torso angular-rate std per condition and seed. `inplace` / `fwd` / `turn` / `postturn` are the 11-22 definition: `metrics.py` per segment type, surviving envs, mean over the walk segments. `all_pooled` covers every alive sample of every env, cut 0.5 s before a fall. The real values use the same `metrics.py` on the logs |
| `compliance_sweep.csv` (E) | c scale, seed, falls, replays, fall rate (no torso noise) |
| `summary.md` | the tables above, with the manuscript / 11-22 numbers next to them |
| `robot_specs.md` (F) | masses, geometry, axes, gear ratios, controller and simulation gains, compliance, armature, delays |
| `runs/` | raw per-run JSON (also holds the per-segment metrics of `walk_replay`) and logs |
| `original_1122/` | the original 11-22 result JSON, scripts and logs from `arti_h1_olaf/logs/eval_1122/`. Their RAW npz (about 70 MB each) stay at `/opt/isaac/projects/arti_h1_olaf/logs/eval_1122/r2s_results/res_sig_*_raw.npz` |

Run record: 2026-11-30, 13:52–17:22 KST.
- 27 replays (7–8 min each) and 15 state-start runs, all finished without errors (`runs/run_all.out`, `runs/logs/`).
- A first launch at 13:3x ran with the estimator-height DR still on. It was stopped before any run finished; nothing from it is used.

## 5. Definitions

- **Real fall time:** the real fall (|roll| or |pitch| > 20 deg) lies 0.06–0.66 s before the end of its walk segment (095329: 53.02 of 53.64 s, 095641: 76.14 of 76.80 s, 100031 second segment: 14.02 of 14.08 s), because the controller leaves walk mode when the robot falls. `summary.md` therefore counts a sim fall in the last 3 s of a segment as "near the real fall".

- **Fall:** the env's termination (torso or upper body on the ground, tilt check) before the end of the replayed segment.
- **fall_after_turn = 1:** the fall comes within 3.0 s after the end of a turn command (|g_z| > 0.15 rad/s, the threshold of `metrics.py`) and not during a turn.
- **Number of replays:** "128 per condition" = 32 envs × 4 walk segments, as on 11-22; each seed gives one such set.
