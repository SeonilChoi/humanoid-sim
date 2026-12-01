# paper_data v2: replays with the identified compliance, raw trajectories, renders (JAMDSM, ARTI-H1)

Generated 2026-12-01 (runs 19:52–23:00 KST, renders 23:09–23:40 KST). Every number comes from the runs listed here;
nothing was estimated or copied by hand. `summary.md` holds the tables (v2 next to the v1 previous-fit rows).
The v1 files in `paper_data/` were not changed; v2 only reads them (`make_tables_v2.py`, `subset_raw.py`).

## 1. Provenance

| Item | Value |
|---|---|
| Simulation code | `arti_h1_olaf` commit `52f82f6d2325b604eaa1cd99cb6a2bebf0f79994`, worktree `/opt/isaac/projects/arti_h1_olaf_52f82f6` (as v1, clean). Scripts assert `arti_h1_olaf` is imported from it |
| This repo | `humanoid_sim` at `4b4475e` + this directory |
| Policy | walk_10, `logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt`, md5 `335c11d1176fa2a2095a5b7511d9e63b` |
| Real logs | `data/real_logs/arti_h1_olaf_run_20261121_{095329,095641,100031}.csv` (4 walk segments, as v1) |
| Robot asset | `ARTI_H1_KB_CFG` of 52f82f6 = `source/arti_h1_olaf/arti_h1_olaf/assets/models/arti_h1/arti_h1/arti_h1.usd` (the Olaf env inherits `ArtiH1VelocityKBEnvCfg`) |
| Software | Isaac Sim 6.2.0.0 (6.2.0-rc.14+release.52805), Isaac Lab 3.0.0 (IsaacLab-main `0ca25c56e`), PhysX (`physics=isaacsim_physx`), torch 2.11.0+cu130, numpy 2.5.1, pandas 3.0.5, Pillow 12.3.0, imageio 2.37.2 (ffmpeg 7.0.2, libx264), RTX 5070 Ti, driver 595.99.02 |
| Seeds | `cfg.seed` = 0, 1, 2 (replays, state starts); 0 (raw, fall scene) |
| Unchanged | rewards, policy, DR ranges, replay / state-start setup: `paper_replay.py` / `paper_state_start.py` of v1 are used as they are. `cfg.est_z_offset_range=None` as v1 |

## 2. Compliance per condition (rad/Nm; the scale range is fixed, so c is exactly these values)

| Condition | hip_yaw | hip_roll | hip_pitch | knee | ankle_pitch | ankle_roll | torso noise (replay) | torso noise (state start) |
|---|---|---|---|---|---|---|---|---|
| rigid (v1) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / (2.0, 2.5, 2.0) for `rigid_tt` |
| `rigid_tt` (v2, 12-02) | 0 | 0 | 0 | 0 | 0 | 0 | (1.5, 2.0, 1.0) Nm | – (the state-start `rigid_tt` row is v1's, (2.0, 2.5, 2.0) Nm) |
| comp1 (v1, previous fit) | 0 | 0.0211 | 0.0063 | 0.0057 | 0.0164 | 0.0028 | 0 | 0 |
| comp1_tt (v1) | as comp1 | | | | | | (1.5, 2.0, 1.0) Nm | (2.0, 2.5, 2.0) Nm |
| `present` | 0 | 0.0130 | **0** | 0.0079 | 0.0134 | 0.0057 | 0 | 0 |
| `present_tt` | as present | | | | | | (1.5, 2.0, 1.0) Nm | (2.0, 2.5, 2.0) Nm |
| `present_hp` | 0 | 0.0130 | **0.0063** | 0.0079 | 0.0134 | 0.0057 | 0 | 0 |
| `present_hp_tt` | as present_hp | | | | | | (1.5, 2.0, 1.0) Nm | (2.0, 2.5, 2.0) Nm |
| `psweep_c{s}` | s × present, s = 0.5, 0.75, 1.25, 1.5 (s = 1.0 is `present`) | | | | | | 0 | – |

Torso noise: per-episode scale U(0.5, 1.75) as v1 (52f82f6 default). The state-start noise (2.0, 2.5, 2.0) Nm is the
v1 / 11-22 state-start setting (agreed with the user on 12-01), so `state_start.csv` is comparable with v1.
Each run's JSON stores the compliance dict actually used (`cfg.joint_series_compliance`); `make_tables_v2.py` asserts it.

## 3. Commands

```bash
cd /opt/isaac/projects/humanoid_sim
bash paper_data/v2/scripts/run_v2.sh                                     # A: 12 state starts + 24 replays (~3 h), present s0 with --raw
/opt/isaac/IsaacLab-main/.venv/bin/python paper_data/v2/scripts/make_tables_v2.py   # A tables + summary.md
mkdir -p paper_data/v2/replay_raw_full && mv paper_data/v2/replay_raw/*_present.npz paper_data/v2/replay_raw_full/
/opt/isaac/IsaacLab-main/.venv/bin/python paper_data/v2/scripts/subset_raw.py      # B
```
`run_v2.sh` holds every replay / state-start command with its full `R2S` string (section 2 values), in the form of v1:
`R2S="cfg.est_z_offset_range=None; cfg.joint_series_compliance={...}; cfg.joint_series_compliance_scale_range=(s,s); cfg.torso_torque_noise_std=(...)" python paper_data/scripts/paper_replay.py --checkpoint $CK --num_envs 32 --tag replay_<cond>_s<seed> --cond <cond> --seed <seed> --out_dir paper_data/v2/runs [--raw] --logs <3 logs> --headless`
(and `paper_state_start.py ... --out paper_data/v2/runs/ss_<cond>_s<seed>.json`), run from the worktree with
`OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf`. (`--headless` is not an Isaac Lab 3 launcher flag; the scripts ignore it, Kit runs headless by default.)

C and D (same environment variables, from the worktree):
```bash
PD=/opt/isaac/projects/humanoid_sim/paper_data/v2
python $PD/scripts/render_sim.py model --out_dir $PD/render --width 3200                       # C
P="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'knee':0.0079,'ankle_roll':0.0057}; cfg.joint_series_compliance_scale_range=(1.0,1.0)"
for c in rigid present; do                                                                       # D, simulation
  [ $c = rigid ] && r="cfg.joint_series_compliance={}" || r="$P"
  SS_ONLY=095641:90.96 FALL_SCENE_NO_RESET=1 R2S="cfg.est_z_offset_range=None; $r; cfg.torso_torque_noise_std=(0.0,0.0,0.0)" \
    python $PD/scripts/paper_fall_scene.py --checkpoint $CK --tag fall_$c --cond $c --seed 0 --per_start 8 --max_envs 8 \
    --out $PD/runs/fall_scene_$c.json --rec $PD/runs/fall_scene_$c.npz
  python $PD/scripts/render_sim.py fall --rec $PD/runs/fall_scene_$c.npz --env 0 --out_prefix $PD/render/fall_$c   # D, render
done
```

## 4. Files

| File | Content |
|---|---|
| `fall_stats.csv` (A) | as v1 (`condition, run, segment, seed, env, fell, time_to_fall_s, fall_after_turn, s_since_turn_end, turning_at_fall, compl_scale`); `rigid_tt` and the 4 present* conditions |
| `state_start.csv` (A) | as v1 (`condition, real_fall_id, start_offset_s, start_t, seed, env, fell`); real-fall starts only |
| `gyro_std.csv` (A) | as v1 (`source, condition, seed, segment_type, n_segments, std_x/y/z`), incl. `all_pooled`, `inplace`, and the real rows; `rigid_tt` and the 4 present* conditions |
| `compliance_sweep_present.csv` (A) | `c_scale, seed, falls, replays, fall_rate`; scale × present (no hip_pitch), no noise |
| `summary.md` | tables, v1 previous-fit rows next to v2 |
| `replay_raw/{run}_{rigid,present}.npz` (B) | seed 0, **envs 0–3**, float32 (`alive` bool). Keys `seg<k>_<name>`, k = walk segment of that log: `t` (T,) s; `phase` (T,4); `quat_wxyz` (T,4,4) torso orientation, world; `q_encoder` (T,4,12) = link + c·τ; `q_link` (T,4,12); `tau_link` (T,4,12) Nm; `contact` (T,4,2) left / right; `alive` (T,4); plus `joint_names` (12,) for the column order. 50 Hz, after each control step. 12 MB in total (no LFS needed). `rigid` = the v1 seed-0 rigid run (same code, seed and settings; v1 stored its raw arrays locally only because `.gitignore` lists `paper_data/replay_raw/`), `present` = `runs/replay_present_s0.json`'s run. None of envs 0–3 fell in either condition. For rigid q_encoder = q_link exactly; for present max \|q_encoder − q_link\| = 6.4 deg (095641) |
| `replay_raw_full/` | the full 32-env present raw arrays (54 MB), **not committed** (ignored), local only at `/opt/isaac/projects/humanoid_sim/paper_data/v2/replay_raw_full/` |
| `render/sim_{front,side,side_left,iso}.png` (C) | model renders, section 5 |
| `render/fall_{rigid,present}.mp4`, `render/fall_{rigid,present}_t{0.00..3.00}.png` (D) | fall scene, section 6 |
| `runs/` | per-run JSON and logs (A), `fall_scene_{rigid,present}.{json,npz}` (D: state-start result + recorded states), `render/*.log` |
| `scripts/` | `run_v2.sh`, `make_tables_v2.py`, `subset_raw.py`, `paper_fall_scene.py` (= v1 `paper_state_start.py` + state recording), `render_sim.py` |

## 5. C: model renders

- Pose: every joint q = 0, which is the URDF reference pose (hip pitch −20, knee 40, ankle pitch −20 deg are baked into
  the URDF joint origins, rpy −0.349066 / +0.698132 / −0.349066). Root at (0, 0, 1) m, identity orientation, gravity 0,
  no floor; the pose is written to the articulation (PD targets = pose, zero velocity) and held.
- Look: one UsdPreviewSurface material, grey 0.72, roughness 0.6, metallic 0, bound on the robot root (stronger than
  descendants), collision geometry hidden. Light: white dome 350 + distant 1200 (rotation XYZ 35/0/25 deg), shadows off.
  Background: render-product background colour white plus zero-alpha background composited onto pure white (255).
  No text, axes or UI.
- Camera: **orthographic**, view from 5 m (irrelevant for orthographic) towards the robot centre; the frame is fitted
  in a first 800 px pass (robot extent from the image) so the robot fills 85 % of the limiting dimension.

| File | Direction (azimuth from the robot's +x = front, elevation) | Target (m) | Ortho width × height (m) | Resolution |
|---|---|---|---|---|
| `sim_front.png` | 0°, 0° (in front of the robot, looking back along −x) | (0.0, −0.0008, 1.2391) | 0.3485 × 0.5576 | 3200 × 5120 |
| `sim_side.png` | −90°, 0° (from the robot's right, −y) | (−0.0007, 0.0, 1.2391) | 0.3485 × 0.5576 | 3200 × 5120 |
| `sim_side_left.png` | +90°, 0° (from the robot's left, +y) | (0.0008, 0.0, 1.2391) | 0.3485 × 0.5576 | 3200 × 5120 |
| `sim_iso.png` | +45° (front-left), 35.264° (isometric) | (−0.0216, −0.0237, 1.2072) | 0.4007 × 0.5665 | 3200 × 4524 |

Note on the side view: seen from the robot's right, its front (+x) points to the image **right**. The request asked
for "from the right, robot facing image left", which cannot both hold without mirroring; nothing was mirrored.
`sim_side.png` is the true right view (facing right), `sim_side_left.png` the true left view (facing left).
Note on the model: at q = 0 the left knee lies 2.5 cm in front of (+x) and the right knee 2.5 cm behind the hip axis
(link origins in `render/render_model.log`, `BODY` lines), because the URDF builds the right leg as the left one rotated
by π about z. Please check this against the CAD.

## 6. D: fall scene (095641)

| Item | Value |
|---|---|
| Start | log 095641, log time **90.9617 s** = 1.50 s before the real fall (log time 92.4619 s; 76.14 s in the walk-segment clock of v1 section 5). The state-start script picks the log row nearest to 90.96 s |
| Setup | v1 state start (start DR level, pushes off, real state copied, real g sequence), 8 envs from the same start, seed 0, no torso noise |
| rigid | **0 / 8** fell |
| present | **2 / 8** fell: env 0 at 1.82 s, env 5 at 2.54 s after the start (first terminated control step; `paper_state_start` lists these as 1.80 / 2.52 s, the index of that step × 0.02 s) |
| present_tt | not run (present fell) |
| Rendered | env 0 in both conditions (present: the first fall; rigid: same env index, none fell) |
| After the fall | with `FALL_SCENE_NO_RESET=1` a terminated env is not reset, so the video shows the rest of the fall (policy still acting). The fall itself = the first termination, as in the state-start statistics |
| States | recorded at every 600 Hz physics substep (read-only hook before each substep), checked equal to the 50 Hz record at every control step |
| Display | kinematic: each frame writes the recorded root pose and link joint angles (no physics in the render script) |
| Camera | perspective, horizontal FOV 30°, 1920 × 1080. Azimuth = start heading (156.54°) − 30° = 126.54° world (front of the robot, 30° to its right), elevation 15°, distance 2.2 m to a target at z = 0.22 m above the floor that follows the pelvis xy low-passed with τ = 0.3 s. Identical rig for both conditions (same start state ⇒ same heading and start position) |
| Scene | grey floor square 3 m × 3 m (grey 0.55), centred at the start position, aligned with the camera azimuth; white background beyond it; robot grey 0.72; dome 350 + distant 1200 with soft shadow |
| Video | `fall_{cond}.mp4`, 60 fps (every 10th substep), 181 frames = 0–3.0 s, H.264 |
| Stills | `fall_{cond}_t{0.00,0.25,…,3.00}.png`, 13 each, exact times (every 150th substep) |

## 7. Run record

- 2026-12-01 19:52–23:00 KST: 12 state starts and 24 replays (`runs_all.out`), all without errors.
- 2026-12-02 00:00–00:23 KST: 3 `rigid_tt` replays (seeds 0–2; `runs_rigid_tt.out`, appended to `run_v2.sh`), without errors; tables regenerated.
- `make_tables_v2.py` was also run once at 21:58 for an interim report; the files here are from the final run after 23:00.
- Render script: the first versions failed (USD edits after `sim.reset()`, replicator orchestrator stalls, paused
  timeline not propagating poses); none of their output is used. A first fall-scene pass (50 Hz record, 60 m floor) was
  discarded and re-run as described; its fall result was identical (0/8, 2/8 at the same times).
