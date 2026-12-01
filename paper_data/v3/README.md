# paper_data v3: simulation started from the real state before the 1 Dec 2026 falls (JAMDSM, ARTI-H1)

Generated 2026-12-02 (runs 06:13–06:20 KST, renders 06:19–06:21 KST). Every number comes from the runs listed here; nothing was
estimated or copied by hand. `summary.md` holds the counts; `fall_stats_v3.csv` the per-env rows.
`paper_data/` (v1) and `paper_data/v2/` were not changed.

## 1. Provenance

| Item | Value |
|---|---|
| Simulation code | `arti_h1_olaf` commit `52f82f6d2325b604eaa1cd99cb6a2bebf0f79994`, worktree `/opt/isaac/projects/arti_h1_olaf_52f82f6` (as v1 / v2). Scripts assert `arti_h1_olaf` is imported from it |
| humanoid_sim commit when run | `55aab49` (v2 + rigid_tt); the v3 files are added by the commit that carries this README |
| Policy (sim) | walk_10 = `logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt` (md5 `335c11d1176fa2a2095a5b7511d9e63b`), the same file as the v2 replays |
| Policy (robot) | `config/robot/ARTI-H1/agent_olaf_walk_smooth_480000.onnx` of the controller repo (branch `arti-h1-olaf`, md5 `0830394132306299377ffb9f7f3e0977`; `model_file` in `robot_olaf.yaml` at commit `297a1d2`, 2026-12-01). It is the export of the checkpoint above: on 920 real observations of Run 5 (rows 10000–10919) ONNX = clip(checkpoint, −1, 1) to 7.5e-7, and ONNX(obs_t) = logged action_t to 5.2e-7. The sim env clamps actions to ±1 itself, so sim and robot run the same function |
| Real logs | controller repo `arti-h1-olaf` @ `297a1d2`, `arti_h1_olaf_run_20261201_182228.csv` (Run 5, md5 `c7120507…`) and `…_180211.csv` (Run 4, md5 `5238c733…`), copied byte-identical to `data/real_logs/` of this repo |
| Seed / envs | `cfg.seed = 0`, 8 envs per (run, start, condition), as v2 D |

## 2. Start states and real falls

Real fall = first log row with IMU tilt > 30 deg (angle between body z and world z, from `imu_q*`); confirmed:
Run 5 219.7214 s, Run 4 300.0814 s (the request's 219.72 / 300.08 s). t0 = fall − 1.5 s, plus t0 ∓ 0.5 s. The start is the
log row nearest to each time:

| run | start | requested t | log row t (s) | real tilt at t0 (deg) | real fall after t0 (s) |
|---|---|---|---|---|---|
| Run 5 | main | 218.2214 | 218.2225 | 5.5 | 1.50 |
| Run 5 | m0.5 | 217.7214 | 217.7213 | 3.7 | 2.00 |
| Run 5 | p0.5 | 218.7214 | 218.7225 | **16.4** | 1.00 |
| Run 4 | main | 298.5814 | 298.5813 | 5.7 | 1.50 |
| Run 4 | m0.5 | 298.0814 | 298.0814 | 4.7 | 2.00 |
| Run 4 | p0.5 | 299.0814 | 299.0821 | 6.5 | 1.00 |

Note that Run 5's t0 + 0.5 s start is already 16.4 deg tilted.

Commands: (g0, g1, g2) of the log from t0 on, every control step (`walk_keys` blend as in training). Run 5: g0 = g1 = 0,
g2 = −0.396 rad/s (turning in place) until 219.40 s, then 0. Run 4: g = 0 throughout (in place; the last turn ended at
297.76 s). **Both logs end shortly after the fall** (Run 5 1.54 s, Run 4 1.94 s after main t0), before the 2.5 s horizon;
from there the script holds the last logged g, which is (0, 0, 0) in both logs. This is the v1 / v2 behaviour (index clipped
to the end of the walk segment), not a new choice.

## 3. Initialisation (unchanged from v2 "D")

`scripts/paper_fall_scene_v3.py` is `paper_data/v2/scripts/paper_fall_scene.py` (= v1 `paper_state_start.py` + recording) with
only these changes:
- `SS_AT=<log>:<t>` picks the log row nearest to t in the walk segment containing it. v2 used `SS_ONLY`, which picks the
  nearest of the script's generated starts (every 2 s + every 0.5 s in the 4 s before a real fall, the fall there being
  |roll| or |pitch| > 20 deg); for v2 D that was exactly the 1.5 s pre-fall row. Check: v3 script with `SS_AT=095641:90.9617`,
  present, 3 s, reproduces v2's `fall_scene_present.npz` bit for bit (all 600 Hz root quaternions and joint angles, max
  difference 0.0; falls 2/8 at 1.80 / 2.52 s, as v2).
- default logs = the two 12-01 logs; `--horizon 2.5`.
- prints / saves the compliance per env (`u.compl`), the torso-noise std and the per-env noise scale actually used
  (`v3_*` keys in the npz; `make_tables_v3.py` asserts them per condition).

What is copied from the log row at t0 (as v2): torso attitude = MTi-3 quaternion, torso angular velocity = gyro, torso
linear velocity = estimator velocity (obs 9:12) rotated to world, joint positions (encoder + the 11-21 foot-flat zero offsets,
minus c·τ_logged when compliance is on, i.e. link angles) and velocities, temperatures, action history a(t−1..t−3), q_des(t−1),
q_des(t−2), the actuator chain warmed by running the env's own FOH / slew / low-pass / delay chain over the last 50 logged q_des,
τ (compliance state), gait phase. Height: the lower sole is put on the ground (+1 mm). The estimator restarts and its path
frame / height are re-anchored to the real obs over the first 4 control steps. The first action is the policy on the real
obs(t0). Start DR level (not final DR), pushes off, `cfg.est_z_offset_range=None`, `FALL_SCENE_NO_RESET=1` (a terminated env
is not reset, so tilt can be followed to the end). The 8 envs start from the same state and differ only by their DR draws
(and noise).

Deviation to note: the joint zero offsets are the 11-21 foot-flat values (v2 D used the same); no zero calibration from
12-01 exists. Nothing else differs from v2 D.

## 4. Conditions (rad/Nm; scale range (1, 1), so c is exactly these values)

| cond | hip_roll | ankle_pitch | knee | ankle_roll | hip_pitch | hip_yaw | torso noise (N·m), scale |
|---|---|---|---|---|---|---|---|
| rigid | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| present | 0.0130 | 0.0134 | 0.0079 | 0.0057 | 0 | 0 | 0 |
| rigid_tt | 0 | 0 | 0 | 0 | 0 | 0 | (1.5, 2.0, 1.0), U(0.5, 1.75) per env |
| present_tt | 0.0130 | 0.0134 | 0.0079 | 0.0057 | 0 | 0 | (1.5, 2.0, 1.0), U(0.5, 1.75) per env |

Noise as v2 (bands 3–12, 3–12, 0.5–5 Hz). With seed 0 the per-env scales were the same in every _tt run (listed in the CSV).

## 5. Fall definition

`fell` = pelvis tilt > 30 deg at any 600 Hz state within 2.5 s of t0 (pelvis = root = the torso body that carries the IMU in
sim; tilt = angle between body z and world z, the same definition as the real fall). `fall_time_s` = first such state, after
t0. The CSV also lists the env termination of v1 / v2 (`terminated`, `term_time_s`, control-step resolution) for reference;
they agree except for rigid_tt in Run 5 t0 − 0.5 (1 env) and t0 + 0.5 (3 envs), which exceed 30 deg without the env terminating.

## 6. Results (k/8; full table in `summary.md`)

| run | start | rigid | present | rigid_tt | present_tt |
|---|---|---|---|---|---|
| Run 5 | main | 1/8 | 0/8 | 0/8 | 2/8 |
| Run 5 | t0 − 0.5 | 0/8 | 0/8 | 1/8 | 0/8 |
| Run 5 | t0 + 0.5 | 0/8 | 5/8 | 3/8 | 5/8 |
| Run 4 | main | 0/8 | 0/8 | 0/8 | 0/8 |
| Run 4 | t0 − 0.5 | 0/8 | 2/8 | 1/8 | 2/8 |
| Run 4 | t0 + 0.5 | 0/8 | 1/8 | 0/8 | 0/8 |

At Run 5 main t0 no present env fell (max tilt 12.6–24.5 deg); the only fall there without noise is rigid env 7 (1.16 s).

## 7. Renders (Run 5, main t0)

- Rendered: env 0 in rigid and present. **Neither falls** (max tilt 22.4 / 22.6 deg). Since no present env fell at main t0,
  no other env was rendered (request: "if env 0 does not fall in present but another env does").
- Display: kinematic replay of the recorded 600 Hz states (root pose + link joint angles), no physics in the render script.
- Camera: **fixed** (does not follow the robot), perspective, horizontal FOV 40° (vertical 30.5° at 4:3), 1600 × 1200,
  elevation 30°, distance 1.8 m to the look-at point. Look-at point: pelvis xy at t0 and z = pelvis height = mean height of
  the two hip-pitch joint origins at t0 (see below; the pelvis link origin of this model is at sole level, so it cannot be
  used). Azimuth 0° = camera in front of the robot looking along −x of the initial pelvis frame (yaw only, yaw0 = −124.89°
  world), increasing counterclockwise seen from above (90° = robot's left side). Same azimuths and xy for both conditions (same start); the look-at height differs by 2 mm (rigid 0.2173 m, present 0.2153 m: present writes link angles = encoder − c·τ, which lowers the hips slightly).
- Scene: light-grey floor 20 m × 20 m (grey 0.80) filling the view, robot one flat grey material 0.42, dome 350 + distant
  1200 light with soft shadow, white background (not visible at this elevation).
- Files: `render/run5_<cond>_env0_az<deg>_t<sec>.png` for az 0–315 step 45 and t = 0.0, 0.5, 1.0, 1.5, 2.0 s (80 PNG);
  `render/run5_<cond>_env0_az000.mp4`, `…_az090.mp4`: 60 fps, every 10th 600 Hz state, 0–2.5 s (151 frames), H.264.

## 8. Commands

```bash
cd /opt/isaac/projects/humanoid_sim
bash paper_data/v3/scripts/run_v3.sh          # 24 runs (~13 s each), writes runs/<run>_<start>_<cond>.{json,npz}, runs/logs/
/opt/isaac/IsaacLab-main/.venv/bin/python paper_data/v3/scripts/make_tables_v3.py   # fall_stats_v3.csv, summary.md
bash paper_data/v3/scripts/render_v3.sh       # renders
```

## 9. Files

| File | Content |
|---|---|
| `fall_stats_v3.csv` | `run, log, start, t0, t0_offset_s, condition, env, fell, fall_time_s, terminated, term_time_s, max_tilt_deg, tilt0_deg, torso_noise_scale, horizon_s` |
| `summary.md` | real starts, k/8 per run × start × condition with fall times, per-env fall times |
| `runs/*.npz` | per run: 50 Hz and 600 Hz root pose (relative to the env origin), root quaternion (xyzw), link joint angles, termination / alive, start log / t, `v3_compl`, `v3_tt_std`, `v3_tt_scale` |
| `runs/*.json`, `runs/logs/`, `runs/run_v3.out` | state-start result per run (script's own tracking-error fields, real fall there by \|roll\|/\|pitch\| > 20 deg) and logs |
| `render/` | PNGs, MP4s, render logs |
| `scripts/` | `run_v3.sh`, `paper_fall_scene_v3.py`, `make_tables_v3.py`, `render_v3.py` (= v2 `render_sim.py`, fall mode rewritten), `render_v3.sh` |
