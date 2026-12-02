# paper_data v4: checks for the RA-L review (identification false positives, noise × compliance grid, short-horizon error, paired fall scene)

Generated 2026-12-02 (runs 08:20–11:44 KST). Every number in this folder comes from the runs and scripts listed here and was
written by the scripts; nothing was tuned, estimated or copied by hand. v1, v2, v3 and v3c were not changed (six grid cells
read v1 / v2 run files, see item 2). `summary.md` collects the result tables.

## Provenance

| Item | Value |
|---|---|
| Simulation code | `arti_h1_olaf` commit `52f82f6d2325b604eaa1cd99cb6a2bebf0f79994`, worktree `/opt/isaac/projects/arti_h1_olaf_52f82f6` (as v1–v3c); every script asserts `arti_h1_olaf` is imported from it |
| humanoid_sim commit when run | `a227f30` (v3c); v4 is added by the commit that carries this README |
| Stack | Isaac Sim 6.2.0.0 (6.2.0-rc.14), Isaac Lab 3.0.0, PhysX GPU, TGS |
| Policy | walk_10 `logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt` (md5 `335c11d1…`) = the robot ONNX up to the ±1 clip (v3 README) |
| Real logs | Runs 1–3: `data/real_logs/arti_h1_olaf_run_20261121_{095329,095641,100031}.csv`; Run 4 / Run 5: `…_20261201_{180211,182228}.csv` |
| Identified compliance ("identified" / "present") | hip_roll 0.0130, ankle_pitch 0.0134, knee 0.0079, ankle_roll 0.0057, hip_pitch 0, hip_yaw 0 rad/N·m; scale range fixed (s, s) |
| Common settings | start DR level, pushes off, `cfg.est_z_offset_range=None`, episode 200 s — the v2 / v3 settings |

## 0. Facts from the code (arti_h1_olaf @ 52f82f6, the commit of v2 / v3 / v3c; file:line in that worktree)

### 0.1 Torso torque noise (`cfg.torso_torque_noise_*`)

- **Frame: torso body frame.** The torque is added to the pelvis body (= the torso, the body carrying the IMU in sim; the
  env's `reference_body`) with `instantaneous_wrench_composer.add_forces_and_torques_index(..., body_ids=_support_body_ids,
  is_global=False)` (`olaf_env.py:666-675`). Axes x / y / z = body roll / pitch / yaw axes.
- **Generation** (`olaf_env.py:144-165`, `666-675`): every **physics step (600 Hz)** a new standard-normal sample w per env and
  axis is drawn (`torch.randn`), and the torque is `(hi − lo) · norm · std · scale`, where `lo` and `hi` are two
  **first-order low-passes** (exponential smoothing, `x += a (w − x)`, `a = 1 − exp(−2π f dt)`, dt = 1/600 s) of the same white
  noise at the band edges f_lo and f_hi. hi − lo is thus a first-order band-pass (difference of two first-order low-passes),
  bands roll 3–12 Hz, pitch 3–12 Hz, yaw 0.5–5 Hz. `norm` makes hi − lo unit-variance (computed once on the CPU from a
  200 000-sample white-noise run with a fixed generator seed 0). **Not held between control steps** (new value at every
  physics substep; the wrench is applied for that substep only). The filter states are zeroed at each episode reset.
- **Per-episode scale:** `tt_scale` ~ U(0.5, 1.75), **one scalar per env, drawn once per episode** in `_reset_idx`
  (`olaf_env.py:685-686`), the same scalar for the 3 axes. So the std per axis is std_axis × scale.
- Applied in the walk env whenever `torso_torque_noise_std > 0` (the stand cfg sets it to 0, `olaf_env_cfg.py:314`).
- **How the values were chosen.** (2.0, 2.5, 2.0) N·m on 2026-11-21 (commit 2ea1883): the real-log replays showed the real
  gyro had 2–3× the sim power at 3–12 Hz (roll / pitch rate) and 0–6 Hz (yaw rate), not reproduced by any actuator delay /
  gain / Coulomb / friction change; the noise std was set so that the replay gyro std matched the real one
  (`scripts/real2sim/walk_replay/README.md` line 14: "torso_torque_noise_std (2.0, 2.5, 2.0) Nm, bands (3-12, 3-12, 0.5-5 Hz)
  matches the std"). (1.5, 2.0, 1.0) N·m on 2026-11-22 (commit 52f82f6), after adding the series compliance, which explained
  most of the roll / pitch excess; the remaining gyro power was "matched with this smaller noise" (cfg comment,
  `olaf_env_cfg.py:250-254`). **No fitting script, grid or record of the search exists in the repository**: the values were
  set by hand from the replay-vs-real gyro std comparison, not by an optimisation. The U(0.5, 1.75) scale was added on 11-21
  with no recorded derivation.

### 0.2 Physics engine and settings

- Isaac Sim 6.2.0.0 (build 6.2.0-rc.14), Isaac Lab 3.0.0, PhysX GPU backend (`physics=isaacsim_physx`):
  `PhysxCfg(solver_type=1, bounce_threshold_velocity=0.2)` = **TGS** solver (`arti_h1_env_cfg.py:164-165`).
- **Physics step 1/600 s**, decimation 12 → **policy / control step 0.02 s (50 Hz)** (`olaf_env_cfg.py:72, 274`).
- Articulation: **4 position / 4 velocity solver iterations**, self-collisions off, gyroscopic forces on, contact offset
  0.02 m, rest offset 0, max depenetration velocity 10 m/s, sleep threshold 0.005, stabilisation threshold 0.001
  (`robots/arti_h1.py:170-190`). Ground: static / dynamic friction 1.0 (`arti_h1_env_cfg.py:215-216`).
- Joints: implicit PD drives (PhysX), plus in software every physics step: first-order hold of the policy target, 5.24 rad/s
  slew limit, 37.5 Hz low-pass, per-joint delay line (10–17 ms + per-env jitter), Coulomb friction with stiction (as a PD-target
  shift), armature (`arti_h1_env.py:441-460`, `olaf_env.py:385-405`).

### 0.3 Series compliance (`cfg.joint_series_compliance`)

- Realised in `_apply_action` every physics step (`olaf_env.py:404-411`): the motor PD acts on the encoder (motor side)
  q_m = q + c τ. With the target u (after delay and Coulomb shift), link position q and velocity q̇:
  **τ = (kp (u − q) − kd q̇) / (1 + kp c)**, clamped to the effort limit, then sent to the implicit PhysX drive as the
  equivalent link target q + (τ + kd q̇)/kp. The spring is massless (quasi-static): **τ is the link torque, equal to the motor
  (commanded PD) torque**; the damping term acts on the link velocity.
- Encoder = link + c τ: the policy observation adds `compl * tau_last` (`olaf_env.py:604-608`), where `tau_last` is the PD
  torque of the last physics substep. **No filtering** of τ or of the deflection.
- c per joint type = dict value × a per-episode scale U(scale_range) (`olaf_env.py:692-694`); v2–v4 use a fixed scale
  (s, s), so c is exactly the stated values. Joints missing from the dict get c = 0.
- The "torque as the driver would report it" saved in v4 `ident_check` is this τ (`tau_last` at the end of each control step);
  it does not include the Coulomb friction (modelled as a target shift, not as a torque) or the armature.

### 0.4 Fall criterion in the v2 replays

- A replay counts as a fall if the env **terminates** at any time during the segment: `died` in `_get_dones`
  (`arti_h1_velocity_env.py:803-813`): the point 0.32367 m above the pelvis origin along the pelvis z axis (the trunk) is
  below 0.2 m, **or** the pelvis tilt exceeds 0.8 rad = 45.8° (up-axis z < cos 0.8). The episode length is 200 s, so time-outs
  do not occur. Each env starts each segment from the stance (`reset_stand_pose_fraction = 1`) and runs the whole segment's
  g sequence; per run 32 envs × 4 segments = 128 replays; fall rate = terminated / 128 per seed.
- v3 / v3c / v4 fall scene and short-horizon starts use instead pelvis tilt > 30° (as the real-fall definition).

### 0.5 v3c pairing

**Not paired.** Same seed and env count, and the start state is identical, but the compliance condition draws one extra
random number per env at reset (the per-episode compliance scale, `olaf_env.py:692-694`, only when compliance is on). All
draws before it (actuator delays, kp, Coulomb, armature, …) are the same in both conditions; every draw after it differs:
the thermal ambient / initial temperatures, the accelerometer bias and impact scale, and the whole per-step random stream
(IMU noise etc.). Checked: the per-env DR tensors after reset differ in `temp`, `temp_amb`, `accel_bias`,
`accel_impact_scale`, `accel_buf` (and `compl`), and the CUDA / CPU RNG states differ after reset and at the end
(`runs/paired/*_rng.npz`). Therefore v4 item 4 re-ran the three starts paired (below).

## 1. Identification false-positive / mismatch arrays (`ident_check/`)

Format: `ident_check/FORMAT.md`. Replays of Runs 1–3 (4 walk segments; Run 3 has two), 32 envs, seed 0, no torso noise;
arrays of envs 0–3 saved at 50 Hz. Scripts: `scripts/ident_one.sh <id>` (sim runs A0, B0, A5, B2, B0lin) with
`scripts/paper_replay_v4.py`, then `scripts/make_ident_v4.py` (derived conditions A1, A2, A3, B1).

| id | what | sim falls / 128 replays (all 32 envs; env termination as v2) |
|---|---|---|
| A0 | rigid, unperturbed | 0 |
| A1 | A0 + IMU roll / pitch noise (white 0.002 rad + random walk 0.01 rad/√s) | (= A0, measurement only) |
| A2 | A0 + IMU 20 ms (1 sample) late | (= A0) |
| A3_tau0.8 / A3_tau1.2 | A0, reported torque × 0.8 / × 1.2 | (= A0) |
| A4 | compliant sole / foot rocking | **not done** |
| A5 | rigid + backlash ±0.5° at hip roll and ankle pitch | 0 |
| B0 | identified compliance, unperturbed | 4 |
| B1 | B0 + A2 delay + A1 noise | (= B0) |
| B2 | identified, nonlinear (incremental c × 2 above \|τ\| = 5 N·m) | 13 |
| B3 | identified + foot rocking | **not done** |

- **A0 / B0 are the v2 runs:** `ident_check/A0` and `B0` are identical (max difference 0) to `paper_data/v2/replay_raw/*_rigid.npz` /
  `*_present.npz` for the saved keys.
- **A1, A2, A3, B1 change the saved measurements only** (`make_ident_v4.py`, numpy seed 20261202). The policy in those runs
  saw the unperturbed sim sensors, so their motion is A0's / B0's. If the request meant the policy to see the perturbed IMU
  (closed loop), that was not done.
  - A1: roll and pitch of the ZYX Euler angles of `quat_wxyz` get, independently per env / segment / axis, white noise
    N(0, 0.002 rad) per sample plus a random walk starting at 0 at the segment start, increments N(0, 0.01·√0.02 rad);
    yaw kept, quaternion rebuilt. `gyro_body` is not perturbed.
  - A2: `quat_wxyz` and `gyro_body` shifted 1 sample later (first sample repeated); encoders, torque unchanged.
  - A3: `tau_link` × 0.8 or × 1.2.
  - B1: B0 delayed as A2, then the A1 noise realisation (same numbers as A1).
- **A5 backlash model** (`V4_MODEL=backlash`, built-in compliance off): per physics step, after the env's actuator chain
  (delay, Coulomb shift) gives the motor target u, with e = u − q (q = link angle) and half-gap b = 0.5° (0.008727 rad) at
  left / right hip roll and ankle pitch (b = 0 elsewhere): τ = kp·sign(e)·max(|e| − b, 0) − kd·q̇, clamped to the effort
  limit, applied through the implicit drive as the link target q + (τ + kd q̇)/kp. Encoder (policy observation and saved
  `q_encoder`) = q + clip(e, −b, b). Massless gear: the motor sits at the dead-zone edge whenever the gap is closed.
  Check: |q_encoder − q_link| ≤ 0.50° at those joints, 0 elsewhere.
- **B2 nonlinear compliance** (`V4_MODEL=nonlin`, `V4_TAU_KNEE=5`): the same quasi-static series spring as the built-in
  model (item 0.3) but piecewise linear: deflection δ(τ) = c·τ for |τ| ≤ 5 N·m, sign(τ)·(5c + 2c(|τ| − 5)) above; τ solved
  in closed form from kp(u − q − δ(τ)) − kd q̇ = τ. Encoder = q + δ(τ). The 5 N·m knee point and the factor 2 are the
  request's / this script's choice, not fitted. B2 hip-roll deflection reaches about 8.8°.
- **Check of the V4 wrapper:** `V4_MODEL=nonlin` with `V4_TAU_KNEE=inf` (linear, `B0lin`, arrays in `runs/ident_B0lin_raw/`)
  vs the built-in compliance B0: falls 5 vs 4 / 128; pooled gyro RMS (x, y, z) 0.3344 / 0.5013 / 0.2522 vs 0.3347 / 0.5011 /
  0.2535 rad/s. Not bitwise equal because the built-in compliance draws one extra random number per env at reset (item 0.5),
  which shifts every later draw.
- **A4 / B3 (foot rocking, compliant sole) not done.** The sole is a rigid body fixed to the ankle-roll link; a rocking or
  compliant sole needs an extra passive joint (or a deformable contact) in the articulation, which changes the robot asset,
  the joint count and the policy's joint order, i.e. a different robot than the one the policy and v1–v3c use. Contact
  compliance through PhysX contact stiffness / damping was not tried because it would change the ground for all bodies and
  was never validated against the real logs.
- Falling envs: in B2 100031 segment 0, 2 of the saved envs 0–3 fall; use `alive`.

## 2. Torso-noise × compliance grid (`noise_grid.csv`, `summary_grid.md`)

Replays of Runs 1–3 (4 walk segments) with the unchanged v1 / v2 script `paper_data/scripts/paper_replay.py`, 32 envs ×
4 segments × seeds 0, 1, 2 = **384 replays per cell**. s = compliance scale (identified values × s, fixed per episode;
s = 0: compliance dict empty), g = noise scale: `torso_torque_noise_std = g × (1.5, 2.0, 1.0)` N·m, bands and the
per-episode U(0.5, 1.75) scale as in v2. Fall = env termination (item 0.4, the v2 replay criterion). Fall rate with Wilson
95 % CI. Torso rate std: body x / y gyro (true sim angular velocity, no IMU noise), all walking steps of all 128 replays pooled
(steps from 0.5 s before a fall on are dropped, as v2), and the v2 in-place-segment metric; mean over seeds.

- Script `scripts/grid_one.sh <s> <g> <seed>`; jobs `scripts/grid_jobs.txt` (`xargs -P 3`); table `scripts/make_grid_v4.py`.
- **Reused cells** (same script, code, settings, seeds; `make_grid_v4.py` asserts the cfg of every file): (0, 0) = v1
  `runs/replay_rigid_s*`; (0, 1) = v2 `rigid_tt`; (1, 0) = v2 `present`; (1, 1) = v2 `present_tt`; (0.5, 0) / (1.5, 0) = v2
  `psweep_c0.5` / `psweep_c1.5`. Re-run check: (1, 0) seed 0 re-run in v4 gives the same per-env falls and gyro sums as v2.

Fall rate k/384 [Wilson 95 % CI]; rows s = compliance scale (identified values x s, hip pitch 0), columns g = noise scale on (1.5, 2.0, 1.0) N·m.

| s \ g | 0.0 | 0.5 | 1.0 | 1.5 |
|---|---|---|---|---|
| 0 | 0/384 = 0.0% [0.0%, 1.0%] | 0/384 = 0.0% [0.0%, 1.0%] | 5/384 = 1.3% [0.6%, 3.0%] | 48/384 = 12.5% [9.6%, 16.2%] |
| 0.5 | 0/384 = 0.0% [0.0%, 1.0%] | 3/384 = 0.8% [0.3%, 2.3%] | 17/384 = 4.4% [2.8%, 7.0%] | 115/384 = 29.9% [25.6%, 34.7%] |
| 1.0 | 9/384 = 2.3% [1.2%, 4.4%] | 34/384 = 8.9% [6.4%, 12.1%] | 142/384 = 37.0% [32.3%, 41.9%] | 250/384 = 65.1% [60.2%, 69.7%] |
| 1.5 | 160/384 = 41.7% [36.8%, 46.7%] | 219/384 = 57.0% [52.0%, 61.9%] | 308/384 = 80.2% [75.9%, 83.9%] | 346/384 = 90.1% [86.7%, 92.7%] |

Torso rate std tables (all walking pooled and in-place) are in `summary_grid.md` / `noise_grid.csv`. Real Runs 1–3: all
walking pooled 0.423 / 0.512 rad/s (roll / pitch rate), in-place 0.418 / 0.512 (v2 `gyro_std.csv`). Falls per seed are in
the CSV (`falls_per_seed`). The Wilson interval treats the 384 replays as independent Bernoulli trials; the 32 envs of one
replay share the segment and the 4 segments share the env DR draws, so it does not include that clustering.

## 3. Short-horizon prediction error (`short_horizon*.csv`, `summary_short.md`)

State starts (the v2 / v3 `state_start` initialisation, item 0 of v3 README) from every walk segment of Runs 1–5,
`scripts/run_short.sh` with `scripts/paper_state_v4.py`, rigid vs identified, 8 envs per start, seed 0, **no torso noise**,
horizon 3 s, `FALL_SCENE_NO_RESET=1`. Errors by `scripts/make_short_v4.py`.

- Starts: every 2 s of each walk segment from 2 s on (the script's 'steady' / 'late' grid; 316 starts), plus every 0.5 s in
  the 4 s before each real fall (used only for time to fall); 356 starts in all.
- **Alignment:** the sim state after control step k (k = 0, 1, …) is compared with real log row start + k + 1.
  The 0.1 s numbers depend on this one-sample convention. h = 0.1 s, RMS over the window,
  316 starts, lag 1 (used) vs lag 0 (row start + k): rigid roll 1.78 vs 1.97 deg, pitch 1.55 vs 1.25 deg, roll rate 0.43 vs
  0.52, pitch rate 0.59 vs 0.61 rad/s, joints 1.62 vs 1.72 deg; identified roll 1.40 vs 1.47, pitch 2.34 vs 1.95, roll rate
  0.50 vs 0.62, pitch rate 0.66 vs 0.60, joints 1.50 vs 1.58. With lag 0 the identified pitch rate at 0.1 s is lower than
  rigid (0.60 vs 0.61) instead of higher; the other orderings are the same.
- Metrics: torso roll / pitch (deg; real from the IMU quaternion, sim from the pelvis quaternion), body x / y rate (rad/s; real
  IMU gyro, sim true angular velocity), joint encoder angles (sim = link + c·τ + the same zero offsets as the real log; RMS
  over the 12 joints, and per joint type in the CSV). Per start: RMS over (0, h] per env, then mean over the 8 envs; also the
  RMS over envs of the error at h. A start enters horizon h only if start + h stays inside its walk segment (grid starts end 0.1 s before a real fall, so a window can run past the real fall).
- CI: block bootstrap over starts, non-overlapping blocks of 5 consecutive grid starts within a segment, 2000 resamples,
  percentile 95 %.
- Time to fall: 30 starts (all kinds) within 3 s before a real fall (tilt > 30 deg), 240 env-starts per condition. Sim fall =
  first 50 Hz step with tilt > 30 deg within 3 s (50 Hz, not 600 Hz as v3c).
- The identified model is **worse** than rigid at 0.5 and 1.0 s for every metric and at 0.1 / 0.2 s for pitch, rates; better
  only for roll and joints at 0.1 s (and roll at 0.2 s, overlapping CI).

## 4. Paired fall scene (`paired_fallscene.csv`, `summary_paired.md`)

v3c was **not paired** (item 0.5). The three Run 5 starts (−1.50, −1.25, −1.00 s before the real fall at 219.7214 s; log rows
218.2225 / 218.4613 / 218.7225 s), 64 envs, seed 0, 2.5 s, no noise, were re-run (`scripts/run_paired.sh`):

- `present` and `rigid` without pairing: identical to the v3c runs (falls and states reproduce v3c bit for bit).
- `rigid_paired` (`PAIR=1` in `paper_state_v4.py`): during the reset the compliance switch is on with the compliance values
  set to 0, so the rigid run draws the same per-env compliance-scale random number as `present` and every later draw (DR,
  per-step IMU noise etc.) is the same. Check (`runs/paired/*_rng.npz`): the CPU / CUDA RNG digests after reset and at the
  end are equal for `present` and `rigid_paired`, and the per-env DR tensors after reset differ only in `compl`.
- Fall = pelvis tilt > 30 deg at any 600 Hz state within 2.5 s (as v3c). 2 × 2 table per start (env k rigid vs env k
  present), exact two-sided McNemar test on the discordant pairs.
- The paired rigid counts (1, 0, 9 / 64) differ from the unpaired v3c rigid counts (2, 0, 8 / 64): different DR draws.

## Files

| File | Content |
|---|---|
| `README.md`, `summary.md` | this file; all result tables (= `summary_grid.md` + `summary_short.md` + `summary_paired.md`) |
| `ident_check/<id>/<run>.npz`, `ident_check/FORMAT.md` | item 1 arrays and format |
| `noise_grid.csv` | `compliance_scale_s, noise_scale_g, falls, replays, fall_rate, ci95_lo, ci95_hi, falls_per_seed, std_roll_rate_all, std_pitch_rate_all, std_roll_rate_inplace, std_pitch_rate_inplace, source` |
| `short_horizon.csv` | condition × horizon × metric × statistic (rms_window / err_at_h): mean, CI, n starts |
| `short_horizon_per_start.csv`, `short_horizon_time_to_fall.csv` | per start × h errors; per env-start real / sim time to fall |
| `paired_fallscene.csv` | per start × env: rigid / present fell, fall time after start and relative to the real fall, max tilt (the 2 × 2 tables and McNemar p are in `summary_paired.md`) |
| `runs/` | per-run json and logs (grid, ident, short, paired), paired npz / RNG dumps, B0lin arrays. **Not committed:** `runs/short/*.pkl`, `runs/short/*_rec.npz` (130 MB, the short-horizon trajectories; regenerate with `run_short.sh`) |
| `scripts/` | all scripts named above |

```bash
cd /opt/isaac/projects/humanoid_sim/paper_data/v4
for id in A0 B0 A5 B2 B0lin; do bash scripts/ident_one.sh $id; done
/opt/isaac/IsaacLab-main/.venv/bin/python scripts/make_ident_v4.py
xargs -P 3 -L 1 bash scripts/grid_one.sh < scripts/grid_jobs.txt
/opt/isaac/IsaacLab-main/.venv/bin/python scripts/make_grid_v4.py
bash scripts/run_short.sh && /opt/isaac/IsaacLab-main/.venv/bin/python scripts/make_short_v4.py
bash scripts/run_paired.sh && /opt/isaac/IsaacLab-main/.venv/bin/python scripts/make_paired_v4.py
```
