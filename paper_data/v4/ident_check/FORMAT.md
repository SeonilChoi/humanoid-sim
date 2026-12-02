# ident_check: simulated walking for the encoder–IMU identification test (v4 item 1)

One folder per condition, one file per real log replayed: `<id>/<run>.npz`, run = 095329 (Run 1), 095641 (Run 2),
100031 (Run 3, two walk segments). Each segment k of that log has the keys `seg<k>_<name>`; `joint_names` (12,) gives the
joint column order (Isaac Lab order: left_hip_yaw, right_hip_yaw, left_hip_roll, …, right_ankle_roll).

Simulation: walk_10 policy, replayed velocity commands of the real segment (from the stand → walk switch), 32 envs, seed 0,
start DR level, pushes off, no torso noise, `cfg.est_z_offset_range=None` — the v2 replay settings. Saved: **envs 0–3**.
All arrays 50 Hz, sampled after every control step, float32 (`alive` bool), shape (T, 4, …):

| key | shape | content |
|---|---|---|
| `t` | (T,) | s since the segment start (0.02, 0.04, …) |
| `g` | (T, 3) | replayed command (vx, vy, yaw rate) |
| `phase` | (T, 4) | gait phase in [0, 1) |
| `quat_wxyz` | (T, 4, 4) | torso (pelvis = IMU body) orientation in world, **order w, x, y, z**, true sim orientation (+ A1 / A2 perturbations) |
| `gyro_body` | (T, 4, 3) | torso angular velocity in the body frame, rad/s (true sim value; delayed in A2 / B1) |
| `q_encoder` | (T, 4, 12) | encoder (motor-side) angle, rad = q_link + motor-side offset of the model (c·τ for compliance, backlash offset for A5) |
| `q_link` | (T, 4, 12) | link (output) angle, rad |
| `tau_link` | (T, 4, 12) | joint torque as the driver would report it, N·m: the motor PD torque of the last 600 Hz substep (= link torque, massless series element; without Coulomb friction / armature); scaled in A3 |
| `contact` | (T, 4, 2) | foot contact left / right (sim contact sensor, 0 / 1) |
| `alive` | (T, 4) | False from the step the env terminated (fall) on; after that the env was reset, so **mask with `alive`** |

Conditions:

| id | joints | measurement / model change | how |
|---|---|---|---|
| A0 | rigid | none | sim run; identical to `paper_data/v2/replay_raw/*_rigid.npz` (checked, max diff 0) |
| A1 | rigid | IMU roll / pitch white noise 0.002 rad per sample + bias random walk 0.01 rad/√s | A0 arrays, perturbed (roll / pitch of the ZYX Euler angles, yaw kept, quaternion rebuilt; walk starts at 0 each segment; independent per env / segment / axis; numpy seed 20261202) |
| A2 | rigid | IMU 20 ms late relative to encoders | A0 arrays, `quat_wxyz` and `gyro_body` shifted by 1 sample (first sample repeated) |
| A3_tau0.8 / A3_tau1.2 | rigid | reported torque × 0.8 / × 1.2 | A0 arrays, `tau_link` scaled |
| A4 | — | compliant sole / foot rocking | **not done**, see README |
| A5 | rigid | backlash ±0.5° at hip roll and ankle pitch | sim run with a dead-zone model (README) |
| B0 | identified compliance | none | sim run; identical to `paper_data/v2/replay_raw/*_present.npz` (checked, max diff 0) |
| B1 | identified | A1 + A2 | B0 arrays delayed by 1 sample, then the same noise realisation as A1 |
| B2 | identified, nonlinear | incremental c doubles above \|τ\| = 5 N·m | sim run (README) |
| B3 | — | identified + foot rocking | **not done**, see README |

A1, A2, A3 and B1 change only the saved measurements: their motion is exactly that of A0 / B0 (the policy saw the
unperturbed sim sensors). A5 and B2 are new simulations (the policy sees their encoder angles).
In A5 / B2 some envs 0–3 fall: B2 100031 segment 0 envs (2 of 4); see `alive`.
