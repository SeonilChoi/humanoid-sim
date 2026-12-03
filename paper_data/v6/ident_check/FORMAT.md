# v6 ident_check: simulated walking with a known compliance allocation (v6 item 3)

One folder per true compliance, one file per real log replayed: `<id>/<run>.npz`, run = 095329 (Run 1), 095641 (Run 2),
100031 (Run 3, two walk segments). Requested: **C2** and **C3**. C0 and C1 are saved the same way (same runs, same random
draws), for reference.

| id | hip_roll | ankle_roll | knee | ankle_pitch | hip_pitch, hip_yaw | rad/(N·m), both legs, fixed (scale range (1, 1)) |
|---|---|---|---|---|---|---|
| C0 | 0 | 0 | 0 | 0 | 0 | |
| C1 | 0.0130 | 0.0057 | 0.0079 | 0.0134 | 0 | |
| C2 | 0.00951 | 0.00989 | 0.0079 | 0.0134 | 0 | |
| C3 | 0.00146 | 0.01946 | 0.0079 | 0.0134 | 0 | |

Simulation: the seed-0, no-torso-noise replay of item 1 (`runs/replay/replay_<id>_none_s0.json`): walk_10, replayed velocity
commands of each real walk segment from the stand → walk switch, 32 envs, start DR level, pushes off, `est_z_offset_range=None`,
built-in series-compliance model (`olaf_env.py` 52f82f6, v4 README item 0.3), no added mismatch. Saved: **envs 0–3** of each
segment (the arrays of the Run 4 / Run 5 segments of the same process are not saved). Each segment k has keys `seg<k>_<name>`;
`joint_names` (12,) gives the joint column order (Isaac Lab order: left_hip_yaw, right_hip_yaw, left_hip_roll, …, right_ankle_roll).
All arrays 50 Hz, sampled after every control step, float32 (`alive` bool), shape (T, 4, …):

| key | shape | content |
|---|---|---|
| `t` | (T,) | s since the segment start (0.02, 0.04, …) |
| `g` | (T, 3) | replayed command (vx, vy, yaw rate) |
| `phase` | (T, 4) | gait phase in [0, 1) |
| `quat_xyzw` | (T, 4, 4) | torso (pelvis = IMU body) orientation in world, **order x, y, z, w** (Isaac Lab 3.x), true sim orientation |
| `gyro_body` | (T, 4, 3) | torso angular velocity in the body frame, rad/s (true sim value) |
| `q_encoder` | (T, 4, 12) | encoder (motor-side) angle, rad = q_link + c·τ |
| `q_link` | (T, 4, 12) | link (output) angle, rad |
| `tau_link` | (T, 4, 12) | joint torque as the driver would report it, N·m: motor PD torque of the last 600 Hz substep (= link torque, massless series spring; without Coulomb friction / armature) |
| `contact` | (T, 4, 2) | foot contact left / right (sim contact sensor, 0 / 1) |
| `alive` | (T, 4) | False from the step the env terminated (fall) on. Unlike v4, a fallen env is **not** reset (it keeps lying), so **mask with `alive`** |

Difference from v4 `ident_check`: the quaternion key is `quat_xyzw` (v4 stored the same x, y, z, w values under the wrong name
`quat_wxyz`); fallen envs are not reset within a segment (pairing, see README).
