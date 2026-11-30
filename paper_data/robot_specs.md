# ARTI-H1 robot specifications (paper_data, 2026-11-30)

Every value below is read from a file; sources are given per table. Nothing was measured on the hardware for this file.

- Simulation code / robot description: `arti_h1_olaf` commit `52f82f6` (2026-11-22, the real2sim v2 analysis).
  - URDF: `source/arti_h1_olaf/arti_h1_olaf/assets/models/arti_h1/arti_h1.urdf` (md5 `43f9cfa4…`).
    - It is byte-identical to `humanoid_sim/source/humanoid_sim/humanoid_sim/assets/models/arti_h1/arti_h1.urdf`.
    - `reference/robot/arti_h1/arti_h1.urdf` in the same commit differs in file content, but has the same masses, joint origins and axes.
  - The simulator loads the USD converted from this URDF (`arti_h1_new/arti_h1.usd`); the USD masses were not checked against the URDF.
- Controller gains at the time of the logs: `humanoid_controller` commit `fc353ed` (2026-11-21 09:40). It is the last commit before the three logs (09:53, 09:56, 10:00).

## 1. Mass (URDF)

| Link | Mass (kg) | | Link | Mass (kg) |
|---|---|---|---|---|
| pelvis | 5.6261 | | left/right_hip_rotation (hip yaw → hip roll) | 0.0910 each |
| left/right_hip (hip roll → hip pitch) | 1.1321 each | | left/right_thigh (hip pitch → knee) | 0.0997 each |
| left/right_shin (knee → ankle pitch) | 0.5846 each | | left/right_foot_rotation (ankle pitch → ankle roll) | 0.7143 each |
| left/right_foot_link (foot) | 0.1523 each | | trunk, left/right_foot (frames) | 0 |
| **Total** | **11.1741** | | One leg | 2.774 |

In simulation the pelvis mass is randomized by +U(−0.2, 0.2) kg at the start DR level used by the replays.

## 2. Joint axes and leg geometry (URDF, joint origins in the parent frame, m)

| Joint | Parent → child | Origin xyz | Origin rpy | Axis | Limits (rad) | URDF effort (Nm) / velocity (rad/s) |
|---|---|---|---|---|---|---|
| hip_yaw (L) | pelvis → hip_rotation | (0, 0.07, 0.31707) | 0 | (0, 0, −1) | ±0.785 | 23.7 / 30 |
| hip_roll | hip_rotation → hip | (−0.06325, 0, −0.065) | 0 | (−1, 0, 0) | ±0.785 | 23.7 / 30 |
| hip_pitch | hip → thigh | (0.06275, 0.0057, 0) | (0, −0.349, 0) | (0, −1, 0) | −0.349 … 1.222 | 23.7 / 30 |
| knee | thigh → shin | (0, −0.0114, −0.074) | (0, 0.698, 0) | (0, −1, 0) | −1.658 … 0.698 | 23.7 / 30 |
| ankle_pitch | shin → foot_rotation | (0, 0.0024, −0.074) | (0, −0.349, 0) | (0, 1, 0) | −1.222 … 0.349 | 24.0 / 5 |
| ankle_roll | foot_rotation → foot_link | (0.0255, −0.0033, −0.06) | 0 | (1, 0, 0) | ±0.785 | 24.0 / 5 |
| foot frame (fixed) | foot_link → foot | (−0.026, 0, −0.051) | 0 | — | — | — |

Notes:
- The right leg mirrors the left: hip_yaw origin y −0.07 with rpy (0, 0, π); every other origin and axis is identical.
- The joint zero is the −20 / 40 / −20 deg (hip pitch / knee / ankle pitch) pose, built into the origin rpy.

Derived lengths (norms of the origins above):

| Segment | Length (m) |
|---|---|
| Thigh: hip pitch axis → knee axis | 0.0749 |
| Shank: knee axis → ankle pitch axis | 0.0740 |
| Ankle pitch axis → ankle roll axis | 0.0653 (vertical 0.060) |
| Ankle roll axis → foot frame | 0.0572 (vertical 0.051) |
| Ankle height: ankle pitch axis → foot frame, vertical | 0.111 |
| Hip yaw axis spacing (left–right) | 0.140 |

The foot frame is the URDF `*_foot` frame. Whether it lies exactly on the sole was not checked here; the foot collision is a mesh.

## 3. Actuators and gains

### Controller (real robot, `motor.yaml` at fc353ed)

Order = `robot.yaml` motor index = policy joint order.

| Motor id | Joint (L / R) | Driver | Gear ratio | kp, kd (driver units) | **Joint-side kp (Nm/rad)** | **Joint-side kd (Nm·s/rad)** |
|---|---|---|---|---|---|---|
| 1 / 2 | hip_yaw | Unitree, rotor side | 6.33 | 2.0, 0.025 | 80.1 (= 2.0 × 6.33²) | 1.00 |
| 3 / 4 | hip_roll | Unitree, rotor side | 6.33 | 2.0, 0.025 | 80.1 | 1.00 |
| 5 / 6 | hip_pitch | Unitree, rotor side | 6.33 | 2.0, 0.025 | 80.1 | 1.00 |
| 7 / 8 | knee | Unitree, rotor side | 6.33 | 2.5, 0.025 | 100.2 | 1.00 |
| 9 / 10 | ankle_pitch | CubeMars MIT, output side | 36 | 30, 0.5 | 30 | 0.5 |
| 11 / 12 | ankle_roll | CubeMars MIT, output side | 36 | 30, 0.5 | 30 | 0.5 |

Bus periods: Unitree 8000 µs, CubeMars 1000 µs.

### Simulation (nominal PD, `robots/arti_h1.py` at 52f82f6)

Comment there: "real gains x identified scale, 10-23".

| Joint | kp (Nm/rad) | kd (Nm·s/rad) | Effort limit (Nm) | Velocity limit (rad/s) |
|---|---|---|---|---|
| hip_yaw | 80.14 | 1.152 | 23.7 | 30 |
| hip_roll | 72.13 | 1.302 | 23.7 | 30 |
| hip_pitch | 72.13 | 1.002 | 23.7 | 30 |
| knee | 100.17 | 1.302 | 23.7 | 30 |
| ankle_pitch | 30.0 | 0.3 | 24.0 | 5 |
| ankle_roll | 27.0 | 0.4 | 24.0 | 5 |

In the replays these kp are multiplied per episode by U(0.8, 0.95), and kd by U(0.9, 1.1); this is the start DR level printed in every run log.

**Note for the manuscript (Sec. 2.1).** It states joint-side kp 72, 72, 100, 30, 27 for hip roll, hip pitch, knee, ankle pitch and ankle roll. These are the **simulation** nominal values above. The robot controller's joint-side gains in the 11-21 recordings were 80.1, 80.1, 100.2, 30 and 30.

## 4. Simulation actuator and disturbance model used in the replays (52f82f6, start DR level 0)

| Item | Value |
|---|---|
| Physics / policy rate | 600 Hz / 50 Hz (decimation 12) |
| Target chain per physics step | first-order hold → slew limit 5.24 rad/s → 37.5 Hz first-order low-pass |
| Actuator transport delay | hip_yaw / hip_roll / hip_pitch / knee 19 ms; ankle_pitch / ankle_roll 18 ms (log: "delay 18.5 ms mean") |
| Delay jitter | per-env U(−2, 2) ms at level 0 (final range ±6 ms); + 0–1 control step redrawn every step |
| Extra lag | hip_roll 10 ms, ankle_pitch 8 ms at the final DR; **0 in the replays** (curriculum not started) |
| Armature (kg·m²) | hip_yaw 0.005, hip_roll 0.005, hip_pitch 0.0, knee 0.01, ankle_pitch 0.02, ankle_roll 0.02; × U(0.9, 1.1) per env |
| Coulomb friction (Nm) | hip_yaw 0.2, hip_roll 0.15, hip_pitch 0.1, knee 0.1, ankle_pitch 0.3, ankle_roll 0.2; × U(0.4, 0.6) per env |
| Ground friction | static U(0.7, 1.0), dynamic U(0.6, 0.9) |
| Pelvis CoM offset | ±5 mm per axis |
| IMU gyro | noise 0.01 rad/s, bias U(−0.01, 0.01) rad/s, +0–1 step delay |
| **Series compliance c (rad/Nm)** | hip_roll 0.0211, ankle_pitch 0.0164, hip_pitch 0.0063, knee 0.0057, ankle_roll 0.0028, hip_yaw 0 |
| Compliance model | the motor PD acts on the encoder angle q_e = q_link + c·τ, so the link sees kp/(1 + kp·c); the policy observes q_e |
| Compliance scale | per episode U(lo, hi) × c; this study fixes lo = hi (0, 0.5, 0.75, 1.0, 1.25). The 11-22 runs used U(0.7, 1.3) |
| Torso torque noise | std (1.5, 2.0, 1.0) Nm about body x, y, z, bands (3–12, 3–12, 0.5–5 Hz), per-episode scale U(0.5, 1.75). The 11-22 state-start runs used std (2.0, 2.5, 2.0) Nm |
| Estimator height drift DR | present in 52f82f6 (offset U(−0.12, 0.01) m, drift U(−0.002, 0.0005) m/s) but added at 08:03 UTC on 11-22, after the cited 11-22 runs; **disabled in every paper_data run** (`cfg.est_z_offset_range=None`) |

Equivalent spring stiffness 1/c at scale 1: hip_roll 47, ankle_pitch 61, hip_pitch 159, knee 175, ankle_roll 357 Nm/rad.
