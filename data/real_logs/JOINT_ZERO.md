# Joint zero of these logs

All logs were recorded with the -20 / 40 / -20 deg URDF zero of hip_pitch / knee / ankle_pitch. On 2026-12-15 the
`pos_*` and `q_des_*` columns of those joints were shifted to the -45 / 90 / -45 deg zero of the current
`assets/models/arti_h1/arti_h1.urdf` (same physical pose):

| joint | added to q [rad] |
|---|---|
| hip_pitch | -0.4363323 |
| knee | +0.8726646 |
| ankle_pitch | +0.4363323 |

Every other column is unchanged: `obs_*` and `action_*` are relative to the default pose, and velocities, torques,
temperatures, IMU and estimator columns do not depend on the joint zero. Do not apply the shift twice.
