# paper_data v6b: the initial transient of the starts from real states

Started 2026-12-03 02:00 KST. Earlier versions were not modified. Items 1 (diagnosis) and 2 (fix and re-runs) are done.
Code: arti_h1_olaf 52f82f6 (sim), humanoid_sim 302fade + this folder.

## Cause (item 1.4)

**At the start the feet's collision meshes are placed below the ground.** The start code (`paper_fall_scene_v3.py` /
`paper_state_v4.py`, the same in the v5 imu_fix and v6 copies) moves the torso down until the **sole centre** of the lower
foot (`_foot_positions()`, the point (−0.026, 0, −0.051) m in the foot link) is 1 mm above the ground. The feet are not
flat in the start pose (log joint angles + zero offsets [− c·τ]), so an edge of the sole is lower than the centre. The
collision mesh of the foot link (`left/right_foot.STL`, sole at z = −0.051 m, x −0.087 … +0.035 m, y ±0.046 m) then
reaches **0.4–10.3 mm below the ground**, in all 13 tested starts and both conditions (variant a below). In the first physics step PhysX
pushes it out: contact forces 0.5–5.3 kN per foot, joint velocities up to 30 rad/s, and the torso rate impulse of the
request. The other foot (placed by the log kinematics) is also below the ground at Run 5 −1.50 s in both conditions (both feet −7 to −10 mm)
and at 095329 19.38 s in present (−0.8 / −1.7 mm).

Evidence (`diag/summary_diag.md`, medians over 8 envs):

- **Reproduction.** Run 5 start 218.7225 s (−1.00 s), variant a: window rate over the first 1.7 ms present
  +10.77 / +2.74 / +4.19 rad/s, rigid +16.98 / +3.09 / +7.12 (request, from the v5 imu_fix 64-env runs: 10.8 / 2.7 / 4.1 and
  17.0 / 3.2 / 7.1); first 10 ms present +3.55 / +0.54 / +0.59 (request 3.56 / 0.57 / 0.59). Logged gyro at that row
  +0.25 / +0.33 / −1.27.
- **Only the geometry changes the impulse.** b (root velocity written last) and e (zero root and joint velocity) leave it
  as it is (218.72 present: +10.78 / +10.45 roll). c (no −c·τ) and d (clearance 0 / 3 mm) change it only through the foot height: the impulse
  follows the lowest-vertex depth (218.72 present: d3 −3.1 mm → +4.90 roll; a −5.1 mm → +10.77; d0 −6.1 mm → +12.82;
  c −7.7 mm → +16.28, the same as rigid a −7.7 mm → +16.98).
- **Placing the lowest collision vertex 1 mm above the ground removes it (variant f, added).** All starts: contact force 0 at step 1,
  max |q̇| about 2 rad/s (a: 5–32), and the 1.7 ms rate equals the logged gyro (218.72: +0.17 / +0.29 / −1.31 vs logged
  +0.25 / +0.33 / −1.27; Runs 1–3 pooled median |rate − logged gyro| 0.02 / 0.02 / 0.01 rad/s rigid, 0.03 / 0.02 / 0.01
  present, vs a 1.23 / 1.03 / 0.93 and 1.71 / 0.59 / 0.66).
- **The size of the impulse depends on the condition.** The −c·τ correction changes the foot pose, so the penetration
  and the impulse differ between rigid and present at the same start (218.46: rigid −8.5 mm, roll −15.6 rad/s; present
  −2.7 mm, −0.7 rad/s). Rigid vs present comparisons from these starts (v3, v3c, v4 item 4, v6 items 2 and 4) therefore
  include a different start disturbance per condition as well as the compliance itself.

What f does not do: it does not make the start match the robot. With f the lower foot stands on its lowest edge,
and in double-support starts the other foot is up to 13 mm above the ground (the log contact flags say both in contact).
That foot-pose mismatch comes from the start state itself (encoder zero offsets, compliance correction). f was not tuned.

## 1. Diagnosis runs

`scripts/diag_v6b.py` (start code copied from `v6/scripts/paper_state_v6.py`, one switch per variant), `scripts/run_diag.sh`,
tables `scripts/make_diag_v6b.py`.

- Sim arti_h1_olaf 52f82f6 (v1–v6), policy walk_10 (as v2–v6), start DR level, no torso noise, `est_z_offset_range=None`, seed 0.
- Conditions: rigid (`joint_series_compliance={}`, `PAIR=1`) and present (= v6 C1: hip_roll 0.0130, ankle_roll 0.0057,
  knee 0.0079, ankle_pitch 0.0134, scale 1).
- Starts (log rows nearest to these times): Run 5 (182228) 218.22 / 218.46 / 218.72 s (−1.50 / −1.25 / −1.00 s before
  219.7214 s); 10 walking starts of Runs 1–3, every 20 s from 10 s after each walk-segment start, kept if ≥ 4 s before
  the segment end: 095329 19.38, 39.38; 095641 26.32, 46.32, 66.32, 86.32; 100031 11.58, 31.58, 51.58, 80.12.
- 8 envs per start (envs 0–7), all 13 starts in one batch. Horizon 0.1 s = 60 physics steps (600 Hz), policy closed loop.
- Variants: a as now; b root velocity written again after every other write; c without −c·τ (present only); d0 / d3
  sole-centre clearance 0 / 3 mm (1 mm = a); e zero root and joint velocity (the IMU gyro delay line gets the written zero
  rate); f (added) lowest collision-mesh vertex of either foot at 1 mm. Before every variant the RNG is reseeded and the
  env is reset, so all variants of a condition get the same DR draws.
- Recorded per physics step: root (pelvis) quaternion (x, y, z, w), position, body-frame angular / linear velocity,
  joint positions / velocities / applied torques, net contact force of each foot link (ContactSensor), lowest
  collision-hull vertex height and sole-centre height of each foot. Logged references: imu_g, obs_9..11, attitude, contact
  flags and phase at the start row and the next 5 rows.
- "Window rate" = rotation vector of q(0)⁻¹ q(t) / t, the mean body rate over (0, t] (as in the request); t = 1 / 6 / 30
  steps = 1.7 / 10 / 50 ms.
- Deviation: a ContactSensor was added to measure the contact forces (`activate_contact_sensors` on the robot spawn). It only
  reports contacts and does not change the dynamics. The variant-a numbers match the request's numbers from runs without the sensor (above).
- Penetration is measured on the foot-link collision mesh (convex hull of the STL, 465 vertices), not on the env's sole
  rectangle (±57 × ±45 mm). The foot-rotation link mesh is not included.

Files: `diag/diag_{rigid,present}.npz` (all arrays, keys `<variant>::<quantity>` with shape (61 steps, 104 envs, …), and
`log<j>::…` for the logged references), `diag/per_step_{rigid,present}.csv.gz` (one row per variant × env × step),
`diag/diag_rates.csv` (per start × variant × condition), `diag/summary_diag.md`.

## 2. Fix and re-runs (12-03 02:18–02:57)

**Fix:** variant f, applied the same way to rigid and present. Each env lowers its torso until the lowest collision-hull
vertex of its own two feet, in its own written pose, is 1 mm above the ground. `scripts/paper_state_v6b.py` with `FIX_FEET=1`;
the only code change is this placement line. Policy, DR, compliance, noise, fall criteria, seeds, env counts and starts
are unchanged.

**as-is vs fix** are run with the same script (`FIX_FEET` unset / set). Side-by-side tables are in **`summary.md`**.
`scripts/one_v6b.sh`, `scripts/jobs_v6b.txt`, `scripts/run_all_v6b.sh`, `scripts/make_tables_v6b.py`.

- **Reproduction of the earlier runs (as-is).** Run 5 paired starts: the 600 Hz pelvis quaternions equal the v5 imu_fix
  v4 paired runs exactly (all 6, max |Δ| = 0). Short horizon: rigid equals v6 `short_C0` and present equals v6 `short_C1`
  and imu_fix v4 `sh_present` exactly. So the contact sensor and diagnostics added here do not change the simulation.
- **Contact and first rate (`start_diag.csv`, summary section 4).** With the fix the first-step contact force is 0 at every
  start of every run (as-is: > 0 at 3 / 3, 324–350 / 356, 29–30 / 30 starts). The median |1.7 ms rate − logged gyro| over
  starts is 0.06–0.09 rad/s, against 4.1–17.9 rad/s as-is. With the fix, two Table VI starts still differ by 0.83 and
  1.19 rad/s with no contact (095641 91.96, 182228 218.62); the largest short-horizon difference is 1.17 rad/s. Not investigated further.

### Results (numbers from `summary.md`)

| item | as-is | fix |
|---|---|---|
| Run 5 −1.50 s rigid / present (k/64), McNemar p | 1 / 5, 0.125 | 0 / 7, 0.0156 |
| Run 5 −1.25 s | 0 / 6, 0.031 | 1 / 6, 0.0625 |
| Run 5 −1.00 s | 8 / 39, 9.3e-10 | 1 / 15, 1.2e-4 |
| Run 5 −1.00 s present fall time rel. real fall, median (range) | +0.263 (+0.181 … +1.128) s | +0.968 (+0.214 … +1.129) s |
| Table VI pre-fall, rigid / present (no noise; 720 env-starts each) | 0.1 % / 12.2 % | 0.3 % / 12.4 % |
| Table VI pre-fall, rigid_tt / present_tt | 0.7 % / 18.5 % | 1.4 % / 17.8 % |
| Short horizon roll RMS h 0.1 s, rigid / present (deg) | 1.79 / 1.39 | 0.98 / 0.76 |
| Short horizon roll RMS h 1.0 s, rigid / present (deg) | 3.01 / 4.31 | 2.82 / 3.79 |
| Short horizon pitch RMS h 0.1 s, rigid / present (deg) | 1.57 / 2.35 | 1.71 / 2.19 |

### Other foot height (limitation)

With the fix the lower foot stands on its lowest edge, so the other foot is lifted. At starts where the log says both feet
are in contact (contact flags 11), its lowest vertex is above the ground by (median / p90 / max):
- short horizon (319 starts): rigid 5.5 / 9.6 / 21.1 mm, present 3.0 / 6.0 / 15.1 mm;
- Table VI starts (10 starts): rigid 3.6 / 10.1 / 15.4 mm, present 3.8 / 10.3 / 10.9 mm;
- Run 5 paired starts (2 starts): −1.50 s rigid 2.5, present 4.3 mm; −1.00 s rigid 13.4, present 9.4 mm.

At single-support starts (01 / 10) the other foot is the swing foot, 18–41 mm up. The log does not give the swing-foot
height, so this was not checked. Per start: summary section 4, `start_diag.csv` (`other_foot_mm`, `log_contact`).

### Deviations

- **Table VI** is re-run under the v4 start code, not with the published v1 / v2 runs. Differences:
  - Runs 1–5 (v1 / v2: Runs 1–3), 30 starts per seed: the real falls of 095329, 095641, 100031, 180211 and 182228
    (tilt > 20°, as the start script defines them), 0.5–3.0 s before each, every 0.5 s.
  - The IMU delay-line fill, rigid with `PAIR=1`, and no reset after a fall.
  - Conditions rigid / present / rigid_tt / present_tt, with the v1 / v2 state-start noise (2.0, 2.5, 2.0) N·m. The
    noise scale range is the cfg default, as in v1 / v2.
  - So the "as-is" column is this re-run, not the manuscript's Table VI numbers.
- **Rigid uses `PAIR=1` in all three items**, so that rigid and present can be paired. This includes the short horizon,
  where the imu_fix v4 rigid run did not use it.
- **Run 1 / 2 / 3 / 4 real falls (tilt > 20° rows)** are 62.40, 92.46, 84.14 and 300.02 s, and Run 5 is 219.12 s. These
  define the pre-fall starts. The paired starts and fall times use 219.7214 s (tilt > 30°), as v3c / v4.
- Two runs were re-run: one started while the script was being edited (NameError), and one Kit start-up crash (exit 139).
  Paired outputs made before the per-step first-100-ms record was added were deleted and re-run.

**Fig. 10 data:** `runs/paired/fix/run5_s-1.00_{rigid,present}.npz` (v4/paired format: `root_quat_xyzw_600hz`, x, y, z, w,
1501 × 64; also `root_pos_600hz`, `joint_pos_link_600hz`, `alive`, …). The first 100 ms per physics step are in `…_diag.npz`,
keys `first100ms_{quat,angvel_b,linvel_b,fc,low,qvel,qpos,torque}`, 60 steps × 64 envs. The as-is versions are in `runs/paired/asis/`.

## Files not committed (kept on the dev PC under `paper_data/v6b/runs/`)

- `runs/short/*/*_rec.npz`, `runs/short/*/*.pkl` and `runs/tab6/*/*_rec.npz`: large; the per-start tables built from them are committed.
- `runs/paired/*/*.npz`, `runs/short/*/*_diag.npz` and `runs/tab6/*/*_diag.npz` (except `*_rng.npz`): the same arrays as the C0 (rigid) /
  C1 (present) files in `paper_data/v6c/runs/` (checked 12-03, all keys equal). Use the v6c copies, e.g. Fig. 10:
  `v6c/runs/paired/fix/run5_s-1.00_{C0,C1}.npz`.
