# paper_data v6d: Fig. 10 renders from the corrected start (v6c, fix f)

Request of 12-03: replace the simulation rows of the Run 5 fall figure. They were renders of the v3c as-is runs. The new renders
come from the v6c runs with the start fix (f). **No new simulation was run.** The v6c records hold everything the v3c renderer
needs: the 600 Hz root position, quaternion and link joint angles, `dt_600hz` and `start_t`. The renders replay them kinematically.

## Files used

| What | Path |
|---|---|
| Records | `paper_data/v6c/runs/paired/fix/run5_s-1.00_C0.npz` and `…_C1.npz`. Run 5 (log 182228), start t0 = 218.7225 s, 64 envs, 1501 × 600 Hz states (2.5 s), placement fix. Committed in `78f471c` |
| Env selection | `paper_data/v6c/prefall_paired.csv` (rows Run5 / fix / −1.00) |
| Renderer | `scripts/render_v3c.py`, a byte copy of `paper_data/v5/imu_fix/v3c/scripts/render_v3c.py` (md5 `c681a318…`), the script that made the paper's v3c renders. Unchanged |
| Driver | `scripts/render_v6d.sh` |
| Sim code | `arti_h1_olaf` `52f82f6d2325b604eaa1cd99cb6a2bebf0f79994` (worktree `/opt/isaac/projects/arti_h1_olaf_52f82f6`, clean). The asset is `ARTI_H1_KB_CFG` |
| humanoid_sim commit when rendered | `78f471c` |

## Environment selection (rule: rigid = first environment, compliant = first environment that fell)

- **C0 env 0:** did not fall within 2.5 s; max tilt 16.43°.
- **C1 env 7:** confirmed from the data. It is the lowest-index C1 env that fell (tilt > 30° in the 600 Hz record).
  - Envs 0–6 do not fall. Env 0 reaches a max tilt of 28.41°.
  - Env 7 first passes 30° at state 1186, log time 218.7225 + 1186/600 = **219.6992 s**. That is **+0.978 s** relative to the real
    fall at 219.7214 s. Its max tilt is 72.0°.
- C1 fell in 15 / 64 envs: 7, 9, 17, 26, 28, 29, 33, 36, 40, 45, 46, 47, 50, 51, 54.
- **Note:** read as "the earliest fall in time" (the v2 rule), the rule would pick env 51 (+0.214 s), not env 7. Env 7 follows the
  rule as stated in the request (first environment index).

## Renders (`render/`)

- **Stills:** `run5_s-1.00_fix_{C0_env0,C1_env7}_az060_r{−1.00,−0.50,−0.25,+0.00,+0.50,+1.00,+1.50}.png`, 1600 × 1200.
- **Videos:** `run5_s-1.00_fix_{C0_env0,C1_env7}_az060.mp4`, the whole 2.5 s record, 60 fps, 151 frames.
- **Camera, scene, lighting and material:** the v3c settings unchanged.
  - Fixed rig: azimuth 60° from the robot's initial heading (yaw0 = −140.82°), elevation 30°, distance 1.8 m.
  - Horizontal FOV 40° (vertical 30.54°), 1600 × 1200.
  - Look-at: pelvis xy at t0, at the mean height of the two hip-pitch joint origins at t0. C0 env 0: (0, 0, 0.2316) m. C1 env 7:
    (0, 0, 0.2253) m. The paper's v3c renders used 0.2229 (rigid) and 0.2192 (present).
  - Floor: grey 0.80, 20 m. Robot: grey 0.42. Dome light 350 and key light 1200; key-light shadows on; white background.
- **Still time:** each still shows the 600 Hz state nearest to t_fall + r, as in v3c. For r = −1.00 that is state 0 (log t 218.7225 s,
  +1.1 ms). For every other r it is the state 0.6 ms before (`render/render_*.log`, lines `STILL`). The record ends at
  221.2225 s, so +1.50 s (state 1499) is inside the record.

## Check of the renderer against the paper

`check/v3c_present_env0_az060_r+0.00.png` re-renders one paper still (v3c present env 0, r +0.00, az 60) with this script copy and
the v3c record. Compared with the paper's `v5/imu_fix/v3c/render/run5_s-1.00_present_env0_az060_r+0.00.png`:
- mean |Δ| is 0.29 / 255;
- 0.32 % of the pixels differ by more than 8 / 255, with max 53 / 255.

It is not bit-identical. The pixels that differ by more than 8 / 255 (6086) all lie inside the robot / shadow region (rows 349–930, columns 610–1033). The IoU of the dark-pixel masks (any channel < 200) is 0.96. The renderer is the same script and record, so the difference was not traced further. Possible causes are RTX sampling or the Kit / driver state; this is not verified.

## Deviations

- **Video azimuth:** the v3c videos were at azimuth 45°. Here there is one MP4 per environment at **60°**, the figure's azimuth. The
  45° video can be made with the same script (`--video_az 45`) if needed.
- **Real-fall time:** stills are placed relative to 219.7214 s, the v3 / v3c / v6c real-fall time.
