# paper_data v3c: Run 5 starts before the real fall with 64 envs, frames matched to the real video times

Generated 2026-12-02 (runs 06:38–06:40 KST, renders 06:40–06:43 KST). Every number comes from the runs listed here; nothing was estimated or
tuned. v1, v2 and v3 were not changed.

## 1. What was run

| Item | Value |
|---|---|
| Simulation code | `arti_h1_olaf` commit `52f82f6d2325b604eaa1cd99cb6a2bebf0f79994` (worktree, as v1–v3) |
| humanoid_sim commit when run | `56e66cf` (v3); v3c is added by the commit that carries this README |
| Script | `scripts/paper_fall_scene_v3.py` = v3's script, byte-identical (md5 `593923c0…`) |
| Policy | walk_10 `logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt` (md5 `335c11d1…`) = robot `agent_olaf_walk_smooth_480000.onnx` up to the ±1 clip (v3 README) |
| Log | Run 5, `data/real_logs/arti_h1_olaf_run_20261201_182228.csv` (as v3) |
| Conditions | `rigid` (c = 0) and `present` (hip_roll 0.0130, ankle_pitch 0.0134, knee 0.0079, ankle_roll 0.0057, hip_pitch 0 rad/Nm, scale fixed 1), torso noise 0 — the v3 strings (`scripts/run_v3c.sh`); compliance and noise asserted per run from the saved `v3_compl` / `v3_tt_std` |
| Envs / seed / horizon | **64** envs per start and condition, `cfg.seed = 0`, 2.5 s |
| Everything else | as v3: start DR level, pushes off, `est_z_offset_range=None`, real state copied at the start row, real g sequence (then held at the last logged value, (0, 0, 0)), `FALL_SCENE_NO_RESET=1` |

Starts (log row nearest to the requested time, `SS_AT`):

| requested | log row t (s) | rel. real fall (219.7214 s) |
|---|---|---|
| 218.22 | 218.2225 | −1.4989 s |
| 218.47 | 218.4613 | −1.2601 s |
| 218.72 | 218.7225 | −0.9989 s |

The −1.50 and −1.00 starts are the same rows as v3's main and t0 + 0.5 starts.

**Deviation / note: the env count changes the draws.** With 64 envs, envs 0–7 are not the v3 envs 0–7: the start
state (step 0) is identical, but the trajectories already differ after the first control step (root quaternion difference
1e-3 at substep 12, up to 0.1–0.8 at 2.5 s). The per-env torso-noise scales happen to coincide for envs 0–7, but the other
DR draws (and/or the GPU solver with a different env count) differ. So v3c env k ≠ v3 env k; e.g. at −1.50 s present env 0
falls here, while v3 present env 0 did not.

## 2. Fall definition

As v3: pelvis tilt (angle between body z and world z) > 30 deg at any 600 Hz state within 2.5 s. `fall_time_after_start_s`
= first such state after the start row; `fall_time_rel_real_s` = start row time + that − 219.7214 s (negative = earlier
than the real robot). For reference, env terminations (v1 / v2 criterion, not used for the counts): −1.50 rigid 2,
present 4; −1.25 rigid 0, present 6; −1.00 rigid 4, present 41.

## 3. Results (k/64; Wilson 95 % CI; details in `summary.md`)

| start | rigid | present |
|---|---|---|
| −1.50 s | 2/64 = 3.1 % (0.9–10.7 %) | 7/64 = 10.9 % (5.4–20.9 %) |
| −1.25 s | 0/64 = 0.0 % (0.0–5.7 %) | 6/64 = 9.4 % (4.4–19.0 %) |
| −1.00 s | 8/64 = 12.5 % (6.5–22.8 %) | 43/64 = 67.2 % (55.0–77.4 %) |

Fall time relative to the real fall, median (range): −1.50 rigid −0.313 (−0.329 … −0.297), present +0.196 (−0.531 … +0.936);
−1.25 present +0.094 (−0.325 … +0.223); −1.00 rigid +0.216 (−0.212 … +0.886), present +0.253 (+0.189 … +1.061).
Some env indices fall from several starts (present env 0, 5, 14, 29), consistent with their DR draw mattering.

## 4. Render selection (rule fixed in the request, applied by `make_tables_v3c.py` → `render_select.json`)

- `present`: lowest-index env that falls; `rigid`: env 0, plus the lowest-index non-falling env if env 0 falls.
- Rendered starts: −1.50 s and −1.00 s (the request lists frames for these two; −1.25 s has counts only).

| start | cond | env picked | result |
|---|---|---|---|
| −1.50 s | present | 0 (lowest falling) | falls 1.723 s after start = **+0.224 s** rel. real fall |
| −1.50 s | rigid | 0 | does not fall, max tilt 21.52 deg (env 0 did not fall, so no second env) |
| −1.00 s | present | 0 (lowest falling) | falls 1.252 s after start = **+0.253 s** rel. real fall |
| −1.00 s | rigid | 0 | does not fall, max tilt 22.25 deg (no second env) |

(For −1.25 s the rule would give present env 0, +0.115 s, and rigid env 0, max tilt 16.47 deg; not rendered.)

## 5. Renders

- Kinematic replay of the recorded 600 Hz states; camera, scene and material exactly as v3 (`scripts/render_v3c.py` =
  v3 `render_v3.py` with only the still-time selection changed): fixed camera, perspective, horizontal FOV 40°,
  1600 × 1200, elevation 30°, distance 1.8 m, look-at = pelvis xy at the start and the hip-pitch joint height at the start,
  azimuth from the initial pelvis heading (0° = front, counterclockwise from above); floor grey 0.80, robot grey 0.42.
- Azimuths 45° (main), 30° and 60°.
- Frame times relative to the real fall: −1.50 start: −1.50, −1.00, −0.50, −0.25, 0.00, +0.50 s; −1.00 start: −1.00, −0.50,
  −0.25, 0.00, +0.50 s. Each frame is the 600 Hz state nearest to log time 219.7214 + r (offset −0.6 ms for every frame except the first;
  the first frame of each start is the start state itself, 1.1 ms after −1.50 s / −1.00 s; listed in `render/render_*.log`).
- **Azimuth reference differs between the two starts.** As in v3, azimuth 0 is the pelvis heading at the start, and the robot
  is turning (g2 = −0.40 rad/s): yaw0 = −124.89° world at the −1.50 s start, −140.82° at the −1.00 s start. So azimuth 45° of
  the −1.00 s renders looks from a world direction 15.93° clockwise (seen from above) of azimuth 45° of the −1.50 s renders;
  a fixed real camera corresponds to −1.50 s az 45° ≈ −1.00 s az 61°. Look-at height: 0.2153 / 0.2173 m (−1.50 present /
  rigid), 0.2192 / 0.2229 m (−1.00 present / rigid). Look-at xy = pelvis xy at each start.
- Files: `render/run5_s<start>_<cond>_env<k>_az<deg>_r<time>.png`; `render/run5_s<start>_<cond>_env<k>_az045.mp4`
  (60 fps, whole 2.5 s from the start, H.264).

## 6. Files and commands

| File | Content |
|---|---|
| `fall_stats_v3c.csv` | `run, start, t0, condition, env, fell, fall_time_after_start_s, fall_time_rel_real_s, max_tilt_deg` (384 rows) |
| `summary.md` | k/64, rates, Wilson CI, fall-time median / range and per env, max tilt of non-falling envs, render selection |
| `render_select.json` | envs picked by the rule |
| `runs/` | per run npz (50 / 600 Hz states, `v3_*` settings), json, logs, `run_v3c.out` |
| `scripts/` | `run_v3c.sh`, `paper_fall_scene_v3.py`, `make_tables_v3c.py`, `render_v3c.py`, `render_v3c.sh` |

```bash
cd /opt/isaac/projects/humanoid_sim
bash paper_data/v3c/scripts/run_v3c.sh
/opt/isaac/IsaacLab-main/.venv/bin/python paper_data/v3c/scripts/make_tables_v3c.py
bash paper_data/v3c/scripts/render_v3c.sh
```
