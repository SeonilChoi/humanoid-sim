# paper_data v6f: own encoder zero offsets for Fig. 10 and the short-horizon table

Request of 12-04 (follow-up to v6e). Two items still used the stored C1–C3 zero offsets (2.62 / 2.59 / 2.36 / 1.56°). Here they
use each condition's own offsets from `v6e/zero_offsets.csv`. Earlier versions are not modified. All numbers are as computed;
nothing was tuned.

## Code and commits

| What | Value |
|---|---|
| humanoid_sim commit when run | `28f255d` (v6e) |
| Sim code | `arti_h1_olaf` `52f82f6d2325b604eaa1cd99cb6a2bebf0f79994` (worktree `/opt/isaac/projects/arti_h1_olaf_52f82f6`, clean) |
| Policy | walk_10 `agent_480000.pt` |
| State-start script | `scripts/paper_state_v6e.py`, byte copy of v6e's (md5 `231ee8a1…`). v6e showed that it reproduces v6c exactly with the stored offsets |
| Renderer | `scripts/render_v3c.py`, byte copy of v6d's = v3c's (md5 `c681a318…`), unchanged |

## 1. Fig. 10 renders from the own-offset run

**Env check** (`env_check.csv`, from `v6e/runs/paired/own/run5_s-1.00_C1.npz`; fall = pelvis tilt > 30° in the 600 Hz record):
- 14 of 64 envs exceed 30°: 0, 9, 17, 22, 26, 29, 33, 36, 45, 47, 50, 51, 54, 63.
- **Env 0 is the lowest-index env that exceeds 30°.** It first does so at state 779, log t 218.7225 + 779/600 = **220.0208 s**,
  which is **+0.299 s** relative to the real fall at 219.7214 s. This confirms the request.
- **Env 0 does not fall over.**
  - Its tilt is above 30° for only 56 states (0.093 s, +0.299 … +0.391 s). It peaks at **31.17°**, recovers, and is
    10.8° at the end of the record (+1.50 s).
  - The env does not terminate. In every still and in the MP4 the robot is upright.
  - For comparison, the v6d compliant env (v6c C1 env 7) peaked at 72° and stayed down.
- Of the 14 envs, 10 end the record lying down (env termination, 70–109° at the end). Envs 22, 26 and 45 end leaning at
  31–44° without termination. Env 0 is the only one that returns below 30°.

**Renders (`render/`)** use the v6d / v3c settings unchanged:
- Fixed rig: azimuth 60° from the initial heading (yaw0 −140.82°), elevation 30°, distance 1.8 m.
- Horizontal FOV 40°, 1600 × 1200, same floor, lights and material.
- Look-at: pelvis xy at t0 and the hip-pitch joint height at t0. For C1 own env 0 that is z = 0.2251 m.
- Each still is the 600 Hz state nearest to 219.7214 s + r (`render/render_*.log`, lines `STILL`). For r = −1.00 that is
  state 0 (+1.1 ms); for every other r it is the state 0.6 ms before.

| Files | What |
|---|---|
| `run5_s-1.00_own_C1_env0_az060_r{-1.00,-0.50,-0.25,+0.00,+0.50,+1.00,+1.50}.png`, `run5_s-1.00_own_C1_env0_az060.mp4` | **as requested**: C1 own env 0. The MP4 covers the whole 2.5 s record at 60 fps (151 frames) |
| `run5_s-1.00_own_C1_env9_az060_r….png`, `…_env9_az060.mp4` | **extra, not requested**: env 9, the lowest-index env that falls and stays down (first > 30° at **+0.969 s**, peak 78.1°, terminated) |

The rigid row stays v6d's C0 env 0 (v6c fix). Its C0 offsets equal the re-estimate, so v6e did not re-run C0.

## 2. Short horizon with own offsets

- **Runs:** `scripts/one_v6f.sh C1|C2|C3` repeats the v6c `short` job (fix placement).
  - Settings: every 2 s of Runs 1–5, 8 envs, seed 0, horizon 3 s, no torso noise, est_z off, PAIR=1, no reset.
  - Code: `paper_state_v6e.py` with `ZERO_DEG` set to the condition's own offsets. The log line `[v6e] ZERO (deg)` confirms the
    offsets used.
- **Pre-fall grid kept:** it stayed in the run so env k's random draws stay those of v6c, and the table does not use it.
  The RNG digests (after reset, end) are identical to v6c fix for C1, C2 and C3. The start lists are identical in all
  11 runs.
- **Table:** `scripts/make_short_v6f.py` builds it from the v6c per-start rows (v6c section 3 code, as in v6e) on the 2 s
  grid (kinds steady + late).
  - The stored columns reproduce v6e `short_horizon_grid_only.csv` ("2 s grid only"): 256 / 256 rows, max |Δ| 5e-5.
  - The own columns reuse the block resamples drawn for the stored column of the same condition, h and metric. So
    own − stored has a paired block-bootstrap CI.
  - C0 has no own run (own = stored).
- **Outputs:** `short_horizon_own.csv` holds all metrics, both statistics (`rms_window`, `err_at_h`) and the per-joint-type
  encoder RMS. `short_horizon_own.md` has the tables.

Main differences, own − stored (RMS over (0, h], [paired 95 % CI]):
- **Roll angle, h = 1.0 s:** lower in all three conditions. C1 −0.20 [−0.23, −0.17]°, C2 −0.24 [−0.28, −0.20]°,
  C3 −0.22 [−0.30, −0.15]°. At h = 0.1–0.2 s the differences are at most ±0.03°.
- **Pitch angle:** higher at every h. At h = 1.0 s: C1 +0.035, C2 +0.059, C3 +0.109°.
- **Encoder RMS:** lower at every h. At h = 1.0 s: C1 −0.08, C2 −0.10, C3 −0.11°.
- **Ordering:** in roll at h = 1.0 s the order is unchanged, C0 2.82 < C3 3.05 < C2 3.36 < C1 3.59°.
  At h = 0.5 s, C0 1.95 is lowest and C2 / C3 own (2.10 / 2.13) have overlapping CIs.

## Deviations and notes

- **Extra env 9 renders:** I rendered env 9 as well because env 0 does not fall in the picture. Which env goes into the
  figure is the authors' decision. Both follow a stated rule: env 0 = "first env with tilt > 30°" (the rule fixed in
  advance); env 9 = "first env that falls and stays down".
- **Sim falls in the short-horizon table:** the count at h = 1.0 s can be lower than at h = 0.5 s. This is because the
  h = 1.0 s set drops one more start (Run 2 92.32 s, late, segment end).
  - Checked for C0: all 8 falls within 0.5 s come from that start (8 / 8 envs). It lies within 1 s of the segment end,
    so it is not in the h = 1.0 s set.
  - The counts are from the v6c code unchanged (`short_horizon_own.md`, last table).
- **Not committed (dev PC only):** `runs/short/own/*.pkl` and `*_rec.npz` (about 190 MB). They are needed to rebuild the
  table; the json, rng and diag files are committed.
- **Not re-run:** the pre-fall grid of the short runs is in the trajectories but not analysed; the request allowed
  skipping it.
