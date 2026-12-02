"""v4 item 3: short-horizon prediction error of state starts (paper_state_v4.py TRAJ pickles), rigid vs identified compliance.
Sim state after control step k (k = 0..) is compared with the real log row start + k + 1 (both 50 Hz).
Error metrics per start (8 envs): RMS over the window (0, h] per env, then mean over envs; also the RMS over envs of the error
at time h. Angles: torso roll / pitch (deg) from the IMU quaternion (real) and the pelvis quaternion (sim); rates: body x / y
gyro (rad/s); joints: encoder angles (sim: link + c tau + homing offset = what the controller logs), RMS over the 12 joints (deg).
Starts used for errors: the 2 s grid ('steady' / 'late'; every 2 s of each walk segment from 2 s on, up to 0.1 s before the
real fall of that segment); a start enters horizon h only if start + h stays inside its walk segment.
Intervals: block bootstrap over starts (non-overlapping blocks of 5 consecutive grid starts within a segment, 2000 resamples,
percentile 95 %). Time to fall: starts within 3 s before a real fall (tilt > 30 deg), all start kinds (2 s grid + 0.5 s
pre-fall grid), sim fall = first step with tilt > 30 deg (horizon 3 s)."""
import pickle, numpy as np, pandas as pd
PD = "/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v4"; L = "/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_"
LOGS = ["20261121_095329", "20261121_095641", "20261121_100031", "20261201_180211", "20261201_182228"]
RUNNAME = {"095329": "Run1", "095641": "Run2", "100031": "Run3", "180211": "Run4", "182228": "Run5"}
HS = [0.1, 0.2, 0.5, 1.0]; DT = 0.02; JT = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"]
# real falls per segment (same segmentation as the script: runs of olaf_walk == 1, in log order)
segfall = []
for f in LOGS:
    d = pd.read_csv(f"{L}{f}.csv"); w = d.olaf_walk.values; ch = np.r_[0, np.flatnonzero(np.diff(w)) + 1, len(d)]
    for a, b in zip(ch[:-1], ch[1:]):
        if w[a] != 1: continue
        x = d.iloc[a:b]; qx, qy = x.imu_qx.values, x.imu_qy.values; n2 = (x[["imu_qw", "imu_qx", "imu_qy", "imu_qz"]].values ** 2).sum(1)
        tl = np.degrees(np.arccos(np.clip(1 - 2 * (qx * qx + qy * qy) / n2, -1, 1))); i = np.flatnonzero(tl > 30)
        segfall.append(int(i[0]) if len(i) else None)
rng = np.random.default_rng(0)
per, ttf = [], []
for cond in ("rigid", "present"):
    T = pickle.load(open(f"{PD}/runs/short/sh_{cond}.pkl", "rb")); names = T["names"]
    jidx = {jt: [names.index(f"{s}_{jt}") for s in ("left", "right")] for jt in JT}
    for st in T["starts"]:
        run = RUNNAME[st["log"]]; fall = segfall[st["seg"]]
        tiltS = np.degrees(np.arccos(np.clip(np.cos(np.radians(st["sim_R"])) * np.cos(np.radians(st["sim_P"])), -1, 1)))  # (H, 8)
        if fall is not None and 0 < fall - st["row"] <= 3.0 / DT + 1e-9:
            for e in range(tiltS.shape[1]):
                k = np.flatnonzero(tiltS[:, e] > 30)
                ttf.append(dict(cond=cond, run=run, seg=st["seg"], start_t=st["t"], kind=st["kind"], real_time_to_fall_s=round((fall - st["row"]) * DT, 3),
                                env=e, sim_fell=int(len(k) > 0), sim_time_to_fall_s=round((k[0] + 1) * DT, 3) if len(k) else np.nan))
        if st["kind"] not in ("steady", "late"): continue
        for h in HS:
            n = int(round(h / DT))
            if st["row"] + n > st["seg_end_row"]: continue
            E = {"roll_deg": st["sim_R"][:n] - st["real_R"][1:n + 1, None], "pitch_deg": st["sim_P"][:n] - st["real_P"][1:n + 1, None],
                 "roll_rate_rad_s": st["sim_gx"][:n] - st["real_gx"][1:n + 1, None], "pitch_rate_rad_s": st["sim_gy"][:n] - st["real_gy"][1:n + 1, None]}
            qe = np.degrees(st["sim_q"][:n] - st["real_q"][1:n + 1, None, :])  # (n, 8, 12)
            row = dict(cond=cond, run=run, log=st["log"], seg=st["seg"], start_t=st["t"], kind=st["kind"], h=h,
                       sim_fell_by_h=int((tiltS[:n] > 30).any(0).sum()))
            for k_, v in E.items():
                row[f"{k_}_rms_window"] = float(np.sqrt((v ** 2).mean(0)).mean()); row[f"{k_}_err_at_h"] = float(np.sqrt((v[-1] ** 2).mean()))
            row["joints_enc_deg_rms_window"] = float(np.sqrt((qe ** 2).mean((0, 2))).mean()); row["joints_enc_deg_err_at_h"] = float(np.sqrt((qe[-1] ** 2).mean()))
            for jt, jj in jidx.items(): row[f"{jt}_enc_deg_rms_window"] = float(np.sqrt((qe[..., jj] ** 2).mean((0, 2))).mean())
            per.append(row)
P = pd.DataFrame(per); P.to_csv(f"{PD}/short_horizon_per_start.csv", index=False, float_format="%.5g")
MET = ["roll_deg", "pitch_deg", "roll_rate_rad_s", "pitch_rate_rad_s", "joints_enc_deg"]
out = []
for (cond, h), x in P.groupby(["cond", "h"]):
    x = x.sort_values(["log", "seg", "start_t"]).reset_index(drop=True)
    blk = (x.groupby(["log", "seg"]).cumcount() // 5).astype(str) + "_" + x.log + "_" + x.seg.astype(str)
    bids = blk.unique(); members = [np.flatnonzero(blk.values == b) for b in bids]
    for m in MET + [f"{jt}_enc_deg" for jt in JT]:
        for kind in ("rms_window", "err_at_h"):
            col = f"{m}_{kind}"
            if col not in x: continue
            v = x[col].values; bs = []
            for _ in range(2000):
                pick = rng.integers(0, len(members), len(members)); idx = np.concatenate([members[i] for i in pick]); bs.append(v[idx].mean())
            out.append(dict(condition=cond, horizon_s=h, metric=m, statistic=kind, mean=v.mean(), ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5),
                            n_starts=len(v), n_blocks=len(members)))
O = pd.DataFrame(out); O.to_csv(f"{PD}/short_horizon.csv", index=False, float_format="%.5g")
TT = pd.DataFrame(ttf); TT.to_csv(f"{PD}/short_horizon_time_to_fall.csv", index=False)
Lines = ["## Item 3: short-horizon prediction error (Runs 1-5, 2 s grid starts, 8 envs, no torso noise)", "",
         "RMS over the window (0, h], mean over envs and starts [block-bootstrap 95 % CI]; joint angles = encoder, RMS over 12 joints.", "",
         "| metric | h (s) | rigid | identified | n starts (rigid / identified) |", "|---|---|---|---|---|"]
for m in MET:
    for h in HS:
        a = O[(O.condition == "rigid") & (O.horizon_s == h) & (O.metric == m) & (O.statistic == "rms_window")].iloc[0]
        b = O[(O.condition == "present") & (O.horizon_s == h) & (O.metric == m) & (O.statistic == "rms_window")].iloc[0]
        Lines.append(f"| {m} | {h} | {a['mean']:.3f} [{a.ci95_lo:.3f}, {a.ci95_hi:.3f}] | {b['mean']:.3f} [{b.ci95_lo:.3f}, {b.ci95_hi:.3f}] | {a.n_starts} / {b.n_starts} |")
Lines += ["", "Error at time h (RMS over envs, mean over starts) is in `short_horizon.csv` (statistic = err_at_h), per joint type too.", "",
          "Per run (RMS window, h = 0.5 s), rigid / identified:", "", "| run | n | roll deg | pitch deg | roll rate | pitch rate | joints deg |", "|---|---|---|---|---|---|---|"]
for run in ["Run1", "Run2", "Run3", "Run4", "Run5"]:
    a = P[(P.cond == "rigid") & (P.h == 0.5) & (P.run == run)]; b = P[(P.cond == "present") & (P.h == 0.5) & (P.run == run)]
    Lines.append(f"| {run} | {len(a)} | " + " | ".join(f"{a[f'{m}_rms_window'].mean():.2f} / {b[f'{m}_rms_window'].mean():.2f}" for m in MET) + " |")
Lines += ["", "### Time to fall, starts within 3 s before a real fall (tilt > 30 deg; sim horizon 3 s)", "",
          "| condition | starts | env-starts | sim fell (≤ 3 s) | median sim − real time to fall (s), fallen envs | IQR |", "|---|---|---|---|---|---|"]
for cond in ("rigid", "present"):
    x = TT[TT.cond == cond]; f = x[x.sim_fell == 1]; dd = f.sim_time_to_fall_s - f.real_time_to_fall_s
    Lines.append(f"| {cond} | {x.groupby(['seg', 'start_t']).ngroups} | {len(x)} | {len(f)} ({len(f) / len(x):.1%}) | {dd.median():+.3f} | {dd.quantile(.25):+.3f} … {dd.quantile(.75):+.3f} |")
Lines += ["", "By real time to fall (bins of 0.5 s): sim fall fraction rigid / identified", "", "| real time to fall (s) | starts | rigid | identified |", "|---|---|---|---|"]
TT["bin"] = (np.ceil(TT.real_time_to_fall_s / 0.5) * 0.5).round(1)
for b_, x in TT.groupby("bin"):
    r_ = x[x.cond == "rigid"]; p_ = x[x.cond == "present"]
    Lines.append(f"| ({b_ - 0.5:.1f}, {b_:.1f}] | {r_.groupby(['seg', 'start_t']).ngroups} | {r_.sim_fell.mean():.1%} | {p_.sim_fell.mean():.1%} |")
open(f"{PD}/summary_short.md", "w").write("\n".join(Lines) + "\n"); print("\n".join(Lines))
