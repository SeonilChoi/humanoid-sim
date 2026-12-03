"""v6 item 4 (copy of v4 / imu_fix make_short_v4.py, same metrics and bootstrap): conditions C0-C3 instead of rigid / identified;
added: paired differences C2 - C1, C3 - C1, Cx - C0 with the same block resampling (starts are identical across conditions).
Original: v4 item 3: short-horizon prediction error of state starts (paper_state_v4.py TRAJ pickles), rigid vs identified compliance.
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
PD = "/opt/isaac/projects/humanoid_sim/paper_data/v6"; CONDS = ["C0", "C1", "C2", "C3"]; L = "/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_"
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
for cond in CONDS:
    T = pickle.load(open(f"{PD}/runs/short/short_{cond}.pkl", "rb")); names = T["names"]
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

# paired differences (same starts in every condition; one block resample applied to both)
key = ["log", "seg", "start_t", "h"]; dif = []
for (a_, b_) in (("C2", "C1"), ("C3", "C1"), ("C1", "C0"), ("C2", "C0"), ("C3", "C0")):
    for h in HS:
        A = P[(P.cond == a_) & (P.h == h)].sort_values(key).reset_index(drop=True); B = P[(P.cond == b_) & (P.h == h)].sort_values(key).reset_index(drop=True)
        assert (A[key].values == B[key].values).all()
        blk = (A.groupby(["log", "seg"]).cumcount() // 5).astype(str) + "_" + A.log + "_" + A.seg.astype(str)
        members = [np.flatnonzero(blk.values == b) for b in blk.unique()]
        for m in MET:
            v = (A[f"{m}_rms_window"] - B[f"{m}_rms_window"]).values; bs = []
            for _ in range(2000):
                pick = rng.integers(0, len(members), len(members)); bs.append(v[np.concatenate([members[i] for i in pick])].mean())
            dif.append(dict(comparison=f"{a_}-{b_}", horizon_s=h, metric=m, statistic="rms_window_diff", mean=v.mean(), ci95_lo=np.percentile(bs, 2.5),
                            ci95_hi=np.percentile(bs, 97.5), n_starts=len(v), n_blocks=len(members)))
DF = pd.DataFrame(dif); DF.to_csv(f"{PD}/short_horizon_diff.csv", index=False, float_format="%.5g")
f3 = lambda r: f"{r['mean']:.3f} [{r.ci95_lo:.3f}, {r.ci95_hi:.3f}]"
Lines = ["## Item 4: short-horizon prediction error (Runs 1-5, 2 s grid starts, 8 envs, no torso noise)", "",
         "RMS over the window (0, h], mean over envs and starts [block-bootstrap 95 % CI]; joint angles = encoder, RMS over 12 joints.", "",
         "| metric | h (s) | C0 rigid | C1 present | C2 prior | C3 static-fixed | n starts |", "|---|---|---|---|---|---|---|"]
for m in MET:
    for h in HS:
        r = {c: O[(O.condition == c) & (O.horizon_s == h) & (O.metric == m) & (O.statistic == "rms_window")].iloc[0] for c in CONDS}
        Lines.append(f"| {m} | {h} | " + " | ".join(f3(r[c]) for c in CONDS) + f" | {r['C0'].n_starts} |")
Lines += ["", "Paired differences of the window RMS (same starts; block bootstrap 95 % CI; negative = smaller error than the second condition):", "",
          "| metric | h (s) | C2 − C1 | C3 − C1 | C1 − C0 | C2 − C0 | C3 − C0 |", "|---|---|---|---|---|---|---|"]
for m in MET:
    for h in HS:
        Lines.append(f"| {m} | {h} | " + " | ".join(f3(DF[(DF.comparison == cmp) & (DF.horizon_s == h) & (DF.metric == m)].iloc[0])
                                                  for cmp in ("C2-C1", "C3-C1", "C1-C0", "C2-C0", "C3-C0")) + " |")
Lines += ["", "Error at time h and per joint type: `short_horizon.csv` (statistic = err_at_h; metric <joint>_enc_deg).", "",
          "Per run (RMS window, h = 0.5 s), C0 / C1 / C2 / C3:", "", "| run | n | roll deg | pitch deg | roll rate | pitch rate | joints deg |", "|---|---|---|---|---|---|---|"]
for run in ["Run1", "Run2", "Run3", "Run4", "Run5"]:
    xs = [P[(P.cond == c) & (P.h == 0.5) & (P.run == run)] for c in CONDS]
    Lines.append(f"| {run} | {len(xs[0])} | " + " | ".join(" / ".join(f"{x[f'{m}_rms_window'].mean():.2f}" for x in xs) for m in MET) + " |")
Lines += ["", "Per joint type, encoder RMS window (deg), h = 0.5 s, C0 / C1 / C2 / C3:", ""]
for jt in JT:
    Lines.append(f"- {jt}: " + " / ".join(f"{O[(O.condition == c) & (O.horizon_s == 0.5) & (O.metric == f'{jt}_enc_deg') & (O.statistic == 'rms_window')].iloc[0]['mean']:.3f}" for c in CONDS))
Lines += ["", "### Time to fall, starts within 3 s before a real fall (tilt > 30 deg; sim horizon 3 s)", "",
          "| condition | starts | env-starts | sim fell (≤ 3 s) | median sim − real time to fall (s), fallen envs | IQR |", "|---|---|---|---|---|---|"]
for cond in CONDS:
    x = TT[TT.cond == cond]; f = x[x.sim_fell == 1]; dd = f.sim_time_to_fall_s - f.real_time_to_fall_s
    Lines.append(f"| {cond} | {x.groupby(['seg', 'start_t']).ngroups} | {len(x)} | {len(f)} ({len(f) / len(x):.1%}) | " +
                 (f"{dd.median():+.3f} | {dd.quantile(.25):+.3f} … {dd.quantile(.75):+.3f} |" if len(f) else "— | — |"))
open(f"{PD}/summary_short.md", "w").write("\n".join(Lines) + "\n"); print("\n".join(Lines))
