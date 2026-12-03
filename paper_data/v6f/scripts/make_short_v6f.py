"""paper_data v6f item 2: short-horizon table (fix placement, 2 s grid = kinds steady + late) with the stored C1-C3 encoder zero
offsets (v6c runs) and each condition's own offsets (v6f runs), side by side.
Per-start rows: section 3 of v6c make_tables_v6c.py, as copied unchanged in v6e make_short_v6e.py. The stored table is computed
exactly as v6e short_horizon_grid_only.csv ("2 s grid only": rows of all eight v6c runs, as-is and fix, rng(0)), and is checked
against that file. For each (condition, h, metric) the own table reuses the block resamples drawn for the stored one (identical start
lists, so identical blocks): the CI of own - stored is then a paired block-bootstrap interval. C0 has no own run (its re-estimate equals
the stored set, v6e), so C0 own = C0 stored. Writes short_horizon_own.csv and short_horizon_own.md."""
import pickle, numpy as np, pandas as pd

V6C = "/opt/isaac/projects/humanoid_sim/paper_data/v6c"; V6E = "/opt/isaac/projects/humanoid_sim/paper_data/v6e"
PD = "/opt/isaac/projects/humanoid_sim/paper_data/v6f"
FX = ("asis", "fix"); CS = ("C0", "C1", "C2", "C3")
LG = "/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_"
LOGS = ["20261121_095329", "20261121_095641", "20261121_100031", "20261201_180211", "20261201_182228"]
RUNNAME = {"095329": "Run1", "095641": "Run2", "100031": "Run3", "180211": "Run4", "182228": "Run5"}
HS = [0.1, 0.2, 0.5, 1.0]; DT = 0.02; JT = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"]
MET = ["roll_deg", "pitch_deg", "roll_rate_rad_s", "pitch_rate_rad_s", "joints_enc_deg"]
segfall = []
for f in LOGS:
    d = pd.read_csv(f"{LG}{f}.csv"); w = d.olaf_walk.values; ch = np.r_[0, np.flatnonzero(np.diff(w)) + 1, len(d)]
    for a, b in zip(ch[:-1], ch[1:]):
        if w[a] != 1: continue
        x = d.iloc[a:b]; qx, qy = x.imu_qx.values, x.imu_qy.values; n2 = (x[["imu_qw", "imu_qx", "imu_qy", "imu_qz"]].values ** 2).sum(1)
        i = np.flatnonzero(np.degrees(np.arccos(np.clip(1 - 2 * (qx * qx + qy * qy) / n2, -1, 1))) > 30); segfall.append(int(i[0]) if len(i) else None)


def rows(cond, fn):  # v6c section 3 per-start rows, unchanged
    per = []; Tk = pickle.load(open(fn, "rb")); names = Tk["names"]
    jidx = {jt: [names.index(f"{s}_{jt}") for s in ("left", "right")] for jt in JT}
    for st in Tk["starts"]:
        run = RUNNAME[st["log"]]
        tiltS = np.degrees(np.arccos(np.clip(np.cos(np.radians(st["sim_R"])) * np.cos(np.radians(st["sim_P"])), -1, 1)))
        if st["kind"] not in ("steady", "late"): continue
        for h in HS:
            n = int(round(h / DT))
            if st["row"] + n > st["seg_end_row"]: continue
            E = {"roll_deg": st["sim_R"][:n] - st["real_R"][1:n + 1, None], "pitch_deg": st["sim_P"][:n] - st["real_P"][1:n + 1, None],
                 "roll_rate_rad_s": st["sim_gx"][:n] - st["real_gx"][1:n + 1, None], "pitch_rate_rad_s": st["sim_gy"][:n] - st["real_gy"][1:n + 1, None]}
            qe = np.degrees(st["sim_q"][:n] - st["real_q"][1:n + 1, None, :])
            row = dict(cond=cond, run=run, log=st["log"], seg=st["seg"], start_t=st["t"], kind=st["kind"], h=h, sim_fell_by_h=int((tiltS[:n] > 30).any(0).sum()))
            for k_, v in E.items():
                row[f"{k_}_rms_window"] = float(np.sqrt((v ** 2).mean(0)).mean()); row[f"{k_}_err_at_h"] = float(np.sqrt((v[-1] ** 2).mean()))
            row["joints_enc_deg_rms_window"] = float(np.sqrt((qe ** 2).mean((0, 2))).mean()); row["joints_enc_deg_err_at_h"] = float(np.sqrt((qe[-1] ** 2).mean()))
            for jt, jj in jidx.items(): row[f"{jt}_enc_deg_rms_window"] = float(np.sqrt((qe[..., jj] ** 2).mean((0, 2))).mean())
            per.append(row)
    return per, [(s["log"], s["row"], s["kind"]) for s in Tk["starts"]]


per, lists = [], {}
for c in CS:
    for fx in FX:
        p, l = rows(f"{c}_{fx}", f"{V6C}/runs/short/{fx}/short_{c}.pkl"); per += p; lists[f"{c}_{fx}"] = l
for c in CS[1:]:
    p, l = rows(f"{c}_own", f"{PD}/runs/short/own/short_{c}.pkl"); per += p; lists[f"{c}_own"] = l
P = pd.DataFrame(per)
same_starts = len({tuple(v) for v in lists.values()}) == 1


def blocks(x):
    blk = (x.groupby(["log", "seg"]).cumcount() // 5).astype(str) + "_" + x.log + "_" + x.seg.astype(str)
    return [np.flatnonzero(blk.values == b) for b in blk.unique()]


# stored table: v6e "2 s grid only" (rows of the eight v6c runs, rng(0), groupby order), keeping each resample's block draws
rg = np.random.default_rng(0); out = []; DRAWS = {}
Pv = P[P.cond.str.endswith(("_asis", "_fix")) & P.kind.isin(["steady", "late"])]
for (cond, h), x in Pv.groupby(["cond", "h"]):
    x = x.sort_values(["log", "seg", "start_t"]).reset_index(drop=True); members = blocks(x)
    for m in MET + [f"{jt}_enc_deg" for jt in JT]:
        for kind in ("rms_window", "err_at_h"):
            col = f"{m}_{kind}"
            if col not in x: continue
            dr = [rg.integers(0, len(members), len(members)) for _ in range(2000)]; DRAWS[(cond, h, col)] = dr
            v = x[col].values; bs = [v[np.concatenate([members[i] for i in d])].mean() for d in dr]
            out.append(dict(condition=cond, horizon_s=h, metric=m, statistic=kind, mean=v.mean(), ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5),
                            n_starts=len(v), n_blocks=len(members)))
ST = pd.DataFrame(out)
ref = pd.read_csv(f"{V6E}/short_horizon_grid_only.csv"); ref = ref[ref.variant == "2 s grid only"]
mg = ST.merge(ref, on=["condition", "horizon_s", "metric", "statistic"], suffixes=("", "_v6e"))
dmax = max(float((mg[k] - mg[f"{k}_v6e"]).abs().max()) for k in ("mean", "ci95_lo", "ci95_hi"))
print("stored table vs v6e short_horizon_grid_only.csv:", len(mg), "/", len(ref), "rows, max |diff|", dmax)
# own table and paired difference, same draws
res = []
for c in CS:
    for h in HS:
        xs = P[(P.cond == f"{c}_fix") & P.kind.isin(["steady", "late"]) & (P.h == h)].sort_values(["log", "seg", "start_t"]).reset_index(drop=True)
        xo = xs if c == "C0" else P[(P.cond == f"{c}_own") & P.kind.isin(["steady", "late"]) & (P.h == h)].sort_values(["log", "seg", "start_t"]).reset_index(drop=True)
        assert (xs[["log", "seg", "start_t"]].values == xo[["log", "seg", "start_t"]].values).all()
        members = blocks(xs)
        for m in MET + [f"{jt}_enc_deg" for jt in JT]:
            for kind in ("rms_window", "err_at_h"):
                col = f"{m}_{kind}"
                if col not in xs: continue
                dr = DRAWS[(f"{c}_fix", h, col)]; vs, vo = xs[col].values, xo[col].values
                bo = np.array([vo[np.concatenate([members[i] for i in d])].mean() for d in dr]); bs = np.array([vs[np.concatenate([members[i] for i in d])].mean() for d in dr])
                s = ST[(ST.condition == f"{c}_fix") & (ST.horizon_s == h) & (ST.metric == m) & (ST.statistic == kind)].iloc[0]
                res.append(dict(condition=c, horizon_s=h, metric=m, statistic=kind, n_starts=len(vs), n_blocks=len(members),
                                stored_mean=vs.mean(), stored_ci95_lo=s.ci95_lo, stored_ci95_hi=s.ci95_hi,
                                own_mean=vo.mean(), own_ci95_lo=np.percentile(bo, 2.5), own_ci95_hi=np.percentile(bo, 97.5),
                                own_minus_stored=vo.mean() - vs.mean(), diff_ci95_lo=np.percentile(bo - bs, 2.5), diff_ci95_hi=np.percentile(bo - bs, 97.5),
                                offsets_own="= stored (C0 re-estimate equals the stored C0 set)" if c == "C0" else "v6e zero_offsets.csv"))
R = pd.DataFrame(res); R.to_csv(f"{PD}/short_horizon_own.csv", index=False, float_format="%.5g")
# sim falls within h (2 s grid), for reference
fl = P[P.kind.isin(["steady", "late"])].groupby(["cond", "h"]).sim_fell_by_h.sum().unstack()
f3 = lambda m, lo, hi: f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
M = ["# Short horizon, fix placement, 2 s grid: stored vs own encoder zero offsets", "",
     f"Generated by `scripts/make_short_v6f.py`. Start lists identical in the 8 v6c runs and the 3 v6f own runs: {same_starts}. "
     f"Stored columns reproduce v6e `short_horizon_grid_only.csv` (2 s grid only): {len(mg)} / {len(ref)} rows, max |Δ| {dmax:.1e}.", "",
     "RMS over the window (0, h], mean over envs and starts [block-bootstrap 95 % CI, 2000 resamples, blocks of 5 starts]. "
     "own − stored uses the same resamples for both (paired). C0 has no own run (own = stored).", ""]
for m in MET:
    M += [f"## {m}", "", "| h (s) | n | C0 | C1 stored | C1 own | C1 own − stored | C2 stored | C2 own | C2 own − stored | C3 stored | C3 own | C3 own − stored |",
          "|---" * 12 + "|"]
    for h in HS:
        cl = []
        for c in CS:
            r = R[(R.condition == c) & (R.horizon_s == h) & (R.metric == m) & (R.statistic == "rms_window")].iloc[0]
            if c == "C0": cl.append(f3(r.stored_mean, r.stored_ci95_lo, r.stored_ci95_hi)); n = r.n_starts
            else: cl += [f3(r.stored_mean, r.stored_ci95_lo, r.stored_ci95_hi), f3(r.own_mean, r.own_ci95_lo, r.own_ci95_hi),
                         f"{r.own_minus_stored:+.3f} [{r.diff_ci95_lo:+.3f}, {r.diff_ci95_hi:+.3f}]"]
        M.append(f"| {h} | {n} | " + " | ".join(cl) + " |")
    M.append("")
M += ["## Sim envs with tilt > 30° within h (2 s grid, summed over starts × 8 envs)", "", "| cond | " + " | ".join(f"h {h}" for h in HS) + " |", "|---" * 5 + "|"]
for cnd in ["C0_fix", "C1_fix", "C1_own", "C2_fix", "C2_own", "C3_fix", "C3_own"]:
    M.append(f"| {cnd.replace('_fix', ' stored').replace('_own', ' own')} | " + " | ".join(str(int(fl.loc[cnd, h])) for h in HS) + " |")
open(f"{PD}/short_horizon_own.md", "w").write("\n".join(M) + "\n"); print("\n".join(M))
