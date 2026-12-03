"""paper_data v6e item 2: composition of the v6c short-horizon starts and the fix-placement table for the 2 s grid only.
Reads the v6c trajectories (paper_data/v6c/runs/short/{asis,fix}/short_C*.pkl, not committed, on the dev PC). The per-start rows,
the block bootstrap and its random stream are section 3 of v6c make_tables_v6c.py, copied unchanged, so the v6c table
(short_horizon.csv) is reproduced first as a check. Writes short_horizon_starts.csv (every start: run, kind, time to the real fall,
which horizons it enters), short_horizon_grid_only.csv and short_horizon_composition.md."""
import pickle, numpy as np, pandas as pd

V6C = "/opt/isaac/projects/humanoid_sim/paper_data/v6c"; PD = "/opt/isaac/projects/humanoid_sim/paper_data/v6e"
FX = ("asis", "fix"); CS = ("C0", "C1", "C2", "C3")
LG = "/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_"
LOGS = ["20261121_095329", "20261121_095641", "20261121_100031", "20261201_180211", "20261201_182228"]
RUNNAME = {"095329": "Run1", "095641": "Run2", "100031": "Run3", "180211": "Run4", "182228": "Run5"}
HS = [0.1, 0.2, 0.5, 1.0]; DT = 0.02; JT = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"]
MET = ["roll_deg", "pitch_deg", "roll_rate_rad_s", "pitch_rate_rad_s", "joints_enc_deg"]
# ---- v6c make_tables_v6c.py section 3, unchanged (per-start rows) ----
segfall = []
for f in LOGS:
    d = pd.read_csv(f"{LG}{f}.csv"); w = d.olaf_walk.values; ch = np.r_[0, np.flatnonzero(np.diff(w)) + 1, len(d)]
    for a, b in zip(ch[:-1], ch[1:]):
        if w[a] != 1: continue
        x = d.iloc[a:b]; qx, qy = x.imu_qx.values, x.imu_qy.values; n2 = (x[["imu_qw", "imu_qx", "imu_qy", "imu_qz"]].values ** 2).sum(1)
        i = np.flatnonzero(np.degrees(np.arccos(np.clip(1 - 2 * (qx * qx + qy * qy) / n2, -1, 1))) > 30); segfall.append(int(i[0]) if len(i) else None)
rg = np.random.default_rng(0); per = []; starts = []
SH = [(c, fx) for fx in FX for c in CS]
for c, fx in SH:
    cond = f"{c}_{fx}"; Tk = pickle.load(open(f"{V6C}/runs/short/{fx}/short_{c}.pkl", "rb")); names = Tk["names"]
    jidx = {jt: [names.index(f"{s}_{jt}") for s in ("left", "right")] for jt in JT}
    for st in Tk["starts"]:
        run = RUNNAME[st["log"]]; fall = segfall[st["seg"]]
        tiltS = np.degrees(np.arccos(np.clip(np.cos(np.radians(st["sim_R"])) * np.cos(np.radians(st["sim_P"])), -1, 1)))
        if cond == "C1_fix":  # composition (identical start list in every condition, checked below)
            starts.append(dict(run=run, log=st["log"], seg=st["seg"], row=st["row"], start_t=st["t"], kind=st["kind"],
                               grid="pre-fall grid" if st["kind"].startswith("pre") else "2 s grid",
                               real_time_to_fall_s=round((fall - st["row"]) * DT, 2) if fall is not None and fall > st["row"] else np.nan,
                               seg_end_minus_start_s=round((st["seg_end_row"] - st["row"]) * DT, 2),
                               **{f"in_table_h{h}": int(st["kind"] in ("steady", "late") and st["row"] + int(round(h / DT)) <= st["seg_end_row"]) for h in HS}))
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
P = pd.DataFrame(per)


def blocks(x):
    blk = (x.groupby(["log", "seg"]).cumcount() // 5).astype(str) + "_" + x.log + "_" + x.seg.astype(str)
    return [np.flatnonzero(blk.values == b) for b in blk.unique()]


def table(P, rg, variant):
    out = []
    for (cond, h), x in P.groupby(["cond", "h"]):
        x = x.sort_values(["log", "seg", "start_t"]).reset_index(drop=True); members = blocks(x)
        for m in MET + [f"{jt}_enc_deg" for jt in JT]:
            for kind in ("rms_window", "err_at_h"):
                col = f"{m}_{kind}"
                if col not in x: continue
                v = x[col].values; bs = [v[np.concatenate([members[i] for i in rg.integers(0, len(members), len(members))])].mean() for _ in range(2000)]
                out.append(dict(variant=variant, condition=cond, horizon_s=h, metric=m, statistic=kind, mean=v.mean(), ci95_lo=np.percentile(bs, 2.5),
                                ci95_hi=np.percentile(bs, 97.5), n_starts=len(v), n_blocks=len(members)))
    return pd.DataFrame(out)


# ---- check: reproduce the v6c table (same rows, same random stream) ----
O = table(P, rg, "v6c table (reproduced)")
ref = pd.read_csv(f"{V6C}/short_horizon.csv")
mg = O.merge(ref, on=["condition", "horizon_s", "metric", "statistic"], suffixes=("", "_v6c"))
dmax = {k: float((mg[k] - mg[f"{k}_v6c"]).abs().max()) for k in ("mean", "ci95_lo", "ci95_hi", "n_starts", "n_blocks")}
print("reproduction of v6c short_horizon.csv:", len(mg), "/", len(ref), "rows, max |diff|", dmax)
# ---- 2 s grid only (kind steady or late; the pre-fall grid 'pre*' excluded) and, as an extra, steady only ----
G = table(P[P.kind.isin(["steady", "late"])], np.random.default_rng(0), "2 s grid only")
S = table(P[P.kind == "steady"], np.random.default_rng(0), "2 s grid, steady only (without the 9 'late' starts)")
ALL = pd.concat([G, S]); ALL = ALL[ALL.condition.str.endswith("_fix")]
ALL.to_csv(f"{PD}/short_horizon_grid_only.csv", index=False, float_format="%.5g")
ST = pd.DataFrame(starts); ST.to_csv(f"{PD}/short_horizon_starts.csv", index=False)
# same start list in all eight runs
lists = {f"{c}_{fx}": [(s["log"], s["row"], s["kind"]) for s in pickle.load(open(f"{V6C}/runs/short/{fx}/short_{c}.pkl", "rb"))["starts"]] for c, fx in SH}
same = len({tuple(v) for v in lists.values()}) == 1
# ---- markdown ----
f3 = lambda r: f"{r['mean']:.3f} [{r.ci95_lo:.3f}, {r.ci95_hi:.3f}]"
M = ["# Short-horizon starts (v6c): composition and the 2 s grid table", "",
     f"Generated by `scripts/make_short_v6e.py`. Start lists identical in all eight v6c short runs (C0–C3 × as-is / fix): {same}.",
     f"Reproduction of v6c `short_horizon.csv` from the trajectories: {len(mg)} / {len(ref)} rows, max |Δ| mean {dmax['mean']:.1e}, "
     f"CI {max(dmax['ci95_lo'], dmax['ci95_hi']):.1e}, n_starts {dmax['n_starts']:.0f}.", "", "## Starts per run", "",
     "| run | 2 s grid: steady | 2 s grid: late | pre-fall grid | total | in table h = 0.1 | 0.2 | 0.5 | 1.0 |", "|---|---|---|---|---|---|---|---|---|"]
for run, x in list(ST.groupby("run")) + [("all", ST)]:
    M.append(f"| {run} | {(x.kind == 'steady').sum()} | {(x.kind == 'late').sum()} | {(x.grid == 'pre-fall grid').sum()} | {len(x)} | " +
             " | ".join(str(int(x[f'in_table_h{h}'].sum())) for h in HS) + " |")
M += ["", "Dropped from the table:", ""]
M.append(f"- the pre-fall grid ({(ST.grid == 'pre-fall grid').sum()} starts, kinds pre0.5 … pre4.0): not in the table at any h (v6c code: `if kind not in (steady, late): continue`);")
for h in HS:
    x = ST[(ST.grid == "2 s grid") & (ST[f"in_table_h{h}"] == 0)]
    if len(x):
        M.append(f"- h = {h} s: {len(x)} grid start(s) whose window runs past the end of the walk segment (rule `row + h/0.02 > seg_end_row`): " +
                 ", ".join(f"{r.run} t {r.start_t:.2f} s ({r.kind}, segment ends {r.seg_end_minus_start_s:.2f} s later)" for r in x.itertuples()))
M += ["", "'late' starts (2 s grid starts within 4 s before a real fall):", "", "| run | t (s) | real fall after (s) | segment ends after (s) |", "|---|---|---|---|"]
for r in ST[ST.kind == "late"].itertuples():
    M.append(f"| {r.run} | {r.start_t:.2f} | {r.real_time_to_fall_s:.2f} | {r.seg_end_minus_start_s:.2f} |")
for var in ALL.variant.unique():
    M += ["", f"## Fix placement, {var}", "", "RMS over the window (0, h], mean over envs and starts [block-bootstrap 95 % CI, 2000 resamples, blocks of 5 starts].", "",
          "| metric | h (s) | C0 | C1 | C2 | C3 | n starts |", "|---|---|---|---|---|---|---|"]
    g = lambda c, h, m: ALL[(ALL.variant == var) & (ALL.condition == f"{c}_fix") & (ALL.horizon_s == h) & (ALL.metric == m) & (ALL.statistic == "rms_window")].iloc[0]
    for m in MET:
        for h in HS:
            M.append(f"| {m} | {h} | " + " | ".join(f3(g(c, h, m)) for c in CS) + f" | {g('C0', h, m).n_starts} |")
open(f"{PD}/short_horizon_composition.md", "w").write("\n".join(M) + "\n")
print("\n".join(M))
