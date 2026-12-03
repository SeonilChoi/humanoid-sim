"""paper_data v6e item 1 tables: v6c fix-placement real-state starts with the stored encoder zero offsets (v6c, "stored") vs each
condition's own re-estimated offsets (v6e, "own"). C0's re-estimate equals the stored C0 set (zero_offsets.csv), so C0 is the v6c run
in both. Writes rerun_falls.csv, rerun_per_env_run5.csv, rerun_per_env_tab6.csv, rerun_checks.md and the item-1 part of summary.md
(rerun_summary.md). Definitions as v6c: Run 5 fall = pelvis tilt > 30 deg in the 600 Hz record within 2.5 s; Table VI fall = env
termination within 3 s. Rates: Wilson 95 % interval over env-starts (env-starts of one start share the start state, so the
interval is nominal). McNemar: exact two-sided on paired env outcomes (same env index = same random numbers, checked)."""
import json, math, numpy as np, pandas as pd

V6C = "/opt/isaac/projects/humanoid_sim/paper_data/v6c"; PD = "/opt/isaac/projects/humanoid_sim/paper_data/v6e"
CS = ("C0", "C1", "C2", "C3"); STS = ["-1.50", "-1.25", "-1.00"]; TF5 = 219.7214
RUNS = {"095329": "Run1", "095641": "Run2", "100031": "Run3", "180211": "Run4", "182228": "Run5"}


def mcnemar(b, c):
    n = b + c; return min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0


def wilson(k, n, z=1.959963984540054):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def tilt(q):
    x, y = q[..., 0], q[..., 1]; return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y) / (q ** 2).sum(-1), -1, 1)))


def rngd(fn):
    r = np.load(fn); return str(r["rng_after_reset"]), str(r["rng_end"])


def src(c, zs, kind):  # file prefix for condition c with offset set zs
    if c == "C0" or zs == "stored": return f"{V6C}/runs/{kind}/fix"
    return f"{PD}/runs/{kind}/own"


CHK = ["# v6e checks (item 1 re-runs)", ""]
VAR = [("C0", "stored")] + [(c, zs) for c in CS[1:] for zs in ("stored", "own")]
# ---------------------------------------------------------------- reproduction: paper_state_v6e.py with the stored set = v6c
q_new = np.load(f"{PD}/runs/paired/stored/run5_s-1.00_C2.npz")["root_quat_xyzw_600hz"]; q_old = np.load(f"{V6C}/runs/paired/fix/run5_s-1.00_C2.npz")["root_quat_xyzw_600hz"]
CHK.append(f"- paper_state_v6e.py with the stored offsets, Run 5 −1.00 s C2 fix vs v6c: max |Δq| {np.abs(q_new - q_old).max():.1e} (600 Hz pelvis quaternion, 1501 × 64)")
jn = json.load(open(f"{PD}/runs/tab6/stored/tab6_C2_none_s0.json")); jo = json.load(open(f"{V6C}/runs/tab6/fix/tab6_C2_none_s0.json"))
CHK.append(f"- same, Table VI C2 none seed 0 vs v6c: per-env outcomes {'identical' if [r['sim_fell_env'] for r in jn] == [r['sim_fell_env'] for r in jo] else 'DIFFERENT'}, "
           f"max |Δ P_err_1s| {max(abs(a['P_err_1s'] - b['P_err_1s']) for a, b in zip(jn, jo)):.1e}")
# ---------------------------------------------------------------- Run 5 starts
rows = []
for st in STS:
    T, t0 = {}, None
    for c, zs in VAR:
        R = np.load(f"{src(c, zs, 'paired')}/run5_s{st}_{c}.npz"); T[(c, zs)] = tilt(R["root_quat_xyzw_600hz"]); t0 = float(R["start_t"]); dt = float(R["dt_600hz"])
        if zs == "own":
            same = rngd(f"{PD}/runs/paired/own/run5_s{st}_{c}_rng.npz") == rngd(f"{V6C}/runs/paired/fix/run5_s{st}_{c}_rng.npz")
            CHK.append(f"- RNG digests Run 5 {st} {c}: own vs v6c stored {'identical' if same else 'DIFFERENT'}")
    for e in range(64):
        r = dict(start=st, t0=round(t0, 4), env=e)
        for (c, zs), Tt in T.items():
            k = np.flatnonzero(Tt[:, e] > 30); r[f"{c}_{zs}_fell"] = int(len(k) > 0)
            r[f"{c}_{zs}_fall_time_rel_real_s"] = round(t0 + k[0] * dt - TF5, 4) if len(k) else np.nan
        rows.append(r)
R5 = pd.DataFrame(rows); R5.to_csv(f"{PD}/rerun_per_env_run5.csv", index=False)
# ---------------------------------------------------------------- Table VI pre-fall
rows = []
for nz in ("none", "tt"):
    for s in (0, 1, 2):
        for c, zs in VAR:
            J = json.load(open(f"{src(c, zs, 'tab6')}/tab6_{c}_{nz}_s{s}.json"))
            if zs == "own":
                same = rngd(f"{PD}/runs/tab6/own/tab6_{c}_{nz}_s{s}_rng.npz") == rngd(f"{V6C}/runs/tab6/fix/tab6_{c}_{nz}_s{s}_rng.npz")
                CHK.append(f"- RNG digests Table VI {nz} seed {s} {c}: own vs v6c stored {'identical' if same else 'DIFFERENT'}")
            for r in J:
                for e, fl in enumerate(r["sim_fell_env"]):
                    rows.append(dict(noise=nz, seed=s, cond=f"{c}_{zs}", log=r["log"], run=RUNS[r["log"]], real_fall_t=r["real_fall_t"],
                                     start_t=round(r["t"], 4), start_offset_s=round(r["real_fall_in"], 2), env=e, fell=int(fl)))
V = pd.DataFrame(rows)
W = V.pivot_table(index=["noise", "seed", "log", "run", "start_t", "env"], columns="cond", values="fell").reset_index(); W.to_csv(f"{PD}/rerun_per_env_tab6.csv", index=False)
# ---------------------------------------------------------------- summary rows
COLS = [f"{c}_{zs}" for c, zs in VAR]
REFS = [("C0", "C0_stored"), ("C1 stored", "C1_stored"), ("C1 own", "C1_own")]


def cells(item, F, n_unit):
    out = []
    for col in COLS:
        k, n = int(F[col].sum()), len(F[col]); lo, hi = wilson(k, n)
        r = dict(item=item, condition=col.split("_")[0], offsets=col.split("_")[1], falls=k, n=n, rate_pct=round(100 * k / n, 2),
                 wilson95_lo_pct=round(100 * lo, 2), wilson95_hi_pct=round(100 * hi, 2), unit=n_unit)
        for lab, ref in REFS:
            if ref == col or (col == "C0_stored"): continue
            a, b = F[col].astype(bool), F[ref].astype(bool); ao, bo = int((a & ~b).sum()), int((~a & b).sum())
            r[f"vs {lab}: only this / only ref"] = f"{ao}/{bo}"; r[f"vs {lab}: McNemar p"] = float(f"{mcnemar(ao, bo):.3g}")
        if col.endswith("_own"):  # own vs the stored run of the same condition
            a, b = F[col].astype(bool), F[col.replace("_own", "_stored")].astype(bool); ao, bo = int((a & ~b).sum()), int((~a & b).sum())
            r["own vs stored (same cond): only own / only stored"] = f"{ao}/{bo}"; r["own vs stored: McNemar p"] = float(f"{mcnemar(ao, bo):.3g}")
        out.append(r)
    return out


S = []
for st in STS:
    S += cells(f"Run 5 {st} s", {c: R5[R5.start == st][f"{c}_fell"].values for c in COLS}, "env (64)")
for nz in ("none", "tt"):
    for runs, lab in ((("Run1", "Run2", "Run3"), "Runs 1–3"), (tuple(RUNS.values()), "Runs 1–5")):
        x = W[(W.noise == nz) & W.run.isin(runs)]
        S += cells(f"Table VI {lab}, noise {nz}", {c: x[c].values for c in COLS}, "env-start (3 seeds pooled)")
SF = pd.DataFrame(S); SF.to_csv(f"{PD}/rerun_falls.csv", index=False)
# ---------------------------------------------------------------- markdown
M = ["## Item 1: re-runs with each condition's own zero offsets (fix placement)", "",
     "`stored` = the v6c run (offsets 2.62 / 2.59 / 2.36 / 1.56° for C1–C3); `own` = v6e re-run with the condition's re-estimated offsets "
     "(`zero_offsets.csv`). C0 = v6c (its re-estimate equals the stored C0 set). Same seeds and random draws (RNG digests identical, `rerun_checks.md`).", ""]
for item, x in SF.groupby("item", sort=False):
    M += [f"### {item} (unit: {x.unit.iloc[0]})", "",
          "| condition | offsets | falls / n = rate [Wilson 95 %] | vs C0 (only this / only C0, p) | vs C1 stored | vs C1 own | own vs stored, same condition |",
          "|---|---|---|---|---|---|---|"]
    for d in x.to_dict("records"):
        def g(lab):
            v = d.get(f"vs {lab}: only this / only ref")
            return f"{v}, p {d[f'vs {lab}: McNemar p']:.3g}" if isinstance(v, str) else "—"
        os_ = (f"{d['own vs stored (same cond): only own / only stored']}, p {d['own vs stored: McNemar p']:.3g}") if d["offsets"] == "own" else "—"
        rate = f"{d['falls']}/{d['n']} = {d['rate_pct']:.1f} % [{d['wilson95_lo_pct']:.1f}, {d['wilson95_hi_pct']:.1f}]"
        M.append(f"| {d['condition']} | {d['offsets']} | {rate} | {g('C0')} | {g('C1 stored')} | {g('C1 own')} | {os_} |")
    M.append("")
M += ["### Run 5 fall times relative to the real fall (219.7214 s), fallen envs: n, median (min … max) s", "",
      "| start | " + " | ".join(COLS) + " |", "|---" * (1 + len(COLS)) + "|"]
for st in STS:
    x = R5[R5.start == st]; cl = []
    for c in COLS:
        v = x[f"{c}_fall_time_rel_real_s"].dropna().values
        cl.append(f"n {len(v)}, {np.median(v):+.3f} ({v.min():+.3f} … {v.max():+.3f})" if len(v) else "none")
    M.append(f"| {st} | " + " | ".join(cl) + " |")
M += ["", "### Table VI per real fall (3 seeds pooled, falls / env-starts)", "", "| real fall | noise | " + " | ".join(COLS) + " |", "|---" * (2 + len(COLS)) + "|"]
for (lg, tf), x in V.groupby(["log", "real_fall_t"]):
    for nz in ("none", "tt"):
        y = x[x.noise == nz]
        M.append(f"| {RUNS[lg]} {tf:.2f} s | {nz} | " + " | ".join(f"{y[y.cond == c].fell.sum()}/{len(y[y.cond == c])}" for c in COLS) + " |")
open(f"{PD}/rerun_summary.md", "w").write("\n".join(M) + "\n"); open(f"{PD}/rerun_checks.md", "w").write("\n".join(CHK) + "\n")
print("\n".join(CHK)); print("\n".join(M))
