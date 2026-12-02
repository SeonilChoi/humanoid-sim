"""paper_data v5: tables from the training logs and the evaluation outputs (whatever exists; rerun when more runs finish).
  train_curves.csv      policy, train_seed, step, metric, value (tensorboard scalars of every run)
  readiness_select.txt  hardware seed per policy, by the rule fixed in README before the runs ended (needs all 3 seeds)
  eval_matrix.csv       policy, train_seed (or 'pooled'), test, metric, value, ci95_lo, ci95_hi, n
  prefall_paired.csv    per test x seed pair x start: rigid vs comp 2x2 counts (same env index = same draws), McNemar p
  readiness.md          item 3 numbers of the selected runs
CI: falls Wilson 95 %; continuous metrics: bootstrap over replays (env rows), 2000 resamples, percentile 95 %."""
import glob, json, math, os, re, numpy as np, pandas as pd
from scipy.stats import binomtest
ROOT = "/opt/isaac/projects/humanoid_sim"; V5 = os.environ.get("V5_OUT", f"{ROOT}/paper_data/v5"); EV = os.environ.get("V5_EV", f"{ROOT}/paper_data/v5/runs/eval")
JT = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"]
rng = np.random.default_rng(0)


def wilson(k, n, z=1.959964):
    if n == 0: return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def runs():
    out = {}
    for d in sorted(glob.glob(f"{ROOT}/logs/skrl/olaf_walk_v5/*_v5_*_s*")):
        m = re.search(r"_v5_(rigid|comp)_s(\d+)$", d)
        if m: out[(m.group(1), int(m.group(2)))] = d
    return out


# ---------------------------------------------------------------- training curves
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
TAGS = ["Reward / Total reward (mean)", "Episode / Total timesteps (mean)", "Reward / Instantaneous reward (mean)", "Episode_Reward/survival",
        "Olaf/joint_err_deg", "Olaf/torso_ori_err_deg", "Olaf/contact_match", "Olaf/tau_rms", "Policy / Standard deviation"]
rows = []; final = {}
for (pol, sd), d in runs().items():
    for f in sorted(glob.glob(f"{d}/events.out.tfevents.*")):
        ea = EventAccumulator(f, size_guidance={"scalars": 0}); ea.Reload()
        for t in TAGS:
            if t in ea.Tags()["scalars"]:
                for e in ea.Scalars(t): rows.append(dict(policy=f"P_{pol}", train_seed=sd, step=e.step, metric=t, value=e.value))
TC = pd.DataFrame(rows)
if len(TC):
    TC.to_csv(f"{V5}/train_curves.csv", index=False, float_format="%.6g")
    R = TC[TC.metric == "Reward / Total reward (mean)"]
    for (pol, sd), x in R.groupby(["policy", "train_seed"]):
        x = x.sort_values("step"); final[(pol, sd)] = dict(last_step=int(x.step.max()), final_reward=float(x.value.tail(10).mean()))
    print("final reward (mean of the last 10 logged points):", final)
# hardware seed rule (README): per policy, among the 3 seeds that finished 480k steps, the one with the median final reward
sel = []
for pol in ("P_rigid", "P_comp"):
    c = {sd: v for (p, sd), v in final.items() if p == pol and v["last_step"] >= 479000}
    if len(c) == 3:
        sd = sorted(c, key=lambda s: c[s]["final_reward"])[1]; sel.append(f"{pol[2:]}_s{sd}")
if len(sel) == 2:
    open(f"{V5}/runs/readiness_select.txt", "w").write(" ".join(sel) + "\n"); print("readiness selection:", sel)

# ---------------------------------------------------------------- replays
def boot(vals, w=None, B=2000):
    vals = np.asarray(vals, float)
    if len(vals) == 0: return (np.nan, np.nan)
    i = rng.integers(0, len(vals), (B, len(vals)))
    return tuple(np.percentile(vals[i].mean(1), [2.5, 97.5]))


def pooled_rms(rows, key, n="n"):
    """sqrt(sum key / sum n) and a bootstrap CI over rows."""
    a = np.array([r[key] if np.isscalar(r[key]) else np.sum(r[key]) for r in rows], float); b = np.array([r[n] for r in rows], float)
    if b.sum() == 0: return np.nan, np.nan, np.nan
    v = math.sqrt(a.sum() / b.sum()); i = rng.integers(0, len(a), (2000, len(a)))
    bs = np.sqrt(a[i].sum(1) / np.maximum(b[i].sum(1), 1)); return v, *np.percentile(bs, [2.5, 97.5])


EM = []
def add(pol, sd, test, metric, v, lo=np.nan, hi=np.nan, n=np.nan): EM.append(dict(policy=pol, train_seed=sd, test=test, metric=metric, value=v, ci95_lo=lo, ci95_hi=hi, n=n))


RP = {}
for f in sorted(glob.glob(f"{EV}/replay_*_T?.json")):
    m = re.search(r"replay_(rigid|comp)_s(\d+)_(T\d)\.json$", f); d = json.load(open(f))
    assert os.environ.get("V5_EV") or (d["meta"]["seed"] == 1001 and d["meta"]["max_steps"] > 11000), f
    RP[(f"P_{m.group(1)}", int(m.group(2)), m.group(3))] = d
for key in sorted(RP) + sorted({(p, "pooled", t) for p, _, t in RP}):
    pol, sd, test = key
    if sd == "pooled":
        ds = [RP[k] for k in RP if k[0] == pol and k[2] == test]
        if len(ds) < 2: continue
    else: ds = [RP[key]]
    rows_ = [r for d in ds for r in d["rows"]]; jn = ds[0]["meta"]["joint_names"]
    k = sum(r["fell"] for r in rows_); n = len(rows_); add(pol, sd, test, "replay_fall_rate", k / n, *wilson(k, n), n)
    for nm, key2 in (("vx_err_rms_m_s", "evx2"), ("yaw_rate_err_rms_rad_s", "ewz2")): add(pol, sd, test, nm, *pooled_rms(rows_, key2), n)
    for nm, k1 in (("vx_err_mean_m_s", "evx"), ("yaw_rate_err_mean_rad_s", "ewz")):
        tot = sum(r["n"] for r in rows_); v = sum(r[k1] for r in rows_) / max(tot, 1)
        per = [r[k1] / r["n"] for r in rows_ if r["n"] > 0]; add(pol, sd, test, nm, v, *boot(per), n)
    for ax in ("x", "y"):
        s1 = sum(r[f"g{ax}"] for r in rows_); s2 = sum(r[f"g{ax}2"] for r in rows_); tot = sum(r["n"] for r in rows_)
        add(pol, sd, test, f"torso_{'roll' if ax == 'x' else 'pitch'}_rate_std_rad_s", math.sqrt(max(s2 / tot - (s1 / tot) ** 2, 0)), n=n)
    tot = sum(r["n"] for r in rows_)
    add(pol, sd, test, "action_change_rms", math.sqrt(sum(np.sum(r["da2"]) for r in rows_) / (tot * 12)), n=n)
    for jt in JT:
        jj = [jn.index(f"{s}_{jt}") for s in ("left", "right")]
        t2 = sum(r["tau2"][j] for r in rows_ for j in jj); add(pol, sd, test, f"tau_rms_Nm_{jt}", math.sqrt(t2 / (2 * tot)), n=n)
        add(pol, sd, test, f"tau_peak_Nm_{jt}", max(r["taumax"][j] for r in rows_ for j in jj), n=n)
        add(pol, sd, test, f"frac_at_torque_limit_{jt}", sum(r["tausat"][j] for r in rows_ for j in jj) / (2 * tot), n=n)
        add(pol, sd, test, f"frac_at_velocity_limit_{jt}", sum(r["vsat"][j] for r in rows_ for j in jj) / (2 * tot), n=n)
        add(pol, sd, test, f"qd_peak_rad_s_{jt}", max(r["qdmax"][j] for r in rows_ for j in jj), n=n)
        add(pol, sd, test, f"pos_limit_margin_min_rad_{jt}", min(r["margin_min"][j] for r in rows_ for j in jj), n=n)

# ---------------------------------------------------------------- pre-fall starts
PF = {}
for f in sorted(glob.glob(f"{EV}/prefall_*_T?.json")):
    m = re.search(r"prefall_(rigid|comp)_s(\d+)_(T\d)\.json$", f); PF[(m.group(1), int(m.group(2)), m.group(3))] = json.load(open(f))
for (pol, sd, test), res in sorted(PF.items()):
    fl = [int(x is not None) for r in res for x in r["tilt_fall_s"]]; add(f"P_{pol}", sd, test, "prefall_fall_rate_tilt30", np.mean(fl), *wilson(sum(fl), len(fl)), len(fl))
for pol in ("rigid", "comp"):
    for test in ("T1", "T2", "T3", "T4", "T5"):
        fl = [int(x is not None) for (p, sd, t), res in PF.items() if p == pol and t == test for r in res for x in r["tilt_fall_s"]]
        if len({sd for (p, sd, t) in PF if p == pol and t == test}) > 1: add(f"P_{pol}", "pooled", test, "prefall_fall_rate_tilt30", np.mean(fl), *wilson(sum(fl), len(fl)), len(fl))
EMd = pd.DataFrame(EM)
if len(EMd): EMd.to_csv(f"{V5}/eval_matrix.csv", index=False, float_format="%.6g")
PP = []
for test in ("T1", "T2", "T3", "T4", "T5"):
    seeds = sorted({sd for (p, sd, t) in PF if t == test and p == "rigid"} & {sd for (p, sd, t) in PF if t == test and p == "comp"})
    for sd in seeds + (["pooled"] if len(seeds) > 1 else []):
        tot = np.zeros(4, int)
        for s_ in (seeds if sd == "pooled" else [sd]):
            A, B = PF[("rigid", s_, test)], PF[("comp", s_, test)]
            za, zb = np.load(f"{EV}/prefall_rigid_s{s_}_{test}.npz"), np.load(f"{EV}/prefall_comp_s{s_}_{test}.npz")
            assert all(np.array_equal(za[k], zb[k]) for k in ("v3_compl", "v3_tt_scale", "v3_tt_std")), ("draws differ", test, s_)  # pairing check
            for ra, rb in zip(A, B):
                assert ra["log"] == rb["log"] and ra["t"] == rb["t"]
                fa = np.array([x is not None for x in ra["tilt_fall_s"]]); fb = np.array([x is not None for x in rb["tilt_fall_s"]])
                c = np.array([(fa & fb).sum(), (fa & ~fb).sum(), (~fa & fb).sum(), (~fa & ~fb).sum()]); tot += c
                if sd != "pooled": PP.append(dict(test=test, seed_pair=s_, log=ra["log"], start_t=ra["t"], both=c[0], rigid_only=c[1], comp_only=c[2], neither=c[3], mcnemar_p=np.nan))
        b, cc = tot[1], tot[2]; p = binomtest(int(min(b, cc)), int(b + cc), 0.5).pvalue if b + cc > 0 else 1.0
        PP.append(dict(test=test, seed_pair=sd, log="all", start_t=np.nan, both=tot[0], rigid_only=b, comp_only=cc, neither=tot[3], mcnemar_p=p))
if PP: pd.DataFrame(PP).to_csv(f"{V5}/prefall_paired.csv", index=False, float_format="%.6g")
print(f"eval_matrix rows {len(EMd)}, replay cells {len(RP)}, prefall cells {len(PF)}, paired rows {len(PP)}")

# ---------------------------------------------------------------- readiness
if os.path.exists(f"{V5}/runs/readiness_select.txt"):
    L = ["# Hardware-readiness checks (simulation only)", "", f"Selected runs (rule in README): {open(f'{V5}/runs/readiness_select.txt').read().strip()}", ""]
    for nm in open(f"{V5}/runs/readiness_select.txt").read().split():
        pol, sd = nm.split("_s"); L += [f"## P_{pol} seed {sd}", ""]
        if len(EMd):
            x = EMd[(EMd.policy == f"P_{pol}") & (EMd.train_seed.astype(str) == sd) & (EMd.test == "T2")]
            if len(x):
                L += ["Replays in T2 (Runs 1-5 command sequences, 224 replays):", "", "| metric | value |", "|---|---|"]
                L += [f"| {r.metric} | {r.value:.4g} |" for r in x.itertuples() if r.metric.startswith(("action_change", "tau_peak", "qd_peak", "pos_limit", "frac_at", "replay_fall"))]; L.append("")
        f = f"{EV}/random600_{nm}_T2.json"
        if os.path.exists(f):
            d = json.load(open(f)); rr = d["rows"]; k = sum(r["fell"] for r in rr); tot = sum(r["n"] for r in rr)
            L += [f"10-min run in T2, {len(rr)} envs, random commands ({d['meta']['random_rule']}): falls {k}/{len(rr)} "
                  f"(Wilson {wilson(k, len(rr))[0]:.1%}-{wilson(k, len(rr))[1]:.1%}); fall times (s) {sorted(r['fall_time_s'] for r in rr if r['fell'])}; "
                  f"action change rms {math.sqrt(sum(np.sum(r['da2']) for r in rr) / (tot * 12)):.4f}; peak |tau| {max(max(r['taumax']) for r in rr):.1f} N m; "
                  f"peak |qd| {max(max(r['qdmax']) for r in rr):.2f} rad/s", ""]
        f = f"{EV}/switch_{nm}_T2/result.txt"
        if os.path.exists(f): L += ["Stand -> walk -> stand switches in T2 (eval_switch_v5.py, stand_07, 256 envs, Play-task final DR):", "", "```", open(f).read().strip(), "```", ""]
    open(f"{V5}/readiness.md", "w").write("\n".join(L) + "\n")
