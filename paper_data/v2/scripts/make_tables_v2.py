"""paper_data v2 tables from v2/runs/*.json, with the v1 runs (paper_data/runs, previous fit comp1 / rigid) alongside.
  /opt/isaac/IsaacLab-main/.venv/bin/python paper_data/v2/scripts/make_tables_v2.py
Writes v2/fall_stats.csv, v2/state_start.csv, v2/gyro_std.csv (same columns as v1; new conditions only),
v2/compliance_sweep_present.csv and v2/summary.md. v1 files are only read."""
import glob, json, os, re
import numpy as np, pandas as pd

import sys; sys.path.insert(0, "/opt/isaac/projects/arti_h1_olaf_52f82f6/scripts/real2sim/walk_replay"); from real import load_real
V2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
V1 = os.path.join(V2, "..")
SEG = ("inplace", "fwd", "turn", "postturn")
NEW = ["present", "present_tt", "present_hp", "present_hp_tt"]
NEW_RIGID = ["rigid_tt"]  # 12-02: compliance 0 + replay torso noise (1.5, 2.0, 1.0) Nm
OLD = ["rigid", "comp1", "comp1_tt"]
SS_NEW = NEW
SS_OLD = ["rigid", "rigid_tt", "comp1", "comp1_tt"]


def load(rdir, prefix):
    out = []
    for f in sorted(glob.glob(os.path.join(rdir, f"{prefix}_*_s*.json"))):
        m = re.match(rf"{prefix}_(.+)_s(\d+)\.json", os.path.basename(f))
        out.append((m.group(1), int(m.group(2)), json.load(open(f))))
    return out


def fall_rows(rep):
    rows = []
    for cond, seed, r in rep:
        assert not r["cfg"].get("est_z_active", False), (cond, seed)
        for e in r["env_rows"]:
            rows.append(dict(condition=cond, run=e["run"], segment=e["segment"], seed=seed, env=e["env"], fell=e["fell"],
                             time_to_fall_s=e["time_to_fall_s"], fall_after_turn=e["fall_after_turn"],
                             s_since_turn_end=e["s_since_turn_end"], turning_at_fall=e["turning_at_fall"],
                             compl_scale=round(e["compl_scale"], 4)))
    return pd.DataFrame(rows)


def ss_rows(ss):
    rows = []
    for cond, seed, res in ss:
        for r in res:
            if not r["real_fall"]: continue
            for k, fl in enumerate(r["sim_fell_env"]):
                rows.append(dict(condition=cond, real_fall_id=f"{r['log']}_t{r['real_fall_t']:.2f}", start_offset_s=round(r["real_fall_in"], 2),
                                 start_t=r["t"], seed=seed, env=k, fell=fl))
    return pd.DataFrame(rows)


def gyro_rows(rep):
    g = []
    for cond, seed, r in rep:
        for st in SEG:
            v = [[d[st][f"gyro_std_{a}"] for a in "xyz"] for d in r["sim"] if d and st in d and "gyro_std_x" in d[st]]
            if v: g.append(dict(source="sim", condition=cond, seed=seed, segment_type=st, n_segments=len(v), **dict(zip(("std_x", "std_y", "std_z"), np.mean(v, 0)))))
        n = sum(e["gyro_n"] for e in r["env_rows"]); s1 = np.sum([e["gyro_sum"] for e in r["env_rows"]], 0); s2 = np.sum([e["gyro_sumsq"] for e in r["env_rows"]], 0)
        sd = np.sqrt(s2 / n - (s1 / n) ** 2)
        g.append(dict(source="sim", condition=cond, seed=seed, segment_type="all_pooled", n_segments=None, std_x=sd[0], std_y=sd[1], std_z=sd[2]))
    return g


rep2 = load(os.path.join(V2, "runs"), "replay")
for cond, seed, r in rep2:  # the compliance actually used must be the identified one (zero for rigid_tt)
    jc = r["cfg"]["joint_series_compliance"]
    if cond in NEW_RIGID:
        assert not jc and list(r["cfg"]["torso_torque_noise_std"]) == [1.5, 2.0, 1.0], (cond, r["cfg"]); continue
    assert jc.get("hip_roll") == 0.0130 and jc.get("ankle_pitch") == 0.0134 and jc.get("knee") == 0.0079 and jc.get("ankle_roll") == 0.0057, (cond, jc)
    assert jc.get("hip_pitch", 0.0) == (0.0063 if "_hp" in cond else 0.0), (cond, jc)
rep1 = [x for x in load(os.path.join(V1, "runs"), "replay") if x[0] in OLD]
F2 = fall_rows(rep2); F1 = fall_rows(rep1)
F2[F2.condition.isin(NEW_RIGID + NEW)].to_csv(os.path.join(V2, "fall_stats.csv"), index=False)
F = pd.concat([F1, F2])

sw = F2[F2.condition.str.startswith("psweep_c") | (F2.condition == "present")].copy()
sw["c_scale"] = sw.condition.map(lambda c: 1.0 if c == "present" else float(c[len("psweep_c"):]))
E = sw.groupby(["c_scale", "seed"]).fell.agg(["sum", "count"]).reset_index()
E["fall_rate"] = E["sum"] / E["count"]
E.rename(columns={"sum": "falls", "count": "replays"}).to_csv(os.path.join(V2, "compliance_sweep_present.csv"), index=False)
E1 = pd.read_csv(os.path.join(V1, "compliance_sweep.csv"))

S2 = ss_rows(load(os.path.join(V2, "runs"), "ss"))
S2.to_csv(os.path.join(V2, "state_start.csv"), index=False)
S1 = pd.read_csv(os.path.join(V1, "state_start.csv"))
S = pd.concat([S1[S1.condition.isin(SS_OLD)], S2])

G2 = pd.DataFrame(gyro_rows([x for x in rep2 if x[0] in NEW_RIGID + NEW]))
r0 = rep2[0][2]
real = []
for st in SEG:
    v = [[d[st][f"gyro_std_{a}"] for a in "xyz"] for d in r0["real"] if d and st in d and "gyro_std_x" in d[st]]
    if v: real.append(dict(source="real", condition="real", seed=None, segment_type=st, n_segments=len(v), **dict(zip(("std_x", "std_y", "std_z"), np.mean(v, 0)))))
gr = np.concatenate([D["gyro"] for x in ("095329", "095641", "100031") for D in load_real(f"/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_20261121_{x}.csv")])
real.append(dict(source="real", condition="real", seed=None, segment_type="all_pooled", n_segments=4, std_x=gr[:, 0].std(), std_y=gr[:, 1].std(), std_z=gr[:, 2].std()))
G2 = pd.concat([pd.DataFrame(real), G2])
G2.to_csv(os.path.join(V2, "gyro_std.csv"), index=False)
G1 = pd.read_csv(os.path.join(V1, "gyro_std.csv"))
G = pd.concat([G1[G1.condition.isin(OLD)], G2[G2.source == "sim"]])

CMP = ["rigid", "rigid_tt", "comp1", "comp1_tt"] + NEW
tag = {c: "(v1, previous fit)" for c in OLD}; tag.update({c: "(v2, identified)" for c in NEW}); tag["rigid"] = "(v1)"; tag["rigid_tt"] = "(v2, compliance 0)"
ss_tag = {"rigid": "(v1)", "rigid_tt": "(v1, state-start noise)", "comp1": "(v1, previous fit)", "comp1_tt": "(v1, previous fit)"}
L = ["# paper_data v2 summary (generated by v2/scripts/make_tables_v2.py)", "",
     "v1 rows (rigid, comp1, comp1_tt) are read from paper_data/ (previous fit: hip_roll 0.0211, ankle_pitch 0.0164, hip_pitch 0.0063, knee 0.0057, ankle_roll 0.0028).",
     "rigid_tt (v2): compliance 0, replay torso noise (1.5, 2.0, 1.0) Nm with scale U(0.5, 1.75), as present_tt.",
     "v2 rows use the identified values: hip_roll 0.0130, ankle_pitch 0.0134, knee 0.0079, ankle_roll 0.0057; hip_pitch 0 (present*) or 0.0063 (present_hp*). Scale fixed at 1.0.", "",
     "## B. Replay falls (32 envs x 4 walk segments = 128 per seed)", "",
     "| Condition | falls per seed | mean rate | after a turn (<= 3 s) / falls |", "|---|---|---|---|"]
for c in CMP:
    d = F[F.condition == c]
    if d.empty: continue
    per = d.groupby("seed").fell.sum()
    L.append(f"| {c} {tag[c]} | {', '.join(str(int(v)) for v in per.values)} / 128 | {d.fell.mean() * 100:.1f} % | {int(d.fall_after_turn.sum())} / {int(d.fell.sum())} |")
L += ["", "Fall timing (all seeds): during a turn command / within 3 s after a turn ended / other", ""]
for c in CMP:
    d = F[(F.condition == c) & (F.fell == 1)]
    if d.empty: L.append(f"- {c}: no falls"); continue
    L.append(f"- {c}: {int((d.turning_at_fall == 1).sum())} / {int(d.fall_after_turn.sum())} / {int(len(d) - (d.turning_at_fall == 1).sum() - d.fall_after_turn.sum())}; fall time median {d.time_to_fall_s.median():.1f} s")
segs = [(x, len(D["g_full"]) * 0.02, D["fell"]) for x in ("095329", "095641", "100031")
        for D in load_real(f"/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_20261121_{x}.csv")]
L += ["", "Per walk segment (all seeds, 96 replays each): sim falls / sim falls in the last 3 s of the segment (= near the real fall)", "",
      "| Condition | " + " | ".join(f"{r} seg{k} ({T:.0f} s, real {'fell' if fl else 'no fall'})" for k, (r, T, fl) in enumerate(segs)) + " |",
      "|---|" + "---|" * len(segs)]
for c in CMP:
    d = F[F.condition == c]; cells = []
    if d.empty: continue
    for k, (r, T, fl) in enumerate(segs):
        g = d[d.segment == k]; f = g[g.fell == 1].time_to_fall_s
        cells.append(f"{len(f)} / {int((f >= T - 3.0).sum())}")
    L.append(f"| {c} | " + " | ".join(cells) + " |")
L += ["", "Real robot: 3 of 4 walk segments fell.", "",
      "## C. Starts from real pre-fall states (real fall within the 3 s horizon; noise = (2.0, 2.5, 2.0) Nm as v1)", "",
      "| Condition | sim fall rate per seed | mean |", "|---|---|---|"]
for c in ["rigid", "rigid_tt", "comp1", "comp1_tt"] + SS_NEW:
    d = S[S.condition == c]
    if d.empty: continue
    per = d.groupby("seed").fell.mean() * 100
    L.append(f"| {c} {ss_tag.get(c, tag.get(c, ''))} | {', '.join(f'{v:.1f} %' for v in per.values)} | {d.fell.mean() * 100:.1f} % |")
L += ["", "## D. Torso angular-rate std (rad/s, x / y / z; mean over seeds)", "", "| Condition | in place (as 11-22) | all walking, pooled |", "|---|---|---|"]
ri = G2[(G2.source == "real") & (G2.segment_type == "inplace")].iloc[0]; rp = G2[(G2.source == "real") & (G2.segment_type == "all_pooled")].iloc[0]
L.append(f"| real | {ri.std_x:.2f} / {ri.std_y:.2f} / {ri.std_z:.2f} | {rp.std_x:.2f} / {rp.std_y:.2f} / {rp.std_z:.2f} |")
for c in CMP:
    a = G[(G.condition == c) & (G.segment_type == "inplace")]; b = G[(G.condition == c) & (G.segment_type == "all_pooled")]
    if a.empty: continue
    L.append(f"| {c} {tag[c]} | {a.std_x.mean():.2f} / {a.std_y.mean():.2f} / {a.std_z.mean():.2f} | {b.std_x.mean():.2f} / {b.std_y.mean():.2f} / {b.std_z.mean():.2f} |")
L += ["", "## E. Compliance scale sweep (no torso noise): previous fit (v1) vs identified values (v2, hip_pitch 0)", "",
      "| c scale | previous fit: falls per seed (/128) | rate | identified: falls per seed (/128) | rate |", "|---|---|---|---|---|"]
for c in sorted(set(E.c_scale) | set(E1.c_scale)):
    a = E1[E1.c_scale == c]; b = E[E.c_scale == c]
    ca = f"{', '.join(str(int(v)) for v in a.falls)} | {a.falls.sum() / a.replays.sum() * 100:.1f} %" if len(a) else "- | -"
    cb = f"{', '.join(str(int(v)) for v in b['sum'])} | {b['sum'].sum() / b['count'].sum() * 100:.1f} %" if len(b) else "- | -"
    L.append(f"| {c} | {ca} | {cb} |")
open(os.path.join(V2, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
