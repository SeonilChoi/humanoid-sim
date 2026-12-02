"""v4 item 2: noise x compliance grid. Cells s (compliance scale on the identified values, hip pitch 0) x g (scale on the v2
noise std (1.5, 2.0, 1.0) Nm, per-episode U(0.5, 1.75) kept), 3 seeds x 128 replays. Fall = env termination (as v2 replays).
Torso rate std: pooled over all walking steps of the surviving parts (v2 'all_pooled', cut 0.5 s before a fall) and the v2
'inplace' segment metric; mean over seeds. Six cells reuse v1 / v2 runs with the same code and settings (asserted)."""
import json, glob, math, os, numpy as np, pandas as pd
PDR = "/opt/isaac/projects/humanoid_sim/paper_data"; PD = f"{PDR}/v4"
S = ["0", "0.5", "1.0", "1.5"]; G = ["0.0", "0.5", "1.0", "1.5"]
REUSE = {("0", "0.0"): f"{PDR}/runs/replay_rigid_s{{}}.json", ("0", "1.0"): f"{PDR}/v2/runs/replay_rigid_tt_s{{}}.json",
         ("1.0", "0.0"): f"{PDR}/v2/runs/replay_present_s{{}}.json", ("1.0", "1.0"): f"{PDR}/v2/runs/replay_present_tt_s{{}}.json",
         ("0.5", "0.0"): f"{PDR}/v2/runs/replay_psweep_c0.5_s{{}}.json", ("1.5", "0.0"): f"{PDR}/v2/runs/replay_psweep_c1.5_s{{}}.json"}
IDC = {"hip_roll": 0.0130, "ankle_pitch": 0.0134, "knee": 0.0079, "ankle_roll": 0.0057}


def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


rows, src = [], {}
for s in S:
    for g in G:
        for seed in (0, 1, 2):
            fn = REUSE[(s, g)].format(seed) if (s, g) in REUSE else f"{PD}/runs/grid_s{s}_g{g}_s{seed}.json"
            r = json.load(open(fn)); c = r["cfg"]; src[(s, g)] = os.path.relpath(fn, PDR).replace(f"_s{seed}.json", "_s<seed>.json")
            assert c["seed"] == seed
            jc = c["joint_series_compliance"]
            if s == "0": assert not jc, (fn, jc)
            else:
                assert all(abs(jc[k] - v) < 1e-12 for k, v in IDC.items()) and jc.get("hip_pitch", 0) == 0 and jc.get("hip_yaw", 0) == 0, (fn, jc)
                assert c["compliance_scale_range"] == [float(s)] * 2, (fn, c["compliance_scale_range"])
            gs = float(g); assert np.allclose(c["torso_torque_noise_std"], [1.5 * gs, 2.0 * gs, 1.0 * gs]), (fn, c["torso_torque_noise_std"])
            if gs > 0: assert c["torso_torque_noise_scale_range"] == [0.5, 1.75]
            assert c["est_z_offset_range"] is None and not c["est_z_active"]
            er = r["env_rows"]; assert len(er) == 128
            n = sum(e["gyro_n"] for e in er); s1 = np.sum([e["gyro_sum"] for e in er], 0); s2 = np.sum([e["gyro_sumsq"] for e in er], 0)
            sd = np.sqrt(s2 / n - (s1 / n) ** 2)
            ip = [[d["inplace"][f"gyro_std_{a}"] for a in "xy"] for d in r["sim"] if d and "inplace" in d and "gyro_std_x" in d["inplace"]]
            rows.append(dict(s=float(s), g=gs, seed=seed, falls=sum(e["fell"] for e in er), replays=len(er), std_roll_rate_all=sd[0], std_pitch_rate_all=sd[1],
                             std_roll_rate_inplace=np.mean(ip, 0)[0] if ip else np.nan, std_pitch_rate_inplace=np.mean(ip, 0)[1] if ip else np.nan))
D = pd.DataFrame(rows)
out = []
for (s, g), x in D.groupby(["s", "g"]):
    k, n = int(x.falls.sum()), int(x.replays.sum()); lo, hi = wilson(k, n)
    out.append(dict(compliance_scale_s=s, noise_scale_g=g, falls=k, replays=n, fall_rate=k / n, ci95_lo=lo, ci95_hi=hi,
                    falls_per_seed="/".join(str(v) for v in x.sort_values("seed").falls),
                    std_roll_rate_all=x.std_roll_rate_all.mean(), std_pitch_rate_all=x.std_pitch_rate_all.mean(),
                    std_roll_rate_inplace=x.std_roll_rate_inplace.mean(), std_pitch_rate_inplace=x.std_pitch_rate_inplace.mean(),
                    source=src[(f"{s:g}" if s == 0 else f"{s:.1f}", f"{g:.1f}")]))
O = pd.DataFrame(out); O.to_csv(f"{PD}/noise_grid.csv", index=False, float_format="%.5g")
real = pd.read_csv(f"{PDR}/v2/gyro_std.csv"); real = real[real.source == "real"].set_index("segment_type")
L = ["## Item 2: noise x compliance grid (Runs 1-3 replays, 384 per cell = 128 x seeds 0-2)", "",
     "Fall rate k/384 [Wilson 95 % CI]; rows s = compliance scale (identified values x s, hip pitch 0), columns g = noise scale on (1.5, 2.0, 1.0) N·m.", "",
     "| s \\ g | " + " | ".join(G) + " |", "|---|" + "---|" * len(G)]
for s in S:
    L.append(f"| {s} | " + " | ".join(f"{int(r.falls)}/384 = {r.fall_rate:.1%} [{r.ci95_lo:.1%}, {r.ci95_hi:.1%}]"
                                       for g in G for r in [O[(O.compliance_scale_s == float(s)) & (O.noise_scale_g == float(g))].iloc[0]]) + " |")
L += ["", f"Torso roll / pitch rate std (rad/s), all walking pooled, mean over seeds. Real (Runs 1-3): {real.loc['all_pooled','std_x']:.2f} / {real.loc['all_pooled','std_y']:.2f}", "",
      "| s \\ g | " + " | ".join(G) + " |", "|---|" + "---|" * len(G)]
for s in S:
    L.append(f"| {s} | " + " | ".join(f"{r.std_roll_rate_all:.2f} / {r.std_pitch_rate_all:.2f}"
                                       for g in G for r in [O[(O.compliance_scale_s == float(s)) & (O.noise_scale_g == float(g))].iloc[0]]) + " |")
L += ["", f"Same, in-place segments (v2 metric). Real: {real.loc['inplace','std_x']:.2f} / {real.loc['inplace','std_y']:.2f}", "",
      "| s \\ g | " + " | ".join(G) + " |", "|---|" + "---|" * len(G)]
for s in S:
    L.append(f"| {s} | " + " | ".join(f"{r.std_roll_rate_inplace:.2f} / {r.std_pitch_rate_inplace:.2f}"
                                       for g in G for r in [O[(O.compliance_scale_s == float(s)) & (O.noise_scale_g == float(g))].iloc[0]]) + " |")
# rerun check of a reused cell
a = json.load(open(f"{PD}/runs/grid_s1.0_g0.0_s0_rerun.json"))["env_rows"]; b = json.load(open(f"{PDR}/v2/runs/replay_present_s0.json"))["env_rows"]
same = all(x["fell"] == y["fell"] and x["gyro_sum"] == y["gyro_sum"] and x["gyro_sumsq"] == y["gyro_sumsq"] for x, y in zip(a, b))
L += ["", f"Re-run check: s = 1.0, g = 0, seed 0 re-run with the v4 grid script vs the reused v2 `replay_present_s0`: per-env falls and gyro sums identical = {same}"]
open(f"{PD}/summary_grid.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
