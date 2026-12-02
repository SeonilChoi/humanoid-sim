"""v4 item 4: paired 2x2 tables for the Run 5 fall scene (rigid_paired env k vs present env k, same random stream).
Fall = pelvis tilt > 30 deg in the 600 Hz record within 2.5 s (v3 / v3c definition)."""
import numpy as np, pandas as pd, math, json
PD = "/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v4"; TF = 219.7214


def tilt(q):
    x, y = q[..., 0], q[..., 1]; return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y) / (q ** 2).sum(-1), -1, 1)))


def ft(R):
    T = tilt(R["root_quat_xyzw_600hz"]); dt = float(R["dt_600hz"])
    return [(np.flatnonzero(T[:, e] > 30)[0] * dt if (T[:, e] > 30).any() else None) for e in range(T.shape[1])], T.max(0)


rows, L = [], []
for st in ["-1.50", "-1.25", "-1.00"]:
    P = np.load(f"{PD}/runs/paired/run5_s{st}_present.npz"); R = np.load(f"{PD}/runs/paired/run5_s{st}_rigid_paired.npz")
    rp, rr = np.load(f"{PD}/runs/paired/run5_s{st}_present_rng.npz"), np.load(f"{PD}/runs/paired/run5_s{st}_rigid_paired_rng.npz")
    assert str(rp["rng_after_reset"]) == str(rr["rng_after_reset"]) and str(rp["rng_end"]) == str(rr["rng_end"])
    t0 = float(P["start_t"]); assert t0 == float(R["start_t"])
    fp, mp = ft(P); fr, mr = ft(R)
    for e in range(64):
        rows.append(dict(run="run5", start=st, t0=round(t0, 4), env=e, rigid_fell=int(fr[e] is not None), present_fell=int(fp[e] is not None),
                         rigid_fall_time_after_start_s=round(fr[e], 4) if fr[e] is not None else "", present_fall_time_after_start_s=round(fp[e], 4) if fp[e] is not None else "",
                         rigid_fall_time_rel_real_s=round(t0 + fr[e] - TF, 4) if fr[e] is not None else "", present_fall_time_rel_real_s=round(t0 + fp[e] - TF, 4) if fp[e] is not None else "",
                         rigid_max_tilt_deg=round(float(mr[e]), 2), present_max_tilt_deg=round(float(mp[e]), 2)))
df = pd.DataFrame(rows); df.to_csv(f"{PD}/paired_fallscene.csv", index=False)
L += ["## Item 4: paired fall scene (Run 5, 64 paired envs per start; rows rigid, columns present)", "",
      "| start | t0 (s) | both fell | rigid only | present only | neither | rigid k/64 | present k/64 | exact McNemar p (two-sided) |", "|---|---|---|---|---|---|---|---|---|"]
for st in ["-1.50", "-1.25", "-1.00"]:
    x = df[df.start == st]; a = int(((x.rigid_fell == 1) & (x.present_fell == 1)).sum()); b = int(((x.rigid_fell == 1) & (x.present_fell == 0)).sum())
    c = int(((x.rigid_fell == 0) & (x.present_fell == 1)).sum()); d = int(((x.rigid_fell == 0) & (x.present_fell == 0)).sum())
    n = b + c; p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0
    L.append(f"| {st} s | {x.t0.iloc[0]:.4f} | {a} | {b} | {c} | {d} | {a + b} | {a + c} | {p:.3g} |")
L += ["", "Fall times relative to the real fall (s): median (min … max)", ""]
for st in ["-1.50", "-1.25", "-1.00"]:
    x = df[df.start == st]
    for c in ("rigid", "present"):
        v = np.array([float(t) for t in x[f"{c}_fall_time_rel_real_s"] if t != ""])
        L.append(f"- {st} {c}: " + (f"n {len(v)}, median {np.median(v):+.3f} ({v.min():+.3f} … {v.max():+.3f})" if len(v) else "none"))
open(f"{PD}/summary_paired.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
