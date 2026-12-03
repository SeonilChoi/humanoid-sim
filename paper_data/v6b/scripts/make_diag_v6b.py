"""paper_data v6b item 1 tables from diag/diag_{rigid,present}.npz (diag_v6b.py). Writes diag/diag_rates.csv (per start x
variant x condition, medians over the 8 envs), diag/per_step_<cond>.csv (per physics step, per env) and diag/summary_diag.md.

Window rate = rotation vector of q(0)^-1 q(t) / t (body frame of the start attitude): the mean torso rate over (0, t], as
computed from root_quat_xyzw_600hz in the request. t = 1, 6, 30 physics steps = 1.7, 10, 50 ms. "PhysX" = the instantaneous
body-frame rate the solver reports after step 1."""
import numpy as np, pandas as pd, os
from scipy.spatial.transform import Rotation as Rot
D = "/opt/isaac/projects/humanoid_sim/paper_data/v6b/diag"
VLAB = dict(a="a as now", b="b root vel written last", c="c no -c*tau", d0="d sole centre 0 mm", d3="d sole centre 3 mm",
            e="e zero root / joint vel", f="f lowest mesh vertex 1 mm (extra)")
rows, steps = [], []
for cond in ("rigid", "present"):
    Z = np.load(f"{D}/diag_{cond}.npz", allow_pickle=True); P = int(Z["per_start"]); dt = float(Z["dt_600hz"]); starts = Z["starts"]
    vars_ = [v for v in VLAB if f"{v}::quat" in Z.files]
    for v in vars_:
        q = Z[f"{v}::quat"]; S = q.shape[0]; N = q.shape[1]
        r0 = Rot.from_quat(q[0]); win = {}
        for n_ in (1, 6, 30):
            win[n_] = (r0.inv() * Rot.from_quat(q[n_])).as_rotvec() / (n_ * dt)  # (N, 3), xyzw = scipy order
        av, lv, fc, low, cen, qv = (Z[f"{v}::{k}"] for k in ("angvel_b", "linvel_b", "fc", "low", "centre", "qvel"))
        fz = np.linalg.norm(fc, axis=-1)  # (S, N, 2)
        for j, (lg, row, t) in enumerate(starts):
            e = slice(j * P, (j + 1) * P); g = Z[f"log{j}::gyro"]; ev = Z[f"log{j}::est_v"]; ct = Z[f"log{j}::contact"]
            md = lambda x: np.median(x[e], 0)
            r = dict(cond=cond, variant=v, log=lg, row=int(row), t=float(t), start=f"{lg} {float(t):.2f}",
                     log_gyro_x=g[0, 0], log_gyro_y=g[0, 1], log_gyro_z=g[0, 2], log_gyro_next_x=g[1, 0], log_gyro_next_y=g[1, 1], log_gyro_next_z=g[1, 2],
                     log_estv_x=ev[0, 0], log_estv_y=ev[0, 1], log_estv_z=ev[0, 2], log_contact=f"{int(ct[0, 0])}{int(ct[0, 1])}",
                     phase=float(Z[f"log{j}::phase"][0]))
            for n_, nm in ((1, "1.7ms"), (6, "10ms"), (30, "50ms")):
                for a, ax in enumerate("xyz"): r[f"rate_{nm}_{ax}"] = md(win[n_])[a]
            for a, ax in enumerate("xyz"):
                r[f"physx_rate_step1_{ax}"] = md(av[1])[a]; r[f"linvel_step0_{ax}"] = md(lv[0])[a]; r[f"linvel_step1_{ax}"] = md(lv[1])[a]
            r.update(low_L_mm=md(low[0])[0] * 1e3, low_R_mm=md(low[0])[1] * 1e3, centre_L_mm=md(cen[0])[0] * 1e3, centre_R_mm=md(cen[0])[1] * 1e3,
                     min_low_mm_allenvs=low[0][e].min() * 1e3, Fc_L_step1_N=md(fz[1])[0], Fc_R_step1_N=md(fz[1])[1],
                     Fc_max_first10ms_N=np.median(fz[1:7, e].max(axis=(0, 2))), Fc_L_50ms_N=md(fz[30])[0], Fc_R_50ms_N=md(fz[30])[1],
                     qvel_maxabs_step1=np.median(np.abs(qv[1, e]).max(-1)), qvel_maxabs_step0=np.median(np.abs(qv[0, e]).max(-1)))
            rows.append(r)
        for s in range(S):
            for n in range(N):
                steps.append((cond, v, starts[n // P][0], float(starts[n // P][2]), n % P, s, s * dt * 1e3, *av[s, n], *lv[s, n], *fc[s, n, 0], *fc[s, n, 1],
                              low[s, n, 0] * 1e3, low[s, n, 1] * 1e3, cen[s, n, 0] * 1e3, cen[s, n, 1] * 1e3, *qv[s, n]))
    names = list(Z["joint_names"])
    pd.DataFrame([x for x in steps if x[0] == cond], columns=["cond", "variant", "log", "t", "env", "step", "time_ms", "wx_b", "wy_b", "wz_b", "vx_b", "vy_b", "vz_b",
                 "FL_x", "FL_y", "FL_z", "FR_x", "FR_y", "FR_z", "lowL_mm", "lowR_mm", "centreL_mm", "centreR_mm"] + [f"qd_{n}" for n in names]
                 ).round(5).to_csv(f"{D}/per_step_{cond}.csv.gz", index=False)
R = pd.DataFrame(rows); R.round(4).to_csv(f"{D}/diag_rates.csv", index=False)

f3 = lambda x, y, z: f"{x:+.2f} / {y:+.2f} / {z:+.2f}"
L = ["# v6b item 1: first-100-ms diagnostics (medians over 8 envs; rates in rad/s, body frame, roll / pitch / yaw)", ""]
for st in R.start.unique():
    x = R[R.start == st]; r0 = x.iloc[0]
    L += [f"## {st} (row {r0.row}; log contact L/R {r0.log_contact}, phase {r0.phase:.2f})", "",
          f"Logged gyro at the start row {f3(r0.log_gyro_x, r0.log_gyro_y, r0.log_gyro_z)}, next row {f3(r0.log_gyro_next_x, r0.log_gyro_next_y, r0.log_gyro_next_z)}; "
          f"estimator velocity (obs 9-11) {f3(r0.log_estv_x, r0.log_estv_y, r0.log_estv_z)} m/s", "",
          "| cond | variant | 1.7 ms | 10 ms | 50 ms | lowest vertex L / R at start (mm) | contact force L / R step 1 (N) | max |qd| step 1 (rad/s) |", "|---|---|---|---|---|---|---|---|"]
    for _, r in x.iterrows():
        L.append(f"| {r.cond} | {VLAB[r.variant]} | {f3(r['rate_1.7ms_x'], r['rate_1.7ms_y'], r['rate_1.7ms_z'])} | {f3(r.rate_10ms_x, r.rate_10ms_y, r.rate_10ms_z)} | "
                 f"{f3(r.rate_50ms_x, r.rate_50ms_y, r.rate_50ms_z)} | {r.low_L_mm:+.1f} / {r.low_R_mm:+.1f} | {r.Fc_L_step1_N:.0f} / {r.Fc_R_step1_N:.0f} | {r.qvel_maxabs_step1:.2f} |")
    L.append("")
# pooled over the 10 walking starts of Runs 1-3: median over starts of |window rate - logged start-row gyro|
L += ["## Runs 1-3, 10 walking starts pooled: median over starts of |window rate − logged start-row gyro| (rad/s, roll / pitch / yaw)", "",
      "| cond | variant | 1.7 ms | 10 ms | 50 ms | median lowest vertex (mm) | median contact force step 1, sum L+R (N) |", "|---|---|---|---|---|---|---|"]
W = R[~R.log.isin(["182228"])]
for (c_, v), x in W.groupby(["cond", "variant"], sort=False):
    dd = lambda nm: [np.median(np.abs(x[f"rate_{nm}_{a}"] - x[f"log_gyro_{a}"])) for a in "xyz"]
    L.append(f"| {c_} | {VLAB[v]} | {f3(*dd('1.7ms'))} | {f3(*dd('10ms'))} | {f3(*dd('50ms'))} | {np.median(np.minimum(x.low_L_mm, x.low_R_mm)):+.1f} | "
             f"{np.median(x.Fc_L_step1_N + x.Fc_R_step1_N):.0f} |")
open(f"{D}/summary_diag.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
