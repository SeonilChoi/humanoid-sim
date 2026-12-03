"""paper_data v6e item 1: encoder zero offsets per condition from the foot_flat runs (runs/foot_flat/<tag>.npz).
Offset (deg) = the joint-angle increment that brings the mean sole tilt in standing double support (11-21 hard-floor logs) to 0.
The tilt-to-joint sign per joint is the one that reproduces the stored sets (and the DQ check, runs/foot_flat/dq_*.log):
left pitch / roll = -tilt, right pitch / roll = +tilt.   python zero_offsets_v6e.py  (from paper_data/v6e)"""
import csv
import numpy as np

SIGN = {"left_ankle_pitch": ("pitchL", -1), "right_ankle_pitch": ("pitchR", 1), "left_ankle_roll": ("rollL", -1), "right_ankle_roll": ("rollR", 1)}
USED_COMPL = {"left_ankle_pitch": 2.62, "right_ankle_pitch": 2.59, "left_ankle_roll": 2.36, "right_ankle_roll": 1.56}  # C1-C3 in v6 / v6c
USED_RIGID = {"left_ankle_pitch": 3.23, "right_ankle_pitch": 1.97, "left_ankle_roll": 0.52, "right_ankle_roll": 0.79}  # C0
TAGS = ["C0", "cfg52f82f6", "C1", "C2", "C3"]
res = {}
for t in TAGS:
    d = np.load(f"runs/foot_flat/{t}.npz", allow_pickle=True)  # own files; "mode" was saved as an object array
    m = d["mode"] == "stand"
    res[t] = {j: s * float(d[k][m].mean()) for j, (k, s) in SIGN.items()}
    res[t]["_se"] = {j: float(d[k][m].std(ddof=1) / np.sqrt(m.sum())) for j, (k, _) in SIGN.items()}
    print(t, "stand samples", int(m.sum()), "compliance used (rad/Nm):",
          {str(n): round(float(c), 5) for n, c in zip(d["names"], d["compl_applied"]) if "left" in str(n)})
rows = []
for j in SIGN:
    r = {"joint": j, "used_C0_deg": USED_RIGID[j], "used_C1_C2_C3_deg": USED_COMPL[j]}
    for t in TAGS:
        r[f"{t}_deg"] = round(res[t][j], 3)
    for t in TAGS:
        r[f"{t}_rad"] = round(float(np.radians(res[t][j])), 5)
    r["sample_se_deg_C1"] = round(res["C1"]["_se"][j], 3)
    r["used_C0_rad"] = round(float(np.radians(USED_RIGID[j])), 5); r["used_C1_C2_C3_rad"] = round(float(np.radians(USED_COMPL[j])), 5)
    r["C0_minus_used_rad"] = round(float(np.radians(res["C0"][j] - USED_RIGID[j])), 5)
    for t in ["cfg52f82f6", "C1", "C2", "C3"]:
        r[f"{t}_minus_used_rad"] = round(float(np.radians(res[t][j] - USED_COMPL[j])), 5)
    r["C2_minus_C1_rad"] = round(float(np.radians(res["C2"][j] - res["C1"][j])), 5)
    r["C3_minus_C1_rad"] = round(float(np.radians(res["C3"][j] - res["C1"][j])), 5)
    rows.append(r)
for t in ["hip_yaw", "hip_roll", "hip_pitch", "knee"]:
    rows.append({"joint": f"left/right_{t}", **{k: 0 for k in rows[0] if k != "joint"}})
w = csv.DictWriter(open("zero_offsets.csv", "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows[:4]:
    print(r)
print("max |diff| > 0.002 rad:", {k: max(abs(r[k]) for r in rows[:4]) for k in rows[0] if k.endswith("_rad") and ("minus" in k)})
