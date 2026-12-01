"""paper_data v2 B: 4-env float32 subsets of the seed-0 replay raw arrays (2026-12-01).
  /opt/isaac/IsaacLab-main/.venv/bin/python paper_data/v2/scripts/subset_raw.py
rigid: paper_data/replay_raw/{run}_rigid.npz (v1 seed-0 run, same code / seed / settings); present: paper_data/v2/replay_raw_full/{run}_present.npz.
Keeps envs 0-3 and the keys t, phase, quat_wxyz, q_encoder, q_link, tau_link, contact, alive (+ joint_names for the column order)."""
import os, numpy as np
V2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); PD = os.path.join(V2, "..")
KEEP = ("t", "phase", "quat_wxyz", "q_encoder", "q_link", "tau_link", "contact", "alive"); NE = 4
src = {"rigid": os.path.join(PD, "replay_raw", "{run}_rigid.npz"), "present": os.path.join(V2, "replay_raw_full", "{run}_present.npz")}
os.makedirs(os.path.join(V2, "replay_raw"), exist_ok=True)
for run in ("095329", "095641", "100031"):
    for cond, pat in src.items():
        z = np.load(pat.format(run=run)); out = {}
        for k in z.files:
            seg, key = k.split("_", 1)
            if key == "joint_names": out[k] = z[k]; continue
            if key not in KEEP: continue
            v = z[k] if key == "t" else z[k][:, :NE]
            out[k] = v if v.dtype == bool else v.astype(np.float32)
        fn = os.path.join(V2, "replay_raw", f"{run}_{cond}.npz"); np.savez_compressed(fn, **out)
        print(fn, f"{os.path.getsize(fn) / 1e6:.1f} MB", sorted({k.split('_', 1)[0] for k in out}))
