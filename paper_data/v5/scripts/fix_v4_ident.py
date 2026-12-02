"""paper_data v5 item 0: corrected v4 ident_check A1 / B1 (2026-12-02).
v4 (and v2 replay_raw) store the Isaac Lab torso quaternion, which is x, y, z, w, under the key `quat_wxyz`. The v4 A1 / B1
noise was computed treating it as w, x, y, z, so it was added to the wrong angles. Here the same recipe (white 0.002 rad +
random walk 0.01 rad/sqrt(s) on ZYX roll / pitch, yaw kept, numpy seed 20261202, same draw order as v4) is applied with
the correct order. Output key `quat_xyzw`; all other keys as v4. Check: roll / pitch of A1 minus A0 = the noise (max error
printed), yaw unchanged."""
import numpy as np, os
V4 = "/opt/isaac/projects/humanoid_sim/paper_data/v4/ident_check"; OUT = "/opt/isaac/projects/humanoid_sim/paper_data/v5/v4_fix/ident_check"
DT = 0.02; RUNS = ("095329", "095641", "100031")


def q2e(q):  # xyzw -> roll, pitch, yaw (ZYX)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return (np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)), np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def e2q(r, p, y):  # -> xyzw
    cr, sr, cp, sp, cy, sy = np.cos(r / 2), np.sin(r / 2), np.cos(p / 2), np.sin(p / 2), np.cos(y / 2), np.sin(y / 2)
    return np.stack((sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy), -1)


rng = np.random.default_rng(20261202); NOISE = {}
def noise(key, shape):
    if key not in NOISE:
        white = rng.normal(0, 0.002, shape + (2,)); walk = np.cumsum(rng.normal(0, 0.01 * np.sqrt(DT), shape + (2,)), 0)
        NOISE[key] = white + walk
    return NOISE[key]


def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


for run in RUNS:
    A0 = dict(np.load(f"{V4}/A0/{run}.npz")); B0 = dict(np.load(f"{V4}/B0/{run}.npz"))
    segs = sorted({int(k.split("_")[0][3:]) for k in A0 if k.startswith("seg")})
    out = {"A1": {}, "B1": {}}
    for name, src in (("A1", A0), ("B1", B0)):
        for kk, v in src.items():
            out[name][kk.replace("quat_wxyz", "quat_xyzw")] = v
    for k in segs:  # same draw order as v4: A1 noise of (run, k), then B1 reuses it
        for name in ("A1", "B1"):
            d = out[name]
            if name == "B1":
                for key in ("quat_xyzw", "gyro_body"):
                    v = d[f"seg{k}_{key}"]; d[f"seg{k}_{key}"] = np.concatenate((v[:1], v[:-1]), 0)
            q = d[f"seg{k}_quat_xyzw"].astype(np.float64); r, p, y = q2e(q); n = noise((run, k), r.shape)
            q2 = e2q(r + n[..., 0], p + n[..., 1], y); d[f"seg{k}_quat_xyzw"] = q2.astype(np.float32)
            r2, p2, y2 = q2e(q2)
            err = max(np.abs(wrap(r2 - r - n[..., 0])).max(), np.abs(wrap(p2 - p - n[..., 1])).max(), np.abs(wrap(y2 - y)).max())
            print(f"CHECK {name} {run} seg{k}: max |angle error| after rebuild {err:.2e} rad; noise rms roll {n[...,0].std():.4f} pitch {n[...,1].std():.4f}")
    for name, d in out.items():
        os.makedirs(f"{OUT}/{name}", exist_ok=True); np.savez_compressed(f"{OUT}/{name}/{run}.npz", **d)
print("WROTE", OUT)
