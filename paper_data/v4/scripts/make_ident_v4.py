"""v4 item 1: derive the measurement-side mismatch sets from the simulated A0 / B0 arrays and check A0 / B0 against v2 B.
A1 = A0 + IMU roll / pitch white noise (0.002 rad per 50 Hz sample) + bias random walk (0.01 rad/sqrt(s), from 0 at the
     segment start), independent per env / segment / axis, rng seed 20261202; yaw untouched.
A2 = A0 with the IMU (quaternion and gyro) delayed by 20 ms = 1 sample at 50 Hz relative to the encoders / torques
     (first sample repeated).
A3 = A0 with the reported torque x 0.8 (A3_tau0.8) and x 1.2 (A3_tau1.2).
B1 = B0 + A2 delay, then A1 noise (same noise realisation as A1).
The dynamics of A1-A3 / B1 are those of A0 / B0 (the policy saw the unperturbed sim sensors)."""
import numpy as np, os, shutil, glob
PD = "/opt/isaac/projects/humanoid_sim/paper_data/v4/ident_check"; V2 = "/opt/isaac/projects/humanoid_sim/paper_data/v2/replay_raw"
DT = 0.02; RUNS = ("095329", "095641", "100031")


def q2e(q):  # wxyz -> roll, pitch, yaw (ZYX)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return (np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)), np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def e2q(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r / 2), np.sin(r / 2), np.cos(p / 2), np.sin(p / 2), np.cos(y / 2), np.sin(y / 2)
    return np.stack((cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy), -1)


rng = np.random.default_rng(20261202); NOISE = {}
def noise(key, shape):  # same realisation for A1 and B1 (key = run, segment)
    if key not in NOISE:
        white = rng.normal(0, 0.002, shape + (2,)); walk = np.cumsum(rng.normal(0, 0.01 * np.sqrt(DT), shape + (2,)), 0)
        NOISE[key] = white + walk
    return NOISE[key]


def imu_noise(d, run, k):
    q = d[f"seg{k}_quat_wxyz"].astype(np.float64); r, p, y = q2e(q); n = noise((run, k), r.shape)
    d[f"seg{k}_quat_wxyz"] = e2q(r + n[..., 0], p + n[..., 1], y).astype(np.float32)


def delay(d, k):
    for key in ("quat_wxyz", "gyro_body"):
        v = d[f"seg{k}_{key}"]; d[f"seg{k}_{key}"] = np.concatenate((v[:1], v[:-1]), 0)


for run in RUNS:
    A0 = dict(np.load(f"{PD}/A0/{run}.npz")); B0 = dict(np.load(f"{PD}/B0/{run}.npz"))
    segs = sorted({int(k.split("_")[0][3:]) for k in A0 if k.startswith("seg")})
    out = {"A1": dict(A0), "A2": dict(A0), "A3_tau0.8": dict(A0), "A3_tau1.2": dict(A0), "B1": dict(B0)}
    for k in segs:
        imu_noise(out["A1"], run, k)
        delay(out["A2"], k)
        out["A3_tau0.8"][f"seg{k}_tau_link"] = (A0[f"seg{k}_tau_link"] * 0.8).astype(np.float32)
        out["A3_tau1.2"][f"seg{k}_tau_link"] = (A0[f"seg{k}_tau_link"] * 1.2).astype(np.float32)
        delay(out["B1"], k); imu_noise(out["B1"], run, k)
    for name, d in out.items():
        os.makedirs(f"{PD}/{name}", exist_ok=True); np.savez_compressed(f"{PD}/{name}/{run}.npz", **d)
    # checks vs v2 B (rigid = v1 seed-0 rigid run, present = v2 seed-0 present run; envs 0-3)
    for name, ref in (("A0", f"{V2}/{run}_rigid.npz"), ("B0", f"{V2}/{run}_present.npz")):
        a = np.load(f"{PD}/{name}/{run}.npz"); b = np.load(ref)
        m = max(float(np.abs(a[kk].astype(np.float64) - b[kk].astype(np.float64)).max()) for kk in b.files if kk != "joint_names" and kk in a.files)
        print(f"CHECK {name} {run} vs v2 B: max abs diff over common keys {m:.3g}; alive all = {all(a[f'seg{k}_alive'].all() for k in segs)}")
print("WROTE A1 A2 A3_tau0.8 A3_tau1.2 B1")
