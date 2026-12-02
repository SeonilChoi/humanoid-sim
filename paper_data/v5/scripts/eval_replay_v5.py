"""paper_data v5 item 2 (replays): one policy in one test simulator, the recorded command sequences of all walking segments
of Runs 1-5 ("same command sequence", not a reproduction of the real runs: the states differ).

All 7 walk segments run at once: env group j (E envs) replays segment j from the stance (stand->walk switch), so one run gives
7 x E replays. Each env follows its segment's g (logged g0..g2, walk_keys blend as in training) until the segment ends; after
that it is ignored. Fall = env termination (v2 criterion: trunk point below 0.2 m or tilt > 0.8 rad = 45.8 deg).
Settings as the v2 replays (start DR level, pushes off, est_z_offset_range None, 300 s episodes) on humanoid_sim; the test
simulator only changes the joint model, the torso noise and the IMU latency:
  T1  rigid, no torso noise
  T2  identified compliance (scale 1), torso noise (1.5, 2.0, 1.0) N m x U(0.5, 1.75)
  T3  identified compliance x 1.5, same noise
  T4  T2 + backlash +-0.5 deg at hip roll / ankle pitch + IMU 20 ms later (imu_latency_s 0.02 -> 0.04, quaternion, gyro, accel)
  T5  T2 with left / right compliance: hip roll 0.0162 / 0.0124, ankle roll 0.0083 / 0.0014, ankle pitch 0.0147 / 0.0129,
      knee 0.0079 / 0.0079, hip pitch 0
Per env (steps of its segment while alive; for a fallen env the last 0.5 s before the fall are dropped, as v2):
  fall, fall time; command tracking: forward velocity (pelvis link-origin velocity in the yaw frame) - commanded vx (u.g[0]),
  yaw rate (world z) - commanded yaw rate (u.g[2]): sum, sum of squares; body x / y angular velocity (true): sum, sum of squares;
  joint torque (PD torque of the last substep) per joint: sum of squares, max |tau|, steps with |tau| >= 0.99 effort limit;
  joint velocity: max |qd|, steps with |qd| >= 0.99 velocity limit; action change |a_k - a_k-1|: sum of squares; min margin of
  the link angle to the soft position limits.
  python eval_replay_v5.py --checkpoint <pt> --test T2 --seed 1001 --envs_per_seg 32 --out <json> --headless
Readiness (--random_cmd_s 600 --random_envs 64): instead of the logs, each env gets its own random command sequence
(piecewise constant, hold U(2, 6) s; with p 0.2 zero, else vx U(0, 0.1) m/s, vy 0, yaw rate U(-0.4, 0.4) rad/s), same metrics."""
import argparse, os, sys, json, math
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--test", required=True, choices=["T1", "T2", "T3", "T4", "T5"])
ap.add_argument("--seed", type=int, required=True); ap.add_argument("--envs_per_seg", type=int, default=32); ap.add_argument("--out", required=True)
ap.add_argument("--max_steps", type=int, default=0, help="debug: stop after this many control steps")
ap.add_argument("--random_cmd_s", type=float, default=0.0, help="readiness: random commands for this long instead of the logs")
ap.add_argument("--random_envs", type=int, default=64)
ap.add_argument("--logs", nargs="+", default=[f"/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_{x}.csv" for x in
                                               ("20261121_095329", "20261121_095641", "20261121_100031", "20261201_180211", "20261201_182228")])
AppLauncher.add_app_launcher_args(ap); args, _ = ap.parse_known_args(); app = AppLauncher(args)
import gymnasium as gym, torch, numpy as np
from isaaclab.utils.math import quat_apply_inverse
from isaaclab_tasks.utils import resolve_task_config
import humanoid_sim.tasks  # noqa
import humanoid_sim; ROOT = os.path.realpath(os.path.join(os.path.dirname(humanoid_sim.__file__), "../../.."))
sys.path.insert(0, os.path.join(ROOT, "scripts/real2sim/walk_replay")); from real import load_real
from humanoid_sim.tasks.direct.olaf.olaf_env import _yaw_of
from humanoid_sim.tasks.direct.base.arti_h1_env_cfg import ARTI_H1_JOINT_VELOCITY_LIMIT

IDC = {"hip_roll": 0.0130, "ankle_pitch": 0.0134, "knee": 0.0079, "ankle_roll": 0.0057, "hip_pitch": 0.0}
LR = {"hip_roll": (0.0162, 0.0124), "ankle_roll": (0.0083, 0.0014), "ankle_pitch": (0.0147, 0.0129), "knee": (0.0079, 0.0079), "hip_pitch": (0.0, 0.0)}
BL_DEG = 0.5
if args.random_cmd_s > 0:  # readiness: one random command sequence per env (numpy seed = --seed)
    rng = np.random.default_rng(args.seed); segs = []
    for n in range(args.random_envs):
        g, t = [], 0.0
        while t < args.random_cmd_s:
            hold = rng.uniform(2.0, 6.0); k = int(round(hold / 0.02))
            c_ = (0.0, 0.0, 0.0) if rng.uniform() < 0.2 else (rng.uniform(0.0, 0.1), 0.0, rng.uniform(-0.4, 0.4))
            g += [c_] * k; t += hold
        segs.append(("random", dict(g_full=np.array(g[:int(round(args.random_cmd_s / 0.02))], dtype=np.float32), fell=False)))
    E = 1
else:
    segs = [(f[-19:-4], D) for f in args.logs for D in load_real(f)]; E = args.envs_per_seg
NS = len(segs); N = NS * E
cfg = resolve_task_config("HumanoidSim-Olaf-Walk-Play-v0", None, overrides=["physics=isaacsim_physx"])[0]
cfg.scene.num_envs = N; cfg.events.push_robot = None; cfg.episode_length_s = max(300.0, args.random_cmd_s + 10.0)
cfg.dr_widen_steps = (10**9, 10**9 + 1); cfg.actuator_delay_extra_curriculum_steps = (10**9, 10**9 + 1)
cfg.reset_stand_pose_fraction = 1.0; cfg.est_z_offset_range = None
cfg.joint_series_compliance_per_joint_scale = False
T = args.test
if T == "T1":
    cfg.joint_series_compliance = {}; cfg.torso_torque_noise_std = (0.0, 0.0, 0.0)
else:
    cfg.torso_torque_noise_std = (1.5, 2.0, 1.0); cfg.torso_torque_noise_scale_range = (0.5, 1.75)
    s = 1.5 if T == "T3" else 1.0
    cfg.joint_series_compliance = {} if T == "T4" else dict(IDC); cfg.joint_series_compliance_scale_range = (s, s)
    if T == "T4": cfg.imu_latency_s = 0.04
cfg.seed = args.seed; torch.manual_seed(args.seed); np.random.seed(args.seed)
env = gym.make("HumanoidSim-Olaf-Walk-Play-v0", cfg=cfg); u = env.unwrapped; dev = u.device
sim_names = list(u.robot.data.joint_names)
jt_of = lambda nm: next(t for t in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll") if t in nm)
if T == "T5":  # per-joint left / right values; the env's compliance path with scale 1
    u.compl_base[:] = torch.tensor([LR[jt_of(nm)][0 if nm.startswith("left") else 1] if jt_of(nm) in LR else 0.0 for nm in sim_names], device=dev)[None]
    assert u.compl_on
u.v5_delta = torch.zeros(N, len(sim_names), device=dev)
if T == "T4":  # compliance + backlash on the link PD target (env compliance off); encoder = link + c tau + gap position
    assert not u.compl_on
    Cv = torch.tensor([IDC.get(jt_of(nm), 0.0) for nm in sim_names], device=dev)[None]
    B = torch.tensor([math.radians(BL_DEG) if jt_of(nm) in ("hip_roll", "ankle_pitch") else 0.0 for nm in sim_names], device=dev)[None]
    _am, _sf = u._apply_actuator_model, u._stale_joint_feedback
    def _am_v5(target):
        target = _am(target); d = u.robot.data
        kp, kd = d.joint_stiffness.torch.clamp_min(1e-3), d.joint_damping.torch; q, qd = d.joint_pos.torch, d.joint_vel.torch
        e = target - q; dz = torch.sign(e) * torch.clamp(e.abs() - B, min=0.0)
        tau = (kp * dz - kd * qd) / (1.0 + kp * Cv); tau = torch.maximum(torch.minimum(tau, u.effort), -u.effort)
        u.v5_delta = Cv * tau + torch.clamp(e, -B, B)
        return torch.where((Cv > 0) | (B > 0), q + (tau + kd * qd) / kp, target)
    def _sf_v5(*a, **k):
        pos, vel = _sf(*a, **k); return pos + u.v5_delta, vel
    u._apply_actuator_model = _am_v5; u._stale_joint_feedback = _sf_v5

c = torch.load(args.checkpoint, map_location=dev, weights_only=False); P, pre = c["policy"], c["observation_preprocessor"]
idx = sorted({int(k.split(".")[1]) for k in P if k.startswith("net_container.") and k.endswith(".weight")})
def policy(o):
    x = ((o - pre["running_mean"].float()) / (torch.sqrt(pre["running_variance"].float()) + 1e-8)).clamp(-5, 5)
    for j, i in enumerate(idx):
        x = x @ P[f"net_container.{i}.weight"].T + P[f"net_container.{i}.bias"]
        if j < len(idx) - 1: x = torch.nn.functional.elu(x)
    return x

Tj = torch.tensor([len(D["g_full"]) for _, D in segs], device=dev).repeat_interleave(E)  # steps per env
TM = int(Tj.max()) if not args.max_steps else min(int(Tj.max()), args.max_steps)
G = torch.zeros(NS, int(Tj.max()), 3, device=dev)
for j, (_, D) in enumerate(segs):
    g = torch.tensor(D["g_full"], dtype=torch.float32, device=dev); G[j, :len(g)] = g; G[j, len(g):] = g[-1]
seg_of = torch.arange(N, device=dev) // E
effort = u.effort.expand(N, -1); vlim = torch.tensor([ARTI_H1_JOINT_VELOCITY_LIMIT[nm] for nm in sim_names], device=dev)[None]
lo, hi = u.robot.data.soft_joint_pos_limits.torch[..., 0], u.robot.data.soft_joint_pos_limits.torch[..., 1]
# per-step contributions go through a 25-step delay line and are committed only if the env does not fall within 0.5 s
F = {"n": 1, "evx": 1, "evx2": 1, "ewz": 1, "ewz2": 1, "gx": 1, "gx2": 1, "gy": 1, "gy2": 1, "tau2": 12, "tausat": 12, "vsat": 12, "da2": 12}
Fo = {}; o_ = 0
for k_, w in F.items(): Fo[k_] = slice(o_, o_ + w); o_ += w
NF = o_; L = 25
ring = torch.zeros(L, N, NF, device=dev); acc = torch.zeros(N, NF, device=dev)
mx = {"taumax": torch.zeros(N, 12, device=dev), "qdmax": torch.zeros(N, 12, device=dev), "margin_min": torch.full((N, 12), 1e9, device=dev)}
ring_mx = {k_: torch.zeros(L, N, 12, device=dev) for k_ in mx}
alive = torch.ones(N, dtype=torch.bool, device=dev); fall_k = torch.full((N,), -1, dtype=torch.long, device=dev)
obs, _ = env.reset(); a_prev = None
for k in range(TM):
    act = k < Tj  # env still inside its segment
    u.command_timer[:] = 1e9
    i_, w_ = u._walk_blend(G[seg_of, min(k, G.shape[1] - 1)].clone()); u.g[:] = (w_[..., None] * u.walk_keys[i_]).sum(1); u.commands[:] = u.g
    with torch.no_grad(): a = policy(obs["policy"])
    obs, _, term, trunc, _ = env.step(a)
    newly = alive & act & (term | trunc)
    fall_k[newly] = k; alive &= ~newly
    ok = alive & act
    pos, q, v, angw = u._torso(); yaw = _yaw_of(q); cy, sy = torch.cos(yaw), torch.sin(yaw)
    vfwd = cy * v[:, 0] + sy * v[:, 1]; wb = quat_apply_inverse(q, angw)
    evx = vfwd - u.g[:, 0]; ewz = angw[:, 2] - u.g[:, 2]
    tau = u.tau_last; qd = u.robot.data.joint_vel.torch; ql = u.robot.data.joint_pos.torch
    ac = a.clamp(-1, 1); da2 = (ac - a_prev) ** 2 if a_prev is not None else torch.zeros_like(ac); a_prev = ac
    row = torch.zeros(N, NF, device=dev)
    row[:, Fo["n"]] = 1; row[:, Fo["evx"]] = evx[:, None]; row[:, Fo["evx2"]] = (evx ** 2)[:, None]; row[:, Fo["ewz"]] = ewz[:, None]; row[:, Fo["ewz2"]] = (ewz ** 2)[:, None]
    row[:, Fo["gx"]] = wb[:, :1]; row[:, Fo["gx2"]] = wb[:, :1] ** 2; row[:, Fo["gy"]] = wb[:, 1:2]; row[:, Fo["gy2"]] = wb[:, 1:2] ** 2
    row[:, Fo["tau2"]] = tau ** 2; row[:, Fo["tausat"]] = (tau.abs() >= 0.99 * effort).float(); row[:, Fo["vsat"]] = (qd.abs() >= 0.99 * vlim).float(); row[:, Fo["da2"]] = da2
    row *= ok[:, None].float()
    rmx = {"taumax": tau.abs() * ok[:, None], "qdmax": qd.abs() * ok[:, None],
           "margin_min": torch.where(ok[:, None], torch.minimum(ql - lo, hi - ql), torch.full_like(ql, 1e9))}
    s_ = k % L
    if k >= L:  # commit the contribution of step k - L for envs that have not fallen since (fallen envs: ring is cleared)
        acc += ring[s_]
        mx["taumax"] = torch.maximum(mx["taumax"], ring_mx["taumax"][s_]); mx["qdmax"] = torch.maximum(mx["qdmax"], ring_mx["qdmax"][s_])
        mx["margin_min"] = torch.minimum(mx["margin_min"], ring_mx["margin_min"][s_])
    ring[s_] = row
    for k2 in mx: ring_mx[k2][s_] = rmx[k2]
    if newly.any():  # drop the last 0.5 s before the fall
        ring[:, newly] = 0.0; ring_mx["taumax"][:, newly] = 0.0; ring_mx["qdmax"][:, newly] = 0.0; ring_mx["margin_min"][:, newly] = 1e9
    if k % 1000 == 0: print(f"step {k}/{TM} alive {int(alive.sum())}/{N} in-segment {int(act.sum())}", flush=True)
acc += ring.sum(0)
mx["taumax"] = torch.maximum(mx["taumax"], ring_mx["taumax"].max(0).values); mx["qdmax"] = torch.maximum(mx["qdmax"], ring_mx["qdmax"].max(0).values)
mx["margin_min"] = torch.minimum(mx["margin_min"], ring_mx["margin_min"].min(0).values)
A = acc.cpu().numpy(); M = {k_: v.cpu().numpy() for k_, v in mx.items()}; fk = fall_k.cpu().numpy()
rows = []
for n in range(N):
    j = n // E; run, D = segs[j]
    r = dict(env=n, seg=j, run=run, seg_T_s=len(D["g_full"]) * 0.02, real_fell=bool(D["fell"]), fell=int(fk[n] >= 0),
             fall_time_s=float((fk[n] + 1) * 0.02) if fk[n] >= 0 else None,
             compl=[float(x) for x in (u.compl[n] if u.compl_on else (Cv[0] if T == "T4" else torch.zeros(12)))])
    for k_, sl in Fo.items():
        v_ = A[n, sl]; r[k_] = float(v_[0]) if v_.size == 1 else v_.tolist()
    for k_, v_ in M.items(): r[k_] = v_[n].tolist()
    rows.append(r)
meta = dict(test=T, seed=args.seed, checkpoint=os.path.realpath(args.checkpoint), envs_per_seg=E, segments=[dict(run=r_, T_s=len(D["g_full"]) * 0.02, real_fell=bool(D["fell"])) for r_, D in segs],
            joint_names=sim_names, effort=u.effort[0].tolist(), vel_limit=vlim[0].tolist(), max_steps=TM, imu_latency_s=cfg.imu_latency_s,
            torso_torque_noise_std=list(cfg.torso_torque_noise_std), compl_on=bool(u.compl_on), compl_base=u.compl_base[0].tolist(),
            compl_scale_range=list(cfg.joint_series_compliance_scale_range), backlash_deg=BL_DEG if T == "T4" else 0.0, random_cmd_s=args.random_cmd_s,
            random_rule="piecewise constant, hold U(2, 6) s; p 0.2 zero, else vx U(0, 0.1) m/s, vy 0, yaw rate U(-0.4, 0.4) rad/s" if args.random_cmd_s > 0 else None)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump(dict(meta=meta, rows=rows), open(args.out, "w"))
print(f"FALLS {sum(r['fell'] for r in rows)}/{N}", "WROTE", args.out, flush=True)
os._exit(0)
