"""paper_data v6b item 1: diagnosis of the initial transient of the starts from real states.

Start procedure = paper_data/v6/scripts/paper_state_v6.py (= v5 imu_fix v4 paper_state_v4.py, the v3 / v3c / v4 item 4 /
imu_fix start code, with the IMU delay-line fill), copied into write_start() below with one switch per tested change.
Same sim (arti_h1_olaf 52f82f6), policy walk_10, start DR level, no torso noise, est_z offset off.

Per variant: torch / numpy reseeded to --seed before the env reset, so every variant of a condition gets the same DR draws
(paired across variants). Rigid runs with PAIR=1 (same draws as present). Horizon --horizon s (default 0.1 s = 60 physics
steps), policy closed loop as in the original runs.

Variants (one change each, vs a):
  a   as now (sole centre of the lower foot 1 mm above the ground, root velocity written before the joint velocity)
  b   a + the root velocity written once more after every other write (just before the first env.step)
  c   joint positions without the -c*tau correction (present only; rigid has c = 0)
  d0  lower sole centre at 0 mm      d3  at 3 mm
  e   zero root and joint velocity (IMU gyro delay line filled with the written (zero) rate)
  f   (extra) the lowest vertex of either foot's collision mesh 1 mm above the ground (instead of the lower sole centre)

Recorded at every physics step (state after i physics steps, i = 0..60), envs all (8 per start):
  root (pelvis) quat xyzw, pos, body-frame angular / linear velocity (PhysX), joint pos / vel, applied joint torque,
  foot_link net contact force (ContactSensor, world frame), per foot lowest collision-mesh vertex height and sole-centre
  height (above the ground; negative = penetration).
The ContactSensor needs activate_contact_sensors on the robot spawn: contact reporting only, no change to the dynamics.
"""
import argparse, os, sys, json
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--cond", required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--per_start", type=int, default=8)
ap.add_argument("--horizon", type=float, default=0.1); ap.add_argument("--variants", default="a,b,c,d0,d3,e,f")
ap.add_argument("--out_dir", required=True)
ap.add_argument("--logs", nargs="+", default=[f"/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_{x}.csv" for x in
                ("20261121_095329", "20261121_095641", "20261121_100031", "20261201_180211", "20261201_182228")])
AppLauncher.add_app_launcher_args(ap); args, _ = ap.parse_known_args(); app = AppLauncher(args)
import gymnasium as gym, torch, numpy as np, pandas as pd, math
from scipy.spatial import ConvexHull
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab.sensors import ContactSensorCfg
from isaaclab_tasks.utils import resolve_task_config
import arti_h1_olaf.tasks  # noqa
import arti_h1_olaf; assert arti_h1_olaf.__file__.startswith(os.environ["OLAF_WT"]), arti_h1_olaf.__file__
from arti_h1_olaf.tasks.direct.olaf.olaf_env import _yaw_of

DT = 0.02; H = int(round(args.horizon / DT)); TT = lambda x: x.torch if hasattr(x, "torch") else x


def rp_deg(qw, qx, qy, qz):
    return (np.degrees(np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))), np.degrees(np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1))))


# ---------------------------------------------------------------- starts (SS_AT = "log:t,log:t,...", as paper_state_v6.py)
segs = []
for f in args.logs:
    d = pd.read_csv(f); w = d.olaf_walk.values; ch = np.r_[0, np.flatnonzero(np.diff(w)) + 1, len(d)]
    for a, b in zip(ch[:-1], ch[1:]):
        if w[a] == 1: segs.append(dict(x=d.iloc[a:b].reset_index(drop=True), log=f[-10:-4]))
starts = []
for item in os.environ["SS_AT"].split(","):
    lg, tt = item.split(":"); tt = float(tt)
    cand = [si for si, s in enumerate(segs) if s["log"] == lg and s["x"].t.values[0] <= tt <= s["x"].t.values[-1]]
    assert len(cand) == 1, (item, cand); si = cand[0]; t = int(np.argmin(abs(segs[si]["x"].t.values - tt))); assert t > 60
    starts.append((si, t)); print(f"[diag] start {item}: log {lg} row {t} t {segs[si]['x'].t.values[t]:.4f}", flush=True)

# ---------------------------------------------------------------- env (+ contact sensor on the feet)
cfg = resolve_task_config("Arti-H1-Olaf-Walk-Play-v0", None, overrides=["physics=isaacsim_physx"])[0]
N = len(starts) * args.per_start
cfg.scene.num_envs = N; cfg.events.push_robot = None; cfg.episode_length_s = 200.0
cfg.dr_widen_steps = (10**9, 10**9 + 1); cfg.actuator_delay_extra_curriculum_steps = (10**9, 10**9 + 1)
cfg.reset_stand_pose_fraction = 1.0
cfg.scene.robot.spawn.activate_contact_sensors = True
cfg.scene.diag_feet_contact = ContactSensorCfg(prim_path="/World/envs/env_.*/Robot/.*_foot_link", update_period=0.0, history_length=0)
if os.environ.get("R2S"): exec(os.environ["R2S"])
cfg.seed = args.seed
env = gym.make("Arti-H1-Olaf-Walk-Play-v0", cfg=cfg); u = env.unwrapped; dev = u.device
CS = u.scene.sensors["diag_feet_contact"]
c = torch.load(args.checkpoint, map_location=dev, weights_only=False); Pn, pre = c["policy"], c["observation_preprocessor"]
idx = sorted({int(k.split(".")[1]) for k in Pn if k.startswith("net_container.") and k.endswith(".weight")})


def policy(o):
    x = ((o - pre["running_mean"].float()) / (torch.sqrt(pre["running_variance"].float()) + 1e-8)).clamp(-5, 5)
    for j, i in enumerate(idx):
        x = x @ Pn[f"net_container.{i}.weight"].T + Pn[f"net_container.{i}.bias"]
        if j < len(idx) - 1: x = torch.nn.functional.elu(x)
    return x


names = list(u.robot.data.joint_names); assert names == list(u.cfg.policy_joint_names)
_reset_true = _reset_env = u._reset_idx
if os.environ.get("PAIR"):
    assert not u.compl_on
    def _reset_paired(env_ids=None, *a, **k):
        u.compl_on = True
        try: return _reset_env(env_ids, *a, **k)
        finally: u.compl_on = False
    _reset_true = _reset_paired
ez_off = torch.zeros(N, device=dev); _est = u._estimate
def _estimate_hook(*a, **k):
    R = _est(*a, **k); u.est_pos[:, 2] += ez_off; return R
u._estimate = _estimate_hook
T = lambda v: torch.as_tensor(np.asarray(v, dtype=np.float32), device=dev)
ZERO = ({"left_ankle_pitch": 2.62, "right_ankle_pitch": 2.59, "left_ankle_roll": 2.36, "right_ankle_roll": 1.56} if u.compl_on else
        {"left_ankle_pitch": 3.23, "right_ankle_pitch": 1.97, "left_ankle_roll": 0.52, "right_ankle_roll": 0.79})  # deg (paper_state_v6.py)
zero_true = T([np.radians(ZERO.get(n, 0.0)) for n in names])
foot_ids = list(u.foot_body_indices); body_names = list(u.robot.data.body_names)


# foot collision meshes (URDF: foot_link collision = <side>_foot.STL, origin 0, scale 1e-3): convex-hull vertices in the link frame
def stl(fn):
    b = open(fn, "rb").read()
    n = np.frombuffer(b[80:84], np.uint32)[0]; dd = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return dd["v"].reshape(-1, 3).astype(np.float64) * 1e-3
MD = os.path.join(os.environ["OLAF_WT"], "source/arti_h1_olaf/arti_h1_olaf/assets/meshes/arti_h1")
HULL = []
for side in ("left", "right"):
    v = stl(f"{MD}/{side}_foot.STL"); HULL.append(T(v[ConvexHull(v).vertices]))
print("[diag] foot hull vertices", [len(h) for h in HULL], "body", [body_names[i] for i in foot_ids], "sensor bodies", CS.body_names, flush=True)


def foot_low():  # (N, 2): lowest hull vertex height above the ground, per foot
    d = u.robot.data; out = []
    for bi, hv in zip(foot_ids, HULL):
        q = TT(d.body_quat_w)[:, bi][:, None].expand(-1, len(hv), -1)
        z = TT(d.body_pos_w)[:, bi, 2:3] + quat_apply(q, hv[None].expand(N, -1, -1))[..., 2]
        out.append(z.min(1).values)
    return torch.stack(out, 1) - u.scene.env_origins[:, 2:3]


def sole_centre():  # (N, 2): sole-centre height (env foot offset), as the original placement uses
    return u._foot_positions()[..., 2] - u.scene.env_origins[:, 2:3]


S_IDX = [CS.body_names.index(body_names[i]) for i in foot_ids]
KEYS = ("quat", "pos", "angvel_b", "linvel_b", "qpos", "qvel", "torque", "fc", "low", "centre")
def snap():
    d = u.robot.data; q = TT(d.root_link_quat_w)
    return dict(quat=q, pos=TT(d.root_link_pos_w) - u.scene.env_origins, angvel_b=quat_apply_inverse(q, TT(d.root_link_ang_vel_w)),
                linvel_b=quat_apply_inverse(q, TT(d.root_link_lin_vel_w)), qpos=TT(d.joint_pos), qvel=TT(d.joint_vel),
                torque=TT(d.applied_torque), fc=TT(CS.data.net_forces_w)[:, S_IDX], low=foot_low(), centre=sole_centre())
REC = None
_apply_orig = u._apply_action
def _apply_hook(*a, **k):
    if REC is not None:
        for kk, v in snap().items(): REC[kk].append(v.detach().cpu().numpy().copy())
    return _apply_orig(*a, **k)
u._apply_action = _apply_hook


def write_start(var):
    """paper_state_v6.py start write (lines 210-279), with the switch of variant var."""
    rows = [segs[si]["x"].iloc[t] for si, t in starts]; prev = [[segs[si]["x"].iloc[t - k] for k in (1, 2, 3)] for si, t in starts]
    rep = lambda arr: T(np.repeat(np.asarray(arr, dtype=np.float32), args.per_start, 0))
    ids = torch.arange(N, device=dev)
    quat = rep([[r.imu_qx, r.imu_qy, r.imu_qz, r.imu_qw] for r in rows]); quat = quat / quat.norm(dim=-1, keepdim=True)
    q = rep([[r[f"pos_{n}"] for n in names] for r in rows]); qd = rep([[r[f"vel_{n}"] for n in names] for r in rows])
    tau_r = rep([[r[f"tau_{n}"] for n in names] for r in rows])
    q = q + zero_true[None] - (u.compl * tau_r if (u.compl_on and var != "c") else 0.0)
    q = torch.clamp(q, u._joint_pos_lower, u._joint_pos_upper)
    v_b = rep([[r.obs_9, r.obs_10, r.obs_11] for r in rows]); w_b = rep([[r.imu_gx, r.imu_gy, r.imu_gz] for r in rows])
    vel = torch.cat((quat_apply(quat, v_b), quat_apply(quat, w_b)), -1)
    if var == "e": vel = vel * 0; qd = qd * 0
    pose = torch.cat((u.scene.env_origins + torch.tensor([0, 0, 1.0], device=dev), quat), -1)
    u.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    u.robot.write_root_link_velocity_to_sim_index(root_velocity=vel * 0, env_ids=ids)
    u.robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
    u.robot.write_joint_velocity_to_sim_index(velocity=qd * 0, env_ids=ids)
    u.sim.forward(); u.scene.update(0.0)
    if var == "f":
        dz = foot_low().min(-1).values; clear = 0.001
    else:
        dz = sole_centre().min(-1).values; clear = {"d0": 0.0, "d3": 0.003}.get(var, 0.001)
    pose[:, 2] -= dz - clear
    u.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    u.robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
    u.robot.write_joint_velocity_to_sim_index(velocity=qd, env_ids=ids)
    u.sim.forward(); u.scene.update(0.0)
    _im = u.mti3_imu; _im.orientation_buffer[:] = quat[:, None]; _im.angular_velocity_buffer[:] = vel[:, None, 3:]
    u.accel_buf[:] = rep([[r.imu_ax, r.imu_ay, r.imu_az] for r in rows])[:, None]
    a1 = rep([[p[0][f"action_{n}"] for n in names] for p in prev]); a2 = rep([[p[1][f"action_{n}"] for n in names] for p in prev])
    a3 = rep([[p[2][f"action_{n}"] for n in names] for p in prev])
    qd1 = rep([[p[0][f"q_des_{n}"] for n in names] for p in prev]); qd2 = rep([[p[1][f"q_des_{n}"] for n in names] for p in prev])
    u.actions[:] = a1; u.previous_actions[:] = a2
    if hasattr(u, "previous_actions2"): u.previous_actions2[:] = a3
    WARM = 50
    hist = T(np.repeat(np.stack([[[segs[si]["x"].iloc[max(t - k, 0)][f"q_des_{n}"] for n in names] for k in range(WARM + 1, 0, -1)]
                                 for si, t in starts]), args.per_start, 0))
    q0 = T(np.repeat(np.stack([[segs[si]["x"].iloc[max(t - WARM, 0)][f"pos_{n}"] for n in names] for si, t in starts]), args.per_start, 0))
    if hasattr(u, "joint_obs_offset"): u.joint_obs_offset[:] = -zero_true[None]
    qf = q0.clone()
    for kk in range(1, WARM + 1):
        for sub in range(u.cfg.decimation):
            fr = (sub + 1) / u.cfg.decimation
            uu = hist[:, kk - 1] + fr * (hist[:, kk] - hist[:, kk - 1]) if u.cfg.action_first_order_hold else hist[:, kk]
            uu = torch.clamp(uu, qf - u.slew, qf + u.slew); qf = qf + u.lp_alpha * (uu - qf)
            if hasattr(u, "actuator_buffer"):
                u.actuator_buffer_head = (u.actuator_buffer_head + 1) % u.actuator_buffer.shape[0]
                u.actuator_buffer[u.actuator_buffer_head] = qf + zero_true[None]
    u.q_target[:] = qf; u.q_filt[:] = qf; u.q_des[:] = qd1; u.q_des_prev[:] = qd2
    if hasattr(u, "actuator_stuck"): u.actuator_stuck[:] = False
    if u.compl_on: u.tau_last[:] = tau_r
    u.temp[:] = rep([[r[f"temp_{n}"] for n in names] for r in rows]); u.temp_rate[:] = 0.0
    u.phase[:] = rep([[r.phase] for r in rows])[:, 0]
    u.episode_length_buf[:] = 0; u.est_init[:] = False; ez_off.zero_()
    u.path[:, :2] = pose[:, :2]; u.path[:, 2] = _yaw_of(quat)
    if var == "b":  # root velocity written last
        u.robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
    return rows, vel, dz


OUT = {}
for var in args.variants.split(","):
    if var == "c" and not u.compl_on: continue
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    u._reset_idx = _reset_true; env.reset()
    rows, vel, dz = write_start(var)
    OB = T(np.repeat(np.stack([segs[si]["x"][[f"obs_{i}" for i in range(80)]].values[t:t + H + 1] for si, t in starts]), args.per_start, 0))
    G = T(np.repeat(np.stack([segs[si]["x"][["g0", "g1", "g2"]].values[t:t + H + 1] for si, t in starts]), args.per_start, 0))
    o = OB[:, 0]
    u._reset_idx = lambda env_ids=None, *a, **k: None
    REC = {k: [] for k in KEYS}
    for k in range(H):
        u.command_timer[:] = 1e9
        i_, w_ = u._walk_blend(G[:, k].clone()); u.g[:] = (w_[..., None] * u.walk_keys[i_]).sum(1); u.commands[:] = u.g
        with torch.no_grad(): a = policy(o)
        obs, _, term, trunc, _ = env.step(a)
        if k <= 3:
            ob = OB[:, k + 1]; e_yerr = torch.atan2(ob[:, 5], ob[:, 3]); u.est_path[:, 2] = u.est_root_yaw - e_yerr
            c_, s_ = torch.cos(u.est_path[:, 2]), torch.sin(u.est_path[:, 2])
            u.est_path[:, 0] = u.est_pos[:, 0] - (c_ * ob[:, 0] - s_ * ob[:, 1]); u.est_path[:, 1] = u.est_pos[:, 1] - (s_ * ob[:, 0] + c_ * ob[:, 1])
            ez_off += ob[:, 2] - u.est_pos[:, 2]; u.est_pos[:, 2] = ob[:, 2]
            obs = {"policy": u._get_observations()["policy"]} if k == 3 else obs
        o = obs["policy"]
    for kk, v in snap().items(): REC[kk].append(v.detach().cpu().numpy().copy())
    R = {k: np.stack(v) for k, v in REC.items()}; REC = None
    for k, v in R.items(): OUT[f"{var}::{k}"] = v
    OUT[f"{var}::dz_shift"] = dz.cpu().numpy(); OUT[f"{var}::written_vel_w"] = vel.cpu().numpy()
    print(f"[diag] {args.cond} {var}: {len(R['quat'])} records; env0 angvel_b step1 {R['angvel_b'][1, 0].round(2).tolist()} "
          f"low feet t0 {(R['low'][0, 0] * 1000).round(1).tolist()} mm, min over envs t0 {R['low'][0].min() * 1000:.1f} mm; "
          f"max |Fc| first step {np.linalg.norm(R['fc'][1], axis=-1).max():.0f} N", flush=True)

# logged references: start row and the next H rows
LOGREF = {}
for j, (si, t) in enumerate(starts):
    x = segs[si]["x"].iloc[t:t + H + 1]
    Rr, Pr = rp_deg(x.imu_qw.values, x.imu_qx.values, x.imu_qy.values, x.imu_qz.values)
    LOGREF[j] = dict(t=x.t.values, gyro=x[["imu_gx", "imu_gy", "imu_gz"]].values, est_v=x[["obs_9", "obs_10", "obs_11"]].values,
                     roll=Rr, pitch=Pr, contact=x[["contact_l", "contact_r"]].values, phase=x.phase.values,
                     quat_xyzw=x[["imu_qx", "imu_qy", "imu_qz", "imu_qw"]].values)
for j, r in LOGREF.items():
    for k, v in r.items(): OUT[f"log{j}::{k}"] = np.asarray(v, dtype=np.float64)
os.makedirs(args.out_dir, exist_ok=True)
fn = f"{args.out_dir}/diag_{args.cond}.npz"
np.savez_compressed(fn, cond=args.cond, joint_names=np.array(names), dt_600hz=u.cfg.sim.dt, per_start=args.per_start,
                    starts=np.array([(segs[si]["log"], int(t), float(segs[si]["x"].t.values[t])) for si, t in starts], dtype=object),
                    compl=(u.compl.cpu().numpy() if u.compl_on else np.zeros((N, len(names)), np.float32)), **OUT)
print("WROTE", fn, flush=True)
env.close(); app.app.close()
