"""paper_data v5 item 2 (pre-fall starts): copy of paper_data/v4/scripts/paper_state_v4.py, ported to humanoid_sim
(task HumanoidSim-Olaf-Walk-Play-v0, the code the v5 policies were trained with). Changes:
  --test T1..T5   test simulator as eval_replay_v5.py (joint model, torso noise, IMU latency; T4 compliance + backlash wrapper,
                  T5 left / right compliance); est_z_offset_range None. With T2-T5 the start state uses the compliance branch
                  (link = encoder - c tau_logged, compliance zero offsets, tau_last = logged tau), with T1 the rigid branch.
  600 Hz tilt     every physics substep the pelvis tilt (angle between body z and world z, root quaternion xyzw) is checked:
                  per env the first substep with tilt > 30 deg (time = substep x 1/600 s after the start state) and the max tilt
                  over the horizon (results: tilt_fall_s, max_tilt_deg). NO_REC600=1 skips storing the 600 Hz states.
IMU delay lines filled with the start state (quaternion and world angular rate of the start row; the env's accelerometer line accel_buf with the logged specific force imu_a*) before the first step.
Pairing across policies: same test simulator, seed, starts and env count -> the same DR / noise draws for every policy.

paper_data v4 (2026-12-02): copy of paper_data/v3/scripts/paper_fall_scene_v3.py. Simulation, initialisation and policy
unchanged. Added (all optional, off by default = v3 behaviour):
  PAIR=1       rigid condition only: during every _reset_idx the env pretends compl_on so it draws the per-env compliance scale
               (0 x U = 0) exactly as the compliance condition does; compl_on is False everywhere else, so the rigid code path
               is unchanged. Purpose: the same random stream (DR draws, IMU noise) in rigid and present -> paired envs.
  RNG_LOG=<npz> torch CPU / CUDA RNG state digests after the first reset and at the end, plus per-env DR tensors after the
               first reset (to check pairing).
  NO_REC600=1  skip the 600 Hz record (short-horizon runs with many starts).
  TRAJ=<npz>   per start: sim torso roll / pitch / gyro x y / encoder q (every control step) and the real log rows.
  Multi-batch fix: the original _reset_idx is put back before each batch's env.reset() (v3 left the no-op from
  FALL_SCENE_NO_RESET in place, harmless there because v3 runs had one batch).
  --every / starts: unchanged (every 2 s of each walk segment from 2 s on + every 0.5 s in the 4 s before a real fall).

paper_data v3 (2026-12-02): copy of paper_data/v2/scripts/paper_fall_scene.py. Changes (start selection only, simulation
unchanged): SS_AT="<log>:<t>" starts at the log row nearest to t inside the walk segment that contains it (v2's SS_ONLY picked
the nearest of the generated starts, which for v2 D was exactly the 1.5 s pre-fall start); default logs = the 12-01 runs.
Also prints / saves the compliance per env (u.compl, rad/Nm) and the torso-noise std and per-env scale actually used.

paper_data v2 (2026-12-01) fall-scene recorder = paper_state_start.py + recording of the root pose and link joint angles
of every env at the start and after every control step (--rec <npz>). With FALL_SCENE_NO_RESET=1 a terminated env is not reset
afterwards (only so the video can show the rest of the fall; the fall itself = the first termination, as in paper_state_start).
Simulation, policy and DR unchanged. Run with SS_ONLY=<log>:<t> --per_start 8 --max_envs 8.

paper_state_start.py: paper_data copy of arti_h1_olaf@52f82f6 scripts/real2sim/walk_replay/state_start.py (2026-11-30). Simulation unchanged;
added: --seed (cfg.seed), --out (json), --cond, per-env fell flags per start; default logs = humanoid_sim data/real_logs copies
(byte-identical to the controller-repo originals). Run with OLAF_WT=<52f82f6 worktree>, PYTHONPATH=$OLAF_WT/source/arti_h1_olaf.
Original docstring:
Olaf real2sim by multiple shooting (2026-11-22): start the sim from the REAL robot state at many instants of the real walk
logs and run the same policy closed loop with the real g sequence for H seconds; compare with what the real robot did next.

  python scripts/real2sim/walk_replay/state_start.py --checkpoint <walk.pt> --tag <name> [--per_start 8] [--horizon 3.0] --headless
  env: R2S="cfg.x=..." (cfg overrides, exec'd), FINAL_DR=1 (final DR ranges; default = the start ranges near the robot),
       EST_Z_DRIFT (m/s) added to the estimator height (real controller drift).

State copied from the log row t (controller order = sim order): torso attitude (MTi-3 quaternion), torso angular velocity
(gyro) and linear velocity (estimator, obs 9:12), joint positions / velocities, temperatures, the action history
a(t-1..t-3) and the actuator chain (q_des(t-1), q_des(t-2)), gait phase, g. The torso height puts the lower sole on the
ground. The estimator restarts (as in every episode) and its path frame is then offset to the real obs (p_rel xy, yaw error,
height). The first action is the policy on the REAL obs(t).
Starts: every --every s of each walk segment + every 0.5 s in the 4 s before each real fall. Output res_ss_<tag>.json/npz."""
import argparse, os, sys, json
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--tag", default="nominal")
ap.add_argument("--per_start", type=int, default=8); ap.add_argument("--horizon", type=float, default=3.0)
ap.add_argument("--every", type=float, default=2.0); ap.add_argument("--max_envs", type=int, default=512)
ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--cond", required=True)
ap.add_argument("--rec", required=True); ap.add_argument("--test", required=True, choices=["T1", "T2", "T3", "T4", "T5"])
ap.add_argument("--logs", nargs="+", default=[f"/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_20261201_{x}.csv"
                                              for x in ("180211", "182228")])
AppLauncher.add_app_launcher_args(ap); args, _ = ap.parse_known_args(); app = AppLauncher(args)
import gymnasium as gym, torch, numpy as np, pandas as pd, math
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_mul, quat_conjugate
from isaaclab_tasks.utils import resolve_task_config
import humanoid_sim.tasks  # noqa
from humanoid_sim.tasks.direct.olaf.olaf_env import _yaw_of, _yaw_quat

DT = 0.02
H = int(round(args.horizon / DT))


def rp_deg(qw, qx, qy, qz):
    R = np.degrees(np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
    P = np.degrees(np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1)))
    return R, P


# ---------------------------------------------------------------- real starts
segs, starts = [], []
for f in args.logs:
    d = pd.read_csv(f)
    w = d.olaf_walk.values; ch = np.r_[0, np.flatnonzero(np.diff(w)) + 1, len(d)]
    for a, b in zip(ch[:-1], ch[1:]):
        if w[a] != 1: continue
        x = d.iloc[a:b].reset_index(drop=True)
        R, P = rp_deg(x.imu_qw.values, x.imu_qx.values, x.imu_qy.values, x.imu_qz.values)
        fl = np.flatnonzero((np.abs(R) > 20) | (np.abs(P) > 20)); fall = int(fl[0]) if len(fl) else None
        si = len(segs); segs.append(dict(x=x, R=R, P=P, fall=fall, log=f[-10:-4]))
        end = (fall if fall is not None else len(x)) - 5
        for t in np.arange(int(2.0 / DT), end, int(args.every / DT)):
            starts.append((si, int(t), "steady" if fall is None or fall - t > 4.0 / DT else "late"))
        if fall is not None:
            for dtb in np.arange(4.0, 0.49, -0.5):
                t = fall - int(dtb / DT)
                if t > 5: starts.append((si, int(t), f"pre{dtb:.1f}"))
if os.environ.get("SS_ONLY"):  # "log:t[,log:t]" -> only the starts nearest to these times
    keep = []
    for item in os.environ["SS_ONLY"].split(","):
        lg, tt = item.split(":"); best = min((abs(segs[si]["x"].t.values[t] - float(tt)), (si, t, k)) for si, t, k in starts if segs[si]["log"] == lg)
        keep.append(best[1])
    starts = keep
if os.environ.get("SS_AT"):  # v3: exact start rows
    keep = []
    for item in os.environ["SS_AT"].split(","):
        lg, tt = item.split(":"); tt = float(tt)
        cand = [(abs(s["x"].t.values - tt).min(), si) for si, s in enumerate(segs) if s["log"] == lg and s["x"].t.values[0] <= tt <= s["x"].t.values[-1]]
        assert len(cand) == 1, (item, cand)
        si = cand[0][1]; t = int(np.argmin(abs(segs[si]["x"].t.values - tt))); assert t > 60, "needs 51 rows of q_des history"
        keep.append((si, t, "v3"))
        print(f"[ss] SS_AT {item}: segment {si} row {t} log t {segs[si]['x'].t.values[t]:.4f} (segment {segs[si]['x'].t.values[0]:.2f}-{segs[si]['x'].t.values[-1]:.2f} s)", flush=True)
    starts = keep
print(f"[ss] {len(starts)} starts from {len(segs)} segments, horizon {args.horizon} s, {args.per_start} envs each", flush=True)

# ---------------------------------------------------------------- env
cfg = resolve_task_config("HumanoidSim-Olaf-Walk-Play-v0", None, overrides=["physics=isaacsim_physx"])[0]
per_batch = max(1, args.max_envs // args.per_start)
cfg.scene.num_envs = per_batch * args.per_start; cfg.events.push_robot = None; cfg.episode_length_s = 200.0
if not os.environ.get("FINAL_DR"):
    cfg.dr_widen_steps = (10**9, 10**9 + 1); cfg.actuator_delay_extra_curriculum_steps = (10**9, 10**9 + 1)
cfg.reset_stand_pose_fraction = 1.0
IDC = {"hip_roll": 0.0130, "ankle_pitch": 0.0134, "knee": 0.0079, "ankle_roll": 0.0057, "hip_pitch": 0.0}
LR = {"hip_roll": (0.0162, 0.0124), "ankle_roll": (0.0083, 0.0014), "ankle_pitch": (0.0147, 0.0129), "knee": (0.0079, 0.0079), "hip_pitch": (0.0, 0.0)}
BL_DEG = 0.5; TS = args.test
cfg.est_z_offset_range = None; cfg.joint_series_compliance_per_joint_scale = False
if TS == "T1":
    cfg.joint_series_compliance = {}; cfg.torso_torque_noise_std = (0.0, 0.0, 0.0)
else:
    cfg.torso_torque_noise_std = (1.5, 2.0, 1.0); cfg.torso_torque_noise_scale_range = (0.5, 1.75)
    s_c = 1.5 if TS == "T3" else 1.0
    cfg.joint_series_compliance = {} if TS == "T4" else dict(IDC); cfg.joint_series_compliance_scale_range = (s_c, s_c)
    if TS == "T4": cfg.imu_latency_s = 0.04
if os.environ.get("R2S"): exec(os.environ["R2S"])
cfg.seed = args.seed; torch.manual_seed(args.seed); np.random.seed(args.seed)
env = gym.make("HumanoidSim-Olaf-Walk-Play-v0", cfg=cfg); u = env.unwrapped; dev = u.device; N = u.num_envs
_jn = list(u.robot.data.joint_names)
jt_of = lambda nm: next(t for t in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll") if t in nm)
if TS == "T5":
    u.compl_base[:] = torch.tensor([LR[jt_of(nm)][0 if nm.startswith("left") else 1] if jt_of(nm) in LR else 0.0 for nm in _jn], device=dev)[None]
    assert u.compl_on
u.v5_delta = torch.zeros(N, len(_jn), device=dev)
COMPL = bool(u.compl_on or TS == "T4")
if TS == "T4":
    assert not u.compl_on
    Cv = torch.tensor([IDC.get(jt_of(nm), 0.0) for nm in _jn], device=dev)[None]
    Bv = torch.tensor([math.radians(BL_DEG) if jt_of(nm) in ("hip_roll", "ankle_pitch") else 0.0 for nm in _jn], device=dev)[None]
    _am, _sf = u._apply_actuator_model, u._stale_joint_feedback
    def _am_v5(target):
        target = _am(target); d = u.robot.data
        kp, kd = d.joint_stiffness.torch.clamp_min(1e-3), d.joint_damping.torch; q, qd = d.joint_pos.torch, d.joint_vel.torch
        e = target - q; dz = torch.sign(e) * torch.clamp(e.abs() - Bv, min=0.0)
        tau = (kp * dz - kd * qd) / (1.0 + kp * Cv); tau = torch.maximum(torch.minimum(tau, u.effort), -u.effort)
        u.v5_delta = Cv * tau + torch.clamp(e, -Bv, Bv)
        return torch.where((Cv > 0) | (Bv > 0), q + (tau + kd * qd) / kp, target)
    def _sf_v5(*a, **k):
        pos, vel = _sf(*a, **k); return pos + u.v5_delta, vel
    u._apply_actuator_model = _am_v5; u._stale_joint_feedback = _sf_v5
CEFF = (lambda: Cv) if TS == "T4" else (lambda: u.compl)
c = torch.load(args.checkpoint, map_location=dev, weights_only=False); Pn, pre = c["policy"], c["observation_preprocessor"]
idx = sorted({int(k.split(".")[1]) for k in Pn if k.startswith("net_container.") and k.endswith(".weight")})


def policy(o):
    x = ((o - pre["running_mean"].float()) / (torch.sqrt(pre["running_variance"].float()) + 1e-8)).clamp(-5, 5)
    for j, i in enumerate(idx):
        x = x @ Pn[f"net_container.{i}.weight"].T + Pn[f"net_container.{i}.bias"]
        if j < len(idx) - 1: x = torch.nn.functional.elu(x)
    return x


names = list(u.robot.data.joint_names); assert names == list(u.cfg.policy_joint_names)
EZD = float(os.environ.get("EST_Z_DRIFT", 0.0))
OPENLOOP = bool(os.environ.get("SS_OPENLOOP"))  # replay the REAL actions (dynamics only) instead of the policy
ez_off = torch.zeros(N, device=dev)
_est = u._estimate


def _estimate_hook(*a, **k):
    R = _est(*a, **k)
    u.est_pos[:, 2] += ez_off + EZD * u.episode_length_buf.float() * u.step_dt
    return R


u._estimate = _estimate_hook
import hashlib
_reset_true = _reset_env = u._reset_idx
if os.environ.get("PAIR") and not u.compl_on:
    def _reset_paired(env_ids=None, *a, **k):
        u.compl_on = True  # compl_base is 0 -> compl = 0 * U(lo, hi) = 0: same draw count as the compliance condition
        try:
            return _reset_env(env_ids, *a, **k)
        finally:
            u.compl_on = False
    _reset_true = _reset_paired
    u._reset_idx = _reset_paired
    print("[v4] PAIR: rigid reset draws the compliance scale like the compliance condition", flush=True)
RNGLOG = {}
def _rng_digest():
    return hashlib.md5(torch.get_rng_state().numpy().tobytes() + torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
def _dr_dump():
    out = {}
    for k, v in vars(u).items():
        if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == N and v.is_floating_point():
            out[f"u.{k}"] = v.detach().float().cpu().numpy()
    for k in ("joint_stiffness", "joint_damping", "joint_armature", "joint_friction_coeff", "default_mass", "default_inertia"):
        try:
            v = getattr(u.robot.data, k); v = v.torch if hasattr(v, "torch") else v; out[f"data.{k}"] = torch.as_tensor(v).float().cpu().numpy()
        except Exception as e:
            pass
    try:
        out["physx.masses"] = u.robot.root_physx_view.get_masses().cpu().numpy()
        out["physx.material"] = u.robot.root_physx_view.get_material_properties().cpu().numpy()
    except Exception:
        pass
    return out
T = lambda v: torch.as_tensor(np.asarray(v, dtype=np.float32), device=dev)
# joint zero errors, true = encoder + ZERO - c tau (foot_flat.py, standing double support): with the series compliance
# model (cfg.joint_series_compliance) / without it
ZERO = ({"left_ankle_pitch": 2.62, "right_ankle_pitch": 2.59, "left_ankle_roll": 2.36, "right_ankle_roll": 1.56} if COMPL else
        {"left_ankle_pitch": 3.23, "right_ankle_pitch": 1.97, "left_ankle_roll": 0.52, "right_ankle_roll": 0.79})  # deg
if os.environ.get("SS_ZERO") == "0": ZERO = {}
zero_true = T([np.radians(ZERO.get(n, 0.0)) for n in names])
foot_ids = list(u.foot_body_indices)


def sole_z():
    return u._foot_positions()[..., 2].min(-1).values


REC = {"root_pos": [], "root_quat_xyzw": [], "joint_pos_link": [], "term": [], "alive": []}
def _rec(term=None):
    REC["root_pos"].append((u.robot.data.root_link_pos_w.torch - u.scene.env_origins).cpu().numpy())
    REC["root_quat_xyzw"].append(u.robot.data.root_link_quat_w.torch.cpu().numpy())
    REC["joint_pos_link"].append(u.robot.data.joint_pos.torch.cpu().numpy())
    REC["term"].append(np.zeros(N, bool) if term is None else term.cpu().numpy())
_reset_orig = u._reset_idx
# 600 Hz record (read-only hook): the state at the start of every physics substep = after 12 k + i substeps
REC600 = {"root_pos": [], "root_quat_xyzw": [], "joint_pos_link": []}
_apply_orig = u._apply_action
TILT = {}
def _tilt_now():
    qq = u.robot.data.root_link_quat_w.torch; x, y = qq[:, 0], qq[:, 1]
    return torch.rad2deg(torch.acos(torch.clamp(1 - 2 * (x * x + y * y) / (qq * qq).sum(-1), -1, 1)))
def _tilt_update():
    tl = _tilt_now(); TILT["max"] = torch.maximum(TILT["max"], tl)
    TILT["first"] = torch.where((TILT["first"] < 0) & (tl > 30.0), TILT["sub"], TILT["first"]); TILT["sub"] += 1
def _apply_hook(*a, **k):
    _tilt_update()
    if os.environ.get("NO_REC600"): return _apply_orig(*a, **k)
    REC600["root_pos"].append((u.robot.data.root_link_pos_w.torch - u.scene.env_origins).cpu().numpy())
    REC600["root_quat_xyzw"].append(u.robot.data.root_link_quat_w.torch.cpu().numpy())
    REC600["joint_pos_link"].append(u.robot.data.joint_pos.torch.cpu().numpy())
    return _apply_orig(*a, **k)
results = []; TRAJ = []
for b0 in range(0, len(starts), per_batch):
    batch = starts[b0:b0 + per_batch]
    nb = len(batch)
    rows = [segs[si]["x"].iloc[t] for si, t, _ in batch]
    prev = [[segs[si]["x"].iloc[t - k] for k in (1, 2, 3)] for si, t, _ in batch]
    rep = lambda arr: T(np.repeat(np.asarray(arr, dtype=np.float32), args.per_start, 0))  # start-major env blocks
    pad = lambda v: torch.cat((v, v[-1:].expand(N - len(v), *v.shape[1:])), 0) if len(v) < N else v
    u._reset_idx = _reset_true
    obs, _ = env.reset()
    ids = torch.arange(N, device=dev)
    if b0 == 0 and os.environ.get("RNG_LOG"):
        RNGLOG["rng_after_reset"] = _rng_digest(); RNGLOG.update({f"dr::{k}": v for k, v in _dr_dump().items()})
    V3 = dict(compl=(u.compl.cpu().numpy() if u.compl_on else np.zeros((N, len(names)), np.float32)), tt_std=u.tt_std.cpu().numpy(), tt_scale=u.tt_scale.cpu().numpy()[:, 0])
    print("[v3] compl env0 (rad/Nm)", dict(zip(names, V3["compl"][0].round(5).tolist())), "| all envs equal", bool((V3["compl"] == V3["compl"][0]).all()),
          "| tt_std", V3["tt_std"].tolist(), "| tt_scale", V3["tt_scale"].round(4).tolist(), flush=True)
    # torso attitude: MTi-3 (w, x, y, z) -> Isaac Lab (x, y, z, w)
    quat = pad(rep([[r.imu_qx, r.imu_qy, r.imu_qz, r.imu_qw] for r in rows]))
    quat = quat / quat.norm(dim=-1, keepdim=True)
    q = pad(rep([[r[f"pos_{n}"] for n in names] for r in rows])); qd = pad(rep([[r[f"vel_{n}"] for n in names] for r in rows]))
    # real joint zero errors (foot_flat.py, standing double support on the hard floor 11-21): true = encoder + ZERO
    tau_r = pad(rep([[r[f"tau_{n}"] for n in names] for r in rows]))
    q = q + zero_true[None] - (CEFF() * tau_r if COMPL else 0.0)
    q = torch.clamp(q, u._joint_pos_lower, u._joint_pos_upper)
    v_b = pad(rep([[r.obs_9, r.obs_10, r.obs_11] for r in rows])); w_b = pad(rep([[r.imu_gx, r.imu_gy, r.imu_gz] for r in rows]))
    vel = torch.cat((quat_apply(quat, v_b), quat_apply(quat, w_b)), -1)
    pose = torch.cat((u.scene.env_origins + torch.tensor([0, 0, 1.0], device=dev), quat), -1)
    u.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    u.robot.write_root_link_velocity_to_sim_index(root_velocity=vel * 0, env_ids=ids)
    u.robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
    u.robot.write_joint_velocity_to_sim_index(velocity=qd * 0, env_ids=ids)
    u.sim.forward(); u.scene.update(0.0)
    dz = sole_z() - u.scene.env_origins[:, 2]  # lower sole height above the ground with the torso at +1 m
    pose[:, 2] -= dz - 0.001
    u.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    u.robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
    u.robot.write_joint_velocity_to_sim_index(velocity=qd, env_ids=ids)
    u.sim.forward(); u.scene.update(0.0)
    chk = (sole_z() - u.scene.env_origins[:, 2]).abs().max().item()
    # v5: the MTi-3 delay lines still hold the reset (stance) samples; fill them with the start state so the first delayed
    # IMU samples are the real start attitude / rate (v3 / v4 left one stale sample at 20 ms latency; T4 would have two)
    im = u.mti3_imu; im.orientation_buffer[:] = quat[:, None]; im.angular_velocity_buffer[:] = vel[:, None, 3:]
    u.accel_buf[:] = pad(rep([[r.imu_ax, r.imu_ay, r.imu_az] for r in rows]))[:, None]  # accelerometer delay line: logged specific force
    if os.environ.get("SS_DEBUG") and b0 == 0:
        fp = u._foot_positions()[0] - u.scene.env_origins[0]; r0 = rows[0]
        from isaaclab.utils.math import euler_xyz_from_quat
        fq = [torch.rad2deg(torch.stack(euler_xyz_from_quat(u.robot.data.body_quat_w.torch[0:1, bi]))).flatten().tolist() for bi in foot_ids]
        print(f"DBG feet z {fp[:, 2].tolist()} contact real {r0.contact_l}{r0.contact_r} phase {r0.phase:.2f} foot rpy {fq}", flush=True)
    # actuator chain / action history (encoder frame, as the controller logs them)
    a1 = pad(rep([[p[0][f"action_{n}"] for n in names] for p in prev])); a2 = pad(rep([[p[1][f"action_{n}"] for n in names] for p in prev]))
    a3 = pad(rep([[p[2][f"action_{n}"] for n in names] for p in prev]))
    qd1 = pad(rep([[p[0][f"q_des_{n}"] for n in names] for p in prev])); qd2 = pad(rep([[p[1][f"q_des_{n}"] for n in names] for p in prev]))
    u.actions[:] = a1; u.previous_actions[:] = a2
    if hasattr(u, "previous_actions2"): u.previous_actions2[:] = a3
    # actuator-rate chain state (FOH -> slew -> low-pass -> delay line) is not logged: run the env's own chain offline over
    # the real q_des of the last WARM control steps, from the measured q at the start of that window
    WARM = 50
    hist = pad(T(np.repeat(np.stack([[[segs[si]["x"].iloc[max(t - k, 0)][f"q_des_{n}"] for n in names] for k in range(WARM + 1, 0, -1)]
                                     for si, t, _ in batch]), args.per_start, 0)))  # (N, WARM+1, J): q_des(t-WARM-1 .. t-1)
    q0 = pad(T(np.repeat(np.stack([[segs[si]["x"].iloc[max(t - WARM, 0)][f"pos_{n}"] for n in names] for si, t, _ in batch]), args.per_start, 0)))
    if hasattr(u, "joint_obs_offset"): u.joint_obs_offset[:] = -zero_true[None]  # encoder = true - ZERO (obs / targets in the encoder frame)
    qf = q0.clone()  # encoder frame (the chain runs on encoder targets)
    for kk in range(1, WARM + 1):
        for sub in range(u.cfg.decimation):
            fr = (sub + 1) / u.cfg.decimation
            uu = hist[:, kk - 1] + fr * (hist[:, kk] - hist[:, kk - 1]) if u.cfg.action_first_order_hold else hist[:, kk]
            uu = torch.clamp(uu, qf - u.slew, qf + u.slew); qf = qf + u.lp_alpha * (uu - qf)
            if hasattr(u, "actuator_buffer"):
                u.actuator_buffer_head = (u.actuator_buffer_head + 1) % u.actuator_buffer.shape[0]
                u.actuator_buffer[u.actuator_buffer_head] = qf + zero_true[None]  # the delay line holds true-frame targets
    u.q_target[:] = qf; u.q_filt[:] = qf; u.q_des[:] = qd1; u.q_des_prev[:] = qd2
    if hasattr(u, "actuator_stuck"): u.actuator_stuck[:] = False
    if COMPL: u.tau_last[:] = tau_r
    if TS == "T4": u.v5_delta[:] = Cv * tau_r + Bv * torch.sign(tau_r)
    u.temp[:] = pad(rep([[r[f"temp_{n}"] for n in names] for r in rows])); u.temp_rate[:] = 0.0
    ph = pad(rep([[r.phase] for r in rows]))[:, 0]
    u.phase[:] = ph  # _pre_physics_step advances it to phase(t+1) with the action at t (obs(t+1) shows phase(t+1))
    u.episode_length_buf[:] = 0; u.est_init[:] = False; ez_off.zero_()
    u.path[:, :2] = pose[:, :2]; u.path[:, 2] = _yaw_of(quat)
    # real obs targets for the estimator path offsets (p_rel xy, yaw error, z) over the first steps
    G = []; OB = []; AR = []; QR = []
    for (si, t, _), r in zip(batch, rows):
        x = segs[si]["x"]; tt = np.arange(t, t + H + 1).clip(max=len(x) - 1)
        G.append(x[["g0", "g1", "g2"]].values[tt]); OB.append(x[[f"obs_{i}" for i in range(9)]].values[tt])
        AR.append(x[[f"action_{n}" for n in names]].values[tt]); QR.append(x[[f"pos_{n}" for n in names]].values[tt])
    G = pad(T(np.repeat(np.stack(G), args.per_start, 0)))
    AR = pad(T(np.repeat(np.stack(AR), args.per_start, 0))); QR = pad(T(np.repeat(np.stack(QR), args.per_start, 0)))
    OB = pad(T(np.repeat(np.stack(OB), args.per_start, 0)))
    o0 = pad(T(np.repeat(np.stack([[r[f"obs_{i}"] for i in range(80)] for r in rows]), args.per_start, 0)))
    alive = torch.ones(N, dtype=torch.bool, device=dev); rec = {k: [] for k in ("P", "R", "gz", "gx", "yaw", "pz")}
    o = o0
    _rec(); u._apply_action = _apply_hook
    TILT.update(max=torch.zeros(N, device=dev), first=torch.full((N,), -1, dtype=torch.long, device=dev), sub=0)
    if os.environ.get("FALL_SCENE_NO_RESET"):
        u._reset_idx = lambda env_ids=None, *a, **k: None
    for k in range(H):
        u.command_timer[:] = 1e9
        i_, w_ = u._walk_blend(G[:, k].clone()); u.g[:] = (w_[..., None] * u.walk_keys[i_]).sum(1); u.commands[:] = u.g
        with torch.no_grad(): a = AR[:, k] if OPENLOOP else policy(o)
        obs, _, term, trunc, _ = env.step(a)
        if k <= 3:  # estimator restarted on its own: re-anchor its path frame / height to the real obs of step t+k+1
            ob = OB[:, k + 1]
            e_yerr = torch.atan2(ob[:, 5], ob[:, 3])
            u.est_path[:, 2] = u.est_root_yaw - e_yerr
            c_, s_ = torch.cos(u.est_path[:, 2]), torch.sin(u.est_path[:, 2])
            u.est_path[:, 0] = u.est_pos[:, 0] - (c_ * ob[:, 0] - s_ * ob[:, 1])
            u.est_path[:, 1] = u.est_pos[:, 1] - (s_ * ob[:, 0] + c_ * ob[:, 1])
            ez_off += ob[:, 2] - u.est_pos[:, 2]; u.est_pos[:, 2] = ob[:, 2]
            obs = {"policy": u._get_observations()["policy"]} if k == 3 else obs
        o = obs["policy"]
        alive &= ~(term | trunc)
        _rec(term | trunc); REC["alive"].append(alive.cpu().numpy())
        pos, qq, _, angw = u._torso(); Rm = matrix_from_quat(qq)
        rec["R"].append(torch.rad2deg(torch.atan2(Rm[:, 2, 1], Rm[:, 2, 2]))); rec["P"].append(torch.rad2deg(torch.asin(-Rm[:, 2, 0].clamp(-1, 1))))
        wb = (Rm.transpose(1, 2) @ angw[..., None])[..., 0]; rec["gz"].append(wb[:, 2]); rec["gx"].append(wb[:, 0])
        rec["yaw"].append(_yaw_of(qq)); rec["pz"].append(o[:, 2].clone())
        rec.setdefault("q", []).append(u.robot.data.joint_pos.torch + u.joint_obs_offset + (u.compl * u.tau_last if u.compl_on else 0.0) + u.v5_delta)  # encoder frame
        rec.setdefault("gy", []).append(wb[:, 1]); rec.setdefault("tau", []).append(u.tau_last.clone())
        rec.setdefault("alive", []).append(alive.clone())
        if os.environ.get("SS_DEBUG_HR") and b0 == 0 and k < 25:
            si, t, _ = batch[0]; xr = segs[si]["x"].iloc[t + k + 1]; qe = (u.robot.data.joint_pos.torch + u.joint_obs_offset)[0]; ql = u.robot.data.joint_pos.torch[0]
            print(f"HR k{k:2d} hrL enc sim {math.degrees(qe[2] + u.compl[0, 2] * u.tau_last[0, 2]):+6.1f} link {math.degrees(ql[2]):+6.1f} real enc {math.degrees(xr.pos_left_hip_roll):+6.1f} "
                  f"tau sim {u.tau_last[0, 2]:+5.2f} real {xr.tau_left_hip_roll:+5.2f} | hrR enc sim {math.degrees(qe[3] + u.compl[0, 3] * u.tau_last[0, 3]):+6.1f} real {math.degrees(xr.pos_right_hip_roll):+6.1f} "
                  f"tau sim {u.tau_last[0, 3]:+5.2f} real {xr.tau_right_hip_roll:+5.2f} | target {math.degrees(u.q_target[0, 2]):+6.1f}", flush=True)
        if os.environ.get("SS_DEBUG") and b0 == 0 and k < int(os.environ.get("SS_DEBUG")):
            si, t, _ = batch[0]; xr = segs[si]["x"].iloc[t + k + 1]; qs = u.robot.data.joint_pos.torch[0]
            print(f"DBG k{k:2d} P sim {rec['P'][-1][0]:+6.1f} real {segs[si]['P'][t + k + 1]:+6.1f} | R sim {rec['R'][-1][0]:+6.1f} real {segs[si]['R'][t + k + 1]:+6.1f} | "
                  f"gy sim {(Rm[0].T @ angw[0])[1]:+5.2f} real {xr.imu_gy:+5.2f} | knee L sim {math.degrees(qs[6]):+5.0f} real {math.degrees(xr.pos_left_knee):+5.0f} "
                  f"R sim {math.degrees(qs[7]):+5.0f} real {math.degrees(xr.pos_right_knee):+5.0f} | gz sim {(Rm[0].T @ angw[0])[2]:+5.2f} real {xr.imu_gz:+5.2f} | "
                  f"apL {math.degrees(qs[8]):+4.0f}/{math.degrees(xr.pos_left_ankle_pitch):+4.0f} apR {math.degrees(qs[9]):+4.0f}/{math.degrees(xr.pos_right_ankle_pitch):+4.0f} "
                  f"hpL {math.degrees(qs[4]):+4.0f}/{math.degrees(xr.pos_left_hip_pitch):+4.0f} hpR {math.degrees(qs[5]):+4.0f}/{math.degrees(xr.pos_right_hip_pitch):+4.0f} "
                  f"c {u.feet_contact[0].int().tolist()}/{int(xr.contact_l)}{int(xr.contact_r)} ph {u.phase[0]:.2f}/{xr.phase:.2f}", flush=True)
    _tilt_update()  # the state after the last substep
    TF = TILT["first"].cpu().numpy(); TM = TILT["max"].cpu().numpy(); DT6 = u.cfg.sim.dt
    Rr = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}
    if os.environ.get("TRAJ"):
        for j, ((si, t, kind), r) in enumerate(zip(batch, rows)):
            s_ = segs[si]; e_ = slice(j * args.per_start, (j + 1) * args.per_start); x_ = s_["x"]
            tt_ = np.arange(t, t + H + 1).clip(max=len(x_) - 1)
            TRAJ.append(dict(log=s_["log"], seg=si, row=int(t), t=float(x_.t.values[t]), kind=kind,
                             sim_R=Rr["R"][:, e_].astype(np.float32), sim_P=Rr["P"][:, e_].astype(np.float32),
                             sim_gx=Rr["gx"][:, e_].astype(np.float32), sim_gy=Rr["gy"][:, e_].astype(np.float32),
                             sim_q=Rr["q"][:, e_].astype(np.float32), sim_alive=Rr["alive"][:, e_],
                             real_R=s_["R"][tt_].astype(np.float32), real_P=s_["P"][tt_].astype(np.float32),
                             real_gx=x_.imu_gx.values[tt_].astype(np.float32), real_gy=x_.imu_gy.values[tt_].astype(np.float32),
                             real_q=x_[[f"pos_{n}" for n in names]].values[tt_].astype(np.float32),
                             real_t=x_.t.values[tt_], seg_end_row=len(x_) - 1))
    for j, ((si, t, kind), r) in enumerate(zip(batch, rows)):
        s = segs[si]; e = slice(j * args.per_start, (j + 1) * args.per_start)
        f = s["fall"]; real_fall = f is not None and f - t <= H
        tt = np.arange(t + 1, t + H + 1).clip(max=len(s["x"]) - 1)
        al = Rr["alive"][:, e]
        sim_fall_t = [int(np.argmin(al[:, n])) for n in range(al.shape[1]) if not al[-1, n]]
        m = min(50, H)  # first second: trajectory error vs real (sim envs alive)
        res = dict(log=s["log"], t=float(s["x"].t.values[t]), kind=kind, real_fall=bool(real_fall),
                   real_fall_in=float((f - t) * DT) if f is not None else None, g2=float(r.g2), phase=float(r.phase),
                   sim_falls=len(sim_fall_t), n=args.per_start, sim_fell_env=[int(not al[-1, n]) for n in range(al.shape[1])],
                   real_fall_t=float(s["x"].t.values[f]) if f is not None else None, cond=args.cond, seed=args.seed, sim_fall_s=[x * DT for x in sim_fall_t],
                   real_pitch_rng=float(np.ptp(s["P"][tt][:min(H, (f - t) if f else H)])) if (f is None or f - t > 5) else None,
                   sim_pitch_rng=float(np.median([np.ptp(Rr["P"][:, e.start + n][al[:, n]]) for n in range(al.shape[1]) if al[:, n].sum() > 5] or [np.nan])),
                   P_err_1s=float(np.sqrt(np.nanmean((Rr["P"][:m, e] - s["P"][tt][:m, None]) ** 2))),
                   gz_err_1s=float(np.sqrt(np.nanmean((Rr["gz"][:m, e] - s["x"].imu_gz.values[tt][:m, None]) ** 2))),
                   R_err_1s=float(np.sqrt(np.nanmean((Rr["R"][:m, e] - s["R"][tt][:m, None]) ** 2))), sole_chk=chk)
        res["tilt_fall_s"] = [float(TF[e.start + n] * DT6) if TF[e.start + n] >= 0 else None for n in range(args.per_start)]
        res["max_tilt_deg"] = [float(TM[e.start + n]) for n in range(args.per_start)]; res["test"] = TS
        res["errh"] = {}
        for hh in (5, 10, 25):
            hh = min(hh, H)
            res["errh"][hh] = {"P": float(np.sqrt(np.mean((Rr["P"][:hh, e] - s["P"][tt][:hh, None]) ** 2))),
                               "R": float(np.sqrt(np.mean((Rr["R"][:hh, e] - s["R"][tt][:hh, None]) ** 2))),
                               "gx": float(np.sqrt(np.mean((Rr["gx"][:hh, e] - s["x"].imu_gx.values[tt][:hh, None]) ** 2))),
                               "gy": float(np.sqrt(np.mean((Rr["gy"][:hh, e] - s["x"].imu_gy.values[tt][:hh, None]) ** 2)))}
        h = min(25, H); qr = s["x"][[f"pos_{n}" for n in names]].values[tt][:h]
        res["err05"] = {"P": float(np.sqrt(np.mean((Rr["P"][:h, e] - s["P"][tt][:h, None]) ** 2))),
                        "R": float(np.sqrt(np.mean((Rr["R"][:h, e] - s["R"][tt][:h, None]) ** 2))),
                        "gx": float(np.sqrt(np.mean((Rr["gx"][:h, e] - s["x"].imu_gx.values[tt][:h, None]) ** 2))),
                        "gy": float(np.sqrt(np.mean((Rr["gy"][:h, e] - s["x"].imu_gy.values[tt][:h, None]) ** 2))),
                        "gz": float(np.sqrt(np.mean((Rr["gz"][:h, e] - s["x"].imu_gz.values[tt][:h, None]) ** 2)))}
        tr = s["x"][[f"tau_{n}" for n in names]].values[tt][:h]
        res["tau_pair"] = [Rr["tau"][:h, e.start].tolist(), tr.tolist()]
        for jt in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"):
            jj = [names.index(f"{sd}_{jt}") for sd in ("left", "right")]
            res["err05"][jt] = float(np.degrees(np.sqrt(np.mean((Rr["q"][:h, e][..., jj] - qr[:, None, jj]) ** 2))))
        results.append(res)
    print(f"[ss] batch {b0 // per_batch + 1}/{math.ceil(len(starts) / per_batch)} done, sole height check {chk * 1000:.1f} mm", flush=True)

u._reset_idx = _reset_orig; u._apply_action = _apply_orig
if os.environ.get("RNG_LOG"):
    RNGLOG["rng_end"] = _rng_digest(); np.savez_compressed(os.environ["RNG_LOG"], **RNGLOG); print("[v4] RNG", RNGLOG["rng_after_reset"], RNGLOG["rng_end"], flush=True)
if os.environ.get("TRAJ"):
    import pickle; pickle.dump(dict(names=names, dt=DT, starts=TRAJ), open(os.environ["TRAJ"], "wb")); print("WROTE", os.environ["TRAJ"], flush=True)
for kk in REC600: REC600[kk].append(REC[kk][-1])  # the state after the last substep
np.savez_compressed(args.rec, dt=DT, joint_names=np.array(names), start_log=segs[starts[0][0]]["log"], start_t=float(segs[starts[0][0]]["x"].t.values[starts[0][1]]),
                    **{k: np.stack(v) for k, v in REC.items()}, **{f"{k}_600hz": np.stack(v) for k, v in REC600.items()}, dt_600hz=u.cfg.sim.dt, **{f"v3_{k}": v for k, v in V3.items()})
print("WROTE", args.rec)
out = args.out; os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(results, open(out, "w"), indent=1, default=float)
by = {}
for r in results:
    k = "steady" if r["kind"] in ("steady", "late") and not r["real_fall"] else ("pre-fall" if r["real_fall"] else "other")
    by.setdefault(k, []).append(r)
for k, rs in by.items():
    print(f"SUMMARY {k:9s} starts {len(rs):3d} | real fell {sum(r['real_fall'] for r in rs):3d} | sim fall frac "
          f"{np.mean([r['sim_falls'] / r['n'] for r in rs]):.3f} | P err 1s {np.nanmean([r['P_err_1s'] for r in rs]):.2f} deg "
          f"gz err {np.nanmean([r['gz_err_1s'] for r in rs]):.2f} R err {np.nanmean([r['R_err_1s'] for r in rs]):.2f}")
ek = list(results[0]["err05"].keys())
for hh in results[0]["errh"]:
    rs = by.get("steady", [])
    print(f"ERRH steady h={int(hh) * 0.02:.2f}s " + " ".join(f"{k} {np.mean([r['errh'][hh][k] for r in rs]):.3f}" for k in ("P", "R", "gx", "gy")))
ts = np.concatenate([np.array(r["tau_pair"][0]) for r in results]); trl = np.concatenate([np.array(r["tau_pair"][1]) for r in results])
print("TAUCORR sim vs real torque per joint: " + " ".join(f"{n}={np.corrcoef(ts[:, i], trl[:, i])[0, 1]:+.2f}(sim mean {ts[:, i].mean():+.2f} real {trl[:, i].mean():+.2f})" for i, n in enumerate(names)))
for grp in ("steady", "pre-fall"):
    rs = by.get(grp, [])
    if rs: print(f"ERR05 {grp:9s} " + " ".join(f"{k} {np.mean([r['err05'][k] for r in rs]):.3f}" for k in ek))
for r in results:
    if r["real_fall"]: print(f"  PRE {r['log']} t {r['t']:6.1f} fall in {r['real_fall_in']:.2f}s g2 {r['g2']:+.2f} sim falls {r['sim_falls']}/{r['n']} at {[round(x, 2) for x in r['sim_fall_s']]}")
print("WROTE", out)
env.close(); app.app.close()
