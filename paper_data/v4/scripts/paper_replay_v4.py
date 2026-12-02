"""paper_data v4 (2026-12-02): copy of paper_data/scripts/paper_replay.py (v1/v2 replays). Unchanged unless V4_MODEL is set:
  V4_MODEL=backlash  rigid + joint backlash +-V4_BL_DEG (default 0.5) deg at hip_roll and ankle_pitch (dead zone between motor
                     and link, see README)
  V4_MODEL=nonlin    series compliance with the identified c (V4_C, rad/Nm per joint type), incremental compliance 2c above
                     |tau| = V4_TAU_KNEE (default 5) Nm; V4_TAU_KNEE=inf gives the linear model (check against the built-in)
  The model is applied every physics step after the env's actuator model (delay, Coulomb), on the link PD target, with the
  env's built-in compliance switched off (cfg.joint_series_compliance = {}); the encoder (policy observation and recorded
  q_encoder) = link + delta, delta = the motor-side offset of the model.
  --raw_envs k: raw arrays of envs 0..k-1 only, written to --raw_dir/<run>.npz (float32, + gyro).

Original: paper_data copy of arti_h1_olaf@52f82f6 scripts/real2sim/walk_replay/walk_replay.py (2026-11-30). Simulation unchanged;
added: --seed (cfg.seed), --out_dir, --cond, per-env fall rows, per-env gyro moments, and with --raw the paper arrays
(t, phase, torso quat wxyz, encoder q, link q, link torque, contact, alive). Must run with PYTHONPATH=<52f82f6 worktree>/source/arti_h1_olaf.
Original docstring:
Olaf real2sim (2026-11-21): sim replay of the real walk segments (same g sequence, from the stand->walk switch), per-segment metrics vs real.
  python scripts/real2sim/walk_replay/walk_replay.py --logs <humanoid_controller arti_h1_olaf_run_*.csv> --checkpoint <walk.pt> --num_envs 64 --tag <name>   env: R2S overrides as python statements on cfg (R2S="cfg.x=..;cfg.y=..")
  DR level: start ranges (near the measured robot) unless FINAL_DR=1."""
import argparse, os, sys, json
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--tag", default="nominal"); ap.add_argument("--logs", nargs="+", required=True)
ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out_dir", required=True); ap.add_argument("--cond", required=True)
ap.add_argument("--raw", action="store_true"); ap.add_argument("--raw_envs", type=int, default=0); ap.add_argument("--raw_dir", default="")
AppLauncher.add_app_launcher_args(ap); args, _ = ap.parse_known_args(); app = AppLauncher(args)
import gymnasium as gym, torch, numpy as np, math
from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse
from isaaclab_tasks.utils import resolve_task_config
import arti_h1_olaf.tasks  # noqa
WR = os.path.join(os.environ["OLAF_WT"], "scripts/real2sim/walk_replay"); sys.path.insert(0, WR); from metrics import *; from real import load_real
import arti_h1_olaf; assert arti_h1_olaf.__file__.startswith(os.environ["OLAF_WT"]), arti_h1_olaf.__file__
cfg = resolve_task_config("Arti-H1-Olaf-Walk-Play-v0", None, overrides=["physics=isaacsim_physx"])[0]
cfg.scene.num_envs = args.num_envs; cfg.events.push_robot = None; cfg.episode_length_s = 200.0
if not os.environ.get("FINAL_DR"):
    cfg.dr_widen_steps = (10**9, 10**9 + 1); cfg.actuator_delay_extra_curriculum_steps = (10**9, 10**9 + 1)
cfg.reset_stand_pose_fraction = 1.0  # every episode starts from the stance at walk_start_phase (controller stand->walk)
if os.environ.get("R2S"): exec(os.environ["R2S"])
cfg.seed = args.seed; torch.manual_seed(args.seed); np.random.seed(args.seed)
env = gym.make("Arti-H1-Olaf-Walk-Play-v0", cfg=cfg); u = env.unwrapped; dev = u.device
u.v4_delta = torch.zeros(u.num_envs, len(u.robot.data.joint_names), device=dev)
V4 = os.environ.get("V4_MODEL", "")
if V4:
    assert not u.compl_on, "V4_MODEL needs the built-in compliance off"
    _jn = list(u.robot.data.joint_names)
    _jt = lambda nm: next(t for t in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll") if t in nm)
    _am = u._apply_actuator_model; _sf = u._stale_joint_feedback
    if V4 == "backlash":
        bl = math.radians(float(os.environ.get("V4_BL_DEG", 0.5)))
        B = torch.tensor([bl if _jt(n) in ("hip_roll", "ankle_pitch") else 0.0 for n in _jn], device=dev)[None]
        print("[v4] backlash half-gap (rad)", dict(zip(_jn, B[0].tolist())), flush=True)
    else:
        C = eval(os.environ["V4_C"]); KNEE = float(os.environ.get("V4_TAU_KNEE", 5.0))
        Cv = torch.tensor([float(C.get(_jt(n), 0.0)) for n in _jn], device=dev)[None]
        print("[v4]", V4, "c (rad/Nm)", dict(zip(_jn, Cv[0].tolist())), "tau knee", KNEE, flush=True)
    def _am_v4(target):
        target = _am(target)
        d = u.robot.data; kp, kd = d.joint_stiffness.torch.clamp_min(1e-3), d.joint_damping.torch
        q, qd = d.joint_pos.torch, d.joint_vel.torch
        if V4 == "backlash":
            e = target - q
            dz = torch.sign(e) * torch.clamp(e.abs() - B, min=0.0)
            tau = kp * dz - kd * qd
            tau = torch.maximum(torch.minimum(tau, u.effort), -u.effort)
            link_t = torch.where(B > 0, q + (tau + kd * qd) / kp, target)
            u.v4_delta = torch.clamp(e, -B, B)
        else:
            uu = kp * (target - q) - kd * qd
            tau = uu / (1.0 + kp * Cv)
            if math.isfinite(KNEE):
                sg = torch.sign(tau); big = tau.abs() > KNEE
                tau = torch.where(big, sg * KNEE + (uu - sg * KNEE * (1.0 + kp * Cv)) / (1.0 + 2.0 * kp * Cv), tau)
            tau = torch.maximum(torch.minimum(tau, u.effort), -u.effort)
            link_t = torch.where(Cv > 0, q + (tau + kd * qd) / kp, target)
            a = tau.abs()
            dl = torch.where(a > KNEE, KNEE * Cv + 2.0 * Cv * (a - KNEE), Cv * a) if math.isfinite(KNEE) else Cv * a
            u.v4_delta = torch.sign(tau) * dl
        return link_t
    def _sf_v4(*a, **k):
        pos, vel = _sf(*a, **k)
        return pos + u.v4_delta, vel
    u._apply_actuator_model = _am_v4; u._stale_joint_feedback = _sf_v4
# real controller estimator height drift (real logs 11-21: est_z -1.4..-1.5 mm/s, never reset across stand<->walk) -> obs pz
EZD, EZO = float(os.environ.get("EST_Z_DRIFT", 0.0)), float(os.environ.get("EST_Z_OFF", 0.0))
if EZD or EZO:
    _est = u._estimate
    def _estimate_drift(*a, **k):
        R = _est(*a, **k); u.est_pos[:, 2] += EZO + EZD * u.episode_length_buf.float() * u.step_dt; return R
    u._estimate = _estimate_drift
c = torch.load(args.checkpoint, map_location=dev, weights_only=False); P, pre = c["policy"], c["observation_preprocessor"]
idx = sorted({int(k.split(".")[1]) for k in P if k.startswith("net_container.") and k.endswith(".weight")})
def policy(o):
    x = ((o - pre["running_mean"].float()) / (torch.sqrt(pre["running_variance"].float()) + 1e-8)).clamp(-5, 5)
    for j, i in enumerate(idx):
        x = x @ P[f"net_container.{i}.weight"].T + P[f"net_container.{i}.bias"]
        if j < len(idx) - 1: x = torch.nn.functional.elu(x)
    return x
sim_names = list(u.robot.data.joint_names); pol_names = list(u.cfg.policy_joint_names)
names = [f"{s}_{j}" for j in JT for s in ("left", "right")]
res = {"real": [], "sim": [], "falls": [], "env_rows": [], "cfg": {"seed": args.seed, "cond": args.cond, "R2S": os.environ.get("R2S", ""), "joint_series_compliance": dict(getattr(cfg, "joint_series_compliance", {}) or {}), "compliance_scale_range": list(cfg.joint_series_compliance_scale_range), "torso_torque_noise_std": list(cfg.torso_torque_noise_std), "torso_torque_noise_scale_range": list(cfg.torso_torque_noise_scale_range), "est_z_offset_range": getattr(cfg, "est_z_offset_range", None), "est_z_active": hasattr(u, "est_z_off")}}; raw = []; seg_i = 0
from arti_h1_olaf.tasks.direct.olaf.olaf_env import _yaw_of
for f in args.logs:
    for D in load_real(f):
        G = torch.tensor(D["g_full"], dtype=torch.float32, device=dev); T = len(G)
        obs, _ = env.reset(); alive = torch.ones(u.num_envs, dtype=torch.bool, device=dev)
        rec = {k: [] for k in ("gyro", "rp", "qdes", "q", "tau", "act", "contact", "alive", "yaw", "fyaw", "phase", "obs", "taul", "quat", "qlink")}
        for k in range(T):
            u.command_timer[:] = 1e9
            i_, w_ = u._walk_blend(G[k].expand(u.num_envs, 3).clone()); u.g[:] = (w_[..., None] * u.walk_keys[i_]).sum(1); u.commands[:] = u.g
            with torch.no_grad(): a = policy(obs["policy"])
            obs, _, term, trunc, _ = env.step(a)
            alive &= ~(term | trunc)
            pos, q, _, angw = u._torso(); Rm = matrix_from_quat(q)
            rec["gyro"].append(quat_apply_inverse(q, angw)); rec["alive"].append(alive.clone())
            rec["rp"].append(torch.rad2deg(torch.stack((torch.atan2(Rm[:, 2, 1], Rm[:, 2, 2]), torch.asin(-Rm[:, 2, 0].clamp(-1, 1))), -1)))
            rec["qdes"].append(u.q_des.clone())
            rec["q"].append(u.robot.data.joint_pos.torch + (u.compl * u.tau_last if getattr(u, "compl_on", False) else 0.0) + u.v4_delta)  # encoder (motor side)
            rec.setdefault("taul", []).append(u.tau_last.clone())
            rec["quat"].append(q.clone()); rec["qlink"].append(u.robot.data.joint_pos.torch.clone())  # torso quat (Isaac Lab w, x, y, z), link q
            rec["tau"].append(torch.sqrt(u.tau_sq_acc / u.cfg.decimation)); rec["act"].append(u.actions.clone()); rec["contact"].append(u.feet_contact.float())
            rec["yaw"].append(_yaw_of(q)); rec["obs"].append(obs["policy"][:, :15].clone()); rec["phase"].append(u.phase.clone())
            rec["fyaw"].append(torch.stack([_yaw_of(u.robot.data.body_quat_w.torch[:, bi]) for bi in u.foot_body_indices], -1))
        R = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}  # (T, N, ...)
        Tn = len(D["t"]); sg = segments(D["g"])
        res["real"].append({s: metrics(D, m) for s, m in sg.items()})
        surv = R["alive"][-1]; falls_t = [float(np.argmin(R["alive"][:, n]) * 0.02) for n in range(u.num_envs) if not surv[n]]
        res["falls"].append({"log": f[-10:-4], "falls": int((~surv).sum()), "envs": u.num_envs, "T_s": T * 0.02, "real_fell": D["fell"], "times": sorted(falls_t)[:10]})
        per = []
        for n in range(u.num_envs):
            if not surv[n]: continue
            Dn = dict(g=D["g"], gyro=R["gyro"][:Tn, n], rp=R["rp"][:Tn, n], contact=R["contact"][:Tn, n],
                      qdes={nm: R["qdes"][:Tn, n, sim_names.index(nm)] for nm in names}, q={nm: R["q"][:Tn, n, sim_names.index(nm)] for nm in names},
                      tau={nm: R["tau"][:Tn, n, sim_names.index(nm)] for nm in names}, act={nm: R["act"][:Tn, n, pol_names.index(nm)] for nm in names})
            per.append({s: metrics(Dn, m) for s, m in sg.items()})
        res["sim"].append({s: {k: float(np.mean([p[s][k] for p in per if k in p[s]])) for k in per[0][s]} for s in sg} if per else {})
        print("FALLS", res["falls"][-1], flush=True)
        # per-env rows: fall time (first dead step), turn context, compliance scale actually drawn, gyro moments
        g2 = D["g_full"][:, 2]; turn = np.abs(g2) > 0.15; tend = np.flatnonzero(turn[:-1] & ~turn[1:]) + 1  # first step after a turn
        cs = (u.compl / u.compl_base.clamp_min(1e-12))[:, u.compl_base[0] > 0].mean(-1).cpu().numpy() if getattr(u, "compl_on", False) else np.zeros(u.num_envs)
        for n in range(u.num_envs):
            fell = not surv[n]; kf = int(np.argmin(R["alive"][:, n])) if fell else None
            prev_end = [int(e) for e in tend if kf is not None and e <= kf]
            after = (kf - prev_end[-1]) * 0.02 if prev_end else None
            ok = R["alive"][:, n].copy()
            if fell: ok[max(kf - 25, 0):] = False  # cut 0.5 s before the fall (as load_real does for real falls)
            gy = R["gyro"][:, n][ok]
            res["env_rows"].append(dict(cond=args.cond, run=f[-10:-4], segment=seg_i, seed=args.seed, env=n, fell=int(fell),
                time_to_fall_s=kf * 0.02 if fell else None, turning_at_fall=int(bool(turn[min(kf, len(turn) - 1)])) if fell else None,
                s_since_turn_end=after, fall_after_turn=int(fell and after is not None and after <= 3.0 and not turn[min(kf, len(turn) - 1)]),
                compl_scale=float(cs[n]), gyro_n=int(ok.sum()), gyro_sum=gy.sum(0).tolist(), gyro_sumsq=(gy ** 2).sum(0).tolist(), seg_T_s=T * 0.02))
        if args.raw:
            raw.append(dict(run=f[-10:-4], seg=seg_i, t=np.arange(T) * 0.02 + 0.02, phase=R["phase"], quat_wxyz=R["quat"], q_encoder=R["q"],
                            q_link=R["qlink"], tau_link=R["taul"], contact=R["contact"], alive=R["alive"], gyro_body=R["gyro"], roll_pitch_deg=R["rp"],
                            g=D["g_full"], joint_names=np.array(sim_names), compl_scale=cs))
        seg_i += 1
os.makedirs(args.out_dir, exist_ok=True)
out = os.path.join(args.out_dir, f"{args.tag}.json")
json.dump(res, open(out, "w"), default=float, indent=1); print("WROTE", out)
if args.raw and args.raw_envs:
    os.makedirs(args.raw_dir, exist_ok=True); E = args.raw_envs
    keys = ("t", "phase", "quat_wxyz", "q_encoder", "q_link", "tau_link", "contact", "alive", "gyro_body", "g")
    for run in sorted({r["run"] for r in raw}):
        rs = [r for r in raw if r["run"] == run]; out_ = {}
        for k_, r in enumerate(rs):
            for key in keys:
                v = r[key]
                if key in ("t", "g"): out_[f"seg{k_}_{key}"] = np.asarray(v, np.float32)
                elif key == "alive": out_[f"seg{k_}_{key}"] = v[:, :E].astype(bool)
                else: out_[f"seg{k_}_{key}"] = np.asarray(v[:, :E], np.float32)
        out_["joint_names"] = np.array(sim_names)
        fn = os.path.join(args.raw_dir, f"{run}.npz"); np.savez_compressed(fn, **out_); print("WROTE", fn)
elif args.raw:
    rd = os.path.join(args.out_dir, "..", "replay_raw"); os.makedirs(rd, exist_ok=True)
    for run in sorted({r["run"] for r in raw}):
        rs = [r for r in raw if r["run"] == run]
        fn = os.path.join(rd, f"{run}_{args.cond}.npz")
        np.savez_compressed(fn, **{f"seg{k}_{key}": v for k, r in enumerate(rs) for key, v in r.items() if key != "run"}); print("WROTE", fn)
env.close(); app.app.close()
