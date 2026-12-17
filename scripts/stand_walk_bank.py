"""Stand -> walk switch-state bank for the walking training (env.switch_bank_file of the walking task).

The standing policy runs from the nominal stance; per env a stand input g is held (zero for most envs: in autonomous mode
the switch to walking happens only at neutral stand; non-zero for --nonzero_fraction of them: the joystick walk button
has no neutral condition), and at a random time in --hold_s the robot state is saved as the walk start state (the
controller switches to walking at once). Falls before the switch are dropped.

    python scripts/stand_walk_bank.py --stand_ckpt <stand agent.pt> --num_envs 4096 \
        --bank olaf_stand_walk_bank_s7.npz [--nonzero_fraction 0.2] [--hold_s 2 5] --headless

A bare file name goes to assets/reference. Uses the Stand Play task (final DR, pushes off unless --push).
"""

import argparse
import os

ap = argparse.ArgumentParser()
ap.add_argument("--stand_ckpt", required=True)
ap.add_argument("--bank", required=True)
ap.add_argument("--num_envs", type=int, default=4096)
ap.add_argument("--nonzero_fraction", type=float, default=0.2, help="envs that hold a random non-zero stand input")
ap.add_argument("--hold_s", type=float, nargs=2, default=(2.0, 5.0), help="standing time before the switch")
ap.add_argument("--push", action="store_true", help="keep the Play task's random pushes (default: off)")
ap.add_argument("--seed", type=int, default=0)

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(ap)
args, _ = ap.parse_known_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import humanoid_sim.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

TASK = "HumanoidSim-Olaf-Stand-Play-v0"


def load_policy(path, dev):
    c = torch.load(path, map_location=dev, weights_only=False)
    P, pre = c["policy"], c["observation_preprocessor"]
    idx = sorted({int(k.split(".")[1]) for k in P if k.startswith("net_container.") and k.endswith(".weight")})
    mean, std = pre["running_mean"].float(), torch.sqrt(pre["running_variance"].float()) + 1e-8

    def pi(o):
        x = ((o - mean) / std).clamp(-5, 5)
        for j, i in enumerate(idx):
            x = x @ P[f"net_container.{i}.weight"].T + P[f"net_container.{i}.bias"]
            if j < len(idx) - 1:
                x = torch.nn.functional.elu(x)
        return x

    return pi


def main():
    cfg = resolve_task_config(TASK, None, overrides=["physics=isaacsim_physx"])[0]
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    if not args.push:
        cfg.events.push_robot = None
    if os.environ.get("NO_COMPLIANCE"):
        cfg.joint_series_compliance_scale_range = (0.0, 0.0)
    cfg.reset_walk_pose_fraction = 0.0  # start at the nominal stance, not from a walk state
    cfg.stand_nominal_fraction = 1.0
    cfg.command_resample_time_s = (1.0e9, 1.0e9)
    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    dev, n, dt = u.device, u.num_envs, u.step_dt
    pi = load_policy(args.stand_ckpt, dev)
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    nonzero = torch.rand(n, device=dev, generator=gen) < args.nonzero_fraction
    g_hold = u.stand_lo + torch.rand(n, 4, device=dev, generator=gen) * (u.stand_hi - u.stand_lo)
    g_hold[~nonzero] = 0.0
    lo, hi = args.hold_s
    t_req = ((lo + torch.rand(n, device=dev, generator=gen) * (hi - lo)) / dt).long()

    obs, _ = env.reset()
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    rows = {}
    origins = u.scene.env_origins
    for t in range(int(hi / dt) + 2):
        u.g_target[:] = g_hold  # the env ramps g toward it with stand_command_rate
        with torch.no_grad():
            obs, _, term, trunc, _ = env.step(pi(obs["policy"]))
        fell |= term & ~done
        go = ~done & ~fell & (t + 1 >= t_req)
        if go.any():
            ids = go.nonzero().flatten()
            d = u.robot.data
            pose = torch.cat((d.root_pos_w.torch, d.root_quat_w.torch), -1)[ids].clone()
            pose[:, :3] -= origins[ids]
            lin = d.root_link_lin_vel_w.torch if hasattr(d, "root_link_lin_vel_w") else d.root_lin_vel_w.torch
            vel = torch.cat((lin, d.root_ang_vel_w.torch), -1)[ids]
            x, y = pose[:, 3], pose[:, 4]
            tilt = torch.rad2deg(torch.acos(torch.clamp(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)))
            batch = {"pose": pose, "vel": vel, "q": d.joint_pos.torch[ids], "qd": d.joint_vel.torch[ids],
                     "g": u.g[ids], "tilt": tilt, "nonzero": nonzero[ids]}
            for i, e in enumerate(ids.tolist()):
                rows[e] = {k: v[i].cpu().numpy() for k, v in batch.items()}
            done[ids] = True
        if bool((done | fell).all()):
            break
    keys = sorted(rows)
    if not keys:
        raise SystemExit("[stand_walk_bank] no switch states")
    from humanoid_sim.tasks.direct.olaf.olaf_env_cfg import REFERENCE_FILE

    bank = args.bank if os.path.dirname(args.bank) else os.path.join(os.path.dirname(REFERENCE_FILE), args.bank)
    data = {k: np.stack([rows[e][k] for e in keys]) for k in ("pose", "vel", "q", "qd", "g", "tilt", "nonzero")}
    np.savez(bank, joint_names=np.array(list(u.robot.data.joint_names)), stand_ckpt=str(args.stand_ckpt),
             wait_s=np.zeros(len(keys), dtype=np.float32), **data)
    nz = data["nonzero"]
    print(f"[stand_walk_bank] {bank}: {len(keys)} states ({int(nz.sum())} non-zero stand input), "
          f"falls before the switch {int(fell.sum())} / {n}, tilt mean {data['tilt'].mean():.2f} deg "
          f"(zero input {data['tilt'][~nz].mean():.2f}, non-zero {data['tilt'][nz].mean() if nz.any() else 0:.2f})")
    env.close()


if __name__ == "__main__":
    main()
    app.close()
