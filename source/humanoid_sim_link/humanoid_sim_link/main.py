"""Run the simulated robot behind I3.

    humanoid-sim-robot --backend kinematic                     # no physics, for gateway tests
    humanoid-sim-robot --backend isaac --device cpu            # Isaac Lab (headless by default), walk / stand policies

The isaac backend reads the policies, low-pass and stand follow rate from the controller's robot config
(--robot_config, default humanoid-controller/config/arti_h1/robot_olaf.yaml next to this repo).
"""

from __future__ import annotations

import argparse
import os
import time

from .server import RobotLinkServer

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROBOT_CONFIG = os.path.normpath(
    os.path.join(HERE, "..", "..", "..", "..", "humanoid-controller", "config", "arti_h1", "robot_olaf.yaml"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulated robot behind the I3 interface")
    ap.add_argument("--backend", choices=["kinematic", "isaac"], default="kinematic")
    ap.add_argument("--listen", default="tcp/127.0.0.1:7447")
    ap.add_argument("--rate", type=float, default=50.0, help="Hz; the isaac backend steps one policy step per tick")
    ap.add_argument("--watchdog", type=float, default=0.3, help="s without the commander's heartbeat")
    ap.add_argument("--robot_config", default=DEFAULT_ROBOT_CONFIG)
    ap.add_argument("--walk_onnx", default=None, help="override the config's walk policy")
    ap.add_argument("--stand_onnx", default=None, help="override the config's stand policy")
    ap.add_argument("--seed", type=int, default=0)
    if "isaac" in __import__("sys").argv:
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    if args.backend == "isaac":
        from isaaclab.app import AppLauncher

        app = AppLauncher(args).app  # Isaac Sim first, on the main thread
        from .isaac_backend import IsaacBackend, RobotPolicyConfig

        robot = RobotPolicyConfig.from_robot_yaml(args.robot_config, args.walk_onnx, args.stand_onnx)
        print(f"sim robot policies: walk {os.path.basename(robot.walk_onnx)}, stand {os.path.basename(robot.stand_onnx)}",
              flush=True)
        viz = getattr(args, "visualizer", None)
        backend = IsaacBackend(robot, seed=args.seed, device=args.device,
                               visualizer=viz.split(",") if isinstance(viz, str) else viz)
    else:
        from .backend import KinematicBackend

        app, backend = None, KinematicBackend()

    server = RobotLinkServer(backend, listen=args.listen, rate=args.rate, watchdog_timeout=args.watchdog)
    server.start(thread=app is None)
    print(f"sim robot ({args.backend}) listening on {args.listen}", flush=True)
    try:
        if app is None:
            while True:
                time.sleep(1.0)
        else:
            server.serve()  # Isaac steps on this (main) thread
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
