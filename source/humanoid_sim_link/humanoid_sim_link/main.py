"""Run the simulated robot behind I3.

    humanoid-sim-robot --backend kinematic        # no physics, for gateway tests
"""

from __future__ import annotations

import argparse
import time

from .backend import KinematicBackend
from .server import RobotLinkServer


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulated robot behind the I3 interface")
    ap.add_argument("--backend", choices=["kinematic"], default="kinematic")
    ap.add_argument("--listen", default="tcp/127.0.0.1:7447")
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--watchdog", type=float, default=0.3, help="s without the commander's heartbeat")
    args = ap.parse_args()
    server = RobotLinkServer(KinematicBackend(), listen=args.listen, rate=args.rate,
                             watchdog_timeout=args.watchdog).start()
    print(f"sim robot ({args.backend}) listening on {args.listen}", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.close()


if __name__ == "__main__":
    main()
