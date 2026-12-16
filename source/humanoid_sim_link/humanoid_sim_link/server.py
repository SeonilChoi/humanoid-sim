"""I3 over Zenoh: receive commands and heartbeats, run the arbiter and backend, publish status."""

from __future__ import annotations

import json
import threading
import time
from typing import Optional

import zenoh

from humanoid_interfaces import MAJOR, MINOR, Mode, StopLevel
from humanoid_interfaces import ros2

from .arbiter import Arbiter
from .backend import Backend, BackendState


def zenoh_config(listen: Optional[str] = None, connect: Optional[str] = None) -> zenoh.Config:
    """Peer mode on explicit endpoints only: no multicast scouting onto the LAN."""
    cfg = {"mode": "peer", "scouting": {"multicast": {"enabled": False}}}
    if listen:
        cfg["listen"] = {"endpoints": [listen]}
    if connect:
        cfg["connect"] = {"endpoints": [connect]}
    return zenoh.Config.from_json5(json.dumps(cfg))


class RobotLinkServer:
    def __init__(self, backend: Backend, listen: str = "tcp/127.0.0.1:7447", rate: float = 50.0,
                 watchdog_timeout: float = 0.3, battery_soc: float = 0.8):
        self.backend = backend
        self.arbiter = Arbiter(watchdog_timeout=watchdog_timeout)
        self.dt = 1.0 / rate
        self.battery_soc = battery_soc
        self.listen = listen
        self.state = BackendState()
        self.switch_log: list[tuple[float, int]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._seq = 0
        self._hb = 0
        self.late_ticks = 0  # control ticks that ended after their deadline

    # --- lifecycle ---------------------------------------------------------

    def start(self, thread: bool = True) -> "RobotLinkServer":
        """Open the link. thread=False: the caller runs the loop with serve() (Isaac Sim steps on the main thread)."""
        self.session = zenoh.open(zenoh_config(listen=self.listen))
        self._subs = [
            self.session.declare_subscriber(ros2.KEY_JOY_COMMAND, self._on_command),
            self.session.declare_subscriber(ros2.KEY_GATEWAY_HEARTBEAT, self._on_heartbeat),
        ]
        self._pub_status = self.session.declare_publisher(ros2.KEY_ROBOT_STATUS)
        self._pub_switched = self.session.declare_publisher(ros2.KEY_POLICY_SWITCHED)
        self._pub_hb = self.session.declare_publisher(ros2.KEY_ROBOT_HEARTBEAT)
        if thread:
            self._thread = threading.Thread(target=self.serve, name="robot_link", daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(2.0)
        self.session.close()

    # --- fault injection (what the controller / safety layer would do) ------

    def set_stop(self, level: StopLevel) -> None:
        with self._lock:
            self.arbiter.set_stop(level)

    def set_mode(self, mode: Mode) -> None:
        with self._lock:
            self.arbiter.set_mode(mode)

    # --- callbacks ----------------------------------------------------------

    def _on_command(self, sample: zenoh.Sample) -> None:
        try:
            c = ros2.JoyCommand.deserialize(sample.payload.to_bytes())
        except Exception:
            self.arbiter.ignored += 1
            return
        with self._lock:
            self.arbiter.on_command(time.monotonic(), c)

    def _on_heartbeat(self, sample: zenoh.Sample) -> None:
        try:
            hb = ros2.Heartbeat.deserialize(sample.payload.to_bytes())
        except Exception:
            return
        with self._lock:
            self.arbiter.on_heartbeat(time.monotonic(), hb)

    # --- loop -----------------------------------------------------------------

    def serve(self) -> None:
        next_t = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            with self._lock:
                target = self.arbiter.tick(now)
                frozen = self.arbiter.stop_level != StopLevel.NONE
                before = self.state.policy
                self.state = self.backend.step(target, self.dt, frozen)
                status = self._status()
            if self.state.policy != before:
                self.switch_log.append((now, self.state.policy))
                self._pub_switched.put(ros2.PolicySwitched(
                    major=MAJOR, minor=MINOR, stamp=time.time(), policy=self.state.policy,
                    command_seq=status.last_command_seq).serialize())
            self._pub_status.put(status.serialize())
            if self._seq % 5 == 0:
                self._hb += 1
                self._pub_hb.put(ros2.heartbeat("sim_robot", self._hb).serialize())
            next_t += self.dt
            late = time.monotonic() - next_t
            if late > 0.0:
                self.late_ticks += 1
                if late > 5 * self.dt:  # the backend runs slower than real time: do not burst to catch up
                    next_t = time.monotonic()
            time.sleep(max(0.0, next_t - time.monotonic()))

    def _status(self) -> ros2.RobotStatus:
        self._seq += 1
        a, s = self.arbiter, self.state
        return ros2.RobotStatus(
            major=MAJOR, minor=MINOR, stamp=time.time(), seq=self._seq,
            mode=ros2.MODE[a.mode], policy=s.policy, stop_level=ros2.STOP[a.stop_level],
            switching=s.switching, fallen=s.fallen, pose_settled=s.pose_settled,
            watchdog_tripped=a.watchdog_tripped, last_command_seq=a.last_command_seq,
            cmd_vx=s.cmd[0], cmd_vy=s.cmd[1], cmd_wz=s.cmd[2],
            meas_vx=s.meas[0], meas_vy=s.meas[1], meas_wz=s.meas[2], battery_soc=self.battery_soc,
        )
