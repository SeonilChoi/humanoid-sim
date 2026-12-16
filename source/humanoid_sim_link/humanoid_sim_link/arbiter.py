"""Command rules the controller applies to commands from the gateway / behavior manager (I3).

- Continuous values expire after `valid_for`; walking then switches to stand (walk at speed 0 is not a stop).
- Commander heartbeat lost for `watchdog_timeout`: zero command and switch to stand.
- Emergency / protective stop: no command moves the robot.
- Joystick mode: commands from the gateway are ignored (the real joystick wins).
- Unknown or reserved requests and other message major versions are ignored; stand is kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from humanoid_interfaces import MAJOR, Mode, PolicyRequest, StopLevel
from humanoid_interfaces import ros2

WALK = ros2.REQUEST[PolicyRequest.WALK]
STAND = ros2.REQUEST[PolicyRequest.STAND]


@dataclass
class Target:
    policy: int = STAND
    walk: tuple[float, float, float] = (0.0, 0.0, 0.0)
    stand: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass
class Arbiter:
    watchdog_timeout: float = 0.3
    mode: Mode = Mode.AUTONOMOUS
    stop_level: StopLevel = StopLevel.NONE
    target: Target = field(default_factory=Target)
    last_command_seq: int = 0
    watchdog_tripped: bool = False
    ignored: int = 0
    _walk_until: float = 0.0
    _pose_until: float = 0.0
    _last_heartbeat: float | None = None

    def on_heartbeat(self, now: float, msg: ros2.Heartbeat) -> None:
        if msg.major != MAJOR:
            return
        self._last_heartbeat = now

    def on_command(self, now: float, c: ros2.JoyCommand) -> bool:
        """Returns True when the command was accepted."""
        if c.major != MAJOR or self.stop_level != StopLevel.NONE or self.mode == Mode.JOYSTICK:
            self.ignored += 1
            return False
        if c.request not in (ros2.REQUEST_NONE, WALK, STAND) or c.valid_for <= 0.0:
            self.ignored += 1
            return False
        self.last_command_seq = c.seq
        self.watchdog_tripped = False
        policy = self.target.policy if c.request == ros2.REQUEST_NONE else c.request
        if policy == WALK:
            self.target = Target(WALK, (c.vx, c.vy, c.wz), (0.0, 0.0, 0.0, 0.0))
            self._walk_until = now + c.valid_for
        else:
            self.target = Target(STAND, (0.0, 0.0, 0.0), (c.dz, c.roll, c.pitch, c.yaw))
            self._pose_until = now + c.valid_for
        return True

    def set_stop(self, level: StopLevel) -> None:
        self.stop_level = level
        if level != StopLevel.NONE:
            self.target = Target(self.target.policy)  # zero values; the backend holds / damps

    def set_mode(self, mode: Mode) -> None:
        self.mode = mode
        if mode == Mode.JOYSTICK:
            self.target = Target(STAND)

    def tick(self, now: float) -> Target:
        hb = self._last_heartbeat
        if hb is not None and now - hb > self.watchdog_timeout and not self.watchdog_tripped:
            self.watchdog_tripped = True
            self.target = Target(STAND)
        if self.target.policy == WALK and now >= self._walk_until:
            self.target = Target(STAND)
        if self.target.policy == STAND and self.target.stand != (0.0, 0.0, 0.0, 0.0) and now >= self._pose_until:
            self.target = Target(STAND)
        return self.target
