"""Robot backends: what moves when the arbiter asks for a policy and command."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .arbiter import STAND, WALK, Target


@dataclass
class BackendState:
    policy: int = STAND
    switching: bool = False
    fallen: bool = False
    pose_settled: bool = True
    meas: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)


class Backend(Protocol):
    def step(self, target: Target, dt: float, frozen: bool) -> BackendState: ...


class KinematicBackend:
    """No physics: switch delay, first-order velocity tracking, rate-limited stand pose. For tests."""

    def __init__(self, switch_time: float = 0.4, tau: float = 0.2, pose_rate: float = 0.5, pose_tol: float = 1e-3):
        self.switch_time, self.tau, self.pose_rate, self.pose_tol = switch_time, tau, pose_rate, pose_tol
        self.s = BackendState()
        self._switch_left = 0.0
        self._pose = [0.0, 0.0, 0.0, 0.0]

    def step(self, target: Target, dt: float, frozen: bool) -> BackendState:
        s = self.s
        if frozen:  # stop: nothing moves
            s.meas = (0.0, 0.0, 0.0)
            s.cmd = (0.0, 0.0, 0.0)
            return s
        if target.policy != s.policy:
            if not s.switching:
                s.switching, self._switch_left = True, self.switch_time
            self._switch_left -= dt
            if self._switch_left <= 0.0:
                s.policy, s.switching = target.policy, False
        else:
            s.switching = False
        cmd = target.walk if (s.policy == WALK and not s.switching) else (0.0, 0.0, 0.0)
        a = min(1.0, dt / self.tau)
        s.meas = tuple(m + a * (c - m) for m, c in zip(s.meas, cmd))
        s.cmd = cmd
        goal = target.stand if s.policy == STAND else (0.0, 0.0, 0.0, 0.0)
        step = self.pose_rate * dt
        self._pose = [p + max(-step, min(step, g - p)) for p, g in zip(self._pose, goal)]
        s.pose_settled = s.policy == STAND and not s.switching and all(
            abs(g - p) <= self.pose_tol for p, g in zip(self._pose, goal))
        return s
