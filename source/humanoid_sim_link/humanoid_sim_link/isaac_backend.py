"""Isaac Lab backend: the walk and stand policies on the simulated robot (HumanoidSim-Olaf-Live-v0).

The policy switch follows the controller (humanoid_controller ArtiH1::observation, olaf_switch_reset):
- stand -> walk at once, walking clock at walk_start_phase;
- walk -> stand on request: the walk policy steps in place (g = 0) and the switch happens at the next touchdown in the
  estimator contact (both soles down now, not in the previous step), at most stand_switch_timeout later.
Policies, low-pass and stand follow rate come from the robot config the controller reads (robot_olaf.yaml), so the sim
runs what the robot runs. A stop (frozen) requests stand with zero input: no command moves the robot.

Isaac Sim must be started on the main thread before this module's Backend is built (see main.py).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .arbiter import STAND, WALK, Target
from .backend import BackendState


@dataclass
class RobotPolicyConfig:
    walk_onnx: str
    stand_onnx: str
    walk_lowpass_hz: float
    stand_lowpass_hz: float
    stand_switch_timeout: float
    stand_command_rate: tuple[float, float, float, float]

    @classmethod
    def from_robot_yaml(cls, path: str, walk_onnx: str | None = None, stand_onnx: str | None = None) -> "RobotPolicyConfig":
        import yaml

        with open(path, encoding="utf-8") as f:
            y = yaml.safe_load(f)
        o = y["olaf"]
        here = os.path.dirname(os.path.abspath(path))

        def onnx(p):  # the yaml paths are relative to the controller's build directory; the files sit next to the yaml
            return p if os.path.isabs(p) and os.path.exists(p) else os.path.join(here, os.path.basename(p))

        return cls(
            walk_onnx=onnx(walk_onnx or y["model_file"]),
            stand_onnx=onnx(stand_onnx or o["stand_model_file"]),
            walk_lowpass_hz=float(o.get("action_lowpass_hz", 37.5)),
            stand_lowpass_hz=float(o.get("stand_action_lowpass_hz", o.get("action_lowpass_hz", 37.5))),
            stand_switch_timeout=float(o.get("stand_switch_timeout", 1.0)),
            stand_command_rate=tuple(float(v) for v in o["stand_command_rate"]),
        )


class IsaacBackend:
    def __init__(self, robot: RobotPolicyConfig, seed: int = 0, respawn_s: float = 3.0, pose_tol: float = 1e-3,
                 device: Optional[str] = None, visualizer: Optional[list] = None):
        import gymnasium as gym
        import onnxruntime as ort
        import torch

        import humanoid_sim.tasks  # noqa: F401  (registers the tasks)
        from isaaclab_tasks.utils import resolve_task_config

        self.torch = torch
        self.robot, self.respawn_s, self.pose_tol = robot, respawn_s, pose_tol
        cfg = resolve_task_config("HumanoidSim-Olaf-Live-v0", None, overrides=["physics=isaacsim_physx"])[0]
        cfg.seed = seed
        if device:  # one robot: CPU physics can beat the GPU pipeline's per-step overhead
            cfg.sim.device = device
        names = [n for n in (visualizer or []) if n not in ("kit", "none")]  # kit is started by AppLauncher itself
        if names:
            from isaaclab.visualizers.visualizer_cfg import VisualizerCfg
            from isaaclab_visualizers.newton import NewtonGLBackendCfg
            from isaaclab_visualizers.rerun import RerunBackendCfg
            from isaaclab_visualizers.viser import ViserBackendCfg

            kinds = {"newton_gl": NewtonGLBackendCfg, "newton": NewtonGLBackendCfg, "rerun": RerunBackendCfg,
                     "viser": ViserBackendCfg}
            cfg.sim.visualizer_cfgs = [VisualizerCfg(backend=kinds[n]()) for n in names]
            cfg.sim.default_visualizer_cfg = None
        self.env = gym.make("HumanoidSim-Olaf-Live-v0", cfg=cfg)
        self.u = self.env.unwrapped
        self.pi = {WALK: ort.InferenceSession(robot.walk_onnx), STAND: ort.InferenceSession(robot.stand_onnx)}
        self.s = BackendState()
        self._stand_request = False
        self._request_t = 0.0
        self._fallen_t = 0.0
        self._both_prev = True
        self._want, self._want_walk = STAND, (0.0, 0.0, 0.0)
        self._respawn()

    # --- helpers ------------------------------------------------------------------

    def _lowpass(self, policy: int) -> float:
        return self.robot.walk_lowpass_hz if policy == WALK else self.robot.stand_lowpass_hz

    def _respawn(self) -> None:
        u = self.u
        u.live_hook = None
        u.live_set_mode(False, self._lowpass(STAND))
        self.obs, _ = self.env.reset()
        u.live_fallen[:] = False
        u.stand_rate = self.torch.tensor(self.robot.stand_command_rate, device=u.device)
        self.s = BackendState()
        self._stand_request = False
        self._both_prev = self._both_down()
        u.live_hook = self._decide

    def _switch(self, policy: int) -> None:
        self.u.live_set_mode(policy == WALK, self._lowpass(policy))
        self.s.policy = policy
        self._stand_request = False
        if policy == WALK:
            self.u.g[:] = self._walk_g(self._want_walk)
            self.u.commands[:] = self.u.g

    def _decide(self) -> None:
        """Called by the env after its estimate in each control step, where the controller decides a switch."""
        s, dt = self.s, self.u.step_dt
        if bool(self.u.live_fallen[0]):
            return
        both = self._both_down()
        if s.policy == STAND and self._want == WALK:
            self._switch(WALK)
        elif s.policy == WALK and self._want == STAND and not self._stand_request:
            self._stand_request, self._request_t = True, 0.0
        elif s.policy == WALK and self._stand_request:
            self._request_t += dt
            if (both and not self._both_prev) or self._request_t >= self.robot.stand_switch_timeout:
                self._switch(STAND)
        self._both_prev = both

    def _both_down(self) -> bool:
        z = self.u.est_feet[0, :, 2]
        return bool(((z - z.min()) < self.u.cfg.est_contact_tolerance).all())

    def _walk_g(self, v: tuple[float, float, float]):
        u, t = self.u, self.torch
        g = t.tensor([v], device=u.device, dtype=t.float32)
        g = t.minimum(t.maximum(g, u.walk_lo), u.walk_hi)
        idx, w = u._walk_blend(g)
        return (w[..., None] * u.walk_keys[idx]).sum(1)

    def _measured(self) -> tuple[float, float, float]:
        from humanoid_sim.tasks.direct.olaf.olaf_env import _yaw_of

        d = self.u.robot.data
        v = d.root_link_lin_vel_w.torch[0]
        yaw = float(_yaw_of(d.root_quat_w.torch[:1])[0])
        c, s = np.cos(yaw), np.sin(yaw)
        vx, vy = float(v[0]), float(v[1])
        return (c * vx + s * vy, -s * vx + c * vy, float(d.root_ang_vel_w.torch[0, 2]))

    # --- Backend ------------------------------------------------------------------

    def step(self, target: Target, dt: float, frozen: bool) -> BackendState:
        u, s, t = self.u, self.s, self.torch
        if s.fallen:
            self._fallen_t += dt
            if self._fallen_t >= self.respawn_s:
                self._respawn()
            return self.s
        self._want = STAND if frozen else target.policy
        self._want_walk = (0.0, 0.0, 0.0) if frozen else target.walk
        if s.policy == WALK:
            u.g[:] = self._walk_g((0.0, 0.0, 0.0) if self._stand_request else self._want_walk)
            u.commands[:] = u.g
        else:
            pose = (0.0, 0.0, 0.0, 0.0) if frozen else target.stand
            u.g_target[:] = t.tensor([pose], device=u.device, dtype=t.float32).clamp(u.stand_lo, u.stand_hi)
        policy = s.policy  # the observation was built for this policy
        a = self.pi[policy].run(["actions"], {"obs": self.obs["policy"].cpu().numpy().astype(np.float32)})[0]
        with t.no_grad():
            self.obs, _, _, _, _ = self.env.step(t.as_tensor(a, device=u.device))  # may switch (_decide)
        if bool(u.live_fallen[0]):
            s.fallen, self._fallen_t = True, 0.0
            s.switching, s.pose_settled = False, False
            return s
        s.cmd = tuple(float(x) for x in u.g[0]) if s.policy == WALK else (0.0, 0.0, 0.0)
        s.switching = self._stand_request
        s.pose_settled = s.policy == STAND and bool((u.g - u.g_target).abs().max() < self.pose_tol)
        s.meas = self._measured()
        return s
