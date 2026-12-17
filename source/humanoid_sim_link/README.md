# humanoid_sim_link

The simulated robot behind the I3 interface (humanoid-ws/docs/interfaces.md I3), over Zenoh. It takes the
controller's place: joystick-format commands in, the controller's command rules applied (validity, watchdog,
stop and joystick precedence), status out. No Isaac Lab import, so it runs and tests anywhere.

- `arbiter.py`: command rules
- `backend.py`: what moves. `KinematicBackend` (no physics) for gateway tests; an Isaac Lab backend with the walk
  and stand policies plugs into the same interface
- `server.py`: Zenoh I/O (peer mode, explicit endpoints, no multicast scouting)

```
uv venv && uv pip install -e ../../../humanoid-interfaces -e .[test] && uv run pytest
humanoid-sim-robot --backend kinematic --listen tcp/127.0.0.1:7447
```

Isaac Lab backend (`isaac_backend.py`, task `HumanoidSim-Olaf-Live-v0`): the walk and stand policies in one env,
switched at runtime as the controller switches them (stand -> walk at once from walk_start_phase; walk -> stand at
the next estimator touchdown, at most stand_switch_timeout later). Policies, low-pass and stand follow rate are read
from the controller's robot config (read only). A fall is reported, then the robot respawns standing after 3 s.
Install into the Isaac Lab venv and run on the main thread:

```
uv pip install --python <isaac venv python> -e ../../../humanoid-interfaces -e .
humanoid-sim-robot --backend isaac --device cpu [--walk_onnx <onnx>] [--stand_onnx <onnx>]
```

Headless is the default (Isaac Lab 3.x has no `--headless`). Use `--device cpu` for the one robot: on an RTX 5070 Ti
the GPU pipeline gave 7 control steps/s, CPU physics about 50 (49.6 status messages/s over 60 s with the gateway
driving it), i.e. real time. The Live task sets `live_lean`: it skips what only training reads (reward terms, impact
sum, critic state) and writes the pelvis torques as one world-frame wrench; the actor observation is unchanged.
