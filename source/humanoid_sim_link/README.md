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
