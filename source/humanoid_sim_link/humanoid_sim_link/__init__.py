"""Simulated robot behind the I3 interface (humanoid-ws/docs/interfaces.md I3).

The simulator takes the controller's place: it receives joystick-format commands over Zenoh, applies the
controller's command rules (validity, watchdog, stop and joystick precedence) and reports status.
Pure Python: no Isaac Lab import here, so it is testable anywhere. The physics comes from a backend.
"""
