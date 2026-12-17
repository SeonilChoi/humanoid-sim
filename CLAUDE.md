# humanoid-sim

- `main` holds only shared, robot-agnostic code. Robot-specific work (models, tasks, policies, logs, paper data) goes on the generation branch (`arti-h1`, `arti-h2`, `arti-h3`).
- Shared changes go to `main` first and are merged into the generation branches.
- Follow humanoid-ws `docs/claude.md` for safety, naming and git rules.
