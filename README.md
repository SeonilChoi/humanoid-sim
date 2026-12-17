# humanoid-sim

Policy training (Isaac Lab) and the simulated robot for testing humanoid-llm-gateway.

`main` keeps only shared code:

- `source/humanoid_sim`: package skeleton, task utilities, PlaCo motion generator core.
- `source/humanoid_sim_link`: the simulated robot behind the I3 interface (arbiter, backend interface, Zenoh server). No Isaac Lab import.

Robot models, tasks, policies, training scripts, logs and paper data are on the generation branches
`arti-h1`, `arti-h2`, `arti-h3`. Check out the branch for your robot. The plan for each generation is in
humanoid-ws `docs/roadmap.md`.
