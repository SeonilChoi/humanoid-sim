#!/usr/bin/env bash
# paper_data v5 training (2026-12-02): P_rigid vs P_comp, the walk_10 recipe with only the joint model changed.
#
#   bash paper_data/v5/scripts/train_v5.sh <rigid|comp> <seed> [num_envs=4096]
#     TMUX_SESSION=<name>  run inside a detached tmux session (server); otherwise in the foreground
#     PY=/path/to/python   interpreter (default: python of the active env); needs Isaac Lab + this repo (pip install -e source/humanoid_sim)
#
# walk_10 recipe (logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/params): fine-tune from walk_09 agent_1944000.pt,
# curriculum offset 2.4M (final DR from the start), rate 15 / acc 3, zero command 0.1, 20 s episodes, 4096 envs, 480k steps,
# agent cfg unchanged. Current humanoid_sim DR for both (actuator delays, kp DR, torso torque noise (1.5, 2, 1) Nm
# x U(0.5, 1.75), est_z DR, b_g,z frozen); rewards added after walk_10 are off (w_yaw_drift 0, w_ang_vel_hf 0 = defaults,
# passed explicitly).
# Joint model (the only difference): identified compliance hip_roll 0.0130, ankle_pitch 0.0134, knee 0.0079,
# ankle_roll 0.0057, hip_pitch 0 rad/Nm, an independent scale per joint and episode:
#   comp : U(0.6, 1.4)        rigid: scale (0, 0) -> c = 0 (same RNG draws as comp)
set -euo pipefail
POL=$1; SEED=$2; N=${3:-4096}
case $POL in rigid) SC="[0.0,0.0]";; comp) SC="[0.6,1.4]";; *) echo "policy must be rigid or comp"; exit 1;; esac
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
PY=${PY:-$(command -v python || true)}
CKPT=logs/skrl/olaf_walk/2026-11-18_09-03-50_ppo_torch/checkpoints/agent_1944000.pt
[ -x "$PY" ] || { echo "no python: activate the Isaac Lab env or set PY=..."; exit 1; }
[ -f "$CKPT" ] || { echo "missing $CKPT (git pull?)"; exit 1; }
echo "c0af65289ebc9089de5a12ed712de6ee  $CKPT" | md5sum -c --quiet || { echo "walk_09 checkpoint md5 mismatch"; exit 1; }
grep -q joint_series_compliance_per_joint_scale source/humanoid_sim/humanoid_sim/tasks/direct/olaf/olaf_env_cfg.py \
  || { echo "this checkout lacks joint_series_compliance_per_joint_scale (git pull)"; exit 1; }
"$PY" -c "import humanoid_sim, os, sys; h=os.path.realpath(os.path.dirname(humanoid_sim.__file__)); print('humanoid_sim from', h); sys.exit(0 if h.startswith(os.path.realpath('$ROOT')) else 1)" \
  || { echo "humanoid_sim is not imported from $ROOT: $PY -m pip install -e source/humanoid_sim"; exit 1; }
NAME=v5_${POL}_s${SEED}
mkdir -p logs/train; LOG=logs/train/${NAME}_$(date +%m%d_%H%M).log
CMD=("$PY" scripts/skrl/train.py --task HumanoidSim-Olaf-Walk-v0 physics=isaacsim_physx --num_envs "$N" --seed "$SEED"
  --checkpoint "$CKPT" agent.agent.experiment.directory=olaf_walk_v5 agent.agent.experiment.experiment_name="$NAME"
  agent.trainer.timesteps=480000
  env.curriculum_step_offset=2400000 env.w_leg_action_rate=15.0 env.w_leg_action_acc=3.0
  env.walk_zero_command_fraction=0.1 env.episode_length_s=20.0 env.w_yaw_drift=0.0 env.w_ang_vel_hf=0.0
  env.ekf_freeze_gyro_bias_z=True
  env.joint_series_compliance.hip_roll=0.0130 env.joint_series_compliance.ankle_pitch=0.0134
  env.joint_series_compliance.knee=0.0079 env.joint_series_compliance.ankle_roll=0.0057 env.joint_series_compliance.hip_pitch=0.0
  env.joint_series_compliance_per_joint_scale=True "env.joint_series_compliance_scale_range=$SC")
export OMNI_KIT_ACCEPT_EULA=yes
if [ -n "${TMUX_SESSION:-}" ]; then
  printf -v Q '%q ' "${CMD[@]}"
  tmux new-session -d -s "$TMUX_SESSION" "cd '$ROOT'; export OMNI_KIT_ACCEPT_EULA=yes; $Q 2>&1 | tee $LOG; echo \"[$NAME] exit \${PIPESTATUS[0]}\"; exec bash"
  echo "started $NAME in tmux $TMUX_SESSION, log $LOG"
else
  "${CMD[@]}" 2>&1 | tee "$LOG"
  ls logs/skrl/olaf_walk_v5/*_${NAME}/checkpoints/agent_480000.pt > /dev/null 2>&1 || { echo "[$NAME] no agent_480000.pt: failed (see $LOG)"; exit 1; }
fi
