#!/usr/bin/env bash
# walk_20 (12-21): the walk_10 recipe on the final ARTI-H1 model (USD b194382, 11.9995 kg, -45/90/-45 joint zero).
# walk_10 is still the best walk policy on the robot (11-24: 130 s, no fall, least torso shake). Everything added after
# it (real2sim DR v1/v2, yaw_drift, ang_vel_hf, impact x3, zero command 0.3, 40 s episodes) looked better in sim but
# never on the robot (walk_15 shook and stomped more). So: start from the walk_10 checkpoint (obs / actions are relative
# to the default pose, so it carries over to the new zero) and train with the walk_10 env settings, plus only:
#   - b_g,z frozen (the controller runs every walk policy with it frozen since 11-24)
#   - series compliance off (it was absent in walk_10)
#   - stand -> walk starts: reset_stand_pose_fraction 0.4 from the stage 7 bank (as walk_18 / walk_19)
# The walk_10 values below come from its params/env.yaml (logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch).
#
#   bash scripts/server_walk20.sh            # runs in tmux session "olaf_walk20"; tmux attach -t olaf_walk20
# Env: N (4096 envs), STEPS (480000), PY (python of the active env).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=${PY:-$(command -v python || true)}
[ -x "$PY" ] || { echo "no python found: source /opt/isaac/IsaacLab-main/.venv/bin/activate first"; exit 1; }
WALK10=logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
[ -f "$WALK10" ] || { echo "missing $WALK10 (git pull?)"; exit 1; }
tmux has-session -t olaf_walk20 2>/dev/null && { echo "tmux session olaf_walk20 already exists (tmux attach -t olaf_walk20)"; exit 1; }
mkdir -p logs/train
LOG=logs/train/walk_20_$(date +%m%d_%H%M).log

CMD="cd $ROOT && export OMNI_KIT_ACCEPT_EULA=yes && $PY scripts/skrl/train.py --task HumanoidSim-Olaf-Walk-v0 \
 physics=isaacsim_physx --num_envs ${N:-4096} agent.agent.experiment.directory=olaf_walk --checkpoint $WALK10 \
 env.curriculum_step_offset=2400000 env.w_leg_action_rate=15.0 env.w_leg_action_acc=3.0 env.w_impact=0.0025 \
 env.walk_zero_command_fraction=0.1 env.episode_length_s=20.0 env.w_yaw_drift=0.0 env.w_ang_vel_hf=0.0 \
 env.actuator_delay_ms.hip_yaw=4.0 env.actuator_delay_ms.hip_roll=4.0 env.actuator_delay_ms.hip_pitch=4.0 \
 env.actuator_delay_ms.knee=4.0 env.actuator_delay_ms.ankle_pitch=3.0 env.actuator_delay_ms.ankle_roll=3.0 \
 env.actuator_delay_extra_ms.hip_roll=25.0 env.actuator_delay_extra_ms.ankle_pitch=12.0 \
 'env.dr_start_kp=[1.05,1.2]' 'env.events.actuator_gains.params.stiffness_distribution_params=[0.85,1.3]' \
 'env.torso_torque_noise_std=[0.0,0.0,0.0]' 'env.est_z_offset_range=[0.0,0.0]' 'env.est_z_drift_range=[0.0,0.0]' \
 'env.joint_series_compliance_scale_range=[0.0,0.0]' env.ekf_freeze_gyro_bias_z=True \
 env.reset_stand_pose_fraction=0.4 env.switch_bank_file=olaf_stand_walk_bank_s7.npz \
 agent.trainer.timesteps=${STEPS:-480000} 2>&1 | tee $LOG; exec bash"

tmux new-session -d -s olaf_walk20 "$CMD"
echo "started walk_20 in tmux olaf_walk20, log $LOG"
echo "check after ~3 min: tail $LOG; ls -td logs/skrl/olaf_walk/*_ppo_torch | head -1"
