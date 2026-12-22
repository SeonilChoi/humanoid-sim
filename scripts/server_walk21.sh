#!/usr/bin/env bash
# walk_21 (12-22): walk_20 fine-tuned for two problems found in the real logs. Everything else is the walk_20 recipe.
#   1. Estimator height drift: est_z sinks 1-3 mm/s while walking and is never reset (12-01: -0.7 m after 4 min); it goes
#      straight into obs_2. walk_20 trained without it and in sim (16 s, commands changing every 4 s, no push) falls
#      47/128 at -0.25 m vs 11/128 at 0 (walk_19 4/128 vs 7/128). est_z offset 0 -> (-0.8, 0.01) m, drift 0 -> (-0.003, 0.0005) m/s.
#   2. Command changes: 10 of the 11 real walking falls since 11-21 came within 3 s of a command change (about 36 % of the
#      walking time). Sim does not show this concentration, so only the robot can confirm the gain. Resample time
#      2-6 -> 1-4 s, zero command 0.1 -> 0.3.
#
#   bash scripts/server_walk21.sh            # runs in tmux session "olaf_walk21"; tmux attach -t olaf_walk21
# Env: N (4096 envs), STEPS (480000), PY (python of the active env).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=${PY:-$(command -v python || true)}
[ -x "$PY" ] || { echo "no python found: source /opt/isaac/IsaacLab-main/.venv/bin/activate first"; exit 1; }
WALK20=logs/skrl/olaf_walk/2026-12-21_01-21-08_ppo_torch/checkpoints/agent_480000.pt
[ -f "$WALK20" ] || { echo "missing $WALK20 (git pull?)"; exit 1; }
tmux has-session -t olaf_walk21 2>/dev/null && { echo "tmux session olaf_walk21 already exists (tmux attach -t olaf_walk21)"; exit 1; }
mkdir -p logs/train
LOG=logs/train/walk_21_$(date +%m%d_%H%M).log

CMD="cd $ROOT && export OMNI_KIT_ACCEPT_EULA=yes && $PY scripts/skrl/train.py --task HumanoidSim-Olaf-Walk-v0 \
 physics=isaacsim_physx --num_envs ${N:-4096} agent.agent.experiment.directory=olaf_walk --checkpoint $WALK20 \
 env.curriculum_step_offset=2400000 env.w_leg_action_rate=15.0 env.w_leg_action_acc=3.0 env.w_impact=0.0025 \
 env.walk_zero_command_fraction=0.3 'env.command_resample_time_s=[1.0,4.0]' env.episode_length_s=20.0 env.w_yaw_drift=0.0 env.w_ang_vel_hf=0.0 \
 env.actuator_delay_ms.hip_yaw=4.0 env.actuator_delay_ms.hip_roll=4.0 env.actuator_delay_ms.hip_pitch=4.0 \
 env.actuator_delay_ms.knee=4.0 env.actuator_delay_ms.ankle_pitch=3.0 env.actuator_delay_ms.ankle_roll=3.0 \
 env.actuator_delay_extra_ms.hip_roll=25.0 env.actuator_delay_extra_ms.ankle_pitch=12.0 \
 'env.dr_start_kp=[1.05,1.2]' 'env.events.actuator_gains.params.stiffness_distribution_params=[0.85,1.3]' \
 'env.torso_torque_noise_std=[0.0,0.0,0.0]' 'env.est_z_offset_range=[-0.8,0.01]' 'env.est_z_drift_range=[-0.003,0.0005]' \
 'env.joint_series_compliance_scale_range=[0.0,0.0]' env.ekf_freeze_gyro_bias_z=True \
 env.reset_stand_pose_fraction=0.4 env.switch_bank_file=olaf_stand_walk_bank_s7.npz \
 agent.trainer.timesteps=${STEPS:-480000} 2>&1 | tee $LOG; exec bash"

tmux new-session -d -s olaf_walk21 "$CMD"
echo "started walk_21 in tmux olaf_walk21, log $LOG"
echo "check after ~3 min: tail $LOG; ls -td logs/skrl/olaf_walk/*_ppo_torch | head -1"
