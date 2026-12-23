#!/usr/bin/env bash
# Final-model round (12-23): walk_22 + stand stage 9, one retraining of both policies on the final CAD body (12.236 kg,
# pelvis 6.574 kg) and the corrected joint limits (real_joint_limit_table was still at the -20/40/-20 zero for
# walk_17-20 and stand stage 7 / 8). Replaces server_walk21.sh, whose changes are included here.
#   walk   walk_22 from walk_10, walk_20 recipe (= walk_10 recipe) + estimator height error (real logs: est_z sinks
#          1-3 mm/s, -0.7 m after 4 min; walk_20 falls more in sim from -0.25 m) + command changes every 1-4 s
#          (was 2-6) and 30 % zero commands (was 10 %): 10 of 11 real walking falls came within 3 s of a change.
#          From walk_10, not walk_20: walk_10 is the best on the robot, never saw the wrong limits, and with the right
#          limits falls less in sim (256 envs, 15 s, no push / push: 9 / 32 vs 14 / 46)
#   banks  walk -> stand switch states of walk_22: touchdown and immediate (e-stop), merged 7:3
#   stand  stage 9 from stage 8, stage 8 recipe + the new bank + the same height error (est_z is not reset at a switch)
#   eval   walk_22 -> stage 9 switch falls, touchdown and immediate
#
#   bash scripts/server_final_round.sh [stages=walk,banks,stand,eval]    # runs in tmux session "olaf_final"
#   WALK_CKPT=<pt> bash scripts/server_final_round.sh banks,stand,eval   # resume with a given walk checkpoint
#   WALK_CKPT=<pt> STAND_CKPT=<pt> bash scripts/server_final_round.sh eval
# Env: WALK_N (4096) / STAND_N (8192) / BANK_N (4096) envs, WALK_STEPS / STAND_STEPS (480000), PY (python).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
STAGES=${1:-walk,banks,stand,eval}
PY=${PY:-$(command -v python || true)}
[ -x "$PY" ] || { echo "no python found: source /opt/isaac/IsaacLab-main/.venv/bin/activate first"; exit 1; }
WALK_FROM=logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt     # walk_10
STAND_FROM=logs/skrl/olaf_stand/2026-12-18_10-38-40_ppo_torch/checkpoints/agent_200000.pt   # stand stage 8
A=source/humanoid_sim/humanoid_sim
for f in "$WALK_FROM" "$STAND_FROM" $A/assets/reference/olaf_stand_walk_bank_s7.npz; do
  [ -f "$f" ] || { echo "missing $f (git pull?)"; exit 1; }
done
# never train on the old body, limits or IMU position again
grep -q 'mass value="6.57351"' $A/assets/models/arti_h1/arti_h1.urdf || { echo "not the final body (pelvis 6.57351 kg): git pull"; exit 1; }
grep -q '"knee": (-0.5000, 1.5258)' $A/tasks/direct/base/arti_h1_env_cfg.py || { echo "old joint limit table: git pull"; exit 1; }
# IMU chip centre (12-23 CAD check; 0.06559 was the board centre), cfg and URDF
grep -q 'ARTI_H1_IMU_OFFSET_FROM_TRUNK = (0.04688,' $A/tasks/direct/base/arti_h1_env_cfg.py && \
  grep -A1 'joint name="imu_frame"' $A/assets/models/arti_h1/arti_h1.urdf | grep -q 'xyz="0.04688 ' || \
  { echo "old IMU position: git pull (the IMU fix must be on arti-h1 first)"; exit 1; }
"$PY" -c "
import importlib.util, os, sys
s = importlib.util.find_spec('humanoid_sim')
if s is None or importlib.util.find_spec('isaaclab') is None: sys.exit('isaaclab / humanoid_sim not installed in this python')
here = os.path.realpath(os.path.dirname(s.origin))
if not here.startswith(os.path.realpath(os.getcwd())): sys.exit(f'humanoid_sim is imported from another checkout: {here}')
"
tmux has-session -t olaf_final 2>/dev/null && { echo "tmux session olaf_final already exists (tmux attach -t olaf_final)"; exit 1; }

mkdir -p logs/train logs/eval_switch
TAG=$(date +%m%d_%H%M)
RUN=logs/train/olaf_final_run.sh
cat > $RUN <<EOF
set -uo pipefail
cd "$ROOT"
export OMNI_KIT_ACCEPT_EULA=yes
PY="$PY"
STAGES=",$STAGES,"
WALK_CKPT="${WALK_CKPT:-}"
STAND_CKPT="${STAND_CKPT:-}"
REC="logs/train/olaf_final_$TAG.txt"   # commit and checkpoints of this round
echo "commit $(git rev-parse --short HEAD)" | tee -a \$REC
fail() { echo "[olaf_final] \$1 failed, stopping" | tee -a \$REC; exec bash; }
newest() { ls -td logs/skrl/\$1/*_ppo_torch 2>/dev/null | head -1; }
EST=("env.est_z_offset_range=[-0.8,0.01]" "env.est_z_drift_range=[-0.003,0.0005]")

if [[ \$STAGES == *,walk,* ]]; then
  echo "[olaf_final] walk_22"
  "\$PY" scripts/skrl/train.py --task HumanoidSim-Olaf-Walk-v0 physics=isaacsim_physx --num_envs ${WALK_N:-4096} \\
    agent.agent.experiment.directory=olaf_walk --checkpoint $WALK_FROM \\
    env.curriculum_step_offset=2400000 env.w_leg_action_rate=15.0 env.w_leg_action_acc=3.0 env.w_impact=0.0025 \\
    env.walk_zero_command_fraction=0.3 "env.command_resample_time_s=[1.0,4.0]" \\
    env.episode_length_s=20.0 env.w_yaw_drift=0.0 env.w_ang_vel_hf=0.0 \\
    env.actuator_delay_ms.hip_yaw=4.0 env.actuator_delay_ms.hip_roll=4.0 env.actuator_delay_ms.hip_pitch=4.0 \\
    env.actuator_delay_ms.knee=4.0 env.actuator_delay_ms.ankle_pitch=3.0 env.actuator_delay_ms.ankle_roll=3.0 \\
    env.actuator_delay_extra_ms.hip_roll=25.0 env.actuator_delay_extra_ms.ankle_pitch=12.0 \\
    "env.dr_start_kp=[1.05,1.2]" "env.events.actuator_gains.params.stiffness_distribution_params=[0.85,1.3]" \\
    "env.torso_torque_noise_std=[0.0,0.0,0.0]" "\${EST[@]}" \\
    "env.joint_series_compliance_scale_range=[0.0,0.0]" env.ekf_freeze_gyro_bias_z=True \\
    env.reset_stand_pose_fraction=0.4 env.switch_bank_file=olaf_stand_walk_bank_s7.npz \\
    agent.trainer.timesteps=${WALK_STEPS:-480000} 2>&1 | tee logs/train/walk_22_$TAG.log
  [ \${PIPESTATUS[0]} -eq 0 ] || fail walk
  WALK_CKPT=\$(newest olaf_walk)/checkpoints/agent_${WALK_STEPS:-480000}.pt
  [ -f "\$WALK_CKPT" ] || fail "walk (no \$WALK_CKPT)"
  echo "walk_22 \$WALK_CKPT" | tee -a \$REC
fi

if [[ \$STAGES == *,banks,* ]]; then
  [ -f "\$WALK_CKPT" ] || fail "banks (set WALK_CKPT)"
  for mode in touchdown immediate; do
    NO_COMPLIANCE=1 "\$PY" scripts/eval_switch.py --walk_ckpt "\$WALK_CKPT" --stand_ckpt - --num_envs ${BANK_N:-4096} \\
      --switch \$mode --bank olaf_switch_bank_walk22_\$mode.npz --out logs/eval_switch/bank_walk22_\$mode --headless \\
      2>&1 | tee logs/train/bank_walk22_\${mode}_$TAG.log
    [ \${PIPESTATUS[0]} -eq 0 ] || fail "bank \$mode"
  done
  "\$PY" scripts/merge_switch_banks.py --out olaf_switch_bank_walk22_mix.npz \\
    olaf_switch_bank_walk22_touchdown.npz:0.7 olaf_switch_bank_walk22_immediate.npz:0.3 || fail "bank merge"
fi

if [[ \$STAGES == *,stand,* ]]; then
  [ -f $A/assets/reference/olaf_switch_bank_walk22_mix.npz ] || fail "stand (no walk_22 bank)"
  echo "[olaf_final] stand stage 9"
  "\$PY" scripts/skrl/train.py --task HumanoidSim-Olaf-Stand-v0 physics=isaacsim_physx --num_envs ${STAND_N:-8192} \\
    agent.agent.experiment.directory=olaf_stand --checkpoint $STAND_FROM env.curriculum_step_offset=1200000 \\
    env.w_leg_action_rate=15.0 env.w_leg_action_acc=3.0 env.action_lowpass_hz=20.0 "\${EST[@]}" \\
    env.ekf_freeze_gyro_bias_z=True "env.joint_series_compliance_scale_range=[0.0,0.0]" \\
    env.switch_bank_file=olaf_switch_bank_walk22_mix.npz env.reset_walk_pose_fraction=0.6 \\
    agent.trainer.timesteps=${STAND_STEPS:-480000} 2>&1 | tee logs/train/stand_s9_$TAG.log
  [ \${PIPESTATUS[0]} -eq 0 ] || fail stand
  STAND_CKPT=\$(newest olaf_stand)/checkpoints/agent_${STAND_STEPS:-480000}.pt
  [ -f "\$STAND_CKPT" ] || fail "stand (no \$STAND_CKPT)"
  echo "stand_s9 \$STAND_CKPT" | tee -a \$REC
fi

if [[ \$STAGES == *,eval,* ]]; then
  [ -f "\$WALK_CKPT" ] && [ -f "\$STAND_CKPT" ] || fail "eval (set WALK_CKPT and STAND_CKPT)"
  for mode in touchdown immediate; do
    NO_COMPLIANCE=1 "\$PY" scripts/eval_switch.py --walk_ckpt "\$WALK_CKPT" --stand_ckpt "\$STAND_CKPT" \\
      --switch \$mode --out logs/eval_switch/r22_\$mode --headless 2>&1 | tee logs/train/eval_switch_r22_\${mode}_$TAG.log
    [ \${PIPESTATUS[0]} -eq 0 ] || fail "eval \$mode"
  done
fi
echo "[olaf_final] done: \$REC" | tee -a \$REC
exec bash
EOF
tmux new-session -d -s olaf_final "bash $RUN"
echo "started stages $STAGES with $PY at commit $(git rev-parse --short HEAD)"
echo "  tmux attach -t olaf_final      (detach: Ctrl-b d)"
