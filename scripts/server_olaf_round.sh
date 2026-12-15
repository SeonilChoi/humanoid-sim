#!/usr/bin/env bash
# Server round walk_17 / stand stage 7 (12-15): retrain both policies on the 12-15 model (-45/90/-45 joint zero, pelvis
# +1 kg, new frames). On that model the old policies fall more in sim (logs/eval/1215, no push, 256 envs): stage 6
# 18 -> 56, walk_16 180 -> 196.
#
# Switch training (architecture doc ch. 2, "prepare the switches in training"), one policy after the other:
#   walk   walk_17 from walk_16 agent_240000, walk_16 recipe; stand -> walk starts from the default stand pose
#          (reset_stand_pose_fraction 0.4: the switch happens only at neutral stand = stand policy + zero command)
#   banks  walk -> stand switch states of walk_17: normal (touchdown) and e-stop (immediate), merged 7:3
#   stand  stage 7 from stage 6 agent_480000, stage 6 recipe + the merged bank (reset_walk_pose_fraction 0.6)
#   eval   walk_17 -> stage 7 switch falls: touchdown and immediate (e-stop path, criteria stage 4)
# Not here yet: stand -> walk start states made by the stage 7 stand policy (incl. ~20 % non-zero stand commands) for
# a short walk fine-tune; do it after the stand policy is checked.
#
#   bash scripts/server_olaf_round.sh [stages=walk,banks,stand,eval]     # runs in tmux session "olaf_round"
#   WALK_CKPT=<pt> bash scripts/server_olaf_round.sh banks,stand,eval    # resume with a given walk checkpoint
#   STAND_CKPT=<pt> WALK_CKPT=<pt> bash scripts/server_olaf_round.sh eval
# Env: WALK_N (4096) / STAND_N (8192) envs, WALK_STEPS / STAND_STEPS (480000), PY (python of the active env).
#
# Python: the interpreter active in the calling shell, or PY=/path/to/python, with Isaac Lab and this repo installed
# (pip install -e source/humanoid_sim). The tmux session stays open after the run ends or fails (tmux attach -t olaf_round).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGES=${1:-walk,banks,stand,eval}
PY=${PY:-$(command -v python || true)}
WALK_FROM=logs/skrl/olaf_walk/2026-11-27_08-50-54_ppo_torch/checkpoints/agent_240000.pt
STAND_FROM=logs/skrl/olaf_stand/server_stage6/checkpoints/agent_480000.pt
cd "$ROOT"

[ -x "$PY" ] || { echo "no python found: activate the Isaac Lab env (conda / venv) or set PY=..."; exit 1; }
for f in "$WALK_FROM" "$STAND_FROM" source/humanoid_sim/humanoid_sim/assets/reference/olaf_kb_reference.npz; do
  [ -f "$f" ] || { echo "missing $f (git pull?)"; exit 1; }
done
"$PY" - <<'EOF' || { echo "-> install this repo into that env: $PY -m pip install -e source/humanoid_sim"; exit 1; }
import importlib.util, sys
missing = [m for m in ("isaaclab", "humanoid_sim") if importlib.util.find_spec(m) is None]
if missing:
    print(f"{sys.executable}: cannot import {missing}"); sys.exit(1)
import humanoid_sim, os
here = os.path.realpath(os.path.dirname(humanoid_sim.__file__))
print("humanoid_sim from", here)
if not here.startswith(os.path.realpath(os.getcwd())):
    print("WARNING: humanoid_sim is imported from another checkout, not this repo")
EOF
tmux has-session -t olaf_round 2>/dev/null && { echo "tmux session olaf_round already exists (tmux attach -t olaf_round)"; exit 1; }

mkdir -p logs/train logs/eval_switch
TAG=$(date +%m%d_%H%M)
RUN=logs/train/olaf_round_run.sh
cat > $RUN <<EOF
set -uo pipefail
cd "$ROOT"
export OMNI_KIT_ACCEPT_EULA=yes
PY="$PY"
STAGES=",$STAGES,"
WALK_CKPT="${WALK_CKPT:-}"
STAND_CKPT="${STAND_CKPT:-}"
REC="logs/train/olaf_round_$TAG.txt"   # checkpoints of this round
fail() { echo "[olaf_round] \$1 failed, stopping"; exec bash; }
newest() { ls -td logs/skrl/\$1/*_ppo_torch 2>/dev/null | head -1; }

if [[ \$STAGES == *,walk,* ]]; then
  echo "[olaf_round] walk_17 (log logs/train/walk_17_$TAG.log)"
  "\$PY" scripts/skrl/train.py --task HumanoidSim-Olaf-Walk-v0 physics=isaacsim_physx --num_envs ${WALK_N:-4096} \\
    agent.agent.experiment.directory=olaf_walk --checkpoint $WALK_FROM \\
    env.curriculum_step_offset=2880000 env.w_leg_action_rate=15.0 env.w_leg_action_acc=3.0 \\
    env.walk_zero_command_fraction=0.3 env.w_yaw_drift=50.0 env.episode_length_s=40.0 \\
    env.ekf_freeze_gyro_bias_z=True "env.joint_series_compliance_scale_range=[0.0,0.0]" \\
    env.w_ang_vel_hf=3.0 env.w_impact=0.0075 env.reset_stand_pose_fraction=0.4 \\
    agent.trainer.timesteps=${WALK_STEPS:-480000} 2>&1 | tee logs/train/walk_17_$TAG.log
  [ \${PIPESTATUS[0]} -eq 0 ] || fail walk
  WALK_CKPT=\$(newest olaf_walk)/checkpoints/agent_${WALK_STEPS:-480000}.pt
  [ -f "\$WALK_CKPT" ] || fail "walk (no \$WALK_CKPT)"
  echo "walk_17 \$WALK_CKPT" | tee -a \$REC
fi

if [[ \$STAGES == *,banks,* ]]; then
  [ -f "\$WALK_CKPT" ] || fail "banks (set WALK_CKPT)"
  for mode in touchdown immediate; do
    echo "[olaf_round] switch bank \$mode from \$WALK_CKPT"
    NO_COMPLIANCE=1 "\$PY" scripts/eval_switch.py --walk_ckpt "\$WALK_CKPT" --stand_ckpt - --num_envs 4096 \\
      --switch \$mode --bank olaf_switch_bank_walk17_\$mode.npz --out logs/eval_switch/bank_walk17_\$mode --headless \\
      2>&1 | tee logs/train/bank_walk17_\${mode}_$TAG.log
    [ \${PIPESTATUS[0]} -eq 0 ] || fail "bank \$mode"
  done
  "\$PY" scripts/merge_switch_banks.py --out olaf_switch_bank_walk17_mix.npz \\
    olaf_switch_bank_walk17_touchdown.npz:0.7 olaf_switch_bank_walk17_immediate.npz:0.3 || fail "bank merge"
  echo "bank olaf_switch_bank_walk17_mix.npz (touchdown 0.7 + immediate 0.3)" | tee -a \$REC
fi

if [[ \$STAGES == *,stand,* ]]; then
  echo "[olaf_round] stand stage 7 (log logs/train/stand_s7_$TAG.log)"
  "\$PY" scripts/skrl/train.py --task HumanoidSim-Olaf-Stand-v0 physics=isaacsim_physx --num_envs ${STAND_N:-8192} \\
    agent.agent.experiment.directory=olaf_stand --checkpoint $STAND_FROM env.curriculum_step_offset=1200000 \\
    env.w_leg_action_rate=15.0 env.w_leg_action_acc=3.0 env.action_lowpass_hz=20.0 \\
    env.ekf_freeze_gyro_bias_z=True "env.joint_series_compliance_scale_range=[0.0,0.0]" \\
    env.switch_bank_file=olaf_switch_bank_walk17_mix.npz env.reset_walk_pose_fraction=0.6 \\
    agent.trainer.timesteps=${STAND_STEPS:-480000} 2>&1 | tee logs/train/stand_s7_$TAG.log
  [ \${PIPESTATUS[0]} -eq 0 ] || fail stand
  STAND_CKPT=\$(newest olaf_stand)/checkpoints/agent_${STAND_STEPS:-480000}.pt
  [ -f "\$STAND_CKPT" ] || fail "stand (no \$STAND_CKPT)"
  echo "stand_s7 \$STAND_CKPT" | tee -a \$REC
fi

if [[ \$STAGES == *,eval,* ]]; then
  [ -f "\$WALK_CKPT" ] && [ -f "\$STAND_CKPT" ] || fail "eval (set WALK_CKPT and STAND_CKPT)"
  for mode in touchdown immediate; do
    echo "[olaf_round] eval switch \$mode"
    NO_COMPLIANCE=1 "\$PY" scripts/eval_switch.py --walk_ckpt "\$WALK_CKPT" --stand_ckpt "\$STAND_CKPT" \\
      --switch \$mode --out logs/eval_switch/r17_\$mode --headless 2>&1 | tee logs/train/eval_switch_r17_\${mode}_$TAG.log
  done
fi
echo "[olaf_round] done: \$REC"
exec bash
EOF
tmux new-session -d -s olaf_round "bash $RUN"
echo "started stages $STAGES with $PY"
echo "  tmux attach -t olaf_round      (detach: Ctrl-b d)"
