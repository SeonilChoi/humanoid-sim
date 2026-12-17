#!/usr/bin/env bash
# Server round walk_18 (12-17): short walk fine-tune from walk_17 with stand -> walk start states made by the stand
# stage 7 policy (architecture doc ch. 2, step d of the switch training). In autonomous mode the walk switch happens only
# at neutral stand (stand policy + zero command); the joystick walk button has no neutral condition, so 20 % of the
# states hold a random non-zero stand input. Local check (logs/eval/1217, no push, 256 envs, 5 s): walk_17 falls 47 from
# these states and 47 from the default stance.
#   bank   stand -> walk bank of stage 7 (scripts/stand_walk_bank.py, 4096 envs, 20 % non-zero input)
#   walk   walk_18 from walk_17, walk_17 recipe, the stand starts (reset_stand_pose_fraction 0.4) from the bank
#   eval   walk starts from the bank (gait_check STAND_BANK, walk_17 vs walk_18) and walk_18 -> stage 7 switches
#          (touchdown, immediate): the stage 7 walk -> stand bank came from walk_17, so check the switch again
#
#   bash scripts/server_walk_finetune.sh [stages=bank,walk,eval]      # runs in tmux session "olaf_walk_ft"
#   WALK18_CKPT=<pt> bash scripts/server_walk_finetune.sh eval
# Env: WALK_N (4096), WALK_STEPS (120000), PY (python of the active env).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGES=${1:-bank,walk,eval}
PY=${PY:-$(command -v python || true)}
WALK_FROM=logs/skrl/olaf_walk/2026-12-15_08-47-04_ppo_torch/checkpoints/agent_480000.pt      # walk_17
STAND=logs/skrl/olaf_stand/2026-12-16_03-31-39_ppo_torch/checkpoints/agent_480000.pt         # stand stage 7
BANK=olaf_stand_walk_bank_s7.npz
cd "$ROOT"

[ -x "$PY" ] || { echo "no python found: activate the Isaac Lab env (conda / venv) or set PY=..."; exit 1; }
for f in "$WALK_FROM" "$STAND"; do [ -f "$f" ] || { echo "missing $f (git pull?)"; exit 1; }; done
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
tmux has-session -t olaf_walk_ft 2>/dev/null && { echo "tmux session olaf_walk_ft already exists (tmux attach -t olaf_walk_ft)"; exit 1; }

mkdir -p logs/train logs/eval_switch
TAG=$(date +%m%d_%H%M)
RUN=logs/train/walk_ft_run.sh
cat > $RUN <<EOF
set -uo pipefail
cd "$ROOT"
export OMNI_KIT_ACCEPT_EULA=yes
PY="$PY"
STAGES=",$STAGES,"
WALK18_CKPT="${WALK18_CKPT:-}"
REC="logs/train/walk_ft_$TAG.txt"
fail() { echo "[walk_ft] \$1 failed, stopping"; exec bash; }
newest() { ls -td logs/skrl/\$1/*_ppo_torch 2>/dev/null | head -1; }

if [[ \$STAGES == *,bank,* ]]; then
  echo "[walk_ft] stand -> walk bank from stage 7"
  NO_COMPLIANCE=1 "\$PY" scripts/stand_walk_bank.py --stand_ckpt $STAND --num_envs 4096 --nonzero_fraction 0.2 \\
    --bank $BANK --headless 2>&1 | tee logs/train/stand_walk_bank_$TAG.log
  [ \${PIPESTATUS[0]} -eq 0 ] || fail bank
  echo "bank $BANK (stage 7, 20 % non-zero stand input)" | tee -a \$REC
fi

if [[ \$STAGES == *,walk,* ]]; then
  echo "[walk_ft] walk_18 (log logs/train/walk_18_$TAG.log)"
  "\$PY" scripts/skrl/train.py --task HumanoidSim-Olaf-Walk-v0 physics=isaacsim_physx --num_envs ${WALK_N:-4096} \\
    agent.agent.experiment.directory=olaf_walk --checkpoint $WALK_FROM \\
    env.curriculum_step_offset=2880000 env.w_leg_action_rate=15.0 env.w_leg_action_acc=3.0 \\
    env.walk_zero_command_fraction=0.3 env.w_yaw_drift=50.0 env.episode_length_s=40.0 \\
    env.ekf_freeze_gyro_bias_z=True "env.joint_series_compliance_scale_range=[0.0,0.0]" \\
    env.w_ang_vel_hf=3.0 env.w_impact=0.0075 env.reset_stand_pose_fraction=0.4 env.switch_bank_file=$BANK \\
    agent.trainer.timesteps=${WALK_STEPS:-120000} 2>&1 | tee logs/train/walk_18_$TAG.log
  [ \${PIPESTATUS[0]} -eq 0 ] || fail walk
  WALK18_CKPT=\$(newest olaf_walk)/checkpoints/agent_${WALK_STEPS:-120000}.pt
  [ -f "\$WALK18_CKPT" ] || fail "walk (no \$WALK18_CKPT)"
  echo "walk_18 \$WALK18_CKPT" | tee -a \$REC
fi

if [[ \$STAGES == *,eval,* ]]; then
  [ -f "\$WALK18_CKPT" ] || fail "eval (set WALK18_CKPT)"
  for w in walk_17:$WALK_FROM walk_18:\$WALK18_CKPT; do
    n=\${w%%:*}; c=\${w#*:}
    echo "[walk_ft] walk start from the stand bank: \$n"
    NO_PUSH=1 STAND_BANK=$BANK "\$PY" scripts/eval/gait_check.py --checkpoint "\$c" --steps 250 --num_envs 256 --headless \\
      2>&1 | tee logs/train/eval_walkstart_\${n}_$TAG.log | grep -E "^steps|torso tilt"
  done
  for mode in touchdown immediate; do
    echo "[walk_ft] eval switch \$mode: walk_18 -> stage 7"
    NO_COMPLIANCE=1 "\$PY" scripts/eval_switch.py --walk_ckpt "\$WALK18_CKPT" --stand_ckpt $STAND \\
      --switch \$mode --out logs/eval_switch/r18_\$mode --headless 2>&1 | tee logs/train/eval_switch_r18_\${mode}_$TAG.log
  done
fi
echo "[walk_ft] done: \$REC"
exec bash
EOF
tmux new-session -d -s olaf_walk_ft "bash $RUN"
echo "started stages $STAGES with $PY"
echo "  tmux attach -t olaf_walk_ft      (detach: Ctrl-b d)"
