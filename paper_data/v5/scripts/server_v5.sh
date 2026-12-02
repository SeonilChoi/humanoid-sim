#!/usr/bin/env bash
# Server half of the v5 training: P_rigid seed 2, P_comp seed 2, P_rigid seed 3, each in its own tmux session
# (v5_rigid_s2, v5_comp_s2, v5_rigid_s3), 4096 envs each (= the local runs; do not change it, the recipe must be identical).
# Runs them all at once by default; SERIAL=1 runs them one after another in one tmux session "v5".
#   git pull && bash paper_data/v5/scripts/server_v5.sh
# Results: logs/skrl/olaf_walk_v5/<timestamp>_ppo_torch_v5_<pol>_s<seed>/ (send back params/, the tfevents file and
# checkpoints/agent_480000.pt; the intermediate checkpoints are not needed).
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
if [ -n "${SERIAL:-}" ]; then
  tmux new-session -d -s v5 "for j in 'rigid 2' 'comp 2' 'rigid 3'; do bash $D/train_v5.sh \$j; done; exec bash"
  echo "started serially in tmux v5"
else
  for j in "rigid 2" "comp 2" "rigid 3"; do set -- $j; TMUX_SESSION=v5_$1_s$2 bash "$D/train_v5.sh" $1 $2; done
fi
