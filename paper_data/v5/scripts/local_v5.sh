#!/usr/bin/env bash
# Local half of the v5 training (changed 12-02 17:20 on request: two at a time). Phase 1: P_comp seed 1 (already running,
# started 17:07 by the first version of this script, pid given as $1) and P_rigid seed 1 in parallel. Phase 2: P_comp seed 3
# (alongside the evaluation processes, started by hand).
#   nohup bash paper_data/v5/scripts/local_v5.sh <pid of the running comp-1 train_v5.sh> >> paper_data/v5/runs/train_local.out 2>&1 &
D=$(cd "$(dirname "$0")" && pwd); cd "$D/../../.."
source /opt/isaac/IsaacLab-main/.venv/bin/activate
ok() { ls logs/skrl/olaf_walk_v5/*_v5_$1/checkpoints/agent_480000.pt > /dev/null 2>&1; }
echo "$(date '+%m-%d %H:%M') start rigid 1 (parallel with comp 1)"
bash "$D/train_v5.sh" rigid 1 > /dev/null & P2=$!
while kill -0 "$1" 2>/dev/null; do sleep 60; done; echo "$(date '+%m-%d %H:%M') end comp 1 ok=$(ok comp_s1 && echo 1 || echo 0)"
wait $P2; echo "$(date '+%m-%d %H:%M') end rigid 1 status $?"
ok comp_s1 && ok rigid_s1 || { echo "phase 1 incomplete, not starting comp 3"; exit 1; }
echo "$(date '+%m-%d %H:%M') start comp 3"; bash "$D/train_v5.sh" comp 3 > /dev/null; echo "$(date '+%m-%d %H:%M') end comp 3 status $?"
echo LOCALDONE
