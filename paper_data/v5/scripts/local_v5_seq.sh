#!/usr/bin/env bash
# Local half of the v5 training, one run at a time (changed 12-03 00:15 on request, to speed up the v6 simulations):
# wait for the running P_comp seed 1 (pid $1), then P_rigid seed 1 (from scratch; the parallel run started 12-02 18:44 was
# stopped at ~120k steps and moved to logs/skrl/olaf_walk_v5_discarded/), then P_comp seed 3.
#   nohup bash paper_data/v5/scripts/local_v5_seq.sh <pid of the running comp-1 train_v5.sh> >> paper_data/v5/runs/train_local.out 2>&1 &
D=$(cd "$(dirname "$0")" && pwd); cd "$D/../../.."
ok() { ls logs/skrl/olaf_walk_v5/*_v5_$1/checkpoints/agent_480000.pt > /dev/null 2>&1; }
while kill -0 "$1" 2>/dev/null; do sleep 60; done; echo "$(date '+%m-%d %H:%M') end comp 1 ok=$(ok comp_s1 && echo 1 || echo 0)"
echo "$(date '+%m-%d %H:%M') start rigid 1"; bash "$D/train_v5.sh" rigid 1 > /dev/null; echo "$(date '+%m-%d %H:%M') end rigid 1 status $? ok=$(ok rigid_s1 && echo 1 || echo 0)"
echo "$(date '+%m-%d %H:%M') start comp 3"; bash "$D/train_v5.sh" comp 3 > /dev/null; echo "$(date '+%m-%d %H:%M') end comp 3 status $? ok=$(ok comp_s3 && echo 1 || echo 0)"
echo LOCALDONE
