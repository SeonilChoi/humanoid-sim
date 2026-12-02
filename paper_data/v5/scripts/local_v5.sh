#!/usr/bin/env bash
# Local half of the v5 training, one run at a time on the local GPU: P_comp seed 1, P_rigid seed 1, P_comp seed 3.
#   nohup bash paper_data/v5/scripts/local_v5.sh > paper_data/v5/runs/train_local.out 2>&1 &
D=$(cd "$(dirname "$0")" && pwd)
source /opt/isaac/IsaacLab-main/.venv/bin/activate
for j in "comp 1" "rigid 1" "comp 3"; do
  echo "$(date '+%m-%d %H:%M') start $j"; bash "$D/train_v5.sh" $j > /dev/null; st=$?; echo "$(date '+%m-%d %H:%M') end $j status $st"; [ $st = 0 ] || exit 1
done
echo LOCALDONE
