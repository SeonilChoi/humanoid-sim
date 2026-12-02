#!/usr/bin/env bash
# paper_data v5: export every finished v5 checkpoint with the robot pipeline (scripts/export_onnx.py: actions clamped to
# [-1, 1] and q_des outputs, ONNX == torch checked on random inputs), md5 sums to onnx/md5.txt.
set -eu
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"; source /opt/isaac/IsaacLab-main/.venv/bin/activate
O=paper_data/v5/onnx; mkdir -p $O
for d in logs/skrl/olaf_walk_v5/*_v5_*_s*; do
  nm=${d##*_v5_}; ck=$d/checkpoints/agent_480000.pt; [ -f $ck ] || { echo "$nm not finished"; continue; }
  [ -f $O/P_$nm.onnx ] || python scripts/export_onnx.py --checkpoint $ck --out $O/P_$nm.onnx 2>&1 | tail -2
done
(cd $O && md5sum P_*.onnx > md5.txt && cat md5.txt)
for d in logs/skrl/olaf_walk_v5/*_v5_*_s*; do [ -f $d/checkpoints/agent_480000.pt ] && md5sum $d/checkpoints/agent_480000.pt; done > $O/md5_checkpoints.txt || true
