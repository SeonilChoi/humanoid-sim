#!/usr/bin/env bash
# paper_data v5: evaluate each policy run as soon as its agent_480000.pt exists (local runs, and server runs once copied to
# logs/skrl/olaf_walk_v5/), one evaluation process at a time; then tables, ONNX export, readiness for the selected seeds.
#   nohup bash paper_data/v5/scripts/eval_watch_v5.sh >> paper_data/v5/runs/eval_watch.out 2>&1 &
# Stops when all 6 runs (rigid / comp x seeds 1-3) are evaluated and the readiness outputs exist.
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"; D=paper_data/v5
source /opt/isaac/IsaacLab-main/.venv/bin/activate
while true; do
  fin=$(ls logs/skrl/olaf_walk_v5/*_v5_*_s*/checkpoints/agent_480000.pt 2>/dev/null | wc -l)
  if [ "$fin" -gt 0 ]; then
    bash $D/scripts/run_eval_v5.sh | grep -v "^pre-fall starts\|EVALDONE\|not finished"
    python $D/scripts/make_tables_v5.py > $D/runs/make_tables.log 2>&1 || echo "$(date +%H:%M) make_tables failed (runs/make_tables.log)"
    bash $D/scripts/export_v5.sh > $D/runs/export.log 2>&1 || echo "$(date +%H:%M) export failed (runs/export.log)"
  fi
  nrep=$(ls $D/runs/eval/replay_*_T?.json 2>/dev/null | wc -l); npf=$(ls $D/runs/eval/prefall_*_T?.json 2>/dev/null | wc -l)
  nrd=$(ls $D/runs/eval/random600_*_T2.json $D/runs/eval/switch_*_T2/result.txt 2>/dev/null | wc -l)
  if [ "$nrep" -ge 30 ] && [ "$npf" -ge 30 ] && [ "$nrd" -ge 4 ]; then python $D/scripts/make_tables_v5.py > $D/runs/make_tables.log 2>&1; echo "$(date '+%m-%d %H:%M') ALLDONE"; exit 0; fi
  sleep 600
done
