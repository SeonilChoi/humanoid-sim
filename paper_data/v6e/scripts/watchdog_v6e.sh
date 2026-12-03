#!/bin/bash
# v6e (copy of v6c watchdog_v6c.sh): Kit sometimes hangs at shutdown after all outputs are written (run4 C0 asis p0.5, 12-03 07:02-07:29). If the newest log ends
# with "SimulationContext cleared" and has not changed for 3 min, kill that run's python processes so the driver goes on.
D=/opt/isaac/projects/humanoid_sim/paper_data/v6e
until grep -q V6ERUNS $D/runs/run_all_v6e.out; do
  f=$(ls -t $D/runs/logs/*.log | head -1)
  if tail -1 "$f" | grep -q "SimulationContext cleared" && [ $(( $(date +%s) - $(stat -c %Y "$f") )) -gt 180 ]; then
    for p in $(ps -eo pid,args | awk '/paper_data\/v6e\/scripts\/paper_state_v6e.py/ && !/awk/ {print $1}'); do kill $p; done
    echo "$(date '+%m-%d %H:%M') killed hung shutdown: $f"
  fi
  sleep 60
done
