#!/bin/bash
# paper_data v6 driver (12-03 00:15, replaces run_all_v6.sh's xargs -P 2 after one v5 training was stopped): runs the jobs of
# jobs_v6.txt that have no output yet, keeping at most P (default 3) one_v6.sh jobs running in total (jobs already running
# from the previous driver count; they are skipped by name), then the tables.
D=/opt/isaac/projects/humanoid_sim/paper_data/v6; P=${P:-3}
running() { ps -eo args | grep "^bash $D/scripts/one_v6.sh" | grep -v grep; }
echo "$(date '+%m-%d %H:%M') pool start P=$P"
while read -r job; do
  running | grep -q -- "one_v6.sh $job\$" && continue
  while [ $(running | wc -l) -ge $P ]; do sleep 20; done
  bash $D/scripts/one_v6.sh $job &
  sleep 5
done < $D/scripts/jobs_v6.txt
while [ $(running | wc -l) -gt 0 ]; do sleep 30; done
/opt/isaac/IsaacLab-main/.venv/bin/python $D/scripts/make_tables_v6.py > $D/runs/make_tables.log 2>&1; echo "tables exit $?"
echo "$(date '+%m-%d %H:%M') V6DONE"
