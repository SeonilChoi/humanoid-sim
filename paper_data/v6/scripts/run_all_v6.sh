#!/bin/bash
# paper_data v6: every job of jobs_v6.txt, P at a time (default 2; two v5 trainings share the GPU), then the tables.
D=/opt/isaac/projects/humanoid_sim/paper_data/v6
echo "$(date '+%m-%d %H:%M') start"
xargs -P ${P:-2} -L 1 bash $D/scripts/one_v6.sh < $D/scripts/jobs_v6.txt
/opt/isaac/IsaacLab-main/.venv/bin/python $D/scripts/make_tables_v6.py > $D/runs/make_tables.log 2>&1
echo "$(date '+%m-%d %H:%M') V6DONE"
