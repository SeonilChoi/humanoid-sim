#!/bin/bash
# paper_data v6b item 2: all runs one after another (next to the v6 replays), then the tables
D=/opt/isaac/projects/humanoid_sim/paper_data/v6b
while read -r job; do bash $D/scripts/one_v6b.sh $job; done < $D/scripts/jobs_v6b.txt
[ -f $D/scripts/make_tables_v6b.py ] && /opt/isaac/IsaacLab-main/.venv/bin/python $D/scripts/make_tables_v6b.py > $D/runs/make_tables.log 2>&1
echo "$(date '+%m-%d %H:%M') V6BDONE"
