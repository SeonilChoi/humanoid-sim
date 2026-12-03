#!/bin/bash
# paper_data v6c driver: the jobs of jobs_v6c.txt one at a time (the v6 replays and one training share the GPU), then the tables.
D=/opt/isaac/projects/humanoid_sim/paper_data/v6c
echo "$(date '+%m-%d %H:%M') start"
while read -r job; do bash $D/scripts/one_v6c.sh $job; done < $D/scripts/jobs_v6c.txt
echo "$(date '+%m-%d %H:%M') V6CRUNS"
