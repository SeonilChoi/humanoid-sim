#!/bin/bash
# paper_data v6e driver: the jobs of jobs_v6e.txt one at a time (one v5 training shares the GPU).
D=/opt/isaac/projects/humanoid_sim/paper_data/v6e
echo "$(date '+%m-%d %H:%M') start"
while read -r job; do bash $D/scripts/one_v6e.sh $job; done < $D/scripts/jobs_v6e.txt
echo "$(date '+%m-%d %H:%M') V6ERUNS"
