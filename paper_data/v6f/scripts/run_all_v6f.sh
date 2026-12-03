#!/bin/bash
# paper_data v6f: renders, then the three short-horizon runs, one at a time (the local walk training shares the GPU).
D=/opt/isaac/projects/humanoid_sim/paper_data/v6f
bash $D/scripts/render_v6f.sh
for c in C1 C2 C3; do bash $D/scripts/one_v6f.sh $c; done
echo V6FDONE
