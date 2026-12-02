#!/bin/bash
# paper_data v3 renders: Run 5 main t0, env 0, rigid and present (no present env fell at main t0, so no extra env).
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v3
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
cd $WT
for c in rigid present; do
  python $PD/scripts/render_v3.py fall --rec $PD/runs/run5_main_$c.npz --env 0 --out_prefix $PD/render/run5_${c}_env0 \
    > $PD/render/render_run5_${c}_env0.log 2>&1
  grep -E "RIG|WROTE" $PD/render/render_run5_${c}_env0.log
done
echo RENDERDONE
