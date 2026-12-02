#!/bin/bash
# paper_data v3c renders (selection from render_select.json, rule fixed in the request): start -1.50 s and -1.00 s,
# present env 0 (lowest-index falling env at both starts), rigid env 0 (does not fall at either start).
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v3c
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
cd $WT
for job in "-1.50:present:0" "-1.50:rigid:0" "-1.00:present:0" "-1.00:rigid:0"; do
  IFS=: read st c e <<< "$job"
  [ $st = -1.50 ] && RT="-1.50,-1.00,-0.50,-0.25,0.00,0.50" || RT="-1.00,-0.50,-0.25,0.00,0.50"
  n=run5_s${st}_${c}_env$e
  python $PD/scripts/render_v3c.py fall --rec $PD/runs/run5_s${st}_$c.npz --env $e --out_prefix $PD/render/$n --r_times=$RT \
    > $PD/render/render_$n.log 2>&1
  grep -E "RIG|STILL|WROTE|Error" $PD/render/render_$n.log
done
echo RENDERDONE
