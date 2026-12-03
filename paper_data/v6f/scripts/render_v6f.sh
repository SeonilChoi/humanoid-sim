#!/bin/bash
# paper_data v6f (12-04) item 1: Fig. 10 compliant row from the v6e own-offset run (Run 5, start -1.00 s = 218.7225 s, fix).
# Renderer: scripts/render_v3c.py = byte copy of v6d/scripts/render_v3c.py = v5/imu_fix/v3c/scripts/render_v3c.py (md5 c681a318...),
# called with the v6d arguments (azimuth 60, elevation 30, distance 1.8 m, FOV 40, 1600 x 1200, same scene, look-at as v3c).
# env 0 = the request's env (lowest-index env with tilt > 30 deg). env 9 = extra (see README): lowest-index env that falls and stays
# down (env termination, tilt > 70 deg at the record end).
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; D=/opt/isaac/projects/humanoid_sim/paper_data/v6f; E6=/opt/isaac/projects/humanoid_sim/paper_data/v6e
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
cd $WT
RT="-1.00,-0.50,-0.25,0.00,0.50,1.00,1.50"
for e in 0 9; do
  n=run5_s-1.00_own_C1_env$e
  python $D/scripts/render_v3c.py fall --rec $E6/runs/paired/own/run5_s-1.00_C1.npz --env $e --out_prefix $D/render/$n \
    --r_times=$RT --azimuths 60 --video_az 60 > $D/render/render_$n.log 2>&1; echo "$n exit $?"; grep -E "RIG|WROTE" $D/render/render_$n.log
done
