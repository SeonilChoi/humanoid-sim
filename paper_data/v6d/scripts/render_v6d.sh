#!/bin/bash
# paper_data v6d (12-03): Fig. 10 renders from the v6c fix runs (Run 5, start -1.00 s = 218.7225 s, placement fix).
# Renderer: scripts/render_v3c.py = byte copy of paper_data/v5/imu_fix/v3c/scripts/render_v3c.py (the paper's v3c renders):
# kinematic replay of the recorded 600 Hz root pose + link joint angles, fixed camera rig (look-at = pelvis xy at t0, hip-pitch
# joint height), azimuth 60, elevation 30, distance 1.8 m, horizontal FOV 40, 1600 x 1200, same floor / light / material.
# Envs: C0 env 0 (rigid: first env), C1 env 7 (compliant: lowest-index env that fell).
# check: re-render of one paper still (v3c present env 0, r +0.00, az 60) with this script, to compare with the paper PNG.
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; D=/opt/isaac/projects/humanoid_sim/paper_data/v6d; C6=/opt/isaac/projects/humanoid_sim/paper_data/v6c
V3C=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v3c
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
cd $WT
RT="-1.00,-0.50,-0.25,0.00,0.50,1.00,1.50"
python $D/scripts/render_v3c.py fall --rec $V3C/runs/run5_s-1.00_present.npz --env 0 --out_prefix $D/check/v3c_present_env0 \
  --r_times=0.00 --azimuths 60 --video_az "" > $D/check/render_check.log 2>&1; echo "check exit $?"
for ce in C0:0 C1:7; do
  c=${ce%:*}; e=${ce#*:}; n=run5_s-1.00_fix_${c}_env$e
  python $D/scripts/render_v3c.py fall --rec $C6/runs/paired/fix/run5_s-1.00_$c.npz --env $e --out_prefix $D/render/$n \
    --r_times=$RT --azimuths 60 --video_az 60 > $D/render/render_$n.log 2>&1; echo "$n exit $?"; grep -E "RIG|WROTE" $D/render/render_$n.log
done
echo V6DDONE
