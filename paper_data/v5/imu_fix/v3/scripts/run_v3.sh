#!/bin/bash
# paper_data v3 (2026-12-02): simulation started from the real state 1.5 s (+-0.5 s) before the 12-01 real falls.
# Same setup as paper_data v2 "D" (paper_fall_scene.py, seed 0, 8 envs, start DR level, pushes off, FALL_SCENE_NO_RESET=1),
# horizon 2.5 s, 4 conditions. Run from anywhere: bash paper_data/v3/scripts/run_v3.sh (skips runs whose npz exists).
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6
PD=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v3
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf FALL_SCENE_NO_RESET=1
cd $WT
EZ="cfg.est_z_offset_range=None"
NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"
TT="cfg.torso_torque_noise_std=(1.5,2.0,1.0); cfg.torso_torque_noise_scale_range=(0.5,1.75)"
P="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'knee':0.0079,'ankle_roll':0.0057}; cfg.joint_series_compliance_scale_range=(1.0,1.0)"
R="cfg.joint_series_compliance={}"
# real fall (first IMU tilt > 30 deg): run5 182228 at 219.7214 s, run4 180211 at 300.0814 s; t0 = fall - 1.5 s, and t0 -+ 0.5 s
STARTS="run5:182228:main:218.2214 run5:182228:m0.5:217.7214 run5:182228:p0.5:218.7214 run4:180211:main:298.5814 run4:180211:m0.5:298.0814 run4:180211:p0.5:299.0814"
for st in $STARTS; do
  IFS=: read run lg tag t <<< "$st"
  for c in rigid present rigid_tt present_tt; do
    case $c in rigid) r="$R; $NO";; present) r="$P; $NO";; rigid_tt) r="$R; $TT";; present_tt) r="$P; $TT";; esac
    n=${run}_${tag}_$c
    [ -f $PD/runs/$n.npz ] && continue
    SS_AT=$lg:$t R2S="$EZ; $r" python $PD/scripts/paper_fall_scene_v3.py --checkpoint $CK --tag $n --cond $c --seed 0 \
      --per_start 8 --max_envs 8 --horizon 2.5 --out $PD/runs/$n.json --rec $PD/runs/$n.npz > $PD/runs/logs/$n.log 2>&1
    echo "$(date +%H:%M:%S) $n: $(grep -h '  PRE\|SUMMARY' $PD/runs/logs/$n.log | head -2 | tr '\n' ' ')"
  done
done
echo ALLDONE
