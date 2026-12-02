#!/bin/bash
# paper_data v3c (2026-12-02): v3 setup unchanged (paper_fall_scene_v3.py copied verbatim, seed 0, start DR level, no torso
# noise, FALL_SCENE_NO_RESET=1, horizon 2.5 s); only the env count changes: 64 envs per start and condition.
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6
PD=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v3c
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf FALL_SCENE_NO_RESET=1
cd $WT
EZ="cfg.est_z_offset_range=None"
NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"
P="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'knee':0.0079,'ankle_roll':0.0057}; cfg.joint_series_compliance_scale_range=(1.0,1.0)"
R="cfg.joint_series_compliance={}"
N=${N:-64}
for st in -1.50:218.22 -1.25:218.47 -1.00:218.72; do
  IFS=: read tag t <<< "$st"
  for c in rigid present; do
    [ $c = rigid ] && r="$R; $NO" || r="$P; $NO"
    n=run5_s${tag}_${c}${SUF:-}
    [ -f $PD/runs/$n.npz ] && continue
    SS_AT=182228:$t R2S="$EZ; $r" python $PD/scripts/paper_fall_scene_v3.py --checkpoint $CK --tag $n --cond $c --seed 0 \
      --per_start $N --max_envs $N --horizon 2.5 --out $PD/runs/$n.json --rec $PD/runs/$n.npz > $PD/runs/logs/$n.log 2>&1
    echo "$(date +%H:%M:%S) $n: $(grep -h 'SS_AT\|  PRE' $PD/runs/logs/$n.log | tr '\n' ' ')"
  done
done
echo ALLDONE
