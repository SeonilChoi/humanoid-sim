#!/bin/bash
# v4 item 4: Run 5 starts -1.50 / -1.25 / -1.00 s, 64 envs, seed 0, v3c settings; rigid re-run with PAIR=1 (paired with present),
# plus rigid without PAIR and present (both = the v3c runs) with RNG digests / DR dumps to check the pairing.
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v4
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf FALL_SCENE_NO_RESET=1
cd $WT
EZ="cfg.est_z_offset_range=None"; NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"
P="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'knee':0.0079,'ankle_roll':0.0057}; cfg.joint_series_compliance_scale_range=(1.0,1.0)"
R="cfg.joint_series_compliance={}"
mkdir -p $PD/runs/paired
for st in -1.50:218.22 -1.25:218.47 -1.00:218.72; do
  IFS=: read tag t <<< "$st"
  for c in present rigid rigid_paired; do
    case $c in present) r="$P; $NO"; pr="";; rigid) r="$R; $NO"; pr="";; rigid_paired) r="$R; $NO"; pr=1;; esac
    n=run5_s${tag}_$c
    [ -f $PD/runs/paired/$n.npz ] && continue
    PAIR=$pr RNG_LOG=$PD/runs/paired/${n}_rng.npz SS_AT=182228:$t R2S="$EZ; $r" python $PD/scripts/paper_state_v4.py --checkpoint $CK --tag $n \
      --cond $c --seed 0 --per_start 64 --max_envs 64 --horizon 2.5 --out $PD/runs/paired/$n.json --rec $PD/runs/paired/$n.npz > $PD/runs/logs/paired_$n.log 2>&1
    echo "$(date +%H:%M:%S) $n: $(grep -h '\[v4\]\|  PRE' $PD/runs/logs/paired_$n.log | tr '\n' ' ')"
  done
done
echo PAIRDONE
