#!/bin/bash
# v4 item 3: state starts every 2 s of every walk segment of Runs 1-5 (+ every 0.5 s in the 4 s before each real fall),
# 8 envs per start, seed 0, horizon 3 s, no torso noise, rigid and identified compliance; trajectories saved (TRAJ).
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v4
L=/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_
LOGS="${L}20261121_095329.csv ${L}20261121_095641.csv ${L}20261121_100031.csv ${L}20261201_180211.csv ${L}20261201_182228.csv"
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf FALL_SCENE_NO_RESET=1 NO_REC600=1
cd $WT
EZ="cfg.est_z_offset_range=None"; NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"
P="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'knee':0.0079,'ankle_roll':0.0057}; cfg.joint_series_compliance_scale_range=(1.0,1.0)"
mkdir -p $PD/runs/short
for c in rigid present; do
  [ $c = rigid ] && r="cfg.joint_series_compliance={}" || r="$P"
  [ -f $PD/runs/short/sh_$c.pkl ] && continue
  TRAJ=$PD/runs/short/sh_$c.pkl R2S="$EZ; $r; $NO" python $PD/scripts/paper_state_v4.py --checkpoint $CK --tag sh_$c --cond $c --seed 0 \
    --per_start 8 --max_envs 512 --horizon 3.0 --every 2.0 --logs $LOGS --out $PD/runs/short/sh_$c.json --rec $PD/runs/short/sh_${c}_rec.npz \
    > $PD/runs/logs/short_$c.log 2>&1
  echo "$(date +%H:%M) short $c: $(grep -h 'starts from\|SUMMARY' $PD/runs/logs/short_$c.log | tr '\n' ' ')"
done
echo SHORTDONE
