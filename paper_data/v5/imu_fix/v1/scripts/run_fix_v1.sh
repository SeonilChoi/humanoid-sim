#!/bin/bash
# imu_fix: v1 C (paper_data/scripts/run_all.sh, state starts only) with the IMU-fill copy of paper_state_start.py.
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v1
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
cd $WT
EZ="cfg.est_z_offset_range=None"; NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"; TT_OLD="cfg.torso_torque_noise_std=(2.0,2.5,2.0)"
ss() { local c=$1 s=$2 r=$3
  [ -f $PD/runs/ss_${c}_s$s.json ] && return
  R2S="$EZ; $r" python $PD/scripts/paper_state_start.py --checkpoint $CK --tag ss_${c}_s$s --cond $c --seed $s \
    --out $PD/runs/ss_${c}_s$s.json --headless > $PD/runs/logs/ss_${c}_s$s.log 2>&1
  echo "$(date +%H:%M) v1 state_start $c seed $s: $(grep 'SUMMARY pre-fall' $PD/runs/logs/ss_${c}_s$s.log)"; }
for s in 0 1 2; do
  ss rigid_tt  $s "cfg.joint_series_compliance={}; $TT_OLD"
  ss comp1_tt  $s "cfg.joint_series_compliance_scale_range=(1.0,1.0); $TT_OLD"
  ss rigid     $s "cfg.joint_series_compliance={}; $NO"
  ss comp1     $s "cfg.joint_series_compliance_scale_range=(1.0,1.0); $NO"
  ss orig1122_compl $s "cfg.joint_series_compliance_scale_range=(0.7,1.3); $TT_OLD"
done
