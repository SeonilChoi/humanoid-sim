#!/bin/bash
# imu_fix: v2 state starts (run_v2.sh) and D fall scene (v2 README section 3) with the IMU-fill copies; D renders as v2.
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v2
SSDIR=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix/v1/scripts
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
cd $WT
EZ="cfg.est_z_offset_range=None"; NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"; TT_OLD="cfg.torso_torque_noise_std=(2.0,2.5,2.0)"
P="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'knee':0.0079,'ankle_roll':0.0057}"
PHP="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'hip_pitch':0.0063,'knee':0.0079,'ankle_roll':0.0057}"
S1="cfg.joint_series_compliance_scale_range=(1.0,1.0)"
ss() { local c=$1 s=$2 r=$3
  [ -f $PD/runs/ss_${c}_s$s.json ] && return
  R2S="$EZ; $r" python $SSDIR/paper_state_start.py --checkpoint $CK --tag ss_${c}_s$s --cond $c --seed $s \
    --out $PD/runs/ss_${c}_s$s.json --headless > $PD/runs/logs/ss_${c}_s$s.log 2>&1
  echo "$(date +%H:%M) v2 state_start $c seed $s: $(grep 'SUMMARY pre-fall' $PD/runs/logs/ss_${c}_s$s.log)"; }
for s in 0 1 2; do
  ss present       $s "$P; $S1; $NO"
  ss present_tt    $s "$P; $S1; $TT_OLD"
  ss present_hp    $s "$PHP; $S1; $NO"
  ss present_hp_tt $s "$PHP; $S1; $TT_OLD"
done
for c in rigid present; do
  [ $c = rigid ] && r="cfg.joint_series_compliance={}" || r="$P; $S1"
  [ -f $PD/runs/fall_scene_$c.npz ] || { SS_ONLY=095641:90.96 FALL_SCENE_NO_RESET=1 R2S="$EZ; $r; $NO" \
    python $PD/scripts/paper_fall_scene.py --checkpoint $CK --tag fall_$c --cond $c --seed 0 --per_start 8 --max_envs 8 \
    --out $PD/runs/fall_scene_$c.json --rec $PD/runs/fall_scene_$c.npz > $PD/runs/logs/fall_scene_$c.log 2>&1
    echo "$(date +%H:%M) v2 D $c: $(grep -h '  PRE' $PD/runs/logs/fall_scene_$c.log)"; }
done
