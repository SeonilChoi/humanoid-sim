#!/bin/bash
# paper_data v6b item 1: diagnosis runs (rigid = C0 with PAIR, present = C1 values of v6). run_diag.sh <rigid|present>
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v6b
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
cd $WT
# Run 5 starts -1.50 / -1.25 / -1.00 s before the real fall (219.7214 s), then 10 walking starts of Runs 1-3: every 20 s from
# 10 s after each walk segment start, kept if at least 4 s before the segment end / real fall
SS="182228:218.22,182228:218.47,182228:218.72,095329:19.38,095329:39.38,095641:26.32,095641:46.32,095641:66.32,095641:86.32,100031:11.58,100031:31.58,100031:51.58,100031:80.12"
EZ="cfg.est_z_offset_range=None"; NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"
case $1 in
  rigid) C="cfg.joint_series_compliance={}"; PR=1;;
  present) C="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_roll':0.0057,'knee':0.0079,'ankle_pitch':0.0134}"; PR="";;
esac
PAIR=$PR SS_AT=$SS R2S="$EZ; $C; cfg.joint_series_compliance_scale_range=(1.0,1.0); $NO" python $PD/scripts/diag_v6b.py \
  --checkpoint $CK --cond $1 --seed 0 --per_start 8 --horizon 0.1 --out_dir $PD/diag --headless > $PD/runs/logs/diag_$1.log 2>&1
echo "diag $1 exit $?"
