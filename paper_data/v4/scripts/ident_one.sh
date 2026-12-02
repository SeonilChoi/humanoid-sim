#!/bin/bash
# v4 item 1: one replay (32 envs, seed 0, 4 walk segments of Runs 1-3, as v2) with raw arrays of envs 0-3. ident_one.sh <id>
set -u
id=$1
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v4
L=/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_20261121_
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
cd $WT
NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"; R="cfg.joint_series_compliance={}"
CI="{'hip_roll':0.0130,'ankle_pitch':0.0134,'knee':0.0079,'ankle_roll':0.0057}"
P="cfg.joint_series_compliance=$CI; cfg.joint_series_compliance_scale_range=(1.0,1.0)"
M=""; K=""; C="$R"
case $id in
  A0) C="$R";; B0) C="$P";;
  A5) M=backlash;; B2) M=nonlin; K=5;; B0lin) M=nonlin; K=inf;;
esac
[ -f $PD/runs/ident_$id.json ] && exit 0
V4_MODEL=$M V4_C="$CI" V4_TAU_KNEE=$K R2S="cfg.est_z_offset_range=None; $C; $NO" python $PD/scripts/paper_replay_v4.py --checkpoint $CK --num_envs 32 \
  --tag ident_$id --cond $id --seed 0 --out_dir $PD/runs --raw --raw_envs 4 --raw_dir $PD/ident_check/$id \
  --logs ${L}095329.csv ${L}095641.csv ${L}100031.csv --headless > $PD/runs/logs/ident_$id.log 2>&1
echo "$(date +%H:%M) ident $id: $(grep -h '\[v4\]' $PD/runs/logs/ident_$id.log | cut -c1-120) falls $(grep FALLS $PD/runs/logs/ident_$id.log | sed 's/.*.falls.: \([0-9]*\).*/\1/' | paste -sd+ | bc)"
