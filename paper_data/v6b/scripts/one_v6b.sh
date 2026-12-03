#!/bin/bash
# paper_data v6b item 2: one run. one_v6b.sh <kind> <cond> <asis|fix> [args]
#   paired <rigid|present> <asis|fix> <tag> <t>   Run 5 start (v3c / v4 item 4 settings): 64 envs, seed 0, horizon 2.5 s, no torso noise
#   tab6 <rigid|rigid_tt|present|present_tt> <asis|fix> <seed>
#                                                  Table VI pre-fall starts (real fall within 3 s: 0.5-3.0 s before each real fall
#                                                  of Runs 1-5, every 0.5 s), 8 envs, horizon 3 s, torso noise of the v1 / v2 state
#                                                  starts (2.0, 2.5, 2.0) N m for *_tt
#   short <rigid|present> <asis|fix>               v4 item 3 short horizon: every 2 s of Runs 1-5, 8 envs, seed 0, horizon 3 s, no noise
# Rigid runs with PAIR=1 everywhere (same random stream as present). asis = the original foot placement, fix = FIX_FEET=1.
set -u
kind=$1; cond=$2; fx=$3; shift 3
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v6b
L=/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_
LOGS="${L}20261121_095329.csv ${L}20261121_095641.csv ${L}20261121_100031.csv ${L}20261201_180211.csv ${L}20261201_182228.csv"
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf FALL_SCENE_NO_RESET=1
cd $WT
EZ="cfg.est_z_offset_range=None"; NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"; TT_OLD="cfg.torso_torque_noise_std=(2.0,2.5,2.0)"
P="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'knee':0.0079,'ankle_roll':0.0057}; cfg.joint_series_compliance_scale_range=(1.0,1.0)"
R="cfg.joint_series_compliance={}"
case $cond in
  rigid) C="$R; $NO"; PR=1;; rigid_tt) C="$R; $TT_OLD"; PR=1;; present) C="$P; $NO"; PR="";; present_tt) C="$P; $TT_OLD"; PR="";;
  *) echo "bad cond"; exit 2;;
esac
[ $fx = fix ] && FF=1 || FF=""
t0=$(date +%s); mkdir -p $PD/runs/$kind/$fx $PD/runs/logs
O=$PD/runs/$kind/$fx
case $kind in
paired)
  st=$1; t=$2; n=run5_s${st}_$cond; [ -f $O/$n.npz ] && exit 0
  DIAG_FULL=1 FIX_FEET=$FF DIAG=$O/${n}_diag.npz PAIR=$PR RNG_LOG=$O/${n}_rng.npz SS_AT=182228:$t R2S="$EZ; $C" python $PD/scripts/paper_state_v6b.py \
    --checkpoint $CK --tag $n --cond $cond --seed 0 --per_start 64 --max_envs 64 --horizon 2.5 --out $O/$n.json --rec $O/$n.npz \
    > $PD/runs/logs/${kind}_${fx}_$n.log 2>&1; rc=$?
  res="$(grep -h '  PRE' $PD/runs/logs/${kind}_${fx}_$n.log | tr '\n' ' ')";;
tab6)
  s=$1; n=tab6_${cond}_s$s; [ -f $O/$n.json ] && exit 0
  NO_REC600=1 PREFALL_ONLY=1 FIX_FEET=$FF DIAG=$O/${n}_diag.npz PAIR=$PR RNG_LOG=$O/${n}_rng.npz R2S="$EZ; $C" python $PD/scripts/paper_state_v6b.py \
    --checkpoint $CK --tag $n --cond $cond --seed $s --per_start 8 --max_envs 512 --horizon 3.0 --every 2.0 --logs $LOGS \
    --out $O/$n.json --rec $O/${n}_rec.npz > $PD/runs/logs/${kind}_${fx}_$n.log 2>&1; rc=$?
  res="$(grep -h 'starts from\|SUMMARY' $PD/runs/logs/${kind}_${fx}_$n.log | tr '\n' ' ' | cut -c1-200)";;
short)
  n=short_$cond; [ -f $O/$n.pkl ] && exit 0
  NO_REC600=1 FIX_FEET=$FF DIAG=$O/${n}_diag.npz PAIR=$PR RNG_LOG=$O/${n}_rng.npz TRAJ=$O/$n.pkl R2S="$EZ; $C" python $PD/scripts/paper_state_v6b.py \
    --checkpoint $CK --tag $n --cond $cond --seed 0 --per_start 8 --max_envs 512 --horizon 3.0 --every 2.0 --logs $LOGS \
    --out $O/$n.json --rec $O/${n}_rec.npz > $PD/runs/logs/${kind}_${fx}_$n.log 2>&1; rc=$?
  res="$(grep -h 'starts from\|SUMMARY' $PD/runs/logs/${kind}_${fx}_$n.log | tr '\n' ' ' | cut -c1-200)";;
esac
echo "$(date '+%m-%d %H:%M') [$kind $cond $fx $*] $(( ($(date +%s) - t0) / 60 )) min, exit $rc : $res"
