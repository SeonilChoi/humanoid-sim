#!/bin/bash
# paper_data v6c (12-03): real-state starts, C0-C3, as-is and fix (f), one run. one_v6c.sh <kind> <cond> <asis|fix> [args]
#   paired <C0..C3> <asis|fix> <tag> <t>        Run 5 start, 64 envs, seed 0, horizon 2.5 s, no torso noise (v3c / v4 / v6 item 2)
#   run4   <C0..C3> <asis|fix> <tag> <t>        Run 4 start, 8 envs, seed 0, horizon 2.5 s, no torso noise (v3 / v6 item 2)
#   short  <C0..C3> <asis|fix>                  short horizon: every 2 s of Runs 1-5, 8 envs, seed 0, horizon 3 s, no noise (v4 item 3 / v6 item 4)
#   tab6   <C0..C3> <asis|fix> <none|tt> <seed> Table VI pre-fall: 0.5-3.0 s before each real fall of Runs 1-5 every 0.5 s, 8 envs,
#                                               horizon 3 s; tt = torso noise of the v1 / v2 state starts (2.0, 2.5, 2.0) N m (= v6b item 2)
# Every condition runs with PAIR=1 (it acts only when the compliance dict is empty, i.e. C0; for C1-C3 it is a no-op), so all four
# conditions draw the same random numbers (DR, torso noise); checked with the RNG digests (RNG_LOG).
# Code: paper_state_v6b.py (byte copy of paper_data/v6b/scripts/paper_state_v6b.py); fix = FIX_FEET=1; DIAG (contact sensor, read-only) always on.
set -u
kind=$1; cond=$2; fx=$3; shift 3
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v6c
L=/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_
LOGS="${L}20261121_095329.csv ${L}20261121_095641.csv ${L}20261121_100031.csv ${L}20261201_180211.csv ${L}20261201_182228.csv"
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf FALL_SCENE_NO_RESET=1 PAIR=1
cd $WT
EZ="cfg.est_z_offset_range=None"; NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"; TT_OLD="cfg.torso_torque_noise_std=(2.0,2.5,2.0)"
case $cond in
  C0) C="cfg.joint_series_compliance={}";;
  C1) C="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_roll':0.0057,'knee':0.0079,'ankle_pitch':0.0134}";;
  C2) C="cfg.joint_series_compliance={'hip_roll':0.00951,'ankle_roll':0.00989,'knee':0.0079,'ankle_pitch':0.0134}";;
  C3) C="cfg.joint_series_compliance={'hip_roll':0.00146,'ankle_roll':0.01946,'knee':0.0079,'ankle_pitch':0.0134}";;
  *) echo "bad cond $cond"; exit 2;;
esac
C="$C; cfg.joint_series_compliance_scale_range=(1.0,1.0)"
[ $fx = fix ] && FF=1 || FF=""
t0=$(date +%s); O=$PD/runs/$kind/$fx; mkdir -p $O
PS="python $PD/scripts/paper_state_v6b.py --checkpoint $CK"
case $kind in
paired|run4)
  st=$1; t=$2; [ $kind = paired ] && { lg=182228; n=64; nm=run5_s${st}_$cond; } || { lg=180211; n=8; nm=run4_s${st}_$cond; }
  [ -f $O/$nm.npz ] && exit 0
  DIAG_FULL=1 FIX_FEET=$FF DIAG=$O/${nm}_diag.npz RNG_LOG=$O/${nm}_rng.npz SS_AT=$lg:$t R2S="$EZ; $C; $NO" $PS \
    --tag $nm --cond $cond --seed 0 --per_start $n --max_envs $n --horizon 2.5 --out $O/$nm.json --rec $O/$nm.npz \
    > $PD/runs/logs/${kind}_${fx}_$nm.log 2>&1; rc=$?
  res="$(grep -h '  PRE' $PD/runs/logs/${kind}_${fx}_$nm.log | cut -c1-90)";;
short)
  nm=short_$cond; [ -f $O/$nm.pkl ] && exit 0
  NO_REC600=1 FIX_FEET=$FF DIAG=$O/${nm}_diag.npz RNG_LOG=$O/${nm}_rng.npz TRAJ=$O/$nm.pkl R2S="$EZ; $C; $NO" $PS \
    --tag $nm --cond $cond --seed 0 --per_start 8 --max_envs 512 --horizon 3.0 --every 2.0 --logs $LOGS \
    --out $O/$nm.json --rec $O/${nm}_rec.npz > $PD/runs/logs/${kind}_${fx}_$nm.log 2>&1; rc=$?
  res="$(grep -h 'SUMMARY' $PD/runs/logs/${kind}_${fx}_$nm.log | tr '\n' ' ' | cut -c1-160)";;
tab6)
  nz=$1; s=$2; [ $nz = tt ] && N="$TT_OLD" || N="$NO"; nm=tab6_${cond}_${nz}_s$s; [ -f $O/$nm.json ] && exit 0
  NO_REC600=1 PREFALL_ONLY=1 FIX_FEET=$FF DIAG=$O/${nm}_diag.npz RNG_LOG=$O/${nm}_rng.npz R2S="$EZ; $C; $N" $PS \
    --tag $nm --cond $cond --seed $s --per_start 8 --max_envs 512 --horizon 3.0 --every 2.0 --logs $LOGS \
    --out $O/$nm.json --rec $O/${nm}_rec.npz > $PD/runs/logs/${kind}_${fx}_$nm.log 2>&1; rc=$?
  res="$(grep -h 'SUMMARY' $PD/runs/logs/${kind}_${fx}_$nm.log | tr '\n' ' ' | cut -c1-160)";;
esac
echo "$(date '+%m-%d %H:%M') [$kind $cond $fx $*] $(( ($(date +%s) - t0) / 60 )) min, exit $rc : $res"
