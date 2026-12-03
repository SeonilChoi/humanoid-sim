#!/bin/bash
# paper_data v6e (12-03): re-run the v6c real-state starts with each condition's own re-estimated encoder zero offsets
# (zero_offsets.csv). Fix placement (f) only. one_v6e.sh <kind> <cond> <own|stored> [args]
#   paired <C1..C3> <own|stored> <tag> <t>   Run 5 start, 64 envs, seed 0, horizon 2.5 s, no torso noise (= v6c paired)
#   tab6   <C1..C3> <own|stored> <none|tt> <seed>   Table VI pre-fall, Runs 1-5 (the request's Runs 1-3 are a subset, taken in the
#                                            tables; running all 5 keeps env k's random draws identical to v6c), 8 envs, horizon 3 s
# own = ZERO from zero_offsets.csv for that condition; stored = the v6 / v6c set (2.62 / 2.59 / 2.36 / 1.56 deg), used only for the
# check that paper_state_v6e.py reproduces v6c. Everything else is one_v6c.sh unchanged (PAIR=1, no reset, est_z off, DIAG, RNG_LOG).
set -u
kind=$1; cond=$2; zs=$3; shift 3
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v6e
L=/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_
LOGS="${L}20261121_095329.csv ${L}20261121_095641.csv ${L}20261121_100031.csv ${L}20261201_180211.csv ${L}20261201_182228.csv"
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf FALL_SCENE_NO_RESET=1 PAIR=1
cd $WT
EZ="cfg.est_z_offset_range=None"; NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"; TT_OLD="cfg.torso_torque_noise_std=(2.0,2.5,2.0)"
case $cond in
  C1) C="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_roll':0.0057,'knee':0.0079,'ankle_pitch':0.0134}"
      Z='{"left_ankle_pitch": 2.290, "right_ankle_pitch": 2.093, "left_ankle_roll": 1.798, "right_ankle_roll": 1.219}';;
  C2) C="cfg.joint_series_compliance={'hip_roll':0.00951,'ankle_roll':0.00989,'knee':0.0079,'ankle_pitch':0.0134}"
      Z='{"left_ankle_pitch": 2.292, "right_ankle_pitch": 2.097, "left_ankle_roll": 1.669, "right_ankle_roll": 1.046}';;
  C3) C="cfg.joint_series_compliance={'hip_roll':0.00146,'ankle_roll':0.01946,'knee':0.0079,'ankle_pitch':0.0134}"
      Z='{"left_ankle_pitch": 2.299, "right_ankle_pitch": 2.105, "left_ankle_roll": 1.366, "right_ankle_roll": 0.649}';;
  *) echo "bad cond $cond"; exit 2;;
esac
[ $zs = stored ] && Z='{"left_ankle_pitch": 2.62, "right_ankle_pitch": 2.59, "left_ankle_roll": 2.36, "right_ankle_roll": 1.56}'
C="$C; cfg.joint_series_compliance_scale_range=(1.0,1.0)"
t0=$(date +%s); O=$PD/runs/$kind/$zs; mkdir -p $O $PD/runs/logs
PS="python $PD/scripts/paper_state_v6e.py --checkpoint $CK"
export ZERO_DEG="$Z" FIX_FEET=1
case $kind in
paired)
  st=$1; t=$2; nm=run5_s${st}_$cond; [ -f $O/$nm.npz ] && exit 0
  DIAG_FULL=1 DIAG=$O/${nm}_diag.npz RNG_LOG=$O/${nm}_rng.npz SS_AT=182228:$t R2S="$EZ; $C; $NO" $PS \
    --tag $nm --cond $cond --seed 0 --per_start 64 --max_envs 64 --horizon 2.5 --out $O/$nm.json --rec $O/$nm.npz \
    > $PD/runs/logs/${kind}_${zs}_$nm.log 2>&1; rc=$?
  res="$(grep -h '  PRE' $PD/runs/logs/${kind}_${zs}_$nm.log | cut -c1-90)";;
tab6)
  nz=$1; s=$2; [ $nz = tt ] && N="$TT_OLD" || N="$NO"; nm=tab6_${cond}_${nz}_s$s; [ -f $O/$nm.json ] && exit 0
  NO_REC600=1 PREFALL_ONLY=1 DIAG=$O/${nm}_diag.npz RNG_LOG=$O/${nm}_rng.npz R2S="$EZ; $C; $N" $PS \
    --tag $nm --cond $cond --seed $s --per_start 8 --max_envs 512 --horizon 3.0 --every 2.0 --logs $LOGS \
    --out $O/$nm.json --rec $O/${nm}_rec.npz > $PD/runs/logs/${kind}_${zs}_$nm.log 2>&1; rc=$?
  res="$(grep -h 'SUMMARY' $PD/runs/logs/${kind}_${zs}_$nm.log | tr '\n' ' ' | cut -c1-160)";;
esac
echo "$(date '+%m-%d %H:%M') [$kind $cond $zs $*] $(( ($(date +%s) - t0) / 60 )) min, exit $rc : $res"
