#!/bin/bash
# paper_data v6: one simulation job. one_v6.sh <kind> <cond> [args]
#   replay <C0..C3> <none|tt> <seed>     Runs 1-5 replays (7 walk segments, 32 envs each, segments one after another as v2)
#   prefall <C0..C3> <start tag> <t>     Run 5 real-state start, 64 envs, seed 0, horizon 2.5 s, no torso noise
#   run4 <C0..C3> <start tag> <t>        Run 4 real-state start, 8 envs, seed 0, horizon 2.5 s, no torso noise
#   short <C0..C3>                       short-horizon starts (every 2 s, Runs 1-5), 8 envs, seed 0, horizon 3 s, no torso noise
# Code: arti_h1_olaf 52f82f6 worktree (the v1-v5 paper sim); state starts with the imu_fix IMU delay-line fill.
set -u
kind=$1; cond=$2; shift 2
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v6
L=/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_
LOGS="${L}20261121_095329.csv ${L}20261121_095641.csv ${L}20261121_100031.csv ${L}20261201_180211.csv ${L}20261201_182228.csv"
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
cd $WT
EZ="cfg.est_z_offset_range=None"; NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"
TT="cfg.torso_torque_noise_std=(1.5,2.0,1.0); cfg.torso_torque_noise_scale_range=(0.5,1.75)"
case $cond in
  C0) C="cfg.joint_series_compliance={}"; PR=1;;
  C1) C="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_roll':0.0057,'knee':0.0079,'ankle_pitch':0.0134}"; PR="";;
  C2) C="cfg.joint_series_compliance={'hip_roll':0.00951,'ankle_roll':0.00989,'knee':0.0079,'ankle_pitch':0.0134}"; PR="";;
  C3) C="cfg.joint_series_compliance={'hip_roll':0.00146,'ankle_roll':0.01946,'knee':0.0079,'ankle_pitch':0.0134}"; PR="";;
  *) echo "bad cond $cond"; exit 2;;
esac
C="$C; cfg.joint_series_compliance_scale_range=(1.0,1.0)"
t0=$(date +%s)
case $kind in
replay)
  nz=$1; seed=$2; [ $nz = tt ] && N="$TT" || N="$NO"; tag=replay_${cond}_${nz}_s$seed
  [ -f $PD/runs/replay/$tag.json ] && exit 0
  RAW=""; [ $nz = none ] && [ $seed = 0 ] && RAW="--raw --raw_envs 4 --raw_dir $PD/ident_check/$cond"
  PAIR=$PR R2S="$EZ; $C; $N" python $PD/scripts/paper_replay_v6.py --checkpoint $CK --num_envs 32 --tag $tag --cond ${cond}_$nz --seed $seed \
    --out_dir $PD/runs/replay $RAW --logs $LOGS --headless > $PD/runs/logs/$tag.log 2>&1; rc=$?
  res="falls $(grep FALLS $PD/runs/logs/$tag.log | sed 's/.*.falls.: \([0-9]*\).*/\1/' | paste -sd' ')";;
prefall|run4)
  st=$1; t=$2; [ $kind = prefall ] && { lg=182228; n=64; } || { lg=180211; n=8; }
  tag=${kind}_s${st}_$cond; [ -f $PD/runs/$kind/$tag.npz ] && exit 0
  FALL_SCENE_NO_RESET=1 PAIR=$PR RNG_LOG=$PD/runs/$kind/${tag}_rng.npz SS_AT=$lg:$t R2S="$EZ; $C; $NO" python $PD/scripts/paper_state_v6.py \
    --checkpoint $CK --tag $tag --cond $cond --seed 0 --per_start $n --max_envs $n --horizon 2.5 \
    --out $PD/runs/$kind/$tag.json --rec $PD/runs/$kind/$tag.npz > $PD/runs/logs/$tag.log 2>&1; rc=$?
  res="$(grep -h '  PRE\|SUMMARY' $PD/runs/logs/$tag.log | head -2 | tr '\n' ' ')";;
short)
  tag=short_$cond; [ -f $PD/runs/short/$tag.pkl ] && exit 0
  FALL_SCENE_NO_RESET=1 NO_REC600=1 PAIR=$PR TRAJ=$PD/runs/short/$tag.pkl R2S="$EZ; $C; $NO" python $PD/scripts/paper_state_v6.py \
    --checkpoint $CK --tag $tag --cond $cond --seed 0 --per_start 8 --max_envs 512 --horizon 3.0 --every 2.0 --logs $LOGS \
    --out $PD/runs/short/$tag.json --rec $PD/runs/short/${tag}_rec.npz > $PD/runs/logs/$tag.log 2>&1; rc=$?
  res="$(grep -h 'starts from\|SUMMARY' $PD/runs/logs/$tag.log | tr '\n' ' ' | cut -c1-200)";;
esac
echo "$(date '+%m-%d %H:%M') [$kind $cond $*] $(( ($(date +%s) - t0) / 60 )) min, exit $rc : $res"
