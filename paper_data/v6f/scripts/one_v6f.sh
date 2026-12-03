#!/bin/bash
# paper_data v6f (12-04) item 2: v6c short-horizon starts (fix placement) for C1-C3 with each condition's own encoder zero
# offsets (v6e/zero_offsets.csv). one_v6f.sh <C1..C3>
# = one_v6c.sh "short" job (every 2 s of Runs 1-5 plus the pre-fall grid, 8 envs, seed 0, horizon 3 s, no torso noise, est_z off,
# PAIR=1, no reset, DIAG, RNG_LOG) with paper_state_v6e.py (byte copy) and ZERO_DEG set, exactly as v6e's one_v6e.sh does for
# the other start kinds. The pre-fall grid is kept in the run so env k's random draws stay those of v6c (RNG digests compared);
# it is not used in the table.
set -u
cond=$1
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v6f
L=/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_
LOGS="${L}20261121_095329.csv ${L}20261121_095641.csv ${L}20261121_100031.csv ${L}20261201_180211.csv ${L}20261201_182228.csv"
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf FALL_SCENE_NO_RESET=1 PAIR=1
cd $WT
EZ="cfg.est_z_offset_range=None"; NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"
case $cond in
  C1) C="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_roll':0.0057,'knee':0.0079,'ankle_pitch':0.0134}"
      Z='{"left_ankle_pitch": 2.290, "right_ankle_pitch": 2.093, "left_ankle_roll": 1.798, "right_ankle_roll": 1.219}';;
  C2) C="cfg.joint_series_compliance={'hip_roll':0.00951,'ankle_roll':0.00989,'knee':0.0079,'ankle_pitch':0.0134}"
      Z='{"left_ankle_pitch": 2.292, "right_ankle_pitch": 2.097, "left_ankle_roll": 1.669, "right_ankle_roll": 1.046}';;
  C3) C="cfg.joint_series_compliance={'hip_roll':0.00146,'ankle_roll':0.01946,'knee':0.0079,'ankle_pitch':0.0134}"
      Z='{"left_ankle_pitch": 2.299, "right_ankle_pitch": 2.105, "left_ankle_roll": 1.366, "right_ankle_roll": 0.649}';;
  *) echo "bad cond $cond"; exit 2;;
esac
C="$C; cfg.joint_series_compliance_scale_range=(1.0,1.0)"
t0=$(date +%s); O=$PD/runs/short/own; mkdir -p $O $PD/runs/logs
export ZERO_DEG="$Z" FIX_FEET=1
nm=short_$cond; [ -f $O/$nm.pkl ] && exit 0
NO_REC600=1 DIAG=$O/${nm}_diag.npz RNG_LOG=$O/${nm}_rng.npz TRAJ=$O/$nm.pkl R2S="$EZ; $C; $NO" \
  python $PD/scripts/paper_state_v6e.py --checkpoint $CK \
  --tag $nm --cond $cond --seed 0 --per_start 8 --max_envs 512 --horizon 3.0 --every 2.0 --logs $LOGS \
  --out $O/$nm.json --rec $O/${nm}_rec.npz > $PD/runs/logs/short_own_$nm.log 2>&1; rc=$?
echo "$(date '+%m-%d %H:%M') [short $cond own] $(( ($(date +%s) - t0) / 60 )) min, exit $rc : $(grep -h 'SUMMARY' $PD/runs/logs/short_own_$nm.log | tr '\n' ' ' | cut -c1-160)"
