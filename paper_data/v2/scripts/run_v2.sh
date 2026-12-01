#!/bin/bash
# paper_data v2 runs (2026-12-01): replay / state start with the compliance values identified in the JAMDSM manuscript.
# Simulation code = arti_h1_olaf@52f82f6 (worktree), policy = walk_10 agent_480000; scripts = paper_data/scripts (unchanged).
#   bash paper_data/v2/scripts/run_v2.sh    (from the humanoid_sim repo root; skips runs whose JSON exists)
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6
PS=/opt/isaac/projects/humanoid_sim/paper_data/scripts
PD=/opt/isaac/projects/humanoid_sim/paper_data/v2
L=/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_20261121_
LOGS="${L}095329.csv ${L}095641.csv ${L}100031.csv"
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
mkdir -p $PD/runs/logs
cd $WT
SEEDS="0 1 2"
EZ="cfg.est_z_offset_range=None"
NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"
TT="cfg.torso_torque_noise_std=(1.5,2.0,1.0)"          # replay noise (as paper_data v1 comp1_tt)
TT_OLD="cfg.torso_torque_noise_std=(2.0,2.5,2.0)"      # state-start noise (as paper_data v1 state starts / 11-22)
# identified compliance (manuscript), rad/Nm; joints missing from the dict get c = 0 (olaf_env.py: comp.get(type, 0.0))
P="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'knee':0.0079,'ankle_roll':0.0057}"
PHP="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'hip_pitch':0.0063,'knee':0.0079,'ankle_roll':0.0057}"
S1="cfg.joint_series_compliance_scale_range=(1.0,1.0)"
replay() {  # cond seed R2S [--raw]
  local c=$1 s=$2 r=$3 x=${4:-}
  [ -f $PD/runs/replay_${c}_s$s.json ] && return
  R2S="$EZ; $r" python $PS/paper_replay.py --checkpoint $CK --num_envs 32 --tag replay_${c}_s$s --cond $c --seed $s \
    --out_dir $PD/runs $x --logs $LOGS --headless > $PD/runs/logs/replay_${c}_s$s.log 2>&1
  echo "$(date +%H:%M) replay $c seed $s: $(grep -c FALLS $PD/runs/logs/replay_${c}_s$s.log) segments"
}
ss() {  # cond seed R2S
  local c=$1 s=$2 r=$3
  [ -f $PD/runs/ss_${c}_s$s.json ] && return
  R2S="$EZ; $r" python $PS/paper_state_start.py --checkpoint $CK --tag ss_${c}_s$s --cond $c --seed $s \
    --out $PD/runs/ss_${c}_s$s.json --headless > $PD/runs/logs/ss_${c}_s$s.log 2>&1
  echo "$(date +%H:%M) state_start $c seed $s: $(grep 'SUMMARY pre-fall' $PD/runs/logs/ss_${c}_s$s.log)"
}
# state starts first (short): identified values, noise off / on (old noise as v1)
for s in $SEEDS; do
  ss present       $s "$P; $S1; $NO"
  ss present_tt    $s "$P; $S1; $TT_OLD"
  ss present_hp    $s "$PHP; $S1; $NO"
  ss present_hp_tt $s "$PHP; $S1; $TT_OLD"
done
# replays: 4 conditions x 3 seeds (present seed 0 with --raw for B)
for s in $SEEDS; do
  x=""; [ $s = 0 ] && x=--raw
  replay present       $s "$P; $S1; $NO" $x
  replay present_tt    $s "$P; $S1; $TT"
  replay present_hp    $s "$PHP; $S1; $NO"
  replay present_hp_tt $s "$PHP; $S1; $TT"
done
# sweep on the identified values, no noise (scale 1.0 = present)
for s in $SEEDS; do
  for c in 0.5 0.75 1.25 1.5; do replay psweep_c$c $s "$P; cfg.joint_series_compliance_scale_range=($c,$c); $NO"; done
done
# 12-02: rigid + replay torso noise (as present_tt, compliance 0), the rigid reference for the *_tt conditions
for s in $SEEDS; do replay rigid_tt $s "cfg.joint_series_compliance={}; $TT"; done
echo ALLDONE
