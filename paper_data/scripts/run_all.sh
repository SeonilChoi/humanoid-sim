#!/bin/bash
# paper_data runs (2026-11-30). Simulation code = arti_h1_olaf@52f82f6 (the 11-22 real2sim v2 analysis), via a git worktree.
# Policy = walk_10 agent_480000 (the policy of the 11-21 robot logs and of the 11-22 analysis).
#   bash paper_data/scripts/run_all.sh            (from the humanoid_sim repo root; ~4 h on one RTX 5070 Ti)
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6          # git -C /opt/isaac/projects/arti_h1_olaf worktree add --detach $WT 52f82f6
PD=/opt/isaac/projects/humanoid_sim/paper_data
L=/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_20261121_
LOGS="${L}095329.csv ${L}095641.csv ${L}100031.csv"
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
mkdir -p $PD/runs/logs
cd $WT
SEEDS="0 1 2"
# est_z DR (estimator height offset / drift) entered the code at 08:03 UTC on 11-22, after every 11-22 replay and
# state-start run that the manuscript cites; None removes it (env: hasattr(self, "est_z_off") is False)
EZ="cfg.est_z_offset_range=None"
NO="cfg.torso_torque_noise_std=(0.0,0.0,0.0)"
TT="cfg.torso_torque_noise_std=(1.5,2.0,1.0)"          # 52f82f6 default (manuscript "torso torque disturbances")
TT_OLD="cfg.torso_torque_noise_std=(2.0,2.5,2.0)"      # default when the 11-22 state-start runs were made
replay() {  # cond seed R2S [--raw]
  local c=$1 s=$2 r=$3 x=${4:-}
  [ -f $PD/runs/replay_${c}_s$s.json ] && return
  R2S="$EZ; $r" python $PD/scripts/paper_replay.py --checkpoint $CK --num_envs 32 --tag replay_${c}_s$s --cond $c --seed $s \
    --out_dir $PD/runs $x --logs $LOGS --headless > $PD/runs/logs/replay_${c}_s$s.log 2>&1
  echo "$(date +%H:%M) replay $c seed $s: $(grep -c FALLS $PD/runs/logs/replay_${c}_s$s.log) segments"
}
ss() {  # cond seed R2S
  local c=$1 s=$2 r=$3
  [ -f $PD/runs/ss_${c}_s$s.json ] && return
  R2S="$EZ; $r" python $PD/scripts/paper_state_start.py --checkpoint $CK --tag ss_${c}_s$s --cond $c --seed $s \
    --out $PD/runs/ss_${c}_s$s.json --headless > $PD/runs/logs/ss_${c}_s$s.log 2>&1
  echo "$(date +%H:%M) state_start $c seed $s: $(grep 'SUMMARY pre-fall' $PD/runs/logs/ss_${c}_s$s.log)"
}
# B (+ A from seed 0): 4 conditions x 3 seeds x (32 envs x 4 walk segments)
for s in $SEEDS; do
  x=""; [ $s = 0 ] && x=--raw
  replay rigid   $s "cfg.joint_series_compliance={}; $NO" $x
  replay comp1   $s "cfg.joint_series_compliance_scale_range=(1.0,1.0); $NO" $x
  replay comp1_tt  $s "cfg.joint_series_compliance_scale_range=(1.0,1.0); $TT"
  replay comp075_tt $s "cfg.joint_series_compliance_scale_range=(0.75,0.75); $TT"
done
# C: real pre-fall states, rigid / c x1, torso noise as on 11-22 (2.0, 2.5, 2.0) and off
for s in $SEEDS; do
  ss rigid_tt  $s "cfg.joint_series_compliance={}; $TT_OLD"
  ss comp1_tt  $s "cfg.joint_series_compliance_scale_range=(1.0,1.0); $TT_OLD"
  ss rigid     $s "cfg.joint_series_compliance={}; $NO"
  ss comp1     $s "cfg.joint_series_compliance_scale_range=(1.0,1.0); $NO"
  # exact 11-22 condition of the manuscript's 33 % (c x U(0.7, 1.3) per episode + old noise)
  ss orig1122_compl $s "cfg.joint_series_compliance_scale_range=(0.7,1.3); $TT_OLD"
done
# exact 11-22 condition of the manuscript's "29 of 128" (c x U(0.7, 1.3) per episode, no noise)
for s in $SEEDS; do replay orig1122_compl $s "cfg.joint_series_compliance_scale_range=(0.7,1.3); $NO"; done
# E: compliance scale sweep, no torso noise (scale 1.0 = B comp1)
for s in $SEEDS; do
  for c in 0.0 0.5 0.75 1.25; do replay sweep_c$c $s "cfg.joint_series_compliance_scale_range=($c,$c); $NO"; done
done
echo ALLDONE
