#!/bin/bash
# one replay of the v4 noise x compliance grid: grid_one.sh <s> <g> <seed> [tag_suffix]
# = paper_data/scripts/paper_replay.py (v1/v2, unchanged), 32 envs x 4 walk segments of Runs 1-3, as the v2 replays.
set -u
s=$1; g=$2; seed=$3; suf=${4:-}
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PS=/opt/isaac/projects/humanoid_sim/paper_data/scripts; PD=/opt/isaac/projects/humanoid_sim/paper_data/v4
L=/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_20261121_
CK=/opt/isaac/projects/humanoid_sim/logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
cd $WT
if [ "$s" = "0" ]; then C="cfg.joint_series_compliance={}"
else C="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'knee':0.0079,'ankle_roll':0.0057}; cfg.joint_series_compliance_scale_range=($s,$s)"; fi
N=$(python3 -c "g=$g; print(f'cfg.torso_torque_noise_std=({1.5*g!r},{2.0*g!r},{1.0*g!r}); cfg.torso_torque_noise_scale_range=(0.5,1.75)')")
tag=grid_s${s}_g${g}_s$seed$suf
[ -f $PD/runs/$tag.json ] && exit 0
R2S="cfg.est_z_offset_range=None; $C; $N" python $PS/paper_replay.py --checkpoint $CK --num_envs 32 --tag $tag --cond grid_s${s}_g$g --seed $seed \
  --out_dir $PD/runs --logs ${L}095329.csv ${L}095641.csv ${L}100031.csv --headless > $PD/runs/logs/$tag.log 2>&1
echo "$(date +%H:%M) $tag: $(grep -c FALLS $PD/runs/logs/$tag.log) segments, falls $(grep FALLS $PD/runs/logs/$tag.log | sed 's/.*.falls.: \([0-9]*\).*/\1/' | paste -sd+ | bc)"
