#!/usr/bin/env bash
# paper_data v5 item 2 / 3: evaluation of every finished v5 policy (logs/skrl/olaf_walk_v5/*_v5_<pol>_s<seed>/checkpoints/agent_480000.pt).
#   bash paper_data/v5/scripts/run_eval_v5.sh [policy-run names, e.g. comp_s1 rigid_s1]   (default: all finished runs)
# Jobs run one after another (one evaluation process next to the training), skipped when the output exists.
# Evaluation seeds (different from the training seeds 1-3; the same for every policy, so policies are paired):
#   replays 1001, pre-fall starts 2001, readiness random commands 3001, switches 4001.
set -u
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"; D=paper_data/v5
source /opt/isaac/IsaacLab-main/.venv/bin/activate; export OMNI_KIT_ACCEPT_EULA=yes
OUT=$D/runs/eval; mkdir -p $OUT/logs
L=data/real_logs/arti_h1_olaf_run_
LOGS="${L}20261121_095329.csv ${L}20261121_095641.csv ${L}20261121_100031.csv ${L}20261201_180211.csv ${L}20261201_182228.csv"
# pre-fall starts: real fall = first row with IMU tilt > 30 deg in a walk segment; starts 3.0, 2.5, ..., 0.5 s before it
SSAT=$(python - <<'P'
import numpy as np, pandas as pd
L = "data/real_logs/arti_h1_olaf_run_"; out = []
for f in ("20261121_095329", "20261121_095641", "20261121_100031", "20261201_180211", "20261201_182228"):
    d = pd.read_csv(f"{L}{f}.csv", usecols=["t", "olaf_walk", "imu_qw", "imu_qx", "imu_qy", "imu_qz"]); w = d.olaf_walk.values
    ch = np.r_[0, np.flatnonzero(np.diff(w)) + 1, len(d)]
    for a, b in zip(ch[:-1], ch[1:]):
        if w[a] != 1: continue
        x = d.iloc[a:b]; qx, qy = x.imu_qx.values, x.imu_qy.values; n2 = (x[["imu_qw", "imu_qx", "imu_qy", "imu_qz"]].values ** 2).sum(1)
        i = np.flatnonzero(np.degrees(np.arccos(np.clip(1 - 2 * (qx * qx + qy * qy) / n2, -1, 1))) > 30)
        if len(i): tf = x.t.values[i[0]]; out += [f"{f[-6:]}:{tf - dt:.4f}" for dt in np.arange(3.0, 0.49, -0.5)]
print(",".join(out))
P
)
echo "pre-fall starts: $SSAT"
STAND=logs/skrl/olaf_stand/2026-11-20_13-25-38_ppo_torch/checkpoints/agent_72000.pt   # stand_07 = the robot's stand_model_file
T2CFG="cfg.joint_series_compliance={'hip_roll':0.0130,'ankle_pitch':0.0134,'knee':0.0079,'ankle_roll':0.0057,'hip_pitch':0.0}; cfg.joint_series_compliance_scale_range=(1.0,1.0); cfg.joint_series_compliance_per_joint_scale=False; cfg.torso_torque_noise_std=(1.5,2.0,1.0); cfg.torso_torque_noise_scale_range=(0.5,1.75)"
NAMES=${*:-$(ls -d logs/skrl/olaf_walk_v5/*_v5_*_s* 2>/dev/null | sed 's/.*_v5_//')}
for nm in $NAMES; do
  CK=$(ls logs/skrl/olaf_walk_v5/*_v5_${nm}/checkpoints/agent_480000.pt 2>/dev/null | head -1)
  [ -n "$CK" ] || { echo "$(date +%H:%M) $nm: not finished, skipped"; continue; }
  for T in T1 T2 T3 T4 T5; do
    o=$OUT/replay_${nm}_${T}.json
    [ -f $o ] || { python $D/scripts/eval_replay_v5.py --checkpoint $CK --test $T --seed 1001 --envs_per_seg 32 --out $o --headless > $OUT/logs/replay_${nm}_${T}.log 2>&1
                   echo "$(date +%H:%M) replay $nm $T: $(grep FALLS $OUT/logs/replay_${nm}_${T}.log | cut -c1-20)"; }
    o=$OUT/prefall_${nm}_${T}.json
    [ -f $o ] || { FALL_SCENE_NO_RESET=1 NO_REC600=1 SS_AT=$SSAT python $D/scripts/eval_prefall_v5.py --checkpoint $CK --test $T --seed 2001 --cond $nm \
                     --per_start 64 --max_envs 640 --horizon 3.5 --out $o --rec $OUT/prefall_${nm}_${T}.npz --logs $LOGS --headless > $OUT/logs/prefall_${nm}_${T}.log 2>&1
                   echo "$(date +%H:%M) prefall $nm $T: $(grep -c '  PRE' $OUT/logs/prefall_${nm}_${T}.log) starts"; }
  done
done
# readiness (item 3): only the policy runs listed in runs/readiness_select.txt (written by make_tables_v5.py from the rule in README)
if [ -f $D/runs/readiness_select.txt ]; then
  for nm in $(cat $D/runs/readiness_select.txt); do
    CK=$(ls logs/skrl/olaf_walk_v5/*_v5_${nm}/checkpoints/agent_480000.pt | head -1)
    o=$OUT/random600_${nm}_T2.json
    [ -f $o ] || { python $D/scripts/eval_replay_v5.py --checkpoint $CK --test T2 --seed 3001 --random_cmd_s 600 --random_envs 64 --out $o --headless > $OUT/logs/random600_${nm}.log 2>&1
                   echo "$(date +%H:%M) random600 $nm: $(grep FALLS $OUT/logs/random600_${nm}.log | cut -c1-20)"; }
    o=$OUT/switch_${nm}_T2
    [ -f $o/result.txt ] || { V5_CFG="$T2CFG" python $D/scripts/eval_switch_v5.py --walk_ckpt $CK --stand_ckpt $STAND --num_envs 256 --seed 4001 --out $o --headless > $OUT/logs/switch_${nm}.log 2>&1
                   echo "$(date +%H:%M) switch $nm: $(grep -h 'stage' $o/result.txt | tr '\n' ' ' | cut -c1-200)"; }
  done
fi
echo EVALDONE
