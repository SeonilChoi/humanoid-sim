#!/bin/bash
# imu_fix: all real-state-start experiments of v1-v4 again with the IMU-fill copies (sequential), then the tables.
F=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix
echo "$(date '+%m-%d %H:%M') start"
bash $F/v3/scripts/run_v3.sh; bash $F/v3c/scripts/run_v3c.sh; bash $F/v4/scripts/run_paired.sh; bash $F/v4/scripts/run_short.sh
bash $F/v1/scripts/run_fix_v1.sh; bash $F/v2/scripts/run_fix_v2.sh
PY=/opt/isaac/IsaacLab-main/.venv/bin/python
$PY $F/v3/scripts/make_tables_v3.py > $F/v3/make_tables.log 2>&1; $PY $F/v3c/scripts/make_tables_v3c.py > $F/v3c/make_tables.log 2>&1
$PY $F/v4/scripts/make_paired_v4.py > $F/v4/make_paired.log 2>&1; $PY $F/v4/scripts/make_short_v4.py > $F/v4/make_short.log 2>&1
echo "$(date '+%m-%d %H:%M') FIXDONE"
