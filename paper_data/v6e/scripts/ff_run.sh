#!/bin/bash
# paper_data v6e: run foot_flat_v6e.py (52f82f6 foot_flat.py + npz output) on the 11-21 hard-floor logs. ff_run.sh <tag> [COMPL=0|1] [COMPL_SET]
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; PD=/opt/isaac/projects/humanoid_sim/paper_data/v6e; L=/opt/isaac/projects/humanoid_sim/data/real_logs/arti_h1_olaf_run_20261121_
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf COMPL=${2:-1}
[ -n "${3:-}" ] && export COMPL_SET=$3
export FF_NPZ=$PD/runs/foot_flat/$1.npz; cd $WT
python $PD/scripts/foot_flat_v6e.py --headless --logs ${L}095329.csv ${L}095641.csv ${L}100031.csv ${EXTRA:-} > $PD/runs/foot_flat/$1.log 2>&1
echo "$1 exit $?"; grep -A6 "^== " $PD/runs/foot_flat/$1.log
