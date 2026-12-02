#!/bin/bash
# imu_fix renders with the v2 / v3 / v3c render scripts and rules, on the re-run records:
#  v3  : Run 5 main t0, env 0, rigid and present (as v3 render_v3.sh: 8 azimuths, stills + mp4)
#  v3c : envs from imu_fix/v3c/render_select.json (the v3c rule), starts -1.50 / -1.00, azimuths 45 / 30 / 60
#  v2 D: present = the env that falls first (the v2 rule), rigid = the same env index; if no present env falls, env 0
set -u
WT=/opt/isaac/projects/arti_h1_olaf_52f82f6; F=/opt/isaac/projects/humanoid_sim/paper_data/v5/imu_fix
source /opt/isaac/IsaacLab-main/.venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=yes OLAF_WT=$WT PYTHONPATH=$WT/source/arti_h1_olaf
bash $F/v3/scripts/render_v3.sh
cd $WT
for st in -1.50 -1.00; do
  [ $st = -1.50 ] && RT="-1.50,-1.00,-0.50,-0.25,0.00,0.50" || RT="-1.00,-0.50,-0.25,0.00,0.50"
  for c in present rigid; do
    for e in $(python -c "import json; print(' '.join(map(str, json.load(open('$F/v3c/render_select.json'))['$st']['$c'])))"); do
      n=run5_s${st}_${c}_env$e
      python $F/v3c/scripts/render_v3c.py fall --rec $F/v3c/runs/run5_s${st}_$c.npz --env $e --out_prefix $F/v3c/render/$n --r_times=$RT > $F/v3c/render/render_$n.log 2>&1
      grep -E "WROTE|Error" $F/v3c/render/render_$n.log | tail -1
    done
  done
done
E=$(python -c "
import json; r=json.load(open('$F/v2/runs/fall_scene_present.json'))[0]; f=[(t, i) for i, t in zip([i for i, x in enumerate(r['sim_fell_env']) if x], r['sim_fall_s'])]
print(min(f)[1] if f else 0)")
echo "v2 D render env $E"
for c in rigid present; do
  python $F/v2/scripts/render_sim.py fall --rec $F/v2/runs/fall_scene_$c.npz --env $E --out_prefix $F/v2/render/fall_$c > $F/v2/render/render_fall_$c.log 2>&1
  grep -E "WROTE|Error" $F/v2/render/render_fall_$c.log | tail -1
done
echo RENDERDONE
