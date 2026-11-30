source /opt/isaac/IsaacLab-main/.venv/bin/activate; export OMNI_KIT_ACCEPT_EULA=yes; cd /opt/isaac/projects/arti_h1_olaf
W1=logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt
S=scripts/real2sim/walk_replay/state_start.py
SS_OPENLOOP=1 R2S='cfg.joint_series_compliance={}' python $S --checkpoint $W1 --tag ol_rigid --horizon 1.0 --every 1.0 --per_start 4 --headless > logs/eval_1122/ol_rigid.log 2>&1
SS_OPENLOOP=1 python $S --checkpoint $W1 --tag ol_compl --horizon 1.0 --every 1.0 --per_start 4 --headless > logs/eval_1122/ol_compl.log 2>&1
python $S --checkpoint $W1 --tag cl_compl --headless > logs/eval_1122/cl_compl.log 2>&1
echo ALLDONE
