source /opt/isaac/IsaacLab-main/.venv/bin/activate; export OMNI_KIT_ACCEPT_EULA=yes; cd /opt/isaac/projects/arti_h1_olaf
L=/opt/isaac/projects/humanoid_controller_olaf/arti_h1_olaf_run_20261121_; LOGS="${L}095329.csv ${L}095641.csv ${L}100031.csv"
W1=logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt; S=scripts/real2sim/walk_replay/walk_replay.py
RAW=1 R2S='cfg.joint_series_compliance={}; cfg.torso_torque_noise_std=(0.0,0.0,0.0)' python $S --checkpoint $W1 --num_envs 32 --tag sig_rigid --logs $LOGS --headless > logs/eval_1122/sig_rigid.log 2>&1
RAW=1 R2S='cfg.torso_torque_noise_std=(0.0,0.0,0.0)' python $S --checkpoint $W1 --num_envs 32 --tag sig_compl --logs $LOGS --headless > logs/eval_1122/sig_compl.log 2>&1
echo ALLDONE
