source /opt/isaac/IsaacLab-main/.venv/bin/activate; export OMNI_KIT_ACCEPT_EULA=yes; cd /opt/isaac/projects/arti_h1_olaf
L=/opt/isaac/projects/humanoid_controller_olaf/arti_h1_olaf_run_20261121_; LOGS="${L}095329.csv ${L}095641.csv ${L}100031.csv"
W1=logs/skrl/olaf_walk/2026-11-20_15-40-44_ppo_torch/checkpoints/agent_480000.pt; S=scripts/real2sim/walk_replay/walk_replay.py
RAW=1 R2S='cfg.joint_series_compliance_scale_range=(0.75,0.75); cfg.torso_torque_noise_std=(1.5,2.0,1.0)' python $S --checkpoint $W1 --num_envs 32 --tag sig_c75tt --logs $LOGS --headless > logs/eval_1122/sig_c75tt.log 2>&1
RAW=1 R2S='cfg.joint_series_compliance_scale_range=(1.0,1.0); cfg.torso_torque_noise_std=(1.5,2.0,1.0)' python $S --checkpoint $W1 --num_envs 32 --tag sig_c100tt --logs $LOGS --headless > logs/eval_1122/sig_c100tt.log 2>&1
echo ALLDONE
