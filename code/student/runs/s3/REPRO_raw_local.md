# Local B+tactile ("raw") student: exact training recipe, for comparison with the cluster runs (758850 / 772991 / 772994)

## Results (Isaac Gym protocol eval, eval seeds 42/43/44 x 64, mean_rotation_reward_after_warmup)
| run | train seed | code | IG per eval seed | mean |
|---|---|---|---|---|
| raw_t0_local (S1) | 0 | 236ee23 | 26.72 / 32.74 / 30.49 | 29.98 |
| raw_t1_local (S3) | 1 | fd03e1c | 29.60 / 40.74 / 34.75 | 35.03 |
| raw_t2_local (S3) | 2 | fd03e1c | 35.86 / 38.85 / 31.61 | 35.44 |
| 3-seed mean | | | | 33.48 |
| teammate ckpts btactile_t0/t1/t2 evaluated HERE (same eval script) | | | 45.12 / 44.29 / 39.92 | 43.11 (cluster: 42.9) |
=> our eval reproduces the cluster checkpoints' scores; the ~10-point gap is in TRAINING, not evaluation.
Training log, last rounds (raw_t1_local, round 400): loss_l1_sum 1.997, pose_l1_cm 2.073, rollout_l1_sum 2.070.

## Command (no Slurm). Chain: code/student/runs/s1/s1_chain.sh (t0), runs/s3/s3_chain.sh <gpu> raw <seed> (t1, t2)
Environment variables set by the chain (everything else unset: TACTILE_ALIGN_F TACTILE_CALIB TACTILE_RAND STUDENT_CHECKPOINT
CONTINUE_ITERS POSE_LOSS_WEIGHT RESERVOIR_CAPACITY):
  GPU=<0..3> RUN_NAME=raw_t<seed>_local INPUT_MODE=proprio_tactile_ends_est TRAIN_SEED=<seed>
  TEACHER=<repo>/models/teacher_705613_best_reward_86.48.pth
then: cd code/student && bash run_train_local.sh   (file at commit 236ee23 / fd03e1c, identical to origin/main 92aee64), which sets
  CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PENSPIN_DAGGER_CONTINUE=1 CONTINUE_MODE=dagger
  CONTINUE_ITERS=400 RESERVOIR_CAPACITY=196608 TORCH_EXTENSIONS_DIR=runs/torch_$RUN_NAME TMPDIR=runs/tmp
and runs:
  python train.py task=AllegroHandHora headless=True seed=$TRAIN_SEED test=False \
    train.algo=DemonTrain train.demon_path=$TEACHER train.load_path=null \
    train.ppo.output_name=AllegroHandHora/objpose_${INPUT_MODE}_${RUN_NAME} \
    train.ppo.distill=True train.ppo.use_l1=True train.ppo.enable_latent_loss=False train.ppo.priv_info=False \
    train.ppo.proprio_mode=True train.ppo.proprio_len=30 train.ppo.input_mode=$INPUT_MODE train.ppo.is_demon=False \
    task.env.numEnvs=48 task.env.numObservations=276 task.env.randomForceProbScalar=0.25 task.env.rotation_axis=+z \
    task.env.reward.pencil_z_dist_penalty_scale=-1.0 task.env.forceScale=2 \
    task.env.randomization.obs_noise_t_scale=0.01 task.env.randomization.obs_noise_e_scale=0.02 \
    task.env.object.type=cylinder_pencil-5-7 task.env.genGraspCategory=pencil \
    task.env.privInfo.enable_obj_orientation=True task.env.privInfo.enable_ft_pos=True \
    task.env.privInfo.enable_obj_angvel=True task.env.privInfo.enable_tactile=True \
    task.env.randomization.randomizeScaleList=[0.29] task.env.grasp_cache_name=allegro_round_tip_thin \
    task.env.hora.point_cloud_sampled_dim=100 task.env.initPoseMode=low task.env.reset_height_threshold=0.605 \
    task.env.reward.angvelClipMax=0.5 task.env.enable_obj_ends=True train.ppo.learning_rate=1e-3 train.ppo.horizon_length=512 \
    train.ppo.minibatch_size=4096 train.ppo.mini_epochs=5 wandb_activate=False
Full resolved Hydra config as printed by train.py: runs/s3/raw_t1_local_resolved_config.yaml (raw_t0 differs only in seed and output_name).

## Code identity (training path)
Branch yuan. S1 raw_t0_local ran at 236ee23; S3 raw_t1/t2 at fd03e1c (fd03e1c only adds the tacdirect mode; raw mode bit-identical, CPU-checked).
Non-asset code differences vs origin/main 92aee64 at 236ee23: export_teacher.py, record_replay.py, record.sbatch (new files, not imported in training),
demon.py +3 lines in test() gated by PENSPIN_RECORD=1. code/student/assets/ and cache/ were ADDED by us from upstream PenSpin 5035c52 (commit 617085d)
-- worth checking against the cluster's assets/cache (hashes below).

## Software / hardware
Python 3.8.20, torch 2.2.2+cu121 (CUDA 12.1, cuDNN 8902), isaacgym 1.0rc4 (Preview 4), numpy 1.22.4, hydra-core 1.3.7, omegaconf 2.3.1, gym 0.26.2,
scipy 1.10.1. GPU NVIDIA GeForce RTX 3090 (24 GB), driver 535.309.01. One run per GPU; 4 runs in parallel on GPUs 0-3 of one machine.

## sha256
518626824ee23632b6c49cc3dd439dd09bc0c3b9679e14b82cccdec600c81e23  models/teacher_705613_best_reward_86.48.pth
a52bd3bad1ab27b2fc03a012337ccf1546a39f5f16cc438c75aae783ae025128  code/student/assets/round_tip/allegro_hand_right_fsr_round_dense.urdf
6e428bdfb0a38502a13cf9ed6938e61797b8d192bc7c5944ccf119b00a419635  code/student/cache/allegro_round_tip_thin/pencil/s028_50k.npy
0ff1e933d814fdd2c953160c876954b63610a172b814c2a5a73d7e0d82bbcdbe  code/student/cache/allegro_round_tip_thin/pencil/s029_50k.npy
2f0ffa5e8b05c3de1b048d186d957d06b8a6e67bd3c5942e2784ec9c95aca87a  code/student/run_train_local.sh (at 236ee23 = S1 raw_t0_local)
5417bf4d58ad0ea7aaa2b1c813ed59ac8c81ecaa9b9999bb7c3cbb14e13f7d1d  code/student/run_ig_eval_local.sh (at 236ee23 = S1 raw_t0_local)
176a5c4a85bb0080b2efd84d2ff575db0dcad63ddbfb110dbfe914b6a29a907d  code/student/dagger_train.py (at 236ee23 = S1 raw_t0_local)
b07a516683e127f42b45b70c8f9ac8b50d66581d586731bbf87865cbf057849f  code/student/penspin/algo/models/models.py (at 236ee23 = S1 raw_t0_local)
bb0cdd4c91fc69abace75cbbb2f5a95aead89eac163103b1fd07061b444817a1  code/student/penspin/algo/models/block.py (at 236ee23 = S1 raw_t0_local)
e7d2ca337df822cc5b6b8182a7a023babdb025ae7d5f5fb8e486b11546fc099e  code/student/penspin/tasks/allegro_hand_hora.py (at 236ee23 = S1 raw_t0_local)
b944f64f0f4eb50584811ffa23ec2c6758309538f8b5ba8ed03da8aeb028cbf4  code/student/penspin/tasks/base/vec_task.py (at 236ee23 = S1 raw_t0_local)
300f281a3d1232584cfd94de0d04be93b33207d17609355a42ec562b263f9771  code/student/configs/task/AllegroHandHora.yaml (at 236ee23 = S1 raw_t0_local)
b4b554a2ac76747a648201cb58fe3d5ca1a54a32891f366b5263c0ad715ee82e  code/student/configs/train/AllegroHandHora.yaml (at 236ee23 = S1 raw_t0_local)
