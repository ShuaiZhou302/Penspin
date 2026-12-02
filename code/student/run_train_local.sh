#!/bin/bash
# Local (no Slurm) version of scratch.sbatch: one DAgger student training on one GPU, identical arguments.
# Run from the student repo root (upstream PenSpin 5035c52 + this code/student overlay), inside its conda env.
#
# usage:
#   GPU=0 RUN_NAME=fT10_t0 INPUT_MODE=proprio_tactile_ends_est TRAIN_SEED=0 \
#     TACTILE_ALIGN_F=$PWD/f_models/f_e2teacher_b10_s0.pt TEACHER=/path/to/teacher_705613_best_reward_86.48.pth \
#     bash run_train_local.sh
# Contact channel (tactile students only, at most one): TACTILE_ALIGN_F=<f .pt> | TACTILE_CALIB=<calib .npz> | TACTILE_RAND=1;
# none of them = raw Isaac Gym contact. INPUT_MODE=proprio for the proprioception-only student.
# EXTRA_OVERRIDES (optional): extra Hydra overrides appended to the command line (e.g. DR ranges); unset = unchanged command.
# Output: outputs/AllegroHandHora/objpose_${INPUT_MODE}_${RUN_NAME}/stage1_nn/final.pth, log runs/train_${RUN_NAME}.out
set -euo pipefail
cd "$(dirname "$0")"
: "${RUN_NAME:?}" "${INPUT_MODE:?}" "${TEACHER:?}"
test -s "$TEACHER"
mkdir -p runs/tmp outputs
# TF: force-magnitude tactile channel iff INPUT_MODE ends with _force (single key for env, model, MuJoCo and analysis)
if [[ "${INPUT_MODE}" == *_force ]]; then export TACTILE_FORCE=1; else unset TACTILE_FORCE; fi
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PENSPIN_DAGGER_CONTINUE=1
export TORCH_EXTENSIONS_DIR="$PWD/runs/torch_${RUN_NAME}" TMPDIR="$PWD/runs/tmp"
export CONTINUE_MODE=dagger
# All students in the paper tables use 400 rounds (9,830,400 labels). The upstream script default was 2401: always pass 400.
export CONTINUE_ITERS="${CONTINUE_ITERS:-400}"
export RESERVOIR_CAPACITY="${RESERVOIR_CAPACITY:-196608}"
python train.py task=AllegroHandHora headless=True seed="${TRAIN_SEED:-0}" test=False \
  train.algo=DemonTrain train.demon_path="$TEACHER" train.load_path=null \
  train.ppo.output_name="AllegroHandHora/objpose_${INPUT_MODE}_${RUN_NAME}" \
  train.ppo.distill=True train.ppo.use_l1=True train.ppo.enable_latent_loss=False train.ppo.priv_info=False \
  train.ppo.proprio_mode=True train.ppo.proprio_len="${PROPRIO_LEN:-30}" ${PROPRIO_LEN:+task.env.hora.propHistoryLen=$PROPRIO_LEN} train.ppo.input_mode="${INPUT_MODE}" train.ppo.is_demon=False \
  task.env.numEnvs="${NUM_ENVS:-48}" task.env.numObservations=276 \
  task.env.randomForceProbScalar=0.25 task.env.rotation_axis=+z \
  task.env.reward.pencil_z_dist_penalty_scale=-1.0 task.env.forceScale=2 \
  task.env.randomization.obs_noise_t_scale=0.01 task.env.randomization.obs_noise_e_scale=0.02 \
  task.env.object.type=cylinder_pencil-5-7 task.env.genGraspCategory=pencil \
  task.env.privInfo.enable_obj_orientation=True task.env.privInfo.enable_ft_pos=True \
  task.env.privInfo.enable_obj_angvel=True task.env.privInfo.enable_tactile=True \
  task.env.randomization.randomizeScaleList=[0.29] task.env.grasp_cache_name=allegro_round_tip_thin \
  task.env.hora.point_cloud_sampled_dim=100 task.env.initPoseMode=low task.env.reset_height_threshold=0.605 \
  task.env.reward.angvelClipMax=0.5 task.env.enable_obj_ends=True train.ppo.learning_rate=1e-3 train.ppo.horizon_length="${HORIZON:-512}" \
  train.ppo.minibatch_size=4096 train.ppo.mini_epochs=5 \
  wandb_activate=False ${EXTRA_OVERRIDES:-} > "runs/train_${RUN_NAME}.out" 2>&1
echo "done: outputs/AllegroHandHora/objpose_${INPUT_MODE}_${RUN_NAME}/stage1_nn/final.pth"
