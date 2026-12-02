#!/bin/bash
# Local (no Slurm) version of evaluate.sbatch: Isaac Gym protocol evaluation of one student, eval seeds 42/43/44 x 64 episodes.
# Run from the student repo root inside its conda env. Use the same contact-channel variable as in training
# (TACTILE_ALIGN_F / TACTILE_CALIB / TACTILE_RAND), because the IG eval feeds the student the training-time channel.
#
# usage:
#   GPU=0 RUN_NAME=fT10_t0 INPUT_MODE=proprio_tactile_ends_est TEACHER=/path/to/teacher_705613_best_reward_86.48.pth \
#     [STUDENT_CHECKPOINT=/path/to/final.pth] [TACTILE_ALIGN_F=...] bash run_ig_eval_local.sh
# Output: runs/objpose_${INPUT_MODE}_pilot${RUN_NAME}_seed{42,43,44}_local.json (rotation reward, duration, ...), logs runs/eval_*.out
set -euo pipefail
cd "$(dirname "$0")"
: "${RUN_NAME:?}" "${INPUT_MODE:?}" "${TEACHER:?}"
CKPT="${STUDENT_CHECKPOINT:-$PWD/outputs/AllegroHandHora/objpose_${INPUT_MODE}_${RUN_NAME}/stage1_nn/final.pth}"
test -s "$CKPT"
mkdir -p runs/tmp
# TF: force-magnitude tactile channel iff INPUT_MODE ends with _force (single key for env, model, MuJoCo and analysis)
if [[ "${INPUT_MODE}" == *_force ]]; then export TACTILE_FORCE=1; else unset TACTILE_FORCE; fi
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PENSPIN_PROTOCOL_AUDIT=1 AUDIT_MODE=baseline TMPDIR="$PWD/runs/tmp"
for SEED in 42 43 44; do
  export TORCH_EXTENSIONS_DIR="$PWD/runs/torch_eval_${RUN_NAME}_${SEED}"
  export AUDIT_LABEL="objpose_${INPUT_MODE}_pilot${RUN_NAME}_seed${SEED}_local"
  python train.py task=AllegroHandHora headless=True seed="$SEED" test=True \
    train.algo=DemonTrain train.demon_path="$TEACHER" train.load_path="$CKPT" \
    train.ppo.output_name="AllegroHandHora/protocol_${AUDIT_LABEL}" \
    train.ppo.distill=True train.ppo.use_l1=True train.ppo.enable_latent_loss=False train.ppo.priv_info=False \
    train.ppo.proprio_mode=True train.ppo.proprio_len="${PROPRIO_LEN:-30}" ${PROPRIO_LEN:+task.env.hora.propHistoryLen=$PROPRIO_LEN} train.ppo.input_mode="${INPUT_MODE}" train.ppo.is_demon=True \
    task.env.numEnvs=64 task.env.numObservations=276 \
    task.env.randomForceProbScalar=0.25 task.env.rotation_axis=+z \
    task.env.reward.pencil_z_dist_penalty_scale=-1.0 task.env.forceScale=2 \
    task.env.randomization.obs_noise_t_scale=0.01 task.env.randomization.obs_noise_e_scale=0.02 \
    task.env.object.type=cylinder_pencil-5-7 task.env.genGraspCategory=pencil \
    task.env.privInfo.enable_obj_orientation=True task.env.privInfo.enable_ft_pos=True \
    task.env.privInfo.enable_obj_angvel=True task.env.privInfo.enable_tactile=True \
    task.env.randomization.randomizeScaleList=[0.29] task.env.grasp_cache_name=allegro_round_tip_thin \
    task.env.hora.point_cloud_sampled_dim=100 task.env.initPoseMode=low task.env.reset_height_threshold=0.605 \
    task.env.reward.angvelClipMax=0.5 task.env.enable_obj_ends=True wandb_activate=False ${EXTRA_OVERRIDES:-} > "runs/eval_${AUDIT_LABEL}.out" 2>&1
done
ls runs/objpose_${INPUT_MODE}_pilot${RUN_NAME}_seed4?_local*.json 2>/dev/null || echo "check runs/eval_*.out for the result JSON path"
