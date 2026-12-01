#!/bin/bash
# TF common-state set (force channel stored; the binary driver reads force>0): pw01_t0 (30-frame proprio_tactile_ends_est student, trained by none of tacdirect/h60) drives the
# training env (run_train_local.sh settings, env seed 5, 30 frames); teacher labels; 48 envs x 2048 steps; no training.
# usage: bash collect_common.sh <gpu 0..3>
S=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # code/student
R=$(cd "$S/../.." && pwd)                                # repo root
source "$S/runs/local_env.sh"; source "$CONDA_SH"; conda activate "$IG_ENV"   # machine paths: runs/local_env.sh (not committed)
S=$R/code/student
cd "$S"
G=$1; case $G in 0|1|2|3) ;; *) echo "gpu must be 0..3"; exit 2 ;; esac
unset TACTILE_ALIGN_F TACTILE_CALIB TACTILE_RAND STUDENT_CHECKPOINT CONTINUE_ITERS POSE_LOSS_WEIGHT RESERVOIR_CAPACITY PROPRIO_LEN GRAD_ACCUM
export GPU=$G RUN_NAME=common_tf_pw01 INPUT_MODE=proprio_tactile_direct_ends_est_force TEACHER=$R/models/teacher_705613_best_reward_86.48.pth \
  TRAIN_SEED=5 COMMON_SET_OUT=$S/runs/tf/common_set_pw01_t0_force.pt \
  COMMON_SET_POLICY=$S/outputs/AllegroHandHora/objpose_proprio_tactile_ends_est_pw01_t0/stage1_nn/final.pth \
  COMMON_SET_POLICY_MODE=proprio_tactile_ends_est COMMON_SET_STEPS=2048
echo "$(date '+%F %T') START collect"
bash run_train_local.sh; rc=$?
echo "$(date '+%F %T') END collect exit=$rc"
