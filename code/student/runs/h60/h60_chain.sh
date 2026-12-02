#!/bin/bash
# H60: tacdirect with 60-frame proprio/tactile history. Same recipe as S3 tacdirect_t<seed> (B+tactile, raw contact, 400 rounds,
# pose weight 1.0, reservoir 196608, INPUT_MODE=proprio_tactile_direct_ends_est); only PROPRIO_LEN=60 differs
# (task.env.hora.propHistoryLen=60 + train.ppo.proprio_len=60, in both training and IG eval). NAME=h60_t<seed>.
# GRAD_ACCUM=2 (training only): 60-frame activations OOM a 24 GB 3090 at minibatch 4096; same minibatch/lr/updates, gradient
# accumulated over 2 x 2048 (memory only; K=1 vs K=2 gradients equal to 1.8e-14 in float64 with dropout off).
# usage: bash h60_chain.sh <gpu 0..3> <seed> [dry]
S=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # code/student
R=$(cd "$S/../.." && pwd)                                # repo root
source "$S/runs/local_env.sh"; source "$CONDA_SH"; conda activate "$IG_ENV"   # machine paths: runs/local_env.sh (not committed)
S=$R/code/student
T=$R/models/teacher_705613_best_reward_86.48.pth
cd "$S"
G=$1; SEED=$2; DRY=${3:-}
case $G in 0|1|2|3) ;; *) echo "gpu must be 0..3"; exit 2 ;; esac
case $SEED in 0|1|2) ;; *) echo "seed must be 0..2"; exit 2 ;; esac
MODE=proprio_tactile_direct_ends_est; NAME=h60_t$SEED
run() {
  local kind=$1 rc
  echo "$(date '+%F %T') START $kind $NAME mode=$MODE seed=$SEED proprio_len=60"
  (
    unset TACTILE_ALIGN_F TACTILE_CALIB TACTILE_RAND STUDENT_CHECKPOINT TRAIN_SEED CONTINUE_ITERS POSE_LOSS_WEIGHT RESERVOIR_CAPACITY PROPRIO_LEN GRAD_ACCUM
    export GPU=$G RUN_NAME=$NAME INPUT_MODE=$MODE TEACHER=$T PROPRIO_LEN=60
    if [ "$kind" = train ]; then export TRAIN_SEED=$SEED GRAD_ACCUM=2; fi
    if [ -n "$DRY" ]; then echo -n "  [$kind] "; env | grep -E '^(GPU|RUN_NAME|INPUT_MODE|TEACHER|TRAIN_SEED|POSE_LOSS_WEIGHT|RESERVOIR_CAPACITY|TACTILE_[A-Z_]+|STUDENT_CHECKPOINT|CONTINUE_ITERS|PROPRIO_LEN|GRAD_ACCUM)=' | sed "s#$R#<repo>#" | sort | tr '\n' ' '; echo; exit 0; fi
    if [ "$kind" = train ]; then bash run_train_local.sh; else bash run_ig_eval_local.sh; fi
  )
  rc=$?
  echo "$(date '+%F %T') END   $kind $NAME exit=$rc"
}
run train
run eval
echo "$(date '+%F %T') CHAIN_DONE gpu$G $NAME"
