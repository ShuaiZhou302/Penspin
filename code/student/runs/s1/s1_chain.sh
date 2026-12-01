#!/bin/bash
# S1 screening: student distillation gap in IG. One GPU per chain: train (B+tactile recipe, raw contact, seed 0, 400 rounds)
# -> IG eval (seeds 42/43/44 x 64). Each arm differs from the local control raw_t0_local by exactly one env variable.
# usage: bash s1_chain.sh <gpu 0..3> [dry]
S=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # code/student
R=$(cd "$S/../.." && pwd)                                # repo root
source "$S/runs/local_env.sh"; source "$CONDA_SH"; conda activate "$IG_ENV"   # machine paths: runs/local_env.sh (not committed)
S=$R/code/student
T=$R/models/teacher_705613_best_reward_86.48.pth
TAC=proprio_tactile_ends_est
cd "$S"
G=$1; DRY=${2:-}
case $G in
0) NAME=raw_t0_local; EXTRA=() ;;                          # control: identical to B+tactile t0 (758850) recipe
1) NAME=pw01_t0;      EXTRA=(POSE_LOSS_WEIGHT=0.1) ;;      # pose-loss weight 1.0 -> 0.1
2) NAME=pw0_t0;       EXTRA=(POSE_LOSS_WEIGHT=0) ;;        # pose-loss weight 1.0 -> 0
3) NAME=res4x_t0;     EXTRA=(RESERVOIR_CAPACITY=786432) ;; # DAgger reservoir 196608 -> 786432
*) echo "gpu must be 0..3"; exit 2 ;;
esac
run() {
  local kind=$1 rc
  echo "$(date '+%F %T') START $kind $NAME ${EXTRA[*]}"
  (
    unset TACTILE_ALIGN_F TACTILE_CALIB TACTILE_RAND STUDENT_CHECKPOINT TRAIN_SEED CONTINUE_ITERS POSE_LOSS_WEIGHT RESERVOIR_CAPACITY
    export GPU=$G RUN_NAME=$NAME INPUT_MODE=$TAC TEACHER=$T
    for kv in "${EXTRA[@]}"; do export "$kv"; done
    if [ "$kind" = train ]; then export TRAIN_SEED=0; fi
    if [ -n "$DRY" ]; then env | grep -E '^(GPU|RUN_NAME|INPUT_MODE|TEACHER|TRAIN_SEED|POSE_LOSS_WEIGHT|RESERVOIR_CAPACITY|TACTILE_[A-Z_]+|STUDENT_CHECKPOINT|CONTINUE_ITERS)=' | sort | tr '\n' ' '; echo; exit 0; fi
    if [ "$kind" = train ]; then bash run_train_local.sh; else bash run_ig_eval_local.sh; fi
  )
  rc=$?
  echo "$(date '+%F %T') END   $kind $NAME exit=$rc"
}
run train
run eval
echo "$(date '+%F %T') CHAIN_DONE gpu$G"
