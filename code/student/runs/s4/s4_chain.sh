#!/bin/bash
# S4 token-embedding arms on the tacdirect base (same recipe as S3 tacdirect_t*: B+tactile, raw contact, 400 rounds, pose weight 1.0,
# reservoir 196608); only INPUT_MODE differs from tacdirect. arm=emb -> proprio_tactile_direct_ends_est_emb, NAME=emb_t<seed>;
# arm=xmod -> proprio_tactile_direct_ends_est_xmod, NAME=xmod_t<seed>. Train then IG eval (seeds 42/43/44 x 64).
# usage: bash s4_chain.sh <gpu 0..3> <emb|xmod> <seed> [dry]
S=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # code/student
R=$(cd "$S/../.." && pwd)                                # repo root
source "$S/runs/local_env.sh"; source "$CONDA_SH"; conda activate "$IG_ENV"   # machine paths: runs/local_env.sh (not committed)
S=$R/code/student
T=$R/models/teacher_705613_best_reward_86.48.pth
cd "$S"
G=$1; ARM=$2; SEED=$3; DRY=${4:-}
case $G in 0|1|2|3) ;; *) echo "gpu must be 0..3"; exit 2 ;; esac
case $SEED in 0|1|2) ;; *) echo "seed must be 0..2"; exit 2 ;; esac
CK=
case $ARM in
emb)  MODE=proprio_tactile_direct_ends_est_emb;  NAME=emb_t$SEED ;;
xmod) MODE=proprio_tactile_direct_ends_est_xmod; NAME=xmod_t$SEED ;;
*) echo "arm must be emb|xmod"; exit 2 ;;
esac
run() {
  local kind=$1 rc
  echo "$(date '+%F %T') START $kind $NAME mode=$MODE seed=$SEED"
  (
    unset TACTILE_ALIGN_F TACTILE_CALIB TACTILE_RAND STUDENT_CHECKPOINT TRAIN_SEED CONTINUE_ITERS POSE_LOSS_WEIGHT RESERVOIR_CAPACITY
    export GPU=$G RUN_NAME=$NAME INPUT_MODE=$MODE TEACHER=$T
    if [ "$kind" = train ]; then export TRAIN_SEED=$SEED; fi
    if [ -n "$CK" ]; then export STUDENT_CHECKPOINT=$CK; fi
    if [ -n "$DRY" ]; then echo -n "  [$kind] "; env | grep -E '^(GPU|RUN_NAME|INPUT_MODE|TEACHER|TRAIN_SEED|POSE_LOSS_WEIGHT|RESERVOIR_CAPACITY|TACTILE_[A-Z_]+|STUDENT_CHECKPOINT|CONTINUE_ITERS)=' | sed "s#$R#<repo>#" | sort | tr '\n' ' '; echo; exit 0; fi
    if [ "$kind" = train ]; then bash run_train_local.sh; else bash run_ig_eval_local.sh; fi
  )
  rc=$?
  echo "$(date '+%F %T') END   $kind $NAME exit=$rc"
}
run train
run eval
echo "$(date '+%F %T') CHAIN_DONE gpu$G $NAME"
