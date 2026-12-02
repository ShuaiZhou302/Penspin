#!/bin/bash
# S3 seed replication. Same recipe as S1 raw_t0_local / S2 tacdirect_t0 (B+tactile, raw contact, 400 rounds, pose weight 1.0,
# reservoir 196608); only TRAIN_SEED differs. arm=raw -> INPUT_MODE=proprio_tactile_ends_est, NAME=raw_t<seed>_local;
# arm=tacdirect -> INPUT_MODE=proprio_tactile_direct_ends_est, NAME=tacdirect_t<seed>;
# arm=ckpt -> eval only of the teammate's cluster checkpoint models/students/btactile_t<seed>_*.pth, NAME=check_btactile_t<seed>.
# usage: bash s3_chain.sh <gpu 0..3> <raw|tacdirect|ckpt> <seed> [dry]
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
raw)       MODE=proprio_tactile_ends_est;        NAME=raw_t${SEED}_local ;;
tacdirect) MODE=proprio_tactile_direct_ends_est; NAME=tacdirect_t$SEED ;;
ckpt)      MODE=proprio_tactile_ends_est;        NAME=check_btactile_t$SEED; CK=$(ls $R/models/students/btactile_t${SEED}_*.pth) ;;
*) echo "arm must be raw|tacdirect|ckpt"; exit 2 ;;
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
if [ "$ARM" != ckpt ]; then run train; fi
run eval
echo "$(date '+%F %T') CHAIN_DONE gpu$G $NAME"
