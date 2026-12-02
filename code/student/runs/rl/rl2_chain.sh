#!/bin/bash
# RLFT continuation: rlft_t<seed>/final.pth (1e8 steps) -> another 1e8 steps with the same config (beta stays 0.1), keeping the
# learned logstd and the trained critic/normalizers (RLFT_RESUME_CRITIC), no critic warm-up, fresh Adam (moments were not saved),
# env seed 100+seed. NAME=rlft2_t<seed>; checkpoints rlft_125M/150M/175M/final(200M); then IG eval of each.
# Machine-specific conda paths come from code/student/runs/local_env.sh (CONDA_SH, IG_ENV; not committed).
# usage: bash rl2_chain.sh <gpu 0..3> <seed 0..2> [dry]
S=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
R=$(cd "$S/../.." && pwd)
source "$S/runs/local_env.sh"; source "$CONDA_SH"; conda activate "$IG_ENV"
T=$R/models/teacher_705613_best_reward_86.48.pth
cd "$S"
G=$1; SEED=$2; DRY=${3:-}
case $G in 0|1|2|3) ;; *) echo "gpu must be 0..3"; exit 2 ;; esac
case $SEED in 0|1|2) ;; *) echo "seed must be 0..2"; exit 2 ;; esac
MODE=proprio_tactile_direct_ends_est; NAME=rlft2_t$SEED
PREV=$S/outputs/AllegroHandHora/objpose_${MODE}_rlft_t$SEED/stage1_nn
OUT=$S/outputs/AllegroHandHora/objpose_${MODE}_$NAME/stage1_nn
CLEAN="TACTILE_ALIGN_F TACTILE_CALIB TACTILE_RAND STUDENT_CHECKPOINT TRAIN_SEED CONTINUE_ITERS POSE_LOSS_WEIGHT RESERVOIR_CAPACITY PROPRIO_LEN GRAD_ACCUM TACTILE_FORCE NUM_ENVS HORIZON RLFT_INIT RLFT_STEPS RLFT_LR RLFT_LR_MAX RLFT_CRITIC_WARMUP RLFT_SAVE_EVERY RLFT_HORIZON RLFT_MINIBATCH RLFT_EPOCHS RLFT_STEP_OFFSET RLFT_KEEP_LOGSTD RLFT_RESUME_CRITIC RLFT_PPO_COEF"
train() {
  echo "$(date '+%F %T') START train $NAME from $PREV/final.pth"
  ( unset $CLEAN
    export GPU=$G RUN_NAME=$NAME INPUT_MODE=$MODE TEACHER=$T TRAIN_SEED=$((100 + SEED)) NUM_ENVS=4096 HORIZON=16 \
      RLFT_INIT=$PREV/final.pth RLFT_RESUME_CRITIC=$PREV/final_critic.pth RLFT_KEEP_LOGSTD=1 RLFT_STEP_OFFSET=100007936 \
      RLFT_STEPS=1e8 RLFT_CRITIC_WARMUP=0
    if [ -n "$DRY" ]; then env | grep -E '^(GPU|RUN_NAME|INPUT_MODE|TRAIN_SEED|NUM_ENVS|HORIZON|RLFT_[A-Z_]+)=' | sed "s#$R#<repo>#" | sort | tr '\n' ' '; echo; exit 0; fi
    bash run_train_local.sh )
  echo "$(date '+%F %T') END   train $NAME exit=$?"
}
evalck() {  # $1 = label, $2 = checkpoint
  echo "$(date '+%F %T') START eval $1 ckpt=$2"
  ( unset $CLEAN
    export GPU=$G RUN_NAME=$1 INPUT_MODE=$MODE TEACHER=$T STUDENT_CHECKPOINT=$2
    if [ -n "$DRY" ]; then echo "  [eval] RUN_NAME=$1 STUDENT_CHECKPOINT=${2/$R/<repo>}"; exit 0; fi
    bash run_ig_eval_local.sh )
  echo "$(date '+%F %T') END   eval $1 exit=$?"
}
train
for M in 125 150 175; do evalck rlft_t${SEED}_${M}M $OUT/rlft_${M}M.pth; done
evalck rlft_t${SEED}_200M $OUT/final.pth
echo "$(date '+%F %T') CHAIN_DONE gpu$G $NAME"
