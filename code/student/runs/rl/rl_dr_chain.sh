#!/bin/bash
# DR-RLFT v1: rlft_t<seed>/final.pth (1e8 steps) -> +5e7 steps with wider PD-gain randomization (P 2.3-3.9, D 0.08-0.16; default
# P 2.5-3.5, D 0.09-0.11) via EXTRA_OVERRIDES; everything else identical to rl2_chain.sh (the control at matched steps).
# NAME=rlft_dr_t<seed>; checkpoints rlft_125M and final (150M); then IG eval (default IG) of both.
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
MODE=proprio_tactile_direct_ends_est; NAME=rlft_dr_t$SEED
PREV=$S/outputs/AllegroHandHora/objpose_${MODE}_rlft_t$SEED/stage1_nn
OUT=$S/outputs/AllegroHandHora/objpose_${MODE}_$NAME/stage1_nn
CLEAN="TACTILE_ALIGN_F TACTILE_CALIB TACTILE_RAND STUDENT_CHECKPOINT TRAIN_SEED CONTINUE_ITERS POSE_LOSS_WEIGHT RESERVOIR_CAPACITY PROPRIO_LEN GRAD_ACCUM TACTILE_FORCE NUM_ENVS HORIZON RLFT_INIT RLFT_STEPS RLFT_LR RLFT_LR_MAX RLFT_CRITIC_WARMUP RLFT_SAVE_EVERY RLFT_HORIZON RLFT_MINIBATCH RLFT_EPOCHS RLFT_STEP_OFFSET RLFT_KEEP_LOGSTD RLFT_RESUME_CRITIC RLFT_PPO_COEF RLFT_FIXED_LR REWARD_REBOUND_W EXTRA_OVERRIDES"
train() {
  echo "$(date '+%F %T') START train $NAME from $PREV/final.pth"
  ( unset $CLEAN
    export GPU=$G RUN_NAME=$NAME INPUT_MODE=$MODE TEACHER=$T TRAIN_SEED=$((100 + SEED)) NUM_ENVS=4096 HORIZON=16 \
      RLFT_INIT=$PREV/final.pth RLFT_RESUME_CRITIC=$PREV/final_critic.pth RLFT_KEEP_LOGSTD=1 RLFT_STEP_OFFSET=100007936 \
      RLFT_STEPS=5e7 RLFT_CRITIC_WARMUP=0 \
      EXTRA_OVERRIDES="task.env.randomization.randomizePGainLower=2.3 task.env.randomization.randomizePGainUpper=3.9 task.env.randomization.randomizeDGainLower=0.08 task.env.randomization.randomizeDGainUpper=0.16"
    if [ -n "$DRY" ]; then env | grep -E '^(GPU|RUN_NAME|INPUT_MODE|TRAIN_SEED|NUM_ENVS|HORIZON|RLFT_[A-Z_]+|EXTRA_OVERRIDES)=' | sed "s#$R#<repo>#" | sort | tr '\n' ' '; echo; exit 0; fi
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
evalck rlft_dr_t${SEED}_125M $OUT/rlft_125M.pth
evalck rlft_dr_t${SEED}_150M $OUT/final.pth
echo "$(date '+%F %T') CHAIN_DONE gpu$G $NAME"
