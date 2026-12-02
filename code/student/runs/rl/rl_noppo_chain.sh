#!/bin/bash
# RLFT attribution control (RLFT_PPO_COEF=0): identical to rl_chain.sh (RLFT from S3 tacdirect_t<seed>, 4096 envs x horizon 16, 1e8 steps,
# same Gaussian sampling noise, beta schedule, pose loss, critic) except: PPO actor loss off, lr fixed at 1e-5 (RLFT_FIXED_LR=1; the KL
# rule would pin lr at 1e-6 without PPO, see rl_finetune.py). NAME=rlft_noppo_t<seed>.
# Then IG eval (seeds 42/43/44 x 64) of the 25M/50M/75M checkpoints and final (the init = tacdirect_t<seed> IG JSONs exist from S3).
# usage: bash rl_chain.sh <gpu 0..3> <seed 0..2> [dry]
S=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # code/student
R=$(cd "$S/../.." && pwd)                                # repo root
source "$S/runs/local_env.sh"; source "$CONDA_SH"; conda activate "$IG_ENV"   # machine paths: runs/local_env.sh (not committed)
S=$R/code/student
T=$R/models/teacher_705613_best_reward_86.48.pth
cd "$S"
G=$1; SEED=$2; DRY=${3:-}
case $G in 0|1|2|3) ;; *) echo "gpu must be 0..3"; exit 2 ;; esac
case $SEED in 0|1|2) ;; *) echo "seed must be 0..2"; exit 2 ;; esac
MODE=proprio_tactile_direct_ends_est; NAME=rlft_noppo_t$SEED
INIT=$S/outputs/AllegroHandHora/objpose_${MODE}_tacdirect_t$SEED/stage1_nn/final.pth
OUT=$S/outputs/AllegroHandHora/objpose_${MODE}_$NAME/stage1_nn
CLEAN="TACTILE_ALIGN_F TACTILE_CALIB TACTILE_RAND STUDENT_CHECKPOINT TRAIN_SEED CONTINUE_ITERS POSE_LOSS_WEIGHT RESERVOIR_CAPACITY PROPRIO_LEN GRAD_ACCUM TACTILE_FORCE NUM_ENVS HORIZON RLFT_INIT RLFT_STEPS RLFT_LR RLFT_LR_MAX RLFT_CRITIC_WARMUP RLFT_SAVE_EVERY RLFT_HORIZON RLFT_MINIBATCH RLFT_EPOCHS RLFT_STEP_OFFSET RLFT_KEEP_LOGSTD RLFT_RESUME_CRITIC RLFT_PPO_COEF RLFT_FIXED_LR REWARD_REBOUND_W"
train() {
  echo "$(date '+%F %T') START train $NAME init=$INIT"
  ( unset $CLEAN
    export GPU=$G RUN_NAME=$NAME INPUT_MODE=$MODE TEACHER=$T TRAIN_SEED=$SEED NUM_ENVS=4096 HORIZON=16 RLFT_INIT=$INIT RLFT_STEPS=1e8 RLFT_PPO_COEF=0 RLFT_FIXED_LR=1
    if [ -n "$DRY" ]; then env | grep -E '^(GPU|RUN_NAME|INPUT_MODE|TRAIN_SEED|NUM_ENVS|HORIZON|RLFT_[A-Z_]+)=' | sed "s#$R#<repo>#" | sort | tr '\n' ' '; echo; exit 0; fi
    bash run_train_local.sh )
  echo "$(date '+%F %T') END   train $NAME exit=$?"
}
evalck() {  # $1 = label suffix ('' for final), $2 = checkpoint
  echo "$(date '+%F %T') START eval $NAME$1 ckpt=$2"
  ( unset $CLEAN
    export GPU=$G RUN_NAME=$NAME$1 INPUT_MODE=$MODE TEACHER=$T STUDENT_CHECKPOINT=$2
    if [ -n "$DRY" ]; then echo "  [eval] RUN_NAME=$NAME$1 STUDENT_CHECKPOINT=${2/$R/<repo>}"; exit 0; fi
    bash run_ig_eval_local.sh )
  echo "$(date '+%F %T') END   eval $NAME$1 exit=$?"
}
train
for M in 25 50 75; do evalck _${M}M $OUT/rlft_${M}M.pth; done
evalck "" $OUT/final.pth
echo "$(date '+%F %T') CHAIN_DONE gpu$G $NAME"
