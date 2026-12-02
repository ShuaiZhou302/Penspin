#!/bin/bash
# Runs the jobs of runs/igsens/jobs.tsv (from igsens_jobs.py) whose stage == $2 and whose index within that stage % $4 == $3,
# sequentially on GPU $1, each with run_ig_eval_local.sh (default IG protocol + the row's EXTRA_OVERRIDES / PENSPIN_DYNALIGN_PARAMS).
# Machine-specific conda paths come from code/student/runs/local_env.sh (CONDA_SH, IG_ENV; not committed).
# usage: bash igsens_lane.sh <gpu 0..2> <stage1|stage2|stage2b> <lane> <n_lanes> [dry]
# empty fields in jobs.tsv are '-'
S=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
R=$(cd "$S/../.." && pwd)
source "$S/runs/local_env.sh"; source "$CONDA_SH"; conda activate "$IG_ENV"
T=$R/models/teacher_705613_best_reward_86.48.pth
cd "$S"
G=$1; STAGE=$2; LANE=$3; NL=$4; DRY=${5:-}
case $G in 0|1|2) ;; *) echo "gpu must be 0..2"; exit 2 ;; esac
CLEAN="TACTILE_ALIGN_F TACTILE_CALIB TACTILE_RAND STUDENT_CHECKPOINT TRAIN_SEED CONTINUE_ITERS POSE_LOSS_WEIGHT RESERVOIR_CAPACITY PROPRIO_LEN GRAD_ACCUM TACTILE_FORCE NUM_ENVS HORIZON RLFT_INIT RLFT_STEPS RLFT_LR RLFT_LR_MAX RLFT_CRITIC_WARMUP RLFT_SAVE_EVERY RLFT_HORIZON RLFT_MINIBATCH RLFT_EPOCHS RLFT_STEP_OFFSET RLFT_KEEP_LOGSTD RLFT_RESUME_CRITIC RLFT_PPO_COEF RLFT_FIXED_LR REWARD_REBOUND_W EXTRA_OVERRIDES PENSPIN_DYNALIGN_PARAMS"
i=0
while IFS=$'\t' read -r st label mode ckpt extra params; do
  [ "$st" = "$STAGE" ] || continue
  if [ $((i % NL)) -eq "$LANE" ]; then
    echo "$(date '+%F %T') START $label"
    ( unset $CLEAN
      export GPU=$G RUN_NAME=$label INPUT_MODE=$mode TEACHER=$T STUDENT_CHECKPOINT=$ckpt
      [ "$extra" != - ] && export EXTRA_OVERRIDES="$extra"
      [ "$params" != - ] && export PENSPIN_DYNALIGN_PARAMS="$params"
      if [ -n "$DRY" ]; then env | grep -E '^(GPU|RUN_NAME|INPUT_MODE|STUDENT_CHECKPOINT|EXTRA_OVERRIDES|PENSPIN_DYNALIGN_PARAMS)=' | sed "s#$R#<repo>#" | sort | tr '\n' ' '; echo; exit 0; fi
      bash run_ig_eval_local.sh > /dev/null )
    rc=$?; echo "$(date '+%F %T') END   $label exit=$rc"
  fi
  i=$((i + 1))
done < "$S/runs/igsens/jobs.tsv"
echo "$(date '+%F %T') LANE_DONE gpu$G $STAGE lane $LANE/$NL"
