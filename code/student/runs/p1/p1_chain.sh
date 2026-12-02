#!/bin/bash
# P1 (docs/HANDOFF_GPU_RUNS.md §4) queue for one GPU: steps run in order; a failed step does not stop the chain.
# usage: bash p1_chain.sh <gpu 0..3>      (launched detached via setsid nohup; log runs/p1/chain_gpu<N>.log)
S=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # code/student
R=$(cd "$S/../.." && pwd)                                # repo root
source "$S/runs/local_env.sh"; source "$CONDA_SH"; conda activate "$IG_ENV"   # machine paths: runs/local_env.sh (not committed)
S=$R/code/student
M=$R/models
ST=$M/students
T=$M/teacher_705613_best_reward_86.48.pth
TAC=proprio_tactile_ends_est
cd "$S"

# step <train|eval> <RUN_NAME> <INPUT_MODE> <TRAIN_SEED or -> <STUDENT_CHECKPOINT or -> <channel VAR=value or ->
step() {
  local kind=$1 name=$2 mode=$3 seed=$4 ckpt=$5 chan=$6 rc
  echo "$(date '+%F %T') START $kind $name mode=$mode seed=$seed ckpt=$ckpt chan=$chan"
  (
    unset TACTILE_ALIGN_F TACTILE_CALIB TACTILE_RAND STUDENT_CHECKPOINT TRAIN_SEED CONTINUE_ITERS
    export GPU=$G RUN_NAME=$name INPUT_MODE=$mode TEACHER=$T
    if [ "$chan" != - ]; then export "$chan"; fi
    if [ "$ckpt" != - ]; then export STUDENT_CHECKPOINT=$ckpt; fi
    if [ "$kind" = train ]; then export TRAIN_SEED=$seed; bash run_train_local.sh; else bash run_ig_eval_local.sh; fi
  )
  rc=$?
  echo "$(date '+%F %T') END   $kind $name exit=$rc"
}

G=$1
case $G in
0)
  step train proprio_t2     proprio 2 - -
  step eval  proprio_t2     proprio - - -
  step eval  proprio_t1     proprio - $ST/proprio_t1_867247.pth -
  step eval  fM_t0_r400     $TAC    - $ST/fM_t0_807066_r400.pth     TACTILE_ALIGN_F=$M/f_M_b100_s0.pt
  ;;
1)
  step train fT10_t0        $TAC    0 - TACTILE_ALIGN_F=$M/f_e2teacher_b10_s0.pt
  step eval  fT10_t0        $TAC    - - TACTILE_ALIGN_F=$M/f_e2teacher_b10_s0.pt
  step eval  fM_t1_r400     $TAC    - $ST/fM_t1_807068_r400.pth     TACTILE_ALIGN_F=$M/f_M_b100_s0.pt
  step eval  fM_t2_r400     $TAC    - $ST/fM_t2_807070_r400.pth     TACTILE_ALIGN_F=$M/f_M_b100_s0.pt
  ;;
2)
  step train fT100_t0       $TAC    0 - TACTILE_ALIGN_F=$M/f_e2teacher_b100_s0.pt
  step eval  fT100_t0       $TAC    - - TACTILE_ALIGN_F=$M/f_e2teacher_b100_s0.pt
  step eval  calibM_t0_r400 $TAC    - $ST/calibM_t0_807072_r400.pth TACTILE_CALIB=$M/calib_M.npz
  step eval  calibM_t1_r400 $TAC    - $ST/calibM_t1_807074_r400.pth TACTILE_CALIB=$M/calib_M.npz
  ;;
3)
  step train cT10_t0        $TAC    0 - TACTILE_CALIB=$M/calib_e2teacher_b10.npz
  step eval  cT10_t0        $TAC    - - TACTILE_CALIB=$M/calib_e2teacher_b10.npz
  step eval  calibM_t2_r400 $TAC    - $ST/calibM_t2_807076_r400.pth TACTILE_CALIB=$M/calib_M.npz
  ;;
*) echo "gpu must be 0..3"; exit 2 ;;
esac
echo "$(date '+%F %T') CHAIN_DONE gpu$G"
