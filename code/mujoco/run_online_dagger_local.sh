#!/bin/bash
# Online DAgger in MuJoCo (target M) from an Isaac Gym-trained student, then zero-shot evaluation of every budget checkpoint.
# Run from the MuJoCo workspace root with its Python environment active (see docs/HANDOFF_GPU_RUNS.md section 2); CPU is enough.
# Settings are those of results/mujoco_online_dagger_seeds_20261129.json (docs/design/ONLINE_DAGGER.md).
#
# usage: bash run_online_dagger_local.sh <run_name> <init student ckpt> [mj_dagger k=v ...]
#   e.g. bash run_online_dagger_local.sh dagger_t1 <repo>/models/students/btactile_t1_772991.pth seed=0
#        bash run_online_dagger_local.sh dagger_t0_lr <repo>/models/students/btactile_t0_758850.pth budgets=128,512 lr=1e-4
#   Later k=v override the defaults below (budgets, workers, seed, lr, rms_update, ...). MODE and EVAL_REC can be set in the environment.
# Writes runs/<run_name>/budget_<N>.pth, runs/<run_name>.log and runs/zsM_<run_name>_b<N>_s{42,43,44}.json; about 2 min per 64 episodes on 8 cores.
set -euo pipefail
cd "$(dirname "$0")"
NAME=$1; CK=$2; shift 2
MODE=${MODE:-proprio_tactile_ends_est}; EVAL_REC=${EVAL_REC:-evalFB:783809}
REC=isaac/runs/record_pairT_seed100_777112.npz,isaac/runs/record_pairT_seed101_777112.npz,isaac/runs/record_pairT_seed102_777112.npz
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
mkdir -p runs
python tools/mj_dagger.py "$CK" "$MODE" "runs/$NAME" records=$REC eps_per_round=64 budgets=128,512,2048 workers=8 seed=0 pose_w=1.0 \
  friction=1.0 noise_t=0.01 noise_e=0.02 pen_length=0.52 pen_radius=0.04 micro=2 "$@" > "runs/$NAME.log" 2>&1
for f in $(ls "runs/$NAME"/budget_*.pth | sort -t_ -k2 -n); do
  b=$(basename "$f" .pth); b=${b#budget_}
  echo -n "$NAME budget $b: "
  bash run_zero_shot_local.sh "runs/zsM_${NAME}_b$b" "$EVAL_REC" policy=student mode="$MODE" ckpt="$PWD/$f"
done
