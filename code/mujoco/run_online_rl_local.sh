#!/bin/bash
# Online RL (PPO) fine-tuning of an Isaac Gym-trained student directly in MuJoCo (target M), then zero-shot evaluation of
# the episode-budget checkpoints (128/512/2,048/8,192 episodes) and the final checkpoint on the eval record.
# Run from the MuJoCo workspace root with its Python environment active (see docs/HANDOFF_GPU_RUNS.md section 2).
# Settings are those of results/online_rl_finetune_20261130.json (docs/design/ONLINE_STUDENT_RL_FINETUNE.md).
#
# usage: bash run_online_rl_local.sh <run_name> <init student ckpt> [ppo_mj k=v ...]
#   e.g. bash run_online_rl_local.sh ppo_synth_s1 <repo>/models/students/btactile_t0_758850.pth seed=1
#        bash run_online_rl_local.sh ppo_pairT_teacherrew_s0 <repo>/models/students/btactile_t0_758850.pth seed=0 \
#          init=runs/pairT_init.npz reward=teacher
#   Later k=v override the defaults below (iters, workers, seed, init, reward, lr, ...). MODE and EVAL_REC can be set in the environment.
# Writes runs/<run_name>/ (config.json, iters.jsonl, eval_it*.pth every 10 iterations, iter*_eps*.pth), runs/<run_name>.log and
# runs/zsM_<run_name>_<ckpt>_s{42,43,44}.json. About 30-40 min per 400 iterations on 20 cores + one GPU (CPU-only also works).
set -euo pipefail
cd "$(dirname "$0")"
NAME=$1; CK=$2; shift 2
MODE=${MODE:-proprio_tactile_ends_est}; EVAL_REC=${EVAL_REC:-evalFB:783809}
mkdir -p runs
if [ ! -s runs/pairT_init.npz ]; then  # step-0 states of the pairT training records (init=runs/pairT_init.npz)
  python tools/make_record_init.py runs/pairT_init.npz isaac/runs/record_pairT_seed10{0,1,2}_777112.npz
fi
python -W ignore tools/ppo_mj.py "$CK" "$MODE" "runs/$NAME" iters=400 eps_per_iter=64 workers=20 micro=4096 seed=0 init=synth \
  "$@" > "runs/$NAME.log" 2>&1
last=$(ls "runs/$NAME"/eval_it*.pth | sed 's/.*eval_it//; s/.pth//' | sort -n | tail -1)
for f in $(ls "runs/$NAME"/iter*_eps*.pth | sort -t_ -k2 -V) "runs/$NAME/eval_it$last.pth"; do
  c=$(basename "$f" .pth)
  echo -n "$NAME $c: "
  bash run_zero_shot_local.sh "runs/zsM_${NAME}_$c" "$EVAL_REC" policy=student mode="$MODE" ckpt="$PWD/$f"
done
