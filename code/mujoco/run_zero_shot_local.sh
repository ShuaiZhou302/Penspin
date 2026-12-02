#!/bin/bash
# Zero-shot closed-loop evaluation in MuJoCo (target M: default contact/limits, 1 substep), same settings as scripts/run_default.sh.
# Run from the MuJoCo workspace root (see docs/HANDOFF_GPU_RUNS.md): tools/, assets/teacher_705613.npz, isaac/ -> student repo
# (penspin package + assets/round_tip URDF), isaac/runs/record_*.npz (Isaac Gym recordings giving the initial states).
#
# usage: bash run_zero_shot_local.sh <out_prefix> <record_id e.g. evalP:777023 or evalFB:783809> [policy=student mode=... ckpt=...]
#   no policy args = evaluate the teacher. Eval seeds 42/43/44 are run; writes <out_prefix>_s{42,43,44}.json (+ .log/.err).
#   Students: proprio -> record evalP:777023, mode=proprio; tactile students -> record evalFB:783809, mode=proprio_tactile_ends_est;
#   teacher -> record evalT:777022.
set -euo pipefail
cd "$(dirname "$0")"
OUT=$1; REC=$2; shift 2
unset MJ_CONTACT MJ_LIMIT MJ_OPT MJ_DYN; export MJ_SUBSTEPS=1 OMP_NUM_THREADS=1
mkdir -p "$(dirname "$OUT")"
for s in 42 43 44; do
  r="isaac/runs/record_${REC/:/_seed${s}_}.npz"; test -s "$r"
  python tools/closed_loop_mj.py "$r" assets/teacher_705613.npz "${OUT}_s$s" all inertia=mesh friction=1.0 noise_t=0.01 noise_e=0.02 seed=$s penlen=ig "$@" > "${OUT}_s$s.log" 2> "${OUT}_s$s.err" &
done
wait
python - "$OUT" <<'PY'
import json, sys, statistics as st
xs = [json.load(open(f"{sys.argv[1]}_s{s}.json"))["summary"] for s in (42, 43, 44)]
print("rotation reward per eval seed", [round(x["sdx_rot_reward_mean"], 2) for x in xs], "mean", round(st.mean(x["sdx_rot_reward_mean"] for x in xs), 2),
      "| duration", round(st.mean(x["sdx_duration_s_mean"] for x in xs), 2), "s")
PY
