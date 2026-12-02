#!/bin/bash
# Touch-gap experiments in MuJoCo (docs/design/TOUCH_GAP_MJ.md, results/touchgap_mj_20261201.json).
# Run from a workspace directory; writes ./data and ./runs there. Every step is skipped when its output exists.
#   PY               python with mujoco 4.0.0 + torch (default: python)
#   PENSPIN_UPSTREAM original PenSpin checkout (grasp cache), only to build data/pool_train.npz
#   STAGES           subset of: teacher upper scan pairs native falign oracle (default: all)
#   SEEDS_FALIGN / SEEDS_ORACLE  training seeds (default 0 1 2)
#   MICRO            gradient-accumulation chunks for the oracle runs (2 fits in ~6 GB; same gradient)
# Code layout: this directory next to ../tools (mj_env, teacher_np, student_policy, train_f) and ../isaac (student code,
# see docs/HANDOFF_GPU_RUNS.md). GPU is used for the student updates when available; rollouts run on CPU workers.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
TGT="solimp=0.5,0.95,0.005"
STAGES=${STAGES:-teacher upper scan pairs native falign oracle}
TACT=proprio_tactile_ends_est
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p data runs
for s in 42 43 44; do [ -f data/init_s$s.npz ] || cp "$HERE/data/init_s$s.npz" data/; done
[ -f data/pool_train.npz ] || $PY "$HERE/gen_init.py" data/pool_train.npz 4096 1000

# Teacher in default MuJoCo
has teacher && { [ -f runs/eval_teacher.json ] || $PY "$HERE/eval_mj.py" runs/eval_teacher.json policy=teacher; }

# (A) Students trained directly in default MuJoCo with the IG student-training randomization (no sim gap)
if has upper; then
  for spec in "$TACT 0" "proprio 0" "$TACT 1" "$TACT 2"; do
    set -- $spec; out=runs/mjR_$1_s$2
    [ -f $out/final.pth ] || $PY "$HERE/dagger_mj.py" data/pool_train.npz $out mode=$1 seed=$2 iters=400 rand=1 > $out.log 2>&1
    [ -f $out/eval_final.json ] || $PY "$HERE/eval_mj.py" $out/eval_final.json policy=$out/final.pth >> $out.eval.log 2>&1
  done
fi

# (B) Candidate targets: zero-shot of the teacher and the source students under changed contact parameters
if has scan; then
  for spec in "soft05|solref=0.05,1" "soft10|solref=0.1,1" "stiff005|solref=0.005,1" "imp05|$TGT"; do
    name=${spec%%|*}; contact=${spec#*|}; out=runs/target_scan/$name; mkdir -p $out
    pols="teacher runs/mjR_${TACT}_s0/final.pth runs/mjR_proprio_s0/final.pth"
    [ $name = imp05 ] && pols="$pols runs/mjR_${TACT}_s1/final.pth runs/mjR_${TACT}_s2/final.pth"
    for pol in $pols; do
      tag=$(basename $(dirname $pol)); [ $pol = teacher ] && tag=teacher
      w=""; [[ $tag == mjR_${TACT}_s[12] ]] && w=workers=8  # as in the original runs (eval batches differ with workers)
      [ -f $out/$tag.json ] || MJ_CONTACT="$contact" $PY "$HERE/eval_mj.py" $out/$tag.json policy=$pol $w >> $out/eval.log 2>&1
    done
  done
fi

# (C) Paired contacts (step-wise resync, source = default MuJoCo, target = T) and the contact mapping f
if has pairs; then
  P="$PY $HERE/collect_pairs_mm.py data/pool_train.npz"; ST=runs/mjR_${TACT}_s0/final.pth; mkdir -p data/pairs_imp05
  [ -f data/pairs_imp05/train.npz ] || $P data/pairs_imp05/train.npz target="$TGT" split=train policy=teacher episodes=150 seed=11 workers=4 ep_offset=0
  [ -f data/pairs_imp05/student.npz ] || $P data/pairs_imp05/student.npz target="$TGT" split=student policy=$ST episodes=100 seed=12 workers=4 ep_offset=1000
  [ -f data/pairs_imp05/val.npz ] || $P data/pairs_imp05/val.npz target="$TGT" split=val policy=teacher episodes=30 seed=13 workers=4 ep_offset=2000
  [ -f data/pairs_imp05/shift.npz ] || $P data/pairs_imp05/shift.npz target="$TGT" split=shift policy=$ST episodes=30 seed=14 workers=4 ep_offset=3000
  [ -f data/pairs_imp05/dataset.npz ] || $PY - <<'EOF'
import numpy as np
parts = [dict(np.load(f'data/pairs_imp05/{s}.npz')) for s in ('train', 'student', 'val', 'shift')]
keys = ('ig_contact', 'resync_contact', 'q', 'target', 'action', 't', 'episode', 'split')
d = {k: np.concatenate([p[k] for p in parts]) for k in keys}
d['target_spec'] = parts[0]['target_spec']
np.savez_compressed('data/pairs_imp05/dataset.npz', **d)
EOF
  [ -f runs/f_imp05/f_b150_s0.pt ] || $PY "$HERE/../tools/train_f.py" data/pairs_imp05/dataset.npz runs/f_imp05 budgets=150 seeds=0 steps=4000 extra=student evals=val,shift
fi

# (D) Target-native students (trained in T) = upper bound in T
if has native; then
  for spec in "$TACT 0" "proprio 0"; do
    set -- $spec; out=runs/tgt_imp05_$1_s$2
    [ -f $out/final.pth ] || MJ_CONTACT="$TGT" $PY "$HERE/dagger_mj.py" data/pool_train.npz $out mode=$1 seed=$2 iters=400 rand=1 > $out.log 2>&1
    [ -f $out/eval_final.json ] || MJ_CONTACT="$TGT" $PY "$HERE/eval_mj.py" $out/eval_final.json policy=$out/final.pth >> $out.eval.log 2>&1
  done
fi

# (D) Trained in the source with tactile = learned f(source contacts); evaluated in T. Training never sets MJ_CONTACT.
if has falign; then
  for seed in ${SEEDS_FALIGN:-0 1 2}; do
    out=runs/falign_imp05_${TACT}_s$seed
    [ -f $out/final.pth ] || $PY "$HERE/dagger_mj.py" data/pool_train.npz $out mode=$TACT seed=$seed iters=400 rand=1 falign=runs/f_imp05/f_b150_s0.pt > $out.log 2>&1
    [ -f $out/eval_target_final.json ] || MJ_CONTACT="$TGT" $PY "$HERE/eval_mj.py" $out/eval_target_final.json policy=$out/final.pth >> $out.eval.log 2>&1
  done
fi

# (D) Perfect f: tactile = T's real contacts from a resynced target env; evaluated in T
if has oracle; then
  for seed in ${SEEDS_ORACLE:-0 1 2}; do
    out=runs/oracle_imp05_${TACT}_s$seed
    [ -f $out/final.pth ] || PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY "$HERE/dagger_mj.py" data/pool_train.npz $out mode=$TACT seed=$seed iters=400 rand=1 falign=oracle:$TGT micro=${MICRO:-2} > $out.log 2>&1
    [ -f $out/eval_target_final.json ] || MJ_CONTACT="$TGT" $PY "$HERE/eval_mj.py" $out/eval_target_final.json policy=$out/final.pth >> $out.eval.log 2>&1
  done
fi
echo ALL_DONE
