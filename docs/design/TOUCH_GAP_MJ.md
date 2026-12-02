# Touch gap in MuJoCo, with a perfect contact mapping: why, how, and what we saw

Status: 2026-12-01. Perfect-f and target-native are single training seeds (preliminary); learned-f has 2 seeds.
Numbers: `results/touchgap_mj_20261201.json`. Code: `code/mujoco/touchgap/` (run script `run_touchgap_local.sh`).
Checkpoints: `models/students/touchgap_mj/`, contact mapping `models/f_mm_imp05_b150_s0.pt`.
Everything here ran on one local workstation (RTX 4070 SUPER, 16 cores), without Isaac Gym.

## 1. Why

1. The project's claim is that aligning the student's contact signal to the target simulator improves the student's
   transfer. On both targets so far, f improved contact F1 but not the student (README findings 2 and 6).
2. Two explanations: (a) there is little touch gap to close for the student, or (b) there is one, but f is not good
   enough to close it. The repo's numbers cannot separate them, because no run shows what a *perfect* f would give.
3. So two questions:
   - **A.** Without any sim gap, how good can a tactile student get? (Train it in MuJoCo itself.)
   - **B.** In a setting with a real touch gap, how much does a perfect contact mapping recover, and how much does our
     learned f recover?

## 2. How

### 2.1 Students trained in MuJoCo (`dagger_mj.py`, `mj_vec.py`)

- DAgger from scratch, as `code/student/dagger_train.py`: β = 0, the frozen teacher 705613 labels every visited state,
  400 rounds × 48 envs × 512 steps (9,830,400 labels), reservoir 196,608, 30 Adam updates per round, lr 1e-3,
  grad-norm 1.0, loss = L1 on the 16 clamped actions + pen-endpoint L1 (cm). Same student network and input modes.
- `rand=1`: the Isaac Gym student-training randomization (`code/student/scratch.sbatch` + task yaml): friction
  U(0.3, 3), PD gains, action noise, random pen forces. Without it the comparison with IG students is unfair (2.5).
- Initial states: no IG records here, so `gen_init.py` builds IG-style ones from the PenSpin grasp cache
  (`data/pool_train.npz`, 4,096 states for training; `init_s4{2,3,4}.npz`, 64 each, for evaluation).

### 2.2 A controlled touch gap: MuJoCo → MuJoCo with softer contacts

- Source = default MuJoCo. Target **T** = MuJoCo with `solimp=0.5,0.95,0.005` on every hand geom and the pen
  (default `0.9,0.95,0.001`; set with `MJ_CONTACT`). Everything else (dynamics, gains, geometry) is identical.
- Chosen from 4 candidates (`B_target_scan` in the JSON) as the one where the tactile student drops most relative to the
  proprio student: tactile 44.3 → 23.4 (−47%), proprio 24.6 → 18.9 (−23%); teacher 140 → 113; contact on-rate
  7.4% → 3.9% (teacher episodes).

### 2.3 Contact mapping f (`collect_pairs_mm.py`, `../tools/train_f.py`)

- Pairs by step-wise resync, as the repo's IG → target pairs: before every control step the target env is set to the
  source state (qpos, qvel, solver warm-start), and both step with the same joint target and the same random draws.
  Identity check (target = source parameters): max |F_T − F_S| = 0.0 (`test_oracle_mm.py`).
- Data: 150 teacher episodes + 100 source-student episodes (40,395 steps); val = 30 teacher episodes, shift = 30
  source-student episodes. `train_f.py` unchanged: budget 150, 4,000 steps.
- Micro F1 (31 channels): val **f 0.73**, identity 0.62, threshold calibration 0.68; on student states 0.64 / 0.51 / 0.59.

### 2.4 Four students, all trained in the source, all evaluated in T

| Student contact channel during training | What it is |
|---|---|
| Source contact (zero-shot) | No mapping. These are the 3 students of 2.1. |
| Learned f | Tactile = f(source contact history, q, target, action), through the same latency / dropout. |
| **Perfect f** | Every control step, a target env is resynced to the source state and stepped with the same target and random draws; its real binary contact is the student's tactile. Exactly what f is trained to predict, with no error. Upper bound for any contact mapping. |
| Trained in T | Target-native student (training sets `MJ_CONTACT` too). Upper bound in T. |

Perfect f needs two simulators per env; `micro=2` (gradient accumulation, same gradient) keeps it under 6 GB of GPU memory.

### 2.5 Evaluation (`eval_mj.py`)

No randomization, friction 1.0, the 3 init files × 64 episodes, fixed per-episode RNG. Rotation reward as in
`docs/METRICS.md`; ≥π / ≥2π are fractions of the 192 episodes. **These init states are not the evalFB/evalBT records**:
the teacher scores 140 here vs 100.7 on evalFB, so compare only within this document, or by fraction of the teacher.
Re-evaluating a checkpoint reproduces the JSON exactly (checked for perfect-f s0: 31.559963…).

## 3. What we saw

### 3.1 A: no sim gap, matched training

| Student, trained in default MuJoCo (`rand=1`) | Rotation reward | Fraction of teacher (140.0) | ≥π |
|---|---|---|---|
| Tactile, 3 seeds | 44.3 / 42.6 / 41.8 = **42.9 ± 1.3** | 31% | 0.45 |
| Proprio, 1 seed | 24.6 | 18% | 0.03 |

- Same fractions as the IG students: B+tactile 44.0 / 136.3 = 32% in IG, and zero-shot in MuJoCo 30.2 / 97.7 = 31%,
  proprio 16%. Training in the target does not beat transferring from IG.
- Without the IG randomization the MuJoCo-trained tactile student reaches 62.3 ± 6.0 (44%), but that is not a fair
  comparison: IG students are trained with friction randomization, which costs the teacher too.
- Video: `results/videos/touchgap_mj_default_s42_ep0-7.mp4`. Teacher | tactile student (s0) | proprio student (s0), same initial state in
  every panel (episodes 0-7 of `init_s42.npz`, not selected), real time, fingers touching the pen drawn green. The end card
  gives the 8-episode means (teacher 120.7, tactile 26.6, proprio 17.9): too few episodes to rank, use the table above.

### 3.2 B: the controlled touch gap, everything evaluated in T

| Tactile student, training contact channel | Training seeds | Rotation reward in T | Per init (s42 / s43 / s44), seed means | ≥π | ≥2π |
|---|---|---|---|---|---|
| Source contact (zero-shot) | 3 | 23.4 / 27.2 / 27.2 = **26.0 ± 2.2** | 23.1 / 28.9 / 25.9 | 0.15 | 0.010 |
| Learned f | 2 | 28.2 / 23.8 = **26.0 ± 3.1** | 22.9 / 28.3 / 26.9 | 0.15 | 0 |
| **Perfect f** | 1 | **31.6** | 29.4 / 31.7 / 33.5 | 0.22 | 0.026 |
| Trained in T | 1 | **37.0** | 35.2 / 37.4 / 38.3 | 0.30 | 0.068 |

Teacher in T: 113.3. Proprio student: zero-shot 18.9, trained in T 17.8 (no gap).

Video: `results/videos/touchgap_mj_softT_s42_ep0-7.mp4`. All seven policies of this section (training seed 0 each) in T, same initial state in every
panel (episodes 0-7 of `init_s42.npz`, not selected). On these 8 episodes perfect f (33.5) comes out above trained in T
(27.4) and no mapping is at 11.4: 8 episodes are noise at this level, so the table, not the video, ranks the students.
What the video does show: every touch student fails within a few seconds, the same way as in the default MuJoCo video.

- **The touch gap is real here:** the tactile student loses 11 points (26.0 vs 37.0); the proprio student loses none.
- **Learned f recovers none of it:** 26.0 vs 26.0 (d = 0.0, 2·SE 5.0; inseparable).
- **Perfect f recovers about half:** 31.6, i.e. (31.6 − 26.0) / (37.0 − 26.0) = 51% of the gap. One seed, so the 2·SE
  rule cannot be applied, but on every eval init it scores above all 3 zero-shot seeds (29.4 > 26.3, 31.7 > 30.4,
  33.5 > 27.7).

## 4. What it means

1. **IG → MuJoCo has no tactile headroom for the student.** A tactile student trained in MuJoCo itself, with the same
   recipe, is no better than the IG student transferred zero-shot. Its limit is what it observes (~31% of the teacher
   in every simulator), which matches the privileged-student result (96 vs teacher 100.7, `ONLINE_DAGGER.md`).
2. **Where there is a touch gap, contact mapping can help, but only about half,** even when it is perfect. The other
   half comes from the softer contacts changing the dynamics, which no sensor mapping can fix.
3. **Our f is too inaccurate to recover anything.** F1 0.73 gives the same student as no mapping. Between F1 0.73 and
   1.0 the student goes from 26 to 31.6, so F1 alone is not the target to optimize; closed-loop score in T, between
   26.0 (no mapping) and 31.6 (perfect), is.

## 5. Caveats

- Perfect-f and trained-in-T are 1 training seed each; learned-f is 2 (seed 2 was killed twice by other GPU jobs).
- T is a synthetic target (softer MuJoCo contacts), not Isaac Gym → MuJoCo or real. It was chosen to have a touch gap.
- Synthetic initial states (2.5): numbers are not comparable with the evalFB/evalBT tables.
- `dagger_mj.py` (from scratch, this document) is not `../tools/mj_dagger.py` (online DAgger that starts from an IG
  student, `ONLINE_DAGGER.md`).

## 6. Next

1. Perfect f, seeds 1–2 (about 1.6 h each on the RTX 4070 SUPER), so the 2·SE rule can be applied.
2. A better f, checked by closed-loop score in T, not F1. f only runs inside the simulator during training, so it can
   use privileged state that it does not use now (pen pose and velocity, contact distance / penetration); f is
   currently given only contact forces, joint positions, target and action.

## 7. How to reproduce

Workspace as in `docs/HANDOFF_GPU_RUNS.md` (this directory next to `tools/` and `isaac/`). From an empty run directory:

```bash
# all stages: 12 trainings of 0.8-1.6 h each on an RTX 4070 SUPER; or e.g. STAGES="oracle" SEEDS_ORACLE="1 2"
PY=python PENSPIN_UPSTREAM=<PenSpin checkout> bash <repo>/code/mujoco/touchgap/run_touchgap_local.sh
# checks: oracle identity (0.0) and a perfect-f eval that must give 31.559963...
python <repo>/code/mujoco/touchgap/test_oracle_mm.py
MJ_CONTACT="solimp=0.5,0.95,0.005" python <repo>/code/mujoco/touchgap/eval_mj.py out.json \
  policy=<repo>/models/students/touchgap_mj/oracle_imp05_proprio_tactile_ends_est_s0.pth
```

Videos (sections 3.1 and 3.2; about 30 s each on a GPU with EGL; run from the repo root): the full command, with the
panel list, is in the `.json` next to each video (`command` + `panels_arg`). The soft-T video also needs
`MJ_CONTACT="solimp=0.5,0.95,0.005"`.

`PENSPIN_UPSTREAM` is needed only to build `data/pool_train.npz` (the evaluation init files are in
`code/mujoco/touchgap/data/` and regenerate bit-identically with `gen_init.py <out> 64 <seed>`).
