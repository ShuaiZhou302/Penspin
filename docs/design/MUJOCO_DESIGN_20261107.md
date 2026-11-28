# MuJoCo as the second target simulator (2026-11-07)

Status: design fixed (written before seeing the full MuJoCo results); results are in Section 5 (complete as of 2026-11-21).

## 1. Decision and motivation

**Handling of gates (user decision, 2026-11-07):**
- The 1 mm penetration and 1e-6 rad joint-limit excess become physics metrics that must be reported for every target setting, and are no longer pass/fail criteria.
- Finite values remain a hard check; qpos is not clipped and limits are not relaxed.

**Reasons for this change:**
- The joint gate is 4 orders of magnitude smaller than the observation noise (0.01 rad).
- 2–3 mm of penetration corresponds to soft-contact deformation.
- IG's initial states themselves have up to 2.8 mm of overlap.

**The two things that actually need to be guaranteed:**
1. The target setting is fixed before seeing results;
2. The conclusions do not depend on a particular numerical setting.

**Why add MuJoCo:**
- The SuperDex default setting has not converged at a 5 ms step.
- An 8-episode smoke test showed the teacher scores 87.0 under MuJoCo default settings (IG 102.6, SuperDex 21.3), making it a target with a much smaller dynamics gap.
- So it can answer the question the compliance sweep did not: when the dynamics gap gets smaller, does alignment start to help?
- A conclusion counts as reliable only if it holds on two different targets.

## 2. Target setting M (fixed)

- **Version:** MuJoCo 4.0.0, `penspin-mujoco-20261107` (`CODE_SHA256` frozen).
- **Contact and limits:** MuJoCo default parameters (solref 0.02/1, default solimp, default limit solref/solimp).
- **Solver settings:** implicitfast, pyramidal friction cone, condim 3, μ=1.0, pen inertia computed from geometry.
- **Why defaults:** for the same reason SuperDex uses defaults, this is the "out-of-the-box" target. The stiffer parameters tuned in the smoke test serve only as a sensitivity reference.
- **Substep count n:** take the smallest n in {1, 2, 4} satisfying |R(n) − R(2n)| < 2·SE (R is the teacher reward over 192 episodes, SE uses the sd across evaluation seeds).
- **If n=4 still does not converge:** use n=4 anyway, and state the non-convergence in the report.
- **All physics metrics are reported:** penetration over the whole episode, penetration after the first control step, joint-limit excess, contact-on rate.

## 3. Pipeline

1. **Teacher:** seeds 42–44 × 64 episodes, n=1/2/4/8; determine n by the rule above.
2. **Zero-shot students (no retraining):**
   - B+tactile, rand, calibration v4, f v4, f v5, 3 training seeds each, plus 1 proprioception-only student;
   - evaluation seeds 42–44 × 64 episodes;
   - note: f and calibration were fit to SuperDex labels, so under M they serve as a "wrong target" control.
3. **Alignment on M:**
   - collect resync pairs and open-loop pairs in M from the same IG recordings: `collect_pairs` only swaps the environment for MuJoCo;
   - data split identical to v4: train=T100/101, val=T102, shift=BT103, train_bt=BT104/105, train_p=P106/107, shift_p=P108;
   - fit f_M (budget 100, plus train_bt, train_p, f seeds 0/1/2, seed 0 used for students) and calibration calib_M with the same settings.
4. **M-aligned students:**
   - new repo cloned from penlen repo 1923a67, swapping only the f/calibration files;
   - 3 training seeds each for f_M and calib_M, with the same DAgger settings as the f v4 students;
   - pass the port test first (0 mismatches between the in-environment channel and offline predictions), then submit training.
5. **Evaluation:** all students evaluated zero-shot under M, with IG-protocol evaluation as a supplement.

## 4. Decision rule (fixed before seeing results)

**Primary metric:** rotation reward under M at μ=1.0, taken as the mean over 3 training seeds. Let d = mean of A − mean of B, SE = sqrt(sd_A²/3 + sd_B²/3). A counts as higher than B only if d > 2·SE; |d| ≤ 2·SE counts as inseparable.

| Comparison | Question |
|---|---|
| f_M student − B+tactile | With a smaller dynamics gap, does learned alignment beat raw contact? |
| f_M student − calib_M student | Does learned alignment beat simple calibration? |
| f_M student − rand | Does learned alignment beat randomization? |
| Zero-shot tactile students − proprio | Does touch help in M at all? (supplementary) |

**Offline:** F1 of f_M and calib_M on val/shift/shift_p of the M pairs, and contact onset timing error (same method as E2b).

**How the overall conclusion is worded:**
- Write "alignment helps when the dynamics gap is small" only if the f_M student satisfies d > 2·SE against all of B+tactile, calib_M, and rand.
- Otherwise write "on both targets, alignment did not improve the policy".

## 5. Results

### 5.1 Teacher and substep convergence (2026-11-07 09:50 CST)

Teacher under M (μ=1.0), 192 episodes for each n. IG is 136.3, SuperDex default is 49.2.

| n | Per eval seed | Mean±sd | Duration | ≥2π / 192 |
|---|---|---|---|---|
| 1 | 113.2 / 103.3 / 76.7 | 97.7±18.9 | 11.00 s | 92 |
| 2 | 108.2 / 105.5 / 86.9 | 100.2±11.6 | 11.33 s | 95 |
| 4 | 113.3 / 106.1 / 85.1 | 101.5±14.7 | 11.46 s | 95 |
| 8 | 118.2 / 98.6 / 85.8 | 100.8±16.3 | 11.36 s | 97 |

**Convergence:**
- n1 vs n2: d=−2.5, 2·SE=25.6; by the rule, take **n=1**.
- Limitation: the sd across evaluation seeds is large, so this check has low statistical power. But the absolute differences between adjacent n are all ≤ 2.5 (about 2.5%), far smaller than the 18–16 in SuperDex.

**Physics metrics (reported, not gates):**
- Teacher: max penetration 4.57 mm, median 1.97 mm; max after the first control step is also 4.57 mm; max joint-limit excess 2.2e-3 rad; all values finite; contact-on rate 7.5%.
- Students (3,072 episodes): max penetration 6.33 mm, median 1.57 mm; max joint-limit excess 3.1e-3 rad, 653 episodes exceed 1e-6 rad.

### 5.2 Zero-shot students (no retraining)

The students' f/calibration were fit to SuperDex labels; mean±sd is across 3 training seeds. The ≥π count covers all 576 episodes.

| Student | IG | SuperDex | MuJoCo M | M duration | M ≥π / 576 |
|---|---|---|---|---|---|
| B+tactile | 42.9±2.3 | 15.7±2.0 | 30.2±1.5 | 3.82 s | 139 |
| Calib v4 | 35.4±3.7 | 17.1±0.9 | 30.3±1.2 | 3.84 s | 133 |
| rand | 26.1±0.9 | 16.6±1.5 | 27.7±0.9 | 3.68 s | 137 |
| f v4 | 25.7±0.5 | 15.9±1.6 | 26.9±1.1 | 3.60 s | 94 |
| f v5 | 24.7±1.4 | 15.3±0.8 | 24.0±0.9 | 3.18 s | 75 |
| Proprio (1 seed) | 14.2 | 11.7 | 15.2 | 2.64 s | 3 / 192 |

**Observations:**
- In M, students largely keep their IG ranking (B+tactile and calibration highest, f students lowest), whereas in SuperDex all tactile students cluster around 16.
- All tactile students are clearly above the proprioception-only student.
- The f students are low in M mainly because they were already low in IG (f is aligned to SuperDex labels).

### 5.3 Pairs and offline alignment on M

**Pairs:**
- 9 IG recordings, split into two halves 0–32/32–64 as in v4, match whole-episode collection element-wise.
- The dataset has 81,820 rows and matches the v4 dataset element-wise in split, episode, t, IG contact, q, target, and action.

**The gap between the two simulators is clearly smaller:**
- Median resync single-step pen error: M 0.047 cm, SuperDex 0.18 cm.
- Contact-on rate (excluding the pen total contact channel): IG 8.0%, M 7.0%, SuperDex 4.8%.

Contact micro F1 (excluding the pen total contact channel):

| Method | val | shift | shift_p |
|---|---|---|---|
| No alignment | 0.790 | 0.796 | 0.792 |
| calib_M (lag 0) | 0.800 | 0.798 | 0.790 |
| f_M seed 0 (used) / seed 1 / seed 2 | 0.848 / 0.847 / 0.848 | 0.838 / 0.834 / 0.837 | 0.830 / 0.830 / 0.831 |

f_M is about 0.05 above no alignment, whereas in SuperDex f is about 0.19 above. So in M, the contact gap that alignment can correct is itself much smaller.

### 5.4 M-aligned students

- **Repo:** `penspin-student-mjalign-20261107`, branch mj, commit 7140f67, manifest 328fab3e.
- **Port test:** f 0/203,776 mismatches, calibration 0.
- **Jobs:** f_M training 807066/807068/807070 (IG evaluation 807067/807069/807071); calib_M training 807072/807074/807076 (IG evaluation 807073/807075/807077).
- **Follow-up:** `mj_auto.sh` ran the 18 zero-shot evaluations under M. Two of them (f_M training seeds 1 and 2, eval seed 44) were killed before writing results; on 2026-11-21 they were re-run with the same commands and frozen code (`CODE_SHA256` check passed), so every group has 9/9 evaluations.

Results (μ=1.0, rotation reward, mean±sd across 3 training seeds; `results/mujoco_aligned_students_20261121.json`):

| Student | IG | MuJoCo M | M duration | M ≥π / 576 |
|---|---|---|---|---|
| B+tactile (raw contact) | 42.9±2.3 | 30.2±1.5 | 3.82 s | 139 |
| calib_M | 40.5±4.1 | 29.4±5.4 | 3.83 s | 169 |
| rand | 26.1±0.9 | 27.7±0.9 | 3.68 s | 137 |
| **f_M** | 26.4±0.8 | **27.7±0.6** | 3.59 s | 126 |
| Proprio (1 seed) | 14.2 | 15.2 | 2.64 s | 3 / 192 |

**Decision rule (Section 4):**

| Comparison | d | 2·SE | Reading |
|---|---|---|---|
| f_M − B+tactile | −2.50 | 1.89 | **f_M lower** |
| f_M − calib_M | −1.75 | 6.34 | inseparable |
| f_M − rand | −0.02 | 1.31 | inseparable |

**Correction (2026-11-27): training length was not matched.** The f_M and calib_M students were trained for 2,401 DAgger rounds (59.0M labels), because their submission did not set `CONTINUE_ITERS=400` and the script default (2,401) applied; every other student uses 400 rounds (9.8M labels). The table above and the IG column use their round-2,401 checkpoints. Re-evaluated at their saved **round-400** checkpoints (same MuJoCo commands, `results/mujoco_aligned_students_r400_20261127.json`):

| Student (400 rounds) | MuJoCo M |
|---|---|
| B+tactile (raw contact) | 30.2±1.5 |
| calib_M | 30.2±0.3 |
| rand | 27.7±0.9 |
| **f_M** | **29.9±1.9** |

| Comparison (400 rounds) | d | 2·SE | Reading |
|---|---|---|---|
| f_M − B+tactile | −0.26 | 2.83 | inseparable |
| f_M − calib_M | −0.27 | 2.25 | inseparable |
| f_M − rand | +2.22 | 2.47 | inseparable |

With matched training, f_M is inseparable from all three baselines; the earlier "f_M lower than raw contact" came from the longer training (training 6x longer lowered f_M's MuJoCo reward from 29.9 to 27.7). The round-400 rows are the ones to compare.

By the pre-fixed wording, the conclusion is **"on both targets, alignment did not improve the policy"** (it holds with either checkpoint). In M the f_M student is even below the raw-contact student, mostly because it is already lower in IG (26.4 vs 42.9). Physics metrics of the M-aligned students (reported, not gates): max penetration 6.21 mm (f_M) / 5.64 mm (calib_M), max joint-limit excess 1.9e-3 / 1.5e-3 rad, all values finite.

### 5.5 Offline onset timing on M (2026-11-21)

Same method as SuperDex E2b (`tools_e2_onset_M.py` is the SuperDex script with only the model paths and splits swapped; window ±5 steps, 250 ms). Results in `results/mujoco_onset_timing_20261121.json`.

| Method | Match rate (val / shift / shift_p) | Mean \|Δt\| ms | Mean delay ms | Extra predicted onsets per true onset |
|---|---|---|---|---|
| No alignment | 0.52 / 0.60 / 0.60 | 65–77 | −4 to +5 | 0.27–0.36 |
| calib_M | 0.50 / 0.58 / 0.58 | 65–78 | −11 to +2 | 0.22–0.34 |
| f_M | 0.46 / 0.50 / 0.49 | 62–64 | +16 to +27 | 0.07–0.14 |

The same pattern as on SuperDex: f_M's higher F1 comes from suppressing false onsets, while it matches fewer true onsets than no alignment and fires 16–27 ms late.

### 5.6 PenSpin-style fine-tuning on M (2026-11-21)

**Open-loop replay** (`tools/collect_replays_mj.py` = SuperDex `collect_replays.py` with the same two swaps as `closed_loop_mj.py`): on the same 119 teacher-pool attempts (seeds 100/101), replays last 49 steps on average (IG 305). 5/119 reach π and **0/119 reach 2π** (IG 90 and 88). With the official 2π filter, budgets 10/25/50/100 give 0 demos, as on SuperDex (`results/mujoco_openloop_replays_20261121.json`).

**Relaxed variant (π filter, user decision 2026-11-21):** demos 0/1/2/5 at budgets 10/25/50/100.
- Demos are recorded by `tools/collect_replay_demos_mj.py`: open-loop replay of the record's targets, storing the student's inputs from the MuJoCo state and the replayed oracle action (collect_oracle.py format). Its rotations match `collect_replays_mj.py` exactly (max difference 0).
- Fine-tuning: `finetune_student.py` unchanged (copied from SuperDex), base = proprio student 713476 iter 400, budgets 25/50/100 × fine-tuning seeds 0–2.
- Evaluation: MuJoCo M zero-shot, eval seeds 42–44 × 64 (`results/mujoco_finetune_20261121.json`).

| Budget | Demos | Rotation reward | Duration | ≥2π / 576 |
|---|---|---|---|---|
| Base (no fine-tuning) | — | 15.2 | 2.64 s | — |
| 25 | 1 | 3.6±0.7 | 1.24 s | 0 |
| 50 | 2 | 2.8±0.8 | 1.45 s | 0 |
| 100 | 5 | 7.7±1.0 | 1.56 s | 0 |

Fine-tuning on 1–5 relaxed demos makes the policy worse at every budget, as on SuperDex (11.7 → 4.6–5.0).
