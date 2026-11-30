# Online DAgger in MuJoCo and the privileged-student check: why, how, and what we saw

Status: 2026-11-29, complete for the runs listed here. Numbers are in
`results/mujoco_online_dagger_seeds_20261129.json`. The log is `docs/RUN_LOG.md`. Code:
`code/mujoco/tools/mj_dagger.py`, `closed_loop_mj.py`, `student_policy.py`, `test_priv_port.py`, and
`code/mujoco/run_online_dagger_local.sh`. Checkpoints: `models/students/btactile_t{0,1,2}_mjdagger2048.pth`.

## 1. Why

1. Aligning Isaac Gym (IG) to MuJoCo did not help the student: neither the contact channel (f_M, calibration) nor the
   dynamics (`docs/design/DYNAMICS_ALIGNMENT.md`) beat the B+tactile baseline in MuJoCo.
2. The one thing that did raise the MuJoCo score was training in MuJoCo itself: online DAgger took the B+tactile
   student from 30 to 41 (`results/mujoco_online_dagger_20261128.json`). That result had one training seed, and the
   score *dropped* at the smallest budget (128 episodes: 23).
3. Two questions followed:
   - Does the online DAgger gain hold over 3 training seeds, by our 2·SE rule? At which target-data budget?
   - Is the student's gap to the teacher caused by the distillation, or by what the student observes?

## 2. How

### 2.1 Online DAgger (`mj_dagger.py`)

- **Start:** an IG-trained B+tactile student (`models/students/btactile_t{0,1,2}_*`).
- **Loop:** the student acts in MuJoCo (target M, β = 0). The frozen teacher labels every visited state from the MuJoCo
  state. Labels go into a reservoir (196,608 samples), and the student is updated with the IG trainer's loss (L1 to
  the teacher action + pen-endpoint estimate error).
- **Per round:** 64 MuJoCo episodes, then 5 × (new samples // 4,096) updates, minibatch 4,096, Adam.
- **Initial states:** the `pairT` records (seeds 100-102). The evaluation records are never used for training.
- **Budget:** counted in MuJoCo training episodes. Checkpoints are saved at 128, 512 and 2,048 episodes.
- **Settings:** identical to the B+tactile group of the 2026-11-28 run, except that we stop at 2,048 episodes (8,192
  gave no further gain there).

Three sets of runs:

| Set | Start checkpoint | Seeds | Settings | Budgets |
|---|---|---|---|---|
| A | each of `btactile_t0`, `t1`, `t2` | DAgger seed 0 | default | 128 / 512 / 2,048 |
| B, default | `btactile_t0` | DAgger seeds 0, 1, 2 | default (lr 1e-3) | 128 / 512 / 2,048 |
| B, lr | `btactile_t0` | DAgger seeds 0, 1, 2 | `lr=1e-4` | 128 / 512 |
| B, normalizer | `btactile_t0` | DAgger seeds 0, 1, 2 | `rms_update=0` | 128 / 512 |

Set A varies the IG training seed, so it is the one our 2·SE rule applies to. Set B varies only the randomness of
the DAgger run, from one start checkpoint.

The two options in set B are new in `mj_dagger.py`; their defaults keep the old behaviour:

- `lr=`: Adam learning rate (default 1e-3).
- `rms_update=0`: keep the student's observation normalizer as trained in IG. By default it is updated on the MuJoCo
  data.

### 2.2 Privileged-student check

- **Policy:** `models/students/privileged_upper_bound_774499.pth` (`input_mode=proprio_priv_gt`). It is distilled with
  the same DAgger trainer as the other students, but it reads the teacher's privileged inputs (pen pose, velocities,
  physical parameters, fingertip positions, contact, point cloud). It is not the teacher: the teacher was trained
  with RL.
- **Why this policy:** comparing teacher against B+tactile changes two things at once (how the policy was trained,
  and what it sees). The privileged student changes only what it sees.
- **Port:** `student_policy.py` now feeds `priv_info` (61 values) and the point cloud to `proprio_priv_gt` students,
  through the frozen teacher's normalizers, as `dagger_train.py` does in IG. `closed_loop_mj.py` passes the values it
  already builds for the teacher. Other input modes are unchanged.
- **Port check:** `test_priv_port.py` compares the new path with a torch reference that uses the teacher `.pth`
  normalizers, on 200 random inputs. Maximum action difference: 0.0.

### 2.3 Evaluation

- MuJoCo zero-shot with `run_zero_shot_local.sh`: record `evalFB:783809`, eval seeds 42-44 × 64 = 192 episodes,
  observation noise on, IG pen lengths, the IG episode-end rule.
- The privileged student and the teacher were also run on the teacher's record `evalT:777022`.
- Rotation reward as everywhere else: the sum over steps of clip(ω_z, −0.5, 0.5).

### 2.4 Machine

Everything here ran on one local workstation (Intel i7-12700K, CPU only), with mujoco 4.0.0, numpy 2.5.4, torch
2.7.1+cpu and Python 3.12. See the first caveat in section 5.

## 3. What we saw

Rotation reward in MuJoCo; ± is the sd over training seeds.

### 3.1 Set A: one run from each of the 3 B+tactile students

| MuJoCo episodes | per start (t0 / t1 / t2) | mean ± sd | avg hold | d vs zero-shot | 2·SE | Reading |
|---|---|---|---|---|---|---|
| 0 (zero-shot) | 32.9 / 27.2 / 28.7 | 29.6 ± 2.9 | 3.8 s | | | |
| 128 | 24.7 / 19.6 / 22.3 | 22.2 ± 2.6 | 3.3 s | −7.4 | 4.5 | worse |
| 512 | 31.9 / 30.1 / 26.6 | 29.5 ± 2.7 | 4.1 s | −0.1 | 4.6 | inseparable |
| 2,048 | 39.5 / 38.6 / 32.9 | 37.0 ± 3.6 | 5.0 s | +7.4 | 5.3 | better |

Decision rule (`docs/METRICS.md` §1): d = mean − mean_zero-shot, SE = sqrt(sd²/3 + sd_zero-shot²/3); "better" only if
d > 2·SE.

### 3.2 Set B: 3 DAgger seeds from `btactile_t0` (zero-shot 32.9)

| Setting | 128 episodes | 512 episodes | 2,048 episodes |
|---|---|---|---|
| default (lr 1e-3) | 25.8 ± 1.0 | 31.9 ± 1.3 | 38.3 ± 1.5 |
| lr 1e-4 | 29.4 ± 1.4 | 34.3 ± 2.9 | not run |
| observation normalizer fixed | 24.5 ± 0.5 | 34.4 ± 2.5 | not run |

Against the default: lr 1e-4 is better at 128 episodes (d = +3.5, 2·SE 2.0) and inseparable at 512 (d = +2.4, 2·SE
3.7). The fixed normalizer does not help at 128 (d = −1.4, 2·SE 1.3) and is inseparable at 512 (d = +2.5, 2·SE 3.3).
The start checkpoint is a single policy, so there is no 2·SE reading against zero-shot in this set.

### 3.3 Privileged student, zero-shot

| Policy | Record | Rotation reward | avg hold | episodes held 20 s (of 192) |
|---|---|---|---|---|
| teacher | evalT | 100.7 | 11.4 s | 90 |
| privileged student | evalT | 95.7 | 10.7 s | 82 |
| privileged student | evalFB | 97.4 | 10.9 s | 84 |
| B+tactile t0 | evalFB | 32.9 | 4.1 s | 0 |

## 4. What it means

- **Online DAgger helps, but only with a large target budget.** At 2,048 MuJoCo episodes all 3 students improve and
  the gain passes the 2·SE rule. At 512 it is the same as zero-shot. At 128 it is worse, for every start checkpoint
  and every DAgger seed.
- **The drop at 128 episodes is partly the update size.** A 10× lower learning rate recovers about half of it. The
  observation normalizer is not the cause. Even with lr 1e-4, 128 episodes stays below zero-shot (29.4 vs 32.9), and
  we do not know why.
- **The student's gap is in what it observes.** The privileged student, distilled the same way, reaches about 96 in
  MuJoCo, close to the teacher (100.7), while B+tactile reaches about 30. Yuan found the same in IG (122 vs 123.5).
  This fits the dynamics-alignment result: the sim difference costs every policy some reward, but most of the
  B+tactile loss is already there in IG.
- **Online DAgger is an upper reference, not a method we can deploy.** It needs the privileged teacher in the target,
  which a real hand does not have. Even at 2,048 episodes the student holds the pen 5 s, against 11 s for the teacher.

## 5. Caveats

- **This machine does not reproduce the cluster numbers exactly.** B+tactile t0 on evalFB scores 32.86 here against
  32.66; the teacher 100.70 against 97.7. The records pass `SHA256SUMS` and the mujoco, numpy and torch versions
  match. Changing only the torch version (2.15 → 2.7.1) moved the t0 value from 33.53 to 32.86, so rollouts are
  sensitive to float-level differences. We suspect the CPU, but did not confirm it. Compare the numbers in this
  document with each other, not with other tables. The zero-shot group mean (29.6) is close to the cluster's (29.9).
- Set A has one DAgger seed per start checkpoint. The DAgger-seed sd in set B (1.0-1.5) is smaller than the
  training-seed sd (about 3).
- The earlier 1-seed run was evaluated on record evalBT. That record was not in the shared set, so we used evalFB.
- The privileged-student result is one checkpoint. Its port is checked against a torch reference only; there is no IG
  record of this student to compare actions with.
- The lr and normalizer runs stop at 512 episodes. Whether lr 1e-4 matches the default at 2,048 is not tested.
- `closed_loop_mj.py` changed by two lines, so it no longer matches the hash in `code/mujoco/scripts/CODE_SHA256`
  (the frozen 2026-11-07 job directory).

## 6. How to reproduce

Set up the MuJoCo workspace as in `docs/HANDOFF_GPU_RUNS.md` §2 (the Isaac Gym repo is needed only for its `penspin`
package and assets; Isaac Gym itself is not installed). Copy `code/mujoco/run_online_dagger_local.sh` next to
`run_zero_shot_local.sh`. Then, from the workspace root with the environment active:

```bash
S=<repo>/models/students
# set A: one run per start checkpoint (about 1 h each on 8 cores)
bash run_online_dagger_local.sh dagger_t0 $S/btactile_t0_758850.pth
bash run_online_dagger_local.sh dagger_t1 $S/btactile_t1_772991.pth
bash run_online_dagger_local.sh dagger_t2 $S/btactile_t2_772994.pth
# set B: other DAgger seeds and the two options
bash run_online_dagger_local.sh dagger_t0_s1 $S/btactile_t0_758850.pth seed=1
bash run_online_dagger_local.sh dagger_t0_lr $S/btactile_t0_758850.pth budgets=128,512 lr=1e-4
bash run_online_dagger_local.sh dagger_t0_rms $S/btactile_t0_758850.pth budgets=128,512 rms_update=0
# privileged student, zero-shot (15 s)
bash run_zero_shot_local.sh runs/zsM_priv evalT:777022 policy=student mode=proprio_priv_gt \
  ckpt=$S/privileged_upper_bound_774499.pth
```

Each DAgger run prints one line per budget with the rotation reward per eval seed. Only the three 2,048-episode
checkpoints of set A are in the repo; the others can be regenerated with the commands above.

## 7. Open

- The same curve from Yuan's tacdirect student: does a better input and target adaptation add up?
- A fair comparison with Xinyao's RL fine-tuning, which starts from the same checkpoint (`btactile_t0`): same
  metric, same number of target episodes.
- Why 128 episodes hurts even at a low learning rate. One candidate is forgetting, since the reservoir then holds
  only MuJoCo data; mixing in IG data would test it.
