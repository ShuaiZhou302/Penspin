# All runs: losses, metrics and performance

Every training run, evaluation, f fit and fine-tuning run of the project as CSV tables, extracted from the raw logs and result JSONs of each experiment directory (directory names as in `docs/RUN_LOG.md`). Metric and loss definitions are in `docs/METRICS.md`. The `file` / `curve_file` columns name the source file inside its experiment directory; raw files are not in the repo. Paths, user and cluster names are replaced with placeholders.

## Tables

| File | One row per | Main columns |
|---|---|---|
| `training_runs.csv` | student training job (59) | `label`, `input_mode`, `student_contact_channel` (raw / `f:<model>` / `calib:<file>` / randomization), `train_seed`, `rounds`, `labels`, final training loss, final and minimum held-out loss, pen-pose error, `curve_file` |
| `training_curves/<dir>__<job>.csv` | DAgger round | `train_loss_l1` (replay-buffer minibatches), `heldout_loss_l1` (fresh on-policy rollout of that round, before training on it), `train_pose_cm`, `heldout_pose_cm`, `episode_len_steps`, `labels_so_far` |
| `ig_evals.csv` | Isaac Gym protocol eval (train job × eval seed, 64 episodes) | `rotation_reward`, `duration_s`, `ge_pi` |
| `target_sim_evals.csv` | closed-loop eval in SuperDex or MuJoCo (policy × eval seed, 64 episodes) | `sim`, `policy` (teacher / student), `label`, `train_job`, `friction`, `contact_override` / `joint_override` / `substeps` (sweeps), `rotation_reward`, `duration_s`, `ge_pi`, `ge_2pi`, physics metrics (`max_penetration_mm`, `max_joint_excess_rad`, `contact_on_rate`); `ig_rotation_reward_of_record` is the Isaac Gym policy that produced the initial-state recording, not the evaluated policy |
| `f_fits.csv` | f model (fit directory × budget × f seed) | dataset, extra splits, budget, training rows, `train_bce`; F1 / precision / recall of f on each held-out split; F1 of no alignment (`identity_*`) and of per-channel thresholds (`threshold_*`) for the same split |
| `finetune_runs.csv` | PenSpin-style fine-tuning run | budget, seed, success threshold (2π = official, π = relaxed), attempts, demos, frames, start / final train and val L1 |

## How to get the headline numbers

- A policy's score = mean `rotation_reward` over its 3 eval seeds; a method's score = mean ± sd over its 3 training seeds (`t0`, `t1`, `t2` in `label`).
- SuperDex main table: `target_sim_evals.csv`, `sim == SuperDex`, `friction == 1.0`, empty `contact_override`, `substeps == 1`.
- MuJoCo: `sim == MuJoCo`, empty overrides, `substeps == 1`. For f_M / calib_M use the rows labelled `[round-400 checkpoint]`; the `[round-2401 checkpoint]` rows come from an accidental 6x longer training (see `docs/design/MUJOCO_DESIGN_20261107.md` 5.4).
- Overfitting: compare `train_loss_l1` and `heldout_loss_l1` in `training_curves/`; `results/f_v4_overfit_curve_20261127.json` has the train / held-out curve of f.

## Labels

`proprio` = proprioception-only student; `A true pen pose` / `B estimated pen pose` = pen-pose students; `B+tactile (raw contact)` = estimator student reading raw Isaac Gym contact; `contact randomization`, `calibration v3/v4`, `f v3/v4/v5` = the same student trained on randomized / calibrated / f-aligned contact; `f_M`, `calib_M` = aligned / calibrated to MuJoCo; `privileged ...` = upper-bound and ablation students with simulator state; `ft`, `ft_diag`, `ft_M` = fine-tuned proprio students. Unlabelled rows are smoke tests and early pilots, kept for completeness.
