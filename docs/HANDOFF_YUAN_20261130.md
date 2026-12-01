# Handoff: student-teacher gap experiments in Isaac Gym (branch `yuan`, 2026-11-28 .. 12-01)

Update 2026-12-01: RLFT final (1e8 steps) results, tacdirect verdict corrected to "not established", Section 5 rewritten
(training curves match the cluster round by round), local checkpoints for cross-evaluation, machine paths removed
(run scripts read `code/student/runs/local_env.sh`; template `local_env.example.sh`).

All numbers are from one local machine (4x RTX 3090), not the cluster. Isaac Gym (IG) scores use the repo protocol
`code/student/run_ig_eval_local.sh` (eval seeds 42/43/44 x 64 envs, `mean_rotation_reward_after_warmup`). MuJoCo scores use
`code/mujoco/run_zero_shot_local.sh` with record `evalFB:783809` (eval seeds 42/43/44, `summary.sdx_rot_reward_mean`).
"d / 2SE" is the difference of means and two standard errors over training seeds unless stated otherwise.

## 0. Reading order (for a person or an agent)
1. Section 1 (results in one table), then Section 2 (what each experiment changed, exactly).
2. Section 3 (code changes; every change keeps the old modes bit-identical, how that was checked).
3. Pre-registered rules and analysis scripts: `code/student/runs/<exp>/PREREG_*.md`, `*_analysis.py`, `*_result.txt`.
4. Raw numbers: Appendix A (all IG / MuJoCo evaluations), `code/student/runs/objpose_*_local.json` (IG),
   `code/student/runs/zs/*.json` (MuJoCo), `code/student/runs/metrics/*.jsonl` (training curves).
5. Local vs cluster discrepancy for the B+tactile student: `code/student/runs/s3/REPRO_raw_local.md`.

## 1. Results in one table
| experiment | change vs its control (only this) | IG | MuJoCo | verdict |
|---|---|---|---|---|
| S1 pose weight | POSE_LOSS_WEIGHT 1 -> 0.1 / 0 (seed 0) | 41.70 / 40.98 vs local raw 29.98 | - | no gain vs cluster B+tactile (42.9) |
| S2/S3 **tacdirect** | tactile encoder feature also enters the policy (Linear 32->40), 3 seeds | 50.48 vs local raw 33.48 (pre-registered PASS) | 32.96 vs 28.02 | **not established** (small positive). The pre-registered pass is inflated by the weak local control. Exploratory vs cluster B+tactile checkpoints: IG +7.4 > 2SE 6.2 (passes, not pre-registered), MuJoCo +3.3 < 2SE 3.4. Cluster replication (3 seeds): IG 46.6+-4.7 vs 42.9+-2.3, MuJoCo 31.3 vs 29.9, both within 2SE. |
| S4a emb | + Linear(32->32)+ReLU token embedding in both temporal encoders (2 seeds) | 45.96 vs tacdirect 50.48 (d -4.5, 2SE 5.3) | 29.17 vs 32.96 | no gain (stopped at 2 seeds) |
| S4b xmod | both encoders read cat(proprio, tactile) tokens 30x64 (2 seeds) | 46.33 (d -4.2, 2SE 8.8) | 29.71 | no gain (stopped at 2 seeds) |
| H60 | 60-frame proprio/tactile history instead of 30 (3 seeds) | 47.64 (d -2.8, 2SE 5.5) | 31.37 (d -1.6, 2SE 1.2) | no gain (pre-registered, both primaries fail) |
| TF tacforce | tactile = log force magnitude instead of binary (3 seeds) | held-out L1 r51-100: 2.153 vs 2.186 (d -0.033, 2SE 0.029) | - | ~1.5 %; stopped at round ~100 |
| **RLFT** | **PPO fine-tuning of the tacdirect student in IG** (2 runs, paired with own init) | **1e8 steps: 51.6 -> 106.3, 45.5 -> 105.6** (paired d +54.7 / +60.1, 2SE 14.0 / 7.6); teacher 123.5 | **33.0 -> 55.4, 32.7 -> 56.6** (paired d +22.4 / +23.9, 2SE 2.8 / 9.2); hold 4.1 -> 7.2 s | **pre-registered claim PASSED** (both runs). 25M checkpoints independently re-evaluated on a second machine by a teammate (README item 11): both pass. Attribution control (PPO loss off) not run yet; continuation to 2e8 steps running, Section 4 |

Reading: changing the student's encoders or inputs (S4a, S4b, H60, TF) leaves the imitation error on a plateau
(held-out L1 ~1.94-1.97 at rounds 311-330 for all of them). Changing the training objective (RLFT) moves both IG and MuJoCo.
This is consistent with the teammates' findings that the privileged student reaches the teacher (IG 122.1 vs 123.5;
MuJoCo 96 vs 100.7): the gap is what the student can observe, and imitating a teacher that uses unobservable information is not
the best policy under the student's observations ("imitation gap").

## 2. Experiments (all: B+tactile DAgger recipe of `run_train_local.sh`, 400 rounds, 48 envs, reservoir 196608, unless stated)
Control variables: every arm differs from its control by exactly the listed item; launch scripts print a dry-run of all env vars.

- **S1** `runs/s1/s1_chain.sh`: raw_t0_local (control = cluster B+tactile recipe), pw01_t0, pw0_t0, res4x_t0 (killed at round 216).
- **S2/S3** `runs/s2/s2_chain.sh`, `runs/s3/s3_chain.sh <gpu> <raw|tacdirect|ckpt> <seed>`: tacdirect t0/t1/t2 vs raw t0/t1/t2 local;
  `ckpt` = local IG eval of the cluster checkpoints `models/students/btactile_t*` (45.12 / 44.29 / 39.92, cluster 42.9: eval matches).
  Pre-registration `runs/s3/PREREG_S3.md`, analysis `runs/s3/s3_analysis.py`, output `runs/s3/s3_analysis_result.txt`.
  New mode `proprio_tactile_direct_ends_est` (826,543 params): `tac_fuse = Linear(32, 40)` on the tactile transformer output,
  concatenated to the policy input before tanh (154 -> 194).
- **Common-state BC** (second primary metric in S3/S4/H60): BC L1 of each checkpoint on one fixed set of states that none of the
  compared students was trained on (S3/S4: 40,000 samples, randperm seed 5, of the `pw01_t0` reservoir; H60/TF: a new set collected
  by `common_set.py`, below). Separates "imitates the teacher better on the same states" from closed-loop luck.
- **Review findings** (independent review, re-run by us; scripts `runs/review/`):
  F1 the env endpoint observation `obj_ends` has U(+-4 cm) noise per coordinate per frame (`allegro_hand_hora.py:443-444`,
  `pen_radius = 0.04` is not multiplied by the object scale 0.29), so the pose-L1 floor is 2.00 cm and "mode A (true ends)" students
  are trained on very noisy ends; F2 tacdirect ignores the 18-d endpoint feature (permutation +0.007) and mostly uses `tac_fuse`;
  F3 on common states the local raw_t0 is the weakest B+tactile student (BC 2.09-2.10 vs cluster seeds 2.02-2.08).
- **S4** `runs/s4/s4_chain.sh <gpu> <emb|xmod> <seed>`: modes `..._emb` (828,655 params) and `..._xmod` (830,703); stopped after
  2 seeds/arm (`runs/s4/PREREG_S4.md` records the stop); interim analysis `runs/s4/s4_analysis_interim_wave1.txt`.
- **H60** `runs/h60/h60_chain.sh <gpu> <seed>`: `PROPRIO_LEN=60` (sets `task.env.hora.propHistoryLen` and `train.ppo.proprio_len`);
  positional-encoding table 61 rows (rows 0-30 identical to the 31-row table); trainable params unchanged. 60-frame activations
  OOM a 24 GB GPU at minibatch 4096, so `GRAD_ACCUM=2` (2 x 2048, same minibatch/lr/updates; gradient equal to 1.8e-14 in float64).
  Common set `runs/h60/collect_common.sh` (pw01_t0 drives the training env, seed 5, 48 envs x 2048 steps, teacher labels).
  Result `runs/h60/h60_analysis_result.txt`.
- **TF** `runs/tf/tf_chain.sh <gpu> <seed>`: mode `..._force` (network identical to tacdirect); env `TACTILE_FORCE=1` (set by the run
  scripts from the mode suffix) makes the student channel `mask * log1p(F/0.05)/log1p(20)` where the binary channel is on, reusing
  the same latency/dropout random samples (env asserts `(force > 0) == binary` every step; teacher privileged tactile stays binary).
  Note: FSR index 11 (`link_13.0_fsr`) is not in the URDF; its IG handle is -1 = the last body = **total contact force on the pen**
  (`mj_env.py` ports this). Force scale IG vs MuJoCo under the teacher: `runs/tf/mujoco_force_scale_check.txt`.
- **RLFT** `runs/rl/rl_chain.sh <gpu> <seed>` (Section 4).

## 3. Code changes on `yuan` (all default to the previous behaviour)
| file | change | how the old behaviour was checked |
|---|---|---|
| `code/student/penspin/algo/models/models.py` | modes `proprio_tactile_direct_ends_est` (+`_emb`, `_xmod`, `_force`); `student_tconv(input_mode, proprio_len)` | `runs/checks/s4_check.py`: state_dict and outputs of all 9 previous modes bit-identical before/after (CPU, seed 0) |
| `code/student/penspin/algo/models/block.py` | `TemporalTransformer(..., pe_len=31)` | default 31 = previous table |
| `code/student/dagger_train.py` | new modes in the mode lists; `GRAD_ACCUM` (default 1 = unchanged code path); dispatch to `common_set.py` (`COMMON_SET_OUT`) and `rl_finetune.py` (`RLFT_INIT`); `TACTILE_FORCE` / mode consistency assert | default path textually unchanged |
| `code/student/penspin/tasks/allegro_hand_hora.py` | `_tactile_force()` channel (off unless `TACTILE_FORCE=1`) | no new random draws; force common set reproduces the binary set exactly (same states, targets, `binary == (force > 0)` on all 94M entries) |
| `code/student/run_train_local.sh`, `run_ig_eval_local.sh` | `PROPRIO_LEN`, `NUM_ENVS`, `HORIZON` overrides; `TACTILE_FORCE=1` iff mode ends with `_force` | unset -> identical command line |
| `code/student/common_set.py` (new) | collects a fixed common-state set with a fixed driver policy | - |
| `code/student/rl_finetune.py` (new) | PPO fine-tuning of a DAgger student (Section 4); continuation options `RLFT_STEP_OFFSET`, `RLFT_KEEP_LOGSTD`, `RLFT_RESUME_CRITIC` (off by default) | continuation smoke test: logstd kept (-2.86), beta 0.1, loaded critic loss 0.04 |
| `code/student/runs/*/*.sh`, `*.py` | repo path derived from the script location; conda paths from `runs/local_env.sh` (template `runs/local_env.example.sh`) | dry-runs print the same env vars as before |
| `code/mujoco/tools/{teacher_np,student_policy,closed_loop_mj}.py` | history length read from the checkpoint PE table; `tactile='force'` channel from the mode suffix | tacdirect_t0 MuJoCo: all 64 episodes identical before/after |
| `code/mujoco/tools/render_rollouts_mj.py` | copied from origin/main; label shows `ckpt@input_mode` | - |

## 4. RLFT: PPO fine-tuning of the student in IG (1e8 steps done; continuation running)
- Start: S3 `tacdirect_t0` / `tacdirect_t1` DAgger checkpoints (`models/students/yuan/tacdirect_t*.pth`). The deployed network,
  inputs and checkpoint format are unchanged (`mode=proprio_tactile_direct_ends_est` in IG and MuJoCo eval).
- Actor = the student (all params trainable; obs normalizer frozen; logstd initialised to the teacher's per-joint logstd, mean -2.77;
  dropout off in rollouts and updates). Critic = new MLP [512,256,128] on (obs96, priv61, critic_info100), training only.
- Loss = PPO (clip 0.2) + beta * L1(clamp(mu), teacher action) on the rollout states (beta 1.0 until 10M steps, linear to 0.1 at
  50M, then 0.1) + endpoint pose loss (weight 1, as in DAgger). Critic warm-up 20 iterations (actor asserted unchanged).
- 4096 envs x horizon 16 (65,536 steps/iteration), minibatch 4096 x 5 epochs, lr 1e-5 KL-adaptive (threshold 0.008, max 1e-4;
  a smoke test with 3e-4 gave KL 4.5 at the first actor update), gamma 0.99, lambda 0.95, reward x0.01 + timeout bootstrap.
  ~14 s/iteration, 1e8 steps ~6 h per run, 17.9 GB GPU memory.
- Pre-registered rule `runs/rl/PREREG_RL.md`: per run, IG of the final checkpoint vs its own init, paired over eval seeds;
  claim only if both runs pass d > 2SE.
- Results `runs/rl/rl_result.txt` (IG and MuJoCo at 25/50/75/100M, all paired with the init):

  | run | IG init / 25M / 50M / 75M / 100M | MuJoCo init / 25M / 50M / 75M / 100M |
  |---|---|---|
  | rlft_t0 | 51.6 / 74.0 / 92.8 / 98.7 / **106.3** | 33.0 / 44.6 / 49.5 / 50.5 / **55.4** |
  | rlft_t1 | 45.5 / 75.8 / 92.7 / 98.0 / **105.6** | 32.7 / 46.0 / 50.9 / 54.0 / **56.6** |

  Checkpoints `models/students/yuan/rlft_t{0,1}_25M.pth` and `rlft_t{0,1}_100M.pth`. Training reward / episode length still
  rising at 1e8 steps (episode length 108 -> ~235; `runs/metrics/rlft_t*.jsonl`).
- Indirect attribution evidence: after beta fell to 0.1 (50M+), the BC L1 to the teacher on the rollout states rose (1.78 -> 1.87)
  while reward and IG kept rising, i.e. the late gains do not come from imitating the teacher more closely. Not a substitute for
  the control below.
- Continuation (running at this update, `runs/rl/rl2_chain.sh`): another 1e8 steps from the 1e8 checkpoints, same config with
  beta 0.1, learned logstd and trained critic kept (`RLFT_KEEP_LOGSTD`, `RLFT_RESUME_CRITIC`, `RLFT_STEP_OFFSET`), fresh Adam
  (moments were not saved), env seed 100+seed; checkpoints tagged 125M..200M.
- **Open confound:** with beta = 1 early, part of the gain may come from large-scale on-policy BC (4096 envs of fresh teacher labels
  per iteration = a much larger DAgger) rather than from the RL objective. Planned control (agreed with a teammate): identical run
  (4096 envs, same Gaussian sampling noise, same beta schedule, pose loss, lr/KL rule) with only the PPO actor loss weight set to 0
  (an `RLFT_PPO_COEF` switch, default 1). Not run yet.

## 5. Local vs cluster: B+tactile student trained here scores ~10 points lower (unresolved)
- IG: local raw t0/t1/t2 = 29.98 / 35.03 / 35.44 (33.5) vs the cluster checkpoints 45.12 / 44.29 / 39.92 (43.1) evaluated on this
  machine with the same script (cluster: 42.9), so evaluation is not the cause. Recipe, code, config, URDF, grasp cache and teacher
  hashes are identical (`runs/s3/REPRO_raw_local.md`; confirmed by a teammate).
- **Training curves match the cluster round by round** (cluster CSVs `results/all_runs/training_curves/*758850/772991/772994.csv`
  on main vs `runs/metrics/raw_t*_local.jsonl`): rounds 381-400 held-out L1 2.06/2.06/2.05 vs 2.06/2.06/2.08, episode length
  101/96/99 vs 95/100/100, train loss 1.98/1.99/2.01 vs 1.99/1.99/2.01 (same agreement at rounds 1-10, 51-100, 201-300).
- Noise decomposition of the 6 checkpoints (two-way: checkpoint x eval seed): eval-seed effect -3.5/+4.8/-1.3; residual eval noise
  sd 3.7 per score -> 2.1 for a 3-seed mean; spread within each group of 3 training seeds sd 3.0 (local) / 2.8 (cluster); gap
  between groups 9.6. Pure chance is unlikely (~2-5 %).
- The local final checkpoints are also slightly worse imitators on common states (S3 common-state BC 2.100/2.064/2.134 vs
  2.032/2.060/2.062); across the 6 checkpoints corr(BC, IG) = -0.71 (all 9 S3 checkpoints: -0.84), slope ~ -116 IG per BC unit,
  i.e. the BC difference (0.048) accounts for roughly half of the IG gap. On-policy training metrics (each student on its own state
  distribution, averaged over rounds) do not show this.
- Not explained: local tacdirect (50.5) is not lower than the cluster tacdirect replication (46.6). Remaining candidates are subtle
  numerical differences (GPU model, torch/CUDA/cuDNN version and defaults such as TF32, PhysX build) that leave training averages
  unchanged. Checkpoints for cross-evaluation: `models/students/yuan/raw_t{0,1,2}_local.pth`.
- Does not affect RLFT, which is paired with its own init (and was reproduced on a second machine).

## 6. Suggested next steps
1. RLFT: attribution control (PPO actor loss off, Section 4); continuation to 2e8 steps (running); more seeds.
2. RLFT from the cluster B+tactile checkpoints (`models/students/btactile_t*`) to confirm it does not depend on tacdirect.
3. Fix or at least document the endpoint-noise scale (F1) before interpreting any "true ends" student.
4. Local vs cluster B+tactile gap: cross-evaluate `models/students/yuan/raw_t*_local.pth` on the cluster; compare GPU and
   torch/CUDA/isaacgym versions.

## Appendix A (generated from the result files)
P1 rows (cT10, fT10/fT100, fM/calibM r400, proprio) are local re-evaluations / reproductions from docs/HANDOFF_GPU_RUNS.md section 4
(`runs/p1/p1_chain.sh`); `check_btactile_*` are the cluster checkpoints evaluated here; `rlft_t*` without suffix = 1e8-step final;
`*_25M_early` = the 25M checkpoint evaluated while training was running (same checkpoint as `*_25M`).

### A1. Isaac Gym protocol evaluations on this machine (run_ig_eval_local.sh; eval seeds 42/43/44 x 64 envs; mean_rotation_reward_after_warmup)
| run label | input_mode | seed 42 | seed 43 | seed 44 | mean |
|---|---|---|---|---|---|
| proprio_t1 | proprio | 12.34 | 14.27 | 12.85 | 13.15 |
| proprio_t2 | proprio | 15.76 | 21.11 | 17.37 | 18.08 |
| emb_t0 | proprio_tactile_direct_ends_est_emb | 38.14 | 61.22 | 38.35 | 45.90 |
| emb_t1 | proprio_tactile_direct_ends_est_emb | 46.40 | 50.44 | 41.21 | 46.01 |
| h60_t0 | proprio_tactile_direct_ends_est | 43.41 | 57.98 | 42.84 | 48.08 |
| h60_t1 | proprio_tactile_direct_ends_est | 42.76 | 53.42 | 41.88 | 46.02 |
| h60_t2 | proprio_tactile_direct_ends_est | 48.36 | 48.78 | 49.30 | 48.81 |
| rlft_t0_25M_early | proprio_tactile_direct_ends_est | 75.74 | 85.00 | 61.29 | 74.01 |
| rlft_t0_25M | proprio_tactile_direct_ends_est | 75.74 | 85.00 | 61.29 | 74.01 |
| rlft_t0_50M | proprio_tactile_direct_ends_est | 81.42 | 107.51 | 89.31 | 92.75 |
| rlft_t0_75M | proprio_tactile_direct_ends_est | 89.35 | 121.96 | 84.75 | 98.69 |
| rlft_t0 | proprio_tactile_direct_ends_est | 94.38 | 125.21 | 99.24 | 106.27 |
| rlft_t1_25M_early | proprio_tactile_direct_ends_est | 68.07 | 91.63 | 67.57 | 75.76 |
| rlft_t1_25M | proprio_tactile_direct_ends_est | 68.07 | 91.63 | 67.57 | 75.76 |
| rlft_t1_50M | proprio_tactile_direct_ends_est | 82.55 | 113.33 | 82.06 | 92.65 |
| rlft_t1_75M | proprio_tactile_direct_ends_est | 87.02 | 116.67 | 90.40 | 98.03 |
| rlft_t1 | proprio_tactile_direct_ends_est | 103.33 | 120.00 | 93.49 | 105.61 |
| tacdirect_t0 | proprio_tactile_direct_ends_est | 48.68 | 56.74 | 49.28 | 51.57 |
| tacdirect_t1 | proprio_tactile_direct_ends_est | 39.30 | 56.15 | 40.95 | 45.46 |
| tacdirect_t2 | proprio_tactile_direct_ends_est | 50.65 | 65.22 | 47.37 | 54.41 |
| xmod_t0 | proprio_tactile_direct_ends_est_xmod | 51.18 | 54.27 | 44.06 | 49.84 |
| xmod_t1 | proprio_tactile_direct_ends_est_xmod | 37.69 | 46.39 | 44.39 | 42.82 |
| cT10_t0 | proprio_tactile_ends_est | 26.62 | 30.05 | 28.82 | 28.50 |
| calibM_t0_r400 | proprio_tactile_ends_est | 40.34 | 50.42 | 38.46 | 43.08 |
| calibM_t1_r400 | proprio_tactile_ends_est | 44.15 | 47.01 | 44.37 | 45.18 |
| calibM_t2_r400 | proprio_tactile_ends_est | 37.18 | 52.56 | 41.76 | 43.84 |
| check_btactile_t0 | proprio_tactile_ends_est | 34.51 | 54.45 | 46.40 | 45.12 |
| check_btactile_t1 | proprio_tactile_ends_est | 44.23 | 47.96 | 40.67 | 44.29 |
| check_btactile_t2 | proprio_tactile_ends_est | 38.07 | 43.58 | 38.11 | 39.92 |
| fM_t0_r400 | proprio_tactile_ends_est | 29.83 | 33.78 | 30.00 | 31.20 |
| fM_t1_r400 | proprio_tactile_ends_est | 29.20 | 35.70 | 35.51 | 33.47 |
| fM_t2_r400 | proprio_tactile_ends_est | 30.39 | 36.12 | 29.46 | 31.99 |
| fT100_t0 | proprio_tactile_ends_est | 22.24 | 28.52 | 23.51 | 24.76 |
| fT10_t0 | proprio_tactile_ends_est | 23.63 | 25.59 | 19.01 | 22.74 |
| pw01_t0 | proprio_tactile_ends_est | 34.55 | 48.65 | 41.90 | 41.70 |
| pw0_t0 | proprio_tactile_ends_est | 40.07 | 45.56 | 37.31 | 40.98 |
| raw_t0_local | proprio_tactile_ends_est | 26.72 | 32.74 | 30.49 | 29.98 |
| raw_t1_local | proprio_tactile_ends_est | 29.60 | 40.74 | 34.75 | 35.03 |
| raw_t2_local | proprio_tactile_ends_est | 35.86 | 38.85 | 31.61 | 35.44 |

### A2. MuJoCo zero-shot (code/mujoco/run_zero_shot_local.sh, record evalFB:783809, eval seeds 42/43/44; summary.sdx_rot_reward_mean)
| run label | seed 42 | seed 43 | seed 44 | mean | hold (s) |
|---|---|---|---|---|---|
| btactile_t0 | 30.20 | 36.98 | 31.41 | 32.87 | 4.16 |
| btactile_t1 | 27.32 | 26.28 | 27.46 | 27.02 | 3.48 |
| btactile_t2 | 31.92 | 30.38 | 25.43 | 29.25 | 3.81 |
| emb_t0 | 30.47 | 30.18 | 29.97 | 30.21 | 3.91 |
| emb_t1 | 28.82 | 27.48 | 28.12 | 28.14 | 3.60 |
| h60_t0 | 31.18 | 30.11 | 29.31 | 30.20 | 3.91 |
| h60_t1 | 36.44 | 27.01 | 32.48 | 31.98 | 4.09 |
| h60_t2 | 34.19 | 31.59 | 30.05 | 31.94 | 4.05 |
| raw_t0_local | 27.30 | 25.79 | 26.03 | 26.37 | 3.39 |
| raw_t1_local | 28.69 | 25.61 | 26.75 | 27.02 | 3.49 |
| raw_t2_local | 32.88 | 29.73 | 29.42 | 30.68 | 4.01 |
| rlft_t0_25M | 43.60 | 48.32 | 41.85 | 44.59 | 5.60 |
| rlft_t0_50M | 56.90 | 47.47 | 44.18 | 49.52 | 6.21 |
| rlft_t0_75M | 55.77 | 47.85 | 48.00 | 50.54 | 6.51 |
| rlft_t0_final | 57.55 | 57.50 | 51.14 | 55.40 | 7.15 |
| rlft_t1_25M | 48.37 | 42.34 | 47.35 | 46.02 | 5.70 |
| rlft_t1_50M | 54.50 | 48.33 | 49.73 | 50.85 | 6.39 |
| rlft_t1_75M | 61.39 | 51.11 | 49.35 | 53.95 | 6.89 |
| rlft_t1_final | 53.24 | 64.85 | 51.67 | 56.59 | 7.26 |
| tacdirect_t0 | 34.14 | 33.29 | 31.51 | 32.98 | 4.14 |
| tacdirect_t1 | 32.87 | 31.84 | 33.30 | 32.67 | 4.23 |
| tacdirect_t2 | 34.22 | 34.37 | 31.13 | 33.24 | 4.27 |
| xmod_t0 | 36.60 | 30.04 | 29.35 | 31.99 | 3.99 |
| xmod_t1 | 27.95 | 26.48 | 27.82 | 27.42 | 3.42 |
