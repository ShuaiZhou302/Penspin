# Handoff: student-teacher gap experiments in Isaac Gym (branch `yuan`, 2026-11-28 .. 12-02)

Update 2026-12-02: RLFT continued to 2e8 steps (best two-seed mean = 200M: IG 112.4, MuJoCo 60.9; checkpoints
`models/students/yuan/rlft_t{0,1}_{150M,200M}.pth`); attribution control (PPO loss off) PASSED; rebound reward and PD-gain DR
did not improve MuJoCo (Section 4); new Section 6 = why RLFT still loses about half its score in MuJoCo (IG-side and
MuJoCo-side parameter sensitivity, failure-mode traces); Section 3 lists the new switches (all off by default).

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
| **RLFT** | **PPO fine-tuning of the tacdirect student in IG** (2 runs, paired with own init) | **1e8 steps: 51.6 -> 106.3, 45.5 -> 105.6** (paired d +54.7 / +60.1, 2SE 14.0 / 7.6); teacher 123.5 | **33.0 -> 55.4, 32.7 -> 56.6** (paired d +22.4 / +23.9, 2SE 2.8 / 9.2); hold 4.1 -> 7.2 s | **pre-registered claim PASSED** (both runs). 25M checkpoints independently re-evaluated on a second machine by a teammate (README item 11): both pass. Section 4 |
| RLFT to 2e8 | continuation 1e8 -> 2e8 steps, same config (beta 0.1; logstd and critic kept) | 100 / 150 / 200M: t0 106.3 / 113.8 / 113.8, t1 105.6 / 104.9 / 111.0 | t0 55.4 / 57.9 / 60.3, t1 56.6 / 63.5 / 61.4 | plateau after ~150M (descriptive). Best two-seed mean = **200M: IG 112.4, MuJoCo 60.9** (150M: 109.4 / 60.7) |
| RLFT attribution control | PPO actor loss off (`RLFT_PPO_COEF=0`, lr fixed 1e-5), everything else identical, 1e8 steps | 65.6 / 64.0 vs RLFT 106.3 / 105.6 (d +40.7 / +41.6, 2SE 10.1 / 8.7) | 36.9 / 38.9 vs 55.4 / 56.6 (d +18.5 / +17.6) | **pre-registered claim PASSED**: the RL objective, not large-scale on-policy BC, drives the gain (on-policy BC alone: IG +14.0 / +18.5 over init) |
| Rebound reward | + finger "rebound" penalty w = 0.15, +5e7 steps from RLFT 1e8, vs RLFT 150M | 115.0 / 106.1 vs 113.8 / 104.9 | 58.0 / 54.2 vs 57.9 / 63.5 | not established: rebound term -16.5 % in both runs (pre-registered threshold -20 %); w = 0.3 (t0 only): -25.8 %, IG 117.1, MuJoCo 56.2 |
| DR-RLFT v1 | PD-gain DR (P U(2.3, 3.9), D U(0.08, 0.16)), +5e7 steps from RLFT 1e8, vs RLFT 125M + 150M | 110.3 / 102.7 (150M) vs 113.8 / 104.9 | 58.6 / 58.4 vs 56.6 / 61.8 | no MuJoCo improvement (t0 d +2.0, 2SE 3.0; t1 d -3.4, 2SE 1.1) |
| MuJoCo-gap diagnostics | IG with the teammates' fitted IG->MuJoCo parameters; 20 MuJoCo parameter changes toward IG; failure-mode traces | fitted parameters cost RLFT 9.2 / 6.5 | no MuJoCo change recovers RLFT | the fitted parameters explain 0.17 / 0.16 of RLFT's IG->MuJoCo gap (pre-registered: not the cause). MuJoCo failures start with ring/middle finger contact loss. Section 6 |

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
| `code/mujoco/tools/render_rollouts_mj.py` | copied from origin/main; label shows `ckpt@input_mode`; `<label>=teacher` renders the privileged teacher | - |
| `code/student/rl_finetune.py` | `RLFT_PPO_COEF` (default 1), `RLFT_FIXED_LR=1` (default off: KL-adaptive lr); logs `env_rebound_penalty`, `env_rotation_reward` | default loss and lr rule unchanged (`ppo_coef == 1` uses the unscaled PPO loss) |
| `code/student/penspin/tasks/allegro_hand_hora.py` | `REWARD_REBOUND_W` (default 0 = off): reward -= w * sum over fingers not touching the pen (any FSR >= 0.05 N; pen-total channel excluded) of the squared joint deviation from the reset pose; `PENSPIN_DYNALIGN_PARAMS` (teammates' hook from origin/main, params only: restitution, rest_offset, joint_friction, armature) | unset: same values (0.01 / 0.001), no new random draws; IG regression `rlft_t0_150M` identical per eval seed (`runs/igsens/igsens_result.txt` stage 1) |
| `code/student/run_train_local.sh`, `run_ig_eval_local.sh` | `${EXTRA_OVERRIDES:-}` appended to the Hydra command line (the last duplicate override wins) | unset -> identical command line |
| `code/mujoco/tools/mj_env.py`, `run_zero_shot_local.sh` | `MJ_DYN="p_gain=..;d_gain=..;joint_friction=..;armature=.."` (summary key `mj_dyn`); the run script unsets it | unset -> the constants; `runs/sens` default row identical to the existing evals for all 5 policies |
| `code/mujoco/tools/closed_loop_mj.py`, `student_policy.py` | `trace=<file.npy>`: per step pen pose, angular velocity, 32 FSR forces, q, target, action, student pen-ends estimate; per episode the termination cause | all 15 traced runs identical to the untraced evals |

Known logging bug: in `runs/rl/rl*_chain.sh` the line `echo "$(date ...) END ... exit=$?"` always prints `exit=0` (the `$(date)`
substitution resets `$?`). Check the result files, not these exit codes. Fixed only in `runs/igsens/igsens_lane.sh`.

## 4. RLFT: PPO fine-tuning of the student in IG (2e8 steps done; attribution control done)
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
- Continuation to 2e8 steps (`runs/rl/rl2_chain.sh`, run name `rlft2_t*`, eval labels `rlft_t*_125M..200M`): another 1e8 steps
  from the 1e8 checkpoints, same config with beta 0.1, learned logstd and trained critic kept (`RLFT_KEEP_LOGSTD`,
  `RLFT_RESUME_CRITIC`, `RLFT_STEP_OFFSET`), fresh Adam (moments were not saved), env seed 100+seed. Descriptive (no pre-registered rule):

  | run | IG 100M / 125M / 150M / 175M / 200M | MuJoCo 100M / 125M / 150M / 175M / 200M | MuJoCo full 20 s (of 192) at 200M |
  |---|---|---|---|
  | rlft_t0 | 106.3 / 107.5 / 113.8 / 114.4 / **113.8** | 55.4 / 55.4 / 57.9 / 62.2 / **60.3** | 17 |
  | rlft_t1 | 105.6 / 107.7 / 104.9 / 108.3 / **111.0** | 56.6 / 60.1 / 63.5 / 56.9 / **61.4** | 24 |

  Gain over 1e8: about +6 IG and +5 MuJoCo, flat after ~150M; per seed the best MuJoCo checkpoint is 175M (t0) / 150M (t1), within
  noise of 200M. Checkpoints `models/students/yuan/rlft_t{0,1}_150M.pth` (used by the Section 6 diagnostics) and
  `rlft_t{0,1}_200M.pth` (= `rlft2_t*/final.pth`). Curves `runs/metrics/rlft2_t*.jsonl` (steps count from 1e8).
- **Attribution control (done; `runs/rl/PREREG_NOPPO.md`, `rl_noppo_chain.sh`, result `runs/rl/noppo_result.txt`):** identical run
  (4096 envs, same Gaussian sampling noise, beta schedule, pose loss, critic) with only the PPO actor loss off (`RLFT_PPO_COEF=0`).
  Without PPO the KL rule drives lr to its 1e-6 floor, so the control fixes lr at 1e-5 (`RLFT_FIXED_LR=1`), the typical RLFT lr.
  At 1e8: IG 65.6 / 64.0 vs RLFT 106.3 / 105.6 (RLFT - control d +40.7 / +41.6, 2SE 10.1 / 8.7) -> **pre-registered claim
  "RL contributes beyond on-policy BC" PASSED**. Large-scale on-policy BC alone gives IG +14.0 / +18.5 over the init and rises
  slowly (25M -> 100M: 57.4 -> 65.6, 50.7 -> 64.0). MuJoCo 36.9 / 38.9 vs 55.4 / 56.6. Last 50 iterations: training episode length
  120 / 124 (control) vs 224 / 226 (RLFT), while the control imitates the teacher at least as well (BC L1 1.80 / 1.77 vs 1.87 / 1.84).
- **Rebound reward** (`runs/rl/PREREG_REB.md`, `rl3_chain.sh` / `rl3b_chain.sh`, result `runs/rl/reb_result.txt`; motivation in
  `runs/review/finger_naturalness.py`: fingers that are not touching the pen drift away from the grasp): `REWARD_REBOUND_W` = 0.15,
  +5e7 steps from RLFT 1e8, vs RLFT at 150M. Rebound term -16.5 % in both runs (pre-registered threshold -20 % -> not established);
  IG +1.2 / +1.1 (no cost); MuJoCo t0 +0.1, t1 -9.3 (2SE 6.7; the t1 control's 150M score 63.5 is its best checkpoint). w = 0.3
  (t0 only): -25.8 %, IG 117.1 vs 113.8, MuJoCo 56.2 vs 57.9. With w = 0.15 the free-finger deviation is lower for all four fingers in both runs, but MuJoCo does not improve.
- **DR-RLFT v1** (`runs/rl/PREREG_DR.md`, `rl_dr_chain.sh`, result `runs/rl/dr_result.txt`): PD-gain randomization in training
  (P U(2.3, 3.9), D U(0.08, 0.16) via `EXTRA_OVERRIDES`), +5e7 steps from RLFT 1e8. Primary = MuJoCo, mean of 125M + 150M vs the
  control's same checkpoints: t0 58.6 vs 56.6 (d +2.0, 2SE 3.0), t1 58.4 vs 61.8 (d -3.4, 2SE 1.1) -> no MuJoCo improvement; IG cost
  acceptable (+0.2 / -2.5). The DR policies are more robust to PD changes in IG (Section 6, rows A2 / B3 / B4), but PD is not what
  limits MuJoCo.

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

## 6. Why RLFT still loses about half its score in MuJoCo (diagnostics, 2026-12-01 .. 12-02)
RLFT 150M: IG 113.8 / 104.9 vs MuJoCo 57.9 / 63.5. Score = hold time x rotation reward per second held: hold 7.73 / 8.45 s in
MuJoCo vs 13.11 / 12.14 s in IG, rate 7.50 / 7.51 vs 8.68 / 8.64 per s. Most of the gap is the shorter hold time.

**Evaluation protocols differ.** IG eval (`run_ig_eval_local.sh` + `configs/task/AllegroHandHora.yaml`): friction U(0.3, 3.0) per env,
PD gains U(2.5, 3.5) / U(0.09, 0.11), restitution U(0, 1), random external forces (`randomForceProbScalar=0.25`, `forceScale=2`).
MuJoCo eval: friction 1.0, P 3.0 / D 0.1, no forces.

**(a) IG-side sensitivity** (`runs/igsens/`: `PREREG_IGSENS.md`, `igsens_jobs.py`, `igsens_lane.sh`, result `igsens_result.txt`).
The IG eval was re-run with one change per row, using the teammates' fitted IG->MuJoCo parameters from origin/main
`results/dynalign_20261128.json` (`runs/igsens/A_fitted.json`). f = IG drop / (IG - MuJoCo).

| row | change | RLFT 150M t0 / t1 IG (default 113.8 / 104.9) | f t0 / t1 |
|---|---|---|---|
| A4 | IG eval with the MuJoCo eval settings (friction 1.0, P 3 / D 0.1, no forces) | 120.7 / 118.9 | -0.12 / -0.34 |
| B8 | all fitted parameters (friction 0.8-1.2 x 0.771, P x1.069, D x1.333, restitution, rest offset, joint friction, armature) | 104.6 / 98.4 | **0.17 / 0.16** |
| B1..B7 | one fitted parameter each | 99.3 .. 112.1 | -0.08 .. 0.20 |

- Pre-registered reading: f(B8) < 0.25 for both runs, so the fitted parameters do not explain the RLFT gap (no DR v2 on them).
  The protocol is not the cause either: matching it to MuJoCo raises IG.
- For the DAgger students the same B8 change explains most of their smaller gap (tacdirect 0.55 / 0.76, cluster B+tactile 1.08),
  consistent with the teammates' alignment results.

**(b) MuJoCo-side sensitivity** (`runs/sens/`: `PREREG_SENS.md`, `sens_run.py`, result `sens_result.txt`; `MJ_DYN` in `mj_env.py`).
20 MuJoCo configurations, each changing one thing from the default: PD gains, joint friction, armature and friction moved toward IG
(reciprocal of the fit) and away; all of them toward IG at once; contact solref / solimp, elliptic cone, condim 4, noslip, 2 and 4
substeps. 5 policies x 192 episodes each. No configuration raises RLFT in both runs (pre-registered: no candidate), and none restores
its rotation rate (7.20-7.97 per s vs IG 8.65).

**(c) Failure-mode traces** (`runs/fail/fail_analysis.py`, result `fail_result.txt`; `closed_loop_mj.py trace=`; descriptive).

| policy (192 MuJoCo episodes) | full 20 s | pen centre drop only | pen end out of bounds only | both | IG eval: full 20 s / centre / end (centre and end overlap) |
|---|---|---|---|---|---|
| teacher | 90 | 81 | 11 | 10 | - |
| tacdirect t0 | 0 | 86 | 58 | 48 | 4 / 150 / 108 |
| RLFT t0 150M | 11 | 110 | 43 | 28 | 102 / 70 / 48 |
| RLFT t1 150M | 27 | 105 | 40 | 20 | 88 / 87 / 48 |

Means over terminated episodes (RLFT t0 150M), "healthy" = steps 20-59 of long episodes:

| signal | healthy | 2-1 s before failure | 1-0.5 s before | last 0.5 s |
|---|---|---|---|---|
| ring finger in contact (any FSR >= 0.05 N) | 0.75 | **0.44** | 0.37 | 0.25 |
| middle finger in contact | 0.21 | 0.14 | 0.10 | 0.07 |
| thumb in contact | 0.45 | 0.56 | 0.42 | 0.41 |
| pen tilt abs(shaft z) | 0.054 | 0.088 | 0.095 | **0.176** |
| angular velocity z (rad/s) | 0.56 | 0.49 | 0.57 | 0.77 |
| student pen-ends estimate error (cm) | 0.39 | 0.67 | 0.70 | 0.85 |

- Sequence for every student (tacdirect, RLFT, both seeds): ring (and middle) finger contact is lost 1-2 s before the failure, then
  the pen tilts and speeds up, then the centre drops. RLFT fails the same way as the DAgger students, only later.
- The teacher loses ring contact the same way (0.80 -> 0.44) but brings the thumb in (0.31 -> 0.68) and survives 90 of 192 episodes.
- The pen-ends estimator is accurate in MuJoCo (median 0.45-0.52 cm over all steps), so an oracle-ends test is low priority.
- Protocol issue found: the MuJoCo termination rule uses length 0.52 x the record's last scale (0.1559 / 0.1510 / 0.1572 m for eval
  seeds 42 / 43 / 44), while IG uses `pen_length * obj_scale` (0.1413 / 0.1584 / 0.1486 m). 5-18 "end only" terminations per policy
  would not fire with the IG length. This lowers every policy's MuJoCo score a little but is not the main gap.
- Open: does ring/middle contact loss happen as often in IG (and the student recovers there), or does MuJoCo contact make the pen
  slip more often? Needs the same traces in IG.

## 7. Suggested next steps
1. IG-side traces of the Section 6c signals for RLFT (per-finger contact, tilt, angular velocity, termination cause): count slip
   events and recoveries in IG vs MuJoCo.
2. MuJoCo eval: use the IG termination length (Section 6c) and re-run all policies.
3. RLFT: more seeds; RLFT from the cluster B+tactile checkpoints (`models/students/btactile_t*`) to confirm it does not depend on tacdirect.
4. Fix or at least document the endpoint-noise scale (F1) before interpreting any "true ends" student.
5. Local vs cluster B+tactile gap: cross-evaluate `models/students/yuan/raw_t*_local.pth` on the cluster; compare GPU and
   torch/CUDA/isaacgym versions.

## Appendix A (generated from the result files)
P1 rows (cT10, fT10/fT100, fM/calibM r400, proprio) are local re-evaluations / reproductions from docs/HANDOFF_GPU_RUNS.md section 4
(`runs/p1/p1_chain.sh`); `check_btactile_*` are the cluster checkpoints evaluated here; `rlft_t*` without suffix = 1e8-step final;
`*_25M_early` = the 25M checkpoint evaluated while training was running (same checkpoint as `*_25M`).
`rlft_t*_125M..200M` = the continuation `rlft2_t*`; `rlft_noppo_*`, `rlft_reb*_*`, `rlft_dr_*` = Section 4 arms;
the IG-sensitivity rows (`igs_*`) are in `runs/igsens/igsens_result.txt` and the MuJoCo-sensitivity runs (`runs/sens/zs/`) in
`runs/sens/sens_result.txt`.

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
| rlft_dr_t0_125M | proprio_tactile_direct_ends_est | 107.99 | 125.83 | 100.51 | 111.44 |
| rlft_dr_t0_150M | proprio_tactile_direct_ends_est | 103.40 | 131.24 | 96.31 | 110.32 |
| rlft_dr_t1_125M | proprio_tactile_direct_ends_est | 93.52 | 125.48 | 95.96 | 104.99 |
| rlft_dr_t1_150M | proprio_tactile_direct_ends_est | 105.32 | 106.18 | 96.69 | 102.73 |
| rlft_noppo_t0_25M_early | proprio_tactile_direct_ends_est | 60.43 | 62.03 | 49.79 | 57.42 |
| rlft_noppo_t0_25M | proprio_tactile_direct_ends_est | 60.43 | 62.03 | 49.79 | 57.42 |
| rlft_noppo_t0_50M_early | proprio_tactile_direct_ends_est | 50.30 | 70.50 | 59.14 | 59.98 |
| rlft_noppo_t0_50M | proprio_tactile_direct_ends_est | 50.30 | 70.50 | 59.14 | 59.98 |
| rlft_noppo_t0_75M_early | proprio_tactile_direct_ends_est | 49.45 | 62.54 | 54.08 | 55.35 |
| rlft_noppo_t0_75M | proprio_tactile_direct_ends_est | 49.45 | 62.54 | 54.08 | 55.35 |
| rlft_noppo_t0 | proprio_tactile_direct_ends_est | 63.57 | 77.79 | 55.30 | 65.56 |
| rlft_noppo_t1_25M_early | proprio_tactile_direct_ends_est | 47.87 | 56.13 | 48.16 | 50.72 |
| rlft_noppo_t1_25M | proprio_tactile_direct_ends_est | 47.87 | 56.13 | 48.16 | 50.72 |
| rlft_noppo_t1_50M_early | proprio_tactile_direct_ends_est | 59.60 | 63.89 | 56.34 | 59.94 |
| rlft_noppo_t1_50M | proprio_tactile_direct_ends_est | 59.60 | 63.89 | 56.34 | 59.94 |
| rlft_noppo_t1_75M_early | proprio_tactile_direct_ends_est | 56.32 | 71.52 | 52.06 | 59.97 |
| rlft_noppo_t1_75M | proprio_tactile_direct_ends_est | 56.32 | 71.52 | 52.06 | 59.97 |
| rlft_noppo_t1 | proprio_tactile_direct_ends_est | 59.43 | 72.29 | 60.30 | 64.01 |
| rlft_reb03_t0_125M | proprio_tactile_direct_ends_est | 100.27 | 120.05 | 86.03 | 102.12 |
| rlft_reb03_t0_150M | proprio_tactile_direct_ends_est | 106.43 | 140.35 | 104.62 | 117.13 |
| rlft_reb_t0_125M_early | proprio_tactile_direct_ends_est | 98.82 | 134.05 | 104.02 | 112.30 |
| rlft_reb_t0_125M | proprio_tactile_direct_ends_est | 98.82 | 134.05 | 104.02 | 112.30 |
| rlft_reb_t0_150M | proprio_tactile_direct_ends_est | 109.44 | 130.80 | 104.85 | 115.03 |
| rlft_reb_t1_125M | proprio_tactile_direct_ends_est | 97.42 | 124.72 | 96.67 | 106.27 |
| rlft_reb_t1_150M | proprio_tactile_direct_ends_est | 96.88 | 128.57 | 92.75 | 106.07 |
| rlft_t0_125M_early | proprio_tactile_direct_ends_est | 97.24 | 125.22 | 100.09 | 107.52 |
| rlft_t0_125M | proprio_tactile_direct_ends_est | 97.24 | 125.22 | 100.09 | 107.52 |
| rlft_t0_150M | proprio_tactile_direct_ends_est | 98.01 | 134.01 | 109.40 | 113.81 |
| rlft_t0_175M | proprio_tactile_direct_ends_est | 111.50 | 128.71 | 103.08 | 114.43 |
| rlft_t0_200M | proprio_tactile_direct_ends_est | 102.75 | 128.43 | 110.11 | 113.76 |
| rlft_t0_25M_early | proprio_tactile_direct_ends_est | 75.74 | 85.00 | 61.29 | 74.01 |
| rlft_t0_25M | proprio_tactile_direct_ends_est | 75.74 | 85.00 | 61.29 | 74.01 |
| rlft_t0_50M | proprio_tactile_direct_ends_est | 81.42 | 107.51 | 89.31 | 92.75 |
| rlft_t0_75M | proprio_tactile_direct_ends_est | 89.35 | 121.96 | 84.75 | 98.69 |
| rlft_t0 | proprio_tactile_direct_ends_est | 94.38 | 125.21 | 99.24 | 106.27 |
| rlft_t1_125M | proprio_tactile_direct_ends_est | 106.47 | 119.44 | 97.22 | 107.71 |
| rlft_t1_150M | proprio_tactile_direct_ends_est | 101.02 | 120.49 | 93.27 | 104.93 |
| rlft_t1_175M | proprio_tactile_direct_ends_est | 103.56 | 121.49 | 99.73 | 108.26 |
| rlft_t1_200M | proprio_tactile_direct_ends_est | 108.88 | 128.92 | 95.06 | 110.95 |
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
| rlft_dr_t0_125M | 65.14 | 61.04 | 48.60 | 58.26 | 7.88 |
| rlft_dr_t0_150M | 62.24 | 59.36 | 55.34 | 58.98 | 8.01 |
| rlft_dr_t1_125M | 59.17 | 59.47 | 54.82 | 57.82 | 7.57 |
| rlft_dr_t1_150M | 62.25 | 57.20 | 57.20 | 58.88 | 7.81 |
| rlft_noppo_t0_25M | 33.62 | 35.87 | 33.75 | 34.41 | 4.27 |
| rlft_noppo_t0_50M | 42.11 | 36.82 | 33.75 | 37.56 | 4.59 |
| rlft_noppo_t0_75M | 43.06 | 34.45 | 36.76 | 38.09 | 4.63 |
| rlft_noppo_t0_final | 37.32 | 35.70 | 37.65 | 36.89 | 4.53 |
| rlft_noppo_t1_25M | 39.01 | 35.24 | 34.90 | 36.39 | 4.44 |
| rlft_noppo_t1_50M | 43.98 | 38.90 | 39.28 | 40.72 | 4.95 |
| rlft_noppo_t1_75M | 39.14 | 35.44 | 35.87 | 36.82 | 4.54 |
| rlft_noppo_t1_final | 44.67 | 34.39 | 37.77 | 38.95 | 4.78 |
| rlft_reb03_t0_150M | 60.26 | 55.54 | 52.90 | 56.23 | 7.46 |
| rlft_reb_t0_125M | 56.23 | 50.73 | 47.66 | 51.54 | 6.73 |
| rlft_reb_t0_150M | 63.92 | 61.16 | 48.88 | 57.99 | 7.71 |
| rlft_reb_t1_150M | 62.86 | 48.31 | 51.28 | 54.15 | 7.33 |
| rlft_t0_125M | 62.48 | 54.55 | 49.06 | 55.36 | 6.97 |
| rlft_t0_150M | 66.05 | 56.60 | 51.15 | 57.93 | 7.73 |
| rlft_t0_175M | 65.00 | 60.85 | 60.72 | 62.19 | 8.51 |
| rlft_t0_200M | 65.07 | 59.84 | 56.07 | 60.33 | 8.10 |
| rlft_t0_25M | 43.60 | 48.32 | 41.85 | 44.59 | 5.60 |
| rlft_t0_50M | 56.90 | 47.47 | 44.18 | 49.52 | 6.21 |
| rlft_t0_75M | 55.77 | 47.85 | 48.00 | 50.54 | 6.51 |
| rlft_t0_final | 57.55 | 57.50 | 51.14 | 55.40 | 7.15 |
| rlft_t1_125M | 63.03 | 58.85 | 58.31 | 60.07 | 7.88 |
| rlft_t1_150M | 67.36 | 64.11 | 58.88 | 63.45 | 8.45 |
| rlft_t1_175M | 59.06 | 58.81 | 52.76 | 56.88 | 7.72 |
| rlft_t1_200M | 69.35 | 53.04 | 61.85 | 61.41 | 8.29 |
| rlft_t1_25M | 48.37 | 42.34 | 47.35 | 46.02 | 5.70 |
| rlft_t1_50M | 54.50 | 48.33 | 49.73 | 50.85 | 6.39 |
| rlft_t1_75M | 61.39 | 51.11 | 49.35 | 53.95 | 6.89 |
| rlft_t1_final | 53.24 | 64.85 | 51.67 | 56.59 | 7.26 |
| tacdirect_t0 | 34.14 | 33.29 | 31.51 | 32.98 | 4.14 |
| tacdirect_t1 | 32.87 | 31.84 | 33.30 | 32.67 | 4.23 |
| tacdirect_t2 | 34.22 | 34.37 | 31.13 | 33.24 | 4.27 |
| teacher | 113.21 | 101.51 | 85.96 | 100.23 | 11.29 |
| xmod_t0 | 36.60 | 30.04 | 29.35 | 31.99 | 3.99 |
| xmod_t1 | 27.95 | 26.48 | 27.82 | 27.42 | 3.42 |
