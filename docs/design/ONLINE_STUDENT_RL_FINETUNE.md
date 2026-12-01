# Online student RL fine-tuning in MuJoCo: why, how, and what we saw

Status: 2026-11-30, complete for the runs listed here. Numbers are in `results/online_rl_finetune_20261130.json`. The
per-run configs, training logs (`iters.jsonl`) and per-episode record evals are in `results/online_rl_20261130/`. The
log is `docs/RUN_LOG.md`. Code: `code/mujoco/tools/ppo_mj.py`, `synth_init.py`, `make_record_init.py`,
`eval_synth.py`, `summarize_online_rl.py`, and `code/mujoco/run_online_rl_local.sh`. Final checkpoints:
`models/students/btactile_t0_ppo_*.pth`.

## 1. Why

1. Aligning Isaac Gym (IG) to MuJoCo did not help the student (contact: f_M, calibration; dynamics:
   `docs/design/DYNAMICS_ALIGNMENT.md`). Training in MuJoCo itself did: online DAgger reaches 37–41
   (`docs/design/ONLINE_DAGGER.md`). But online DAgger needs the privileged teacher in the target.
2. The student is already a working policy, so it can be fine-tuned with RL in the target simulator from its own
   reward, with no teacher at all. That is the setting a real hand would have (reward from the pen state, no labels).
3. Questions:
   - How far does PPO in MuJoCo take the B+tactile student, and at which budget of MuJoCo episodes?
   - Does it help to use the PenSpin teacher's full reward and IG initial states, instead of a rotation-only reward
     and grasp-cache initial states?

## 2. How

### 2.1 PPO fine-tuning (`ppo_mj.py`)

- **Start:** `models/students/btactile_t0_758850.pth` (B+tactile, IG training seed 0, `proprio_tactile_ends_est`). All
  runs start from this one checkpoint.
- **Actor:** the student network itself, unchanged architecture. The policy is a Gaussian around its output with a
  learned, state-independent log-std (init −2, std 0.135). The executed action is clamp(sample, −1, 1), as everywhere
  else. The student's observation normalizer stays frozen. The pen-endpoint estimator keeps its auxiliary loss (labels
  from the simulator, as in DAgger training, `pose_w=1`).
- **Critic:** a separate MLP on privileged simulator inputs [obs (96), priv (61), t/400] (asymmetric actor-critic). It
  is only used in training; the deployed policy reads the same inputs as before.
- **PPO:** GAE γ 0.99, λ 0.95; clip 0.2; target KL 0.02 (early stop of the epoch loop); 5 epochs; minibatch 4,096
  (micro-batched); actor lr 3e-5, critic lr 1e-3; returns normalized by a running std. The first 3 iterations update
  the critic only (`warmup=3`). Falling ends the episode (no bootstrap); the 400-step cap is a truncation
  (bootstrapped).
- **Budget:** 64 MuJoCo episodes per iteration, 400 iterations = 25,600 episodes (about 3 M control steps). The
  checkpoints after 128 / 512 / 2,048 / 8,192 episodes are kept for the budget curve. Every 10 iterations the run also
  evaluates itself on held-out synthetic initial states (`eval_synth.py`; not the record eval below).
- **Implementation notes that mattered:**
  - The actor update runs with the model in eval mode. In train mode its dropout made the first-step KL 0.9 between
    identical parameters; in eval mode it is about 1e-9.
  - lr 1e-4 gave KL ≈ 0.056 per update (above the target); 3e-5 gives ≈ 0.01.

### 2.2 The two groups

| Group | Initial states | Reward | Runs (PPO seeds) |
|---|---|---|---|
| synth + rotation reward | PenSpin grasp cache `s029_50k`, rows [0, 40000) (eval rows [40000, 50000) held out); pen length, mass, restitution sampled as in `allegro_hand_hora.reset_idx` | clip(ω_z, −0.5, 0.5) − 1.0 × pen end z-extent | s0, s1, s2 |
| pairT + teacher reward | step 0 of the IG pairT records, seeds 100–102 (181 episodes; `make_record_init.py`, the same states online DAgger trains from) | PenSpin's full teacher reward (8 terms, scales from `AllegroHandHora.yaml`) | s0, s1, s2 |

The teacher reward, per control step (`synth_init.teacher_reward`): rotate +1.0 × clip(ω_z, −0.5, 0.5); obj_linvel
−0.3 (L1 of the pen velocity); pose_diff −0.1 (squared joint distance to the initial grasp); torque −0.1 (last
substep); work −1.0; z_dist −1.0 (pen point-cloud z-extent, 0 if ≤ 3 cm); position −0.1 (pen position to (0, 0,
0.615)); rotate_penalty −0.3 × max(ω_z − 1, 0).

Before training we checked the terms on 16 pairT episodes in MuJoCo (per-episode sums):

| Policy | steps | total | rotate | pose_diff | z_dist | rotate_penalty | obj_linvel | others |
|---|---|---|---|---|---|---|---|---|
| teacher | 268 | 81.7 | 117.3 | −27.4 | −3.4 | −2.4 | −2.1 | −0.2 |
| B+tactile t0 | 74 | 18.8 | 27.9 | −5.6 | −1.6 | −1.1 | −0.7 | −0.1 |

The two groups differ in both the initial states and the reward. They are not a single-factor ablation.

### 2.3 Evaluation

- MuJoCo zero-shot protocol (same as `run_zero_shot_local.sh`): record `evalFB:783809`, eval seeds 42–44 × 64 = 192
  episodes, observation noise on, IG pen lengths, the IG episode-end rule, 400-step cap (20 s).
- Rotation reward: the sum over steps of clip(ω_z, −0.5, 0.5), max 200. It is not a success rate. We also report the
  fraction of episodes with ≥ 2π total rotation, the hold time, and the fraction held for all 400 steps.
- Rule (`docs/METRICS.md`): paired per run, d = mean over eval seeds of (checkpoint − start), 2·SE from the 3 per-seed
  differences; between groups, d = mean_A − mean_B, SE = sqrt(sd_A²/3 + sd_B²/3).

### 2.4 Machine

One local workstation: AMD Ryzen 9 7900 (12 cores), RTX 4070 Ti for the PPO updates, rollouts on 20 CPU workers.
Python 3.12.14, mujoco 4.0.0, numpy 2.5.5, torch 2.7.1+cu126. One run of 400 iterations takes 30–37 min. See the
first caveat in section 5.

## 3. What we saw

Rotation reward on evalFB; ± is the sd over the 3 PPO seeds. The start checkpoint scores 35.65 here (37.59 / 35.69 /
33.67), holds 4.4 s on average, and reaches 2π in 4% of episodes.

### 3.1 Budget curve

| MuJoCo episodes | synth + rotation | pairT + teacher reward (s0 / s1 / s2) | mean ± sd |
|---|---|---|---|
| 0 (start) | 35.65 | 35.65 | 35.65 |
| 128 | 35.65 (s1) | 35.65 / 35.65 / 35.65 | 35.65 |
| 512 | 35.48 (s1) | 36.36 / 34.62 / 34.99 | 35.3 ± 0.9 |
| 1,920 | 40.99 (s0) | | |
| 2,048 | 41.52 (s1) | 39.84 / 41.66 / 44.22 | 41.9 ± 2.2 |
| 3,840 | 48.37 (s0) | | |
| 8,192 | 57.29 (s1); 55.75 (s0, 8,320) | 50.74 / 49.79 / 52.88 | 51.1 ± 1.6 |
| 25,600 | 70.31 (s0) / 75.78 (s1) / 90.71 (s2, 24,320) | 66.24 / 65.47 / 62.98 | 64.9 ± 1.7 |

At 128 episodes nothing has changed yet by construction: the first 3 iterations (192 episodes) train only the
critic.

Paired against the start (per run, d and 2·SE over eval seeds):

- 512 episodes: d between −1.0 and +0.7 in all four runs; within 2·SE (except pairT s1, d = −1.0, 2·SE 0.8).
- 2,048: d = +4.2 to +8.6, above 2·SE in all four runs.
- 8,192: d = +14 to +22, above 2·SE in all four runs.
- Final: d = +27 to +55, above 2·SE in all six runs.

### 3.2 Final checkpoints

| Run | Rotation reward | ≥ 2π | avg hold | held 20 s | longest episode |
|---|---|---|---|---|---|
| start (B+tactile t0) | 35.65 | 4% | 4.4 s | 0% | 239 steps |
| synth s0, it400 | 70.31 | 46% | 7.9 s | 0% | 344 |
| synth s1, it400 | 75.78 | 54% | 9.0 s | 0% | 327 |
| synth s2, it380 | 90.71 | 58% | 10.0 s | 0.5% (1/192) | 400 |
| pairT + teacher s0, it400 | 66.24 | 43% | 7.1 s | 0% | 237 |
| pairT + teacher s1, it400 | 65.47 | 30% | 7.0 s | 0% | 231 |
| pairT + teacher s2, it400 | 62.98 | 43% | 6.8 s | 0% | 213 |

Episode length in steps (0.05 s each), from the same evals:

| Run | mean | median | p90 | max |
|---|---|---|---|---|
| start | 89 | 90 | 170 | 239 |
| synth s0 / s1 | 159 / 180 | 174 / 236 | 252 / 295 | 344 / 327 |
| pairT + teacher s0 / s1 / s2 | 143 / 140 / 137 | 194 / 189 / 182 | 209 / 205 / 201 | 237 / 231 / 213 |

Group comparison at the end (synth s0 it400, s1 it400, s2 it380 against pairT + teacher s0–s2 it400): 78.9 ± 10.6 vs
64.9 ± 1.7, d = +14.0, 2·SE 12.4. By the rule synth + rotation is higher, but only just, and the margin comes from s2.
Without s2 the two synth runs (70.3, 75.8) are still above all three pairT runs.

### 3.3 In-training synthetic eval

The in-training eval (`eval_synth.py`, held-out grasp-cache states, eval seeds 42–44 × 64) starts at 41.6 for every
run and ends at 92.0 / 91.8 / 104.8 (synth s0 / s1 / s2 at it380) and 69.8 / 70.7 / 68.1 (pairT + teacher). It ranks
the runs like the record eval but sits higher: these states are not the record's, and the first observation history
is refilled instead of taken from the record.

## 4. What it means

- **RL in the target works, without a teacher.** From the same start checkpoint, PPO in MuJoCo goes from 35.7 to
  63–91 within 25,600 episodes. Every run passes the paired 2·SE rule from 2,048 episodes on, and ≥ 2π rises from 4% to
  30–58%.
- **At equal budget it is about as good as online DAgger, and it keeps improving.** At 2,048 episodes PPO gains +4 to
  +9 (start 35.7). Online DAgger from the same checkpoint gained +5.4 (set B, 32.9 → 38.3, another machine) and lost
  reward at 128 episodes; PPO does not lose reward early. Online DAgger stopped improving between 2,048 and 8,192
  episodes (41 in the single-seed run); PPO goes on to 50–57 at 8,192 and 63–91 at 25,600. PPO needs no privileged
  teacher in the target, but it needs ~10× more target episodes than the budgets DAgger was tested at.
- **The full teacher reward with IG initial states did worse, not better.** The pairT + teacher-reward runs lag from
  8,192 episodes on (51.1 vs 57.3) and end lower (64.9 vs 70–91), with a very consistent spread (sd 1.7). The two
  groups differ in two things, so we cannot say which one costs reward. The likely candidate is the pose_diff term:
  in MuJoCo it is the largest penalty even for the teacher (−27 per episode), and it pulls the fingers back to the
  initial grasp. The pairT runs also have a hard ceiling on episode length (no episode beyond ~240 steps, p90 ≈ 200)
  that the synth runs do not have.
- **Holding is still the weak point.** Even the best run holds the pen 10 s on average and keeps it for 20 s in 1 of
  192 episodes; the teacher keeps it in 44% (on evalT, 97.7).

## 5. Caveats

- **Machine.** B+tactile t0 scores 35.65 on evalFB here, against 32.66 on the cluster and 32.86 on the online-DAgger
  workstation, with the same records (SHA256SUMS OK) and package versions. On this machine a CPU torch 2.15 build
  gives 33.97 (35.52 / 36.02 / 30.36); MuJoCo rollouts are chaotic, so float-level differences add up. The teacher
  (evalT, numpy policy) reproduces the cluster's 97.73 exactly here. Compare the numbers in
  this document with each other; compare with other documents only through differences from each one's own start.
- **One start checkpoint.** All runs start from `btactile_t0`; the seeds are PPO seeds (rollout and sampling
  randomness), like set B of `ONLINE_DAGGER.md`, not IG training seeds. The 2·SE rule of `METRICS.md` is meant for
  training seeds.
- **synth s2 was stopped at iteration 388** (by request, to free the machine). Its it380 checkpoint (24,320 episodes)
  is used; its budget checkpoints were not evaluated on records. It is the best run by a wide margin and drives the
  group comparison.
- **The groups change two factors at once** (initial states and reward).
- **No teacher reference on evalFB.** The teacher's 97.7 (44% of episodes held 20 s) is on its own record evalT.
- The early s0 checkpoints (1,920 / 3,840 / 8,320 episodes) are the in-training eval checkpoints (it30 / it60 / it130),
  not the budget checkpoints; s0 was run before budget checkpoints were added.
- 128 episodes equals the start by construction (critic-only warm-up), so it says nothing about early PPO updates.

## 6. How to reproduce

Set up the MuJoCo workspace as in `docs/HANDOFF_GPU_RUNS.md` §2 (records in `isaac/runs/`). Copy
`code/mujoco/run_online_rl_local.sh` next to `run_zero_shot_local.sh`. Then, from the workspace root with the
environment active (a GPU is optional; 20 rollout workers by default, `workers=` to change):

```bash
CK=<repo>/models/students/btactile_t0_758850.pth
# synth initial states + rotation reward (the s0 run predates budget checkpoints; it used the same settings)
for s in 0 1 2; do bash run_online_rl_local.sh ppo_btactile_t0_synth_s$s $CK seed=$s; done
# pairT initial states + PenSpin teacher reward (runs/pairT_init.npz is built from the pairT records on first use)
for s in 0 1 2; do bash run_online_rl_local.sh ppo_btactile_t0_pairT_teacherrew_s$s $CK seed=$s init=runs/pairT_init.npz reward=teacher; done
# summary JSON (expects runs/<run>/ and the record evals renamed to runs/rec/<run>_<ckpt>_s{42,43,44}.json, as in results/online_rl_20261130/)
python tools/summarize_online_rl.py online_rl.json runs ppo_btactile_t0_synth_s1 ppo_btactile_t0_pairT_teacherrew_s0
```

Each run prints one line per evaluated checkpoint with the rotation reward per eval seed. Only the final checkpoints
are in the repo (`models/students/btactile_t0_ppo_{synth_s0_it400, synth_s1_it400, synth_s2_it380,
pairTteach_s{0,1,2}_it400}.pth`).

## 7. Open

- Separate the two factors: pairT + rotation reward, and synth + teacher reward; and the teacher reward without
  pose_diff.
- Why the pairT + teacher-reward policies never pass ~240 steps: split the episode ends by cause (pen centre low, end
  low, end high) and look at the pen height over time.
- Start from `btactile_t1` and `t2` so that the 2·SE rule applies to training seeds.
- The teacher on evalFB on this machine, and online DAgger on this machine, for a same-machine comparison.
