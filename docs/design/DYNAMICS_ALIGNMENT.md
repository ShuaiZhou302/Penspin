# Dynamics alignment of Isaac Gym to MuJoCo: why we tried it, how, and what we saw

Status: 2026-11-29. Seed-0 results for 3 of the 4 cells. Still running: seeds 1-2 of the two raw-contact cells, and
the A + f_M cell. Numbers are in `results/dynalign_20261128.json` (fits, held-out checks, `student_results`) and
`results/termination_audit_20261129.json` (episode-end rule). The log is `docs/RUN_LOG.md`. Code:
`code/student/ig_dynalign.py`, `dynalign_delta.py`, `dynalign_overrides.py`, the `PENSPIN_DYNALIGN_PARAMS` /
`PENSPIN_DELTA_NET` hooks in `penspin/tasks/allegro_hand_hora.py`, `code/mujoco/tools/collect_nextstate_mj.py`, and
`code/mujoco/tools/termination_audit_mj.py`.

## 1. Why we tried it

1. Students trained in Isaac Gym (IG) lose a lot in MuJoCo. The B+tactile student scores 43.6 in IG but 29.9 ± 1.4 in
   MuJoCo (rotation reward, 3 training seeds). In MuJoCo it holds the pen about 4 s per episode (episodes are capped
   at 20 s). For reference, the privileged teacher holds it 11.0 s in MuJoCo (reward 97.7, eval seeds 42-44).
2. Our first guess was the tactile signal, since IG and MuJoCo report contact forces differently. We trained students
   on a contact channel mapped to look like MuJoCo's (f_M). In MuJoCo they scored the same as before (29.9 vs 29.9).
   The tactile mismatch alone does not explain the gap.
3. The other candidate is the physics itself (friction, joint gains, damping, and so on). A quick test supported it.
   We fitted IG physics parameters to MuJoCo transitions (method A, section 2.2). Then we ran the unchanged B+tactile
   student in this aligned IG. Its score dropped from 43.6 to 32.0, close to its MuJoCo score of 30.2. Narrowing
   friction alone only brought it to 40.7.
4. Hypothesis: if the aligned IG behaves like MuJoCo, a student trained in it should also do better in MuJoCo.

## 2. How

### 2.1 Paired transition data

- Source: Isaac Gym teacher rollouts (teacher 705613; records `pairT` seeds 100, 101 and 102; 64 episodes each).
- Pairing: MuJoCo (target M: mujoco 4.0.0, implicitfast, 1 substep, friction 1) is reset to each recorded IG state.
  It then runs the recorded joint targets open loop for 1 and 5 control steps (0.05 s and 0.25 s).
- Size: 17,986 / 18,279 / 18,393 states.
- Splits: pairT100 is used for fitting (A, and also B with pairT101). pairT102 is held out.
- Both sides run with no action noise and no random forces.
- Harness check: the IG harness against the IG record agrees to a median joint error of 0.0015 rad. The record itself
  contains action noise and random forces. MuJoCo against the IG record differs by 0.0037 rad.

### 2.2 Method A: fitted physics parameters

- Fit: CEM over 8 IG parameters. The shape parameters apply to both hand and pen.
- Budget: population 32, 20 generations, 8 batches of one state per episode per generation. All candidates in a
  generation see the same states.
- Score: errors after 1 step and after 5 steps, each divided by the error with default parameters. The terms are
  joint position (max over joints), pen position, and pen rotation. Per-sample errors are clipped at 10× the default
  median, so that rare pen drops do not dominate.

Search ranges, fitted values, and what student training used:

| Parameter | IG default | Search range | Fitted | Used in student training |
|---|---|---|---|---|
| shape friction (hand + pen) | randomized 0.3-3.0 | 0.3-3.0 | **0.771** | randomized 0.617-0.925 (±20 % around the fit) |
| restitution | randomized 0-1 | 0-1 | 0.092 | fixed 0.092 |
| compliance | 0 | 0-0.05 | 0.00095 | **not applied** (stays 0; see caveats) |
| rest offset (m) | 0 | -0.002 to 0.0015 | -0.00016 | fixed -0.00016 |
| P gain multiplier | P randomized 2.5-3.5 | 0.7-1.3 | **1.069** | P randomized 2.67-3.74 |
| D gain multiplier | D randomized 0.09-0.11 | 0.5-2.0 | **1.333** | D randomized 0.120-0.147 |
| joint friction (N m) | 0.01 | 0-0.05 | 0.0039 | fixed 0.0039 |
| armature | 0.001 | 0-0.01 | 0.00044 | fixed 0.00044 |

All other domain randomization is unchanged from the baseline students: mass, center of mass, random pen forces,
action noise and observation noise. The A-aligned IG used in the evaluations is the same configuration.

Held-out (pairT102) median errors, IG with default parameters → IG with A parameters, against MuJoCo:

| | 1 step | 5 steps |
|---|---|---|
| joint position (max over joints, rad) | 0.0039 → 0.0027 | 0.0063 → 0.0050 |
| pen position (cm) | 0.046 → 0.047 | 0.126 → 0.105 |
| pen rotation (rad) | 0.026 → 0.024 | 0.072 → 0.069 |

A mostly fixes the joint (PD) side. The pen errors barely move.

### 2.3 Method B: learned residual action (ASAP-style)

1. **Per-state targets.** For every state in pairT100 and pairT101, CEM finds a correction δ on the 16 joint PD
   targets. The goal is that one IG control step with target + δ lands where MuJoCo lands with the plain target.
   - Bound |δ| ≤ 0.1 rad; 32 candidates, 6 iterations, initial std 0.03.
   - Score: joint, pen-position and pen-rotation errors, each divided by its default median and clipped at 10.
   - Mean score falls from 4.87 to 3.29 (pairT100) and from 4.98 to 3.36 (pairT101). Mean |δ| is 0.0034 rad.
2. **Network.**
   - Input: q, q̇, pen position, quaternion and velocities, target, and target − q (77 features, normalized).
   - Architecture: MLP 77 → 256 → 256 → 16 with ELU activations; output = 0.1 · tanh(·).
   - Training: L1 regression to δ on 90 % of episodes, 10 % held out. AdamW, lr 1e-3, weight decay 1e-4,
     6,000 steps, batch 1,024.
   - Final validation L1 is 0.00309, against 0.00315 for predicting zero. So the network captures only a small part
     of the per-state δ. Most of δ looks like state-specific noise.
3. **Held-out check** (pairT102, one step, IG + network vs MuJoCo; mean / median):

   | | without δ | with δ |
   |---|---|---|
   | joint position (rad) | 0.0106 / 0.0039 | 0.0091 / 0.0039 |
   | pen position (cm) | 0.132 / 0.046 | 0.047 / 0.037 |
   | pen rotation (rad) | 0.121 / 0.026 | 0.032 / 0.021 |

   Mean score falls from 6.01 to 4.50. The gain is mostly in the tail of large pen errors. The 5-step pen-position
   median also improves, from 0.126 to 0.112 cm.
4. **Use in training.** At every control step the IG env adds δ(state, target) to the clamped PD target before the
   PD loop (`PENSPIN_DELTA_NET`). The policy, its observations and its own target integration are unchanged. Only
   the simulator's response to the target changes.

### 2.4 Student training (identical for all cells and the baselines)

- **Algorithm:** DAgger from the frozen IG teacher 705613 (best reward 86.48), β = 0: the student always acts, and
  the teacher labels every visited state.
- **Per round:** 48 parallel IG envs × 512 steps = 24,576 labels. 400 rounds = 9.83 M labels.
- **Optimization:**
  - Reservoir: 196,608 samples, random-priority, so it keeps a uniform sample of all rounds.
  - Updates: 30 per round, minibatch 4,096, Adam, lr 1e-3.
  - Loss: L1 between the clamped student action and the teacher action, plus 1.0 × the pen-endpoint estimate error
    in cm.
- **Student input** (`proprio_tactile_ends_est`):
  - a 30-step history of joint positions and targets, through a temporal transformer;
  - a 30-step binary tactile history (32 sensors), through a second transformer;
  - both feed an estimator of the pen endpoints over 3 frames. The policy reads the proprio feature and the estimate.
- **Environment:** pen `cylinder_pencil-5-7` at scale 0.29. Domain randomization as in the PenSpin task config:
  mass, center of mass, friction 0.3-3.0, PD gains, random pen forces (probability scalar 0.25, scale 2), action
  noise, and observation noise (0.01 / 0.02). Cell A replaces the ranges listed in 2.2.
- **Contact channel:** raw IG contact, or f_M (`TACTILE_ALIGN_F`).
- **Seeds:** 0 for all four cells. Seeds 1 and 2 are running for both raw-contact cells.

### 2.5 Evaluation

- **MuJoCo zero-shot** (target M, observation noise on, IG pen lengths):
  - Same initial states for every policy: the evalFB record, eval seeds 42-44 × 64 = 192 episodes.
  - Rotation reward: the sum over steps of clip(ω_z, -0.5, 0.5), as in IG.
  - Episode end: the IG task rule (section 4), at most 400 steps (20 s).
- **IG protocol eval**, same seeds and 64 episodes each, in two sims: default IG, and each student's own aligned IG.

## 3. What we saw (seed 0)

| Student | MuJoCo | default IG | its own aligned IG |
|---|---|---|---|
| B+tactile baseline (3 seeds) | 29.9 ± 1.4 (seed 0: 32.7) | 43.6 (seed 0) | — (in A-IG: 32.0) |
| f_M baseline (3 seeds) | 29.9 ± 1.1 | — | — |
| A, raw contact | 29.0 | 35.1 | 40.3 |
| B, raw contact | 33.3 | 39.9 | 42.7 |
| B, f_M | 30.7 | 32.4 | 30.4 |

The same comparison in plain terms (MuJoCo, seed 0, 192 episodes, 20 s maximum):

| Student | avg hold | episodes held > 5 s | avg turns |
|---|---|---|---|
| proprio only (no tactile) | 2.7 s | 6 % | 0.17 |
| B+tactile | 4.1 s | 30 % | 0.39 |
| B, raw contact | 4.4 s | 39 % | 0.39 |
| A, raw contact | 4.0 s | 27 % | 0.33 |
| B, f_M | 4.1 s | 33 % | 0.36 |

## 4. The episode-end rule

The MuJoCo eval ends an episode with the original PenSpin Isaac Gym task rule, the same rule used in training. The
episode ends when either:

- **low**: the pen centre is below z = 0.605 m (`reset_height_threshold`); or
- **tilt**: a pen end is below z = 0.56 m or above z = 0.71 m (the pen tipped over).

Otherwise it ends at 400 steps (20 s).

The rule is strict for *holding*. The pen centre starts at 0.605-0.628 m (mean 0.615), so "low" fires once the pen
sinks about 1 cm, even if the hand still holds it. To check whether this changes our conclusions, we re-ran the full
MuJoCo eval with the rule switched off (`termination_audit_mj.py`). The run used identical start states and noise,
and reproduces the eval's rewards exactly. We recorded when the rule would have fired, and when the pen actually leaves
the hand. "Leaves the hand" means the pen centre is below the hand root, z < 0.5 m; that cutoff is our choice, since
there is no table in the scene.

| Student (seed 0, 192 episodes) | ended by low / tilt | hold until rule | hold until pen leaves hand | pen still in hand at 20 s | reward until rule | reward until pen leaves hand |
|---|---|---|---|---|---|---|
| B+tactile baseline | 136 / 56 | 4.1 s | 9.9 s | 54 | 32.7 | 35.8 |
| B, raw contact | 149 / 43 | 4.4 s | 10.6 s | 46 | 33.3 | 35.8 |
| A, raw contact | 163 / 29 | 4.0 s | 10.1 s | 43 | 29.0 | 32.5 |
| B, f_M | 126 / 66 | 4.1 s | 10.6 s | 52 | 30.7 | 33.0 |

Reading:

- With the looser end, the pen stays in the hand about 10 s instead of 4 s, and about a quarter of episodes keep it
  in the hand for the full 20 s.
- But the rotation reward rises by only 2-4. After the rule fires, the pen mostly rests low in the hand and does not
  spin.
- So the strict rule shortens the reported hold time a lot, but it barely changes the spinning score. It does not
  change the comparison: neither alignment beats the baseline under the looser end either.

## 5. What it means

- **A (fitted parameters) did not help.** The A student learned its aligned IG well: 40.3 there, against 32.0 for the
  baseline student. But it still scored 29.0 in MuJoCo, and it lost robustness in default IG (35.1 vs 43.6). The
  fitted parameters make IG about as *hard* as MuJoCo for a fixed policy, mostly by changing the PD response. They do
  not capture *how* MuJoCo differs at the pen contacts: the pen errors barely moved in the fit. So training under them
  does not transfer.
- **B (residual action) did not help with f_M** (30.7, same as the f_M baseline). With raw contact, seed 0 scores
  33.3, but the baseline's own seed 0 scores 32.7, so this may be seed luck. Seeds 1-2 decide.
- **Matching one-step physics is not enough.** B cuts the one-step pen error by about two thirds (mean) and the
  closed-loop score barely moves. A reproduces the fixed-policy score drop, yet trained policies do not improve.
  Small per-step differences in contact-rich spinning compound over a rollout in ways that one-step fits do not
  constrain.
- **The gap is still large for every student:** about 4 s held, against 11 s for the privileged teacher in MuJoCo.
  Our upper bound, online DAgger directly in MuJoCo, raises the B+tactile score from 30 to 41
  (`results/mujoco_online_dagger_20261128.json`). So the student *can* do better if it learns in MuJoCo itself.

## 6. Caveats

- One training seed per cell so far. The decision rule needs 3 seeds and a difference larger than 2 SE.
- Fitted compliance (0.00095, near the default 0) was not applied in student training or in the A-aligned IG
  evaluations. Its effect is probably small, but it is an omission.
- The residual network predicts little of the per-state δ (validation L1 0.00309 vs 0.00315 for zero). Its held-out
  gain comes mostly from the large-error tail.
- The A fit used teacher-visited states, and student-visited states may differ. The teacher was trained in default
  IG and not retrained in the aligned sims.
- MuJoCo stands in for the real hand. Aligning to MuJoCo tests the method; it is not the final goal.

## 7. Pending

- Seeds 1-2 of A (raw contact) and B (raw contact), and A + f_M seed 0, all expected on 2026-11-29.
- Fill the 3-seed table and the 2-SE verdict here.
