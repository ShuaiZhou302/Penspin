# Metrics and losses

What every number in this repo means, how it is computed, and how to read it. Tables of all runs are in `results/all_runs/` (see its README).

## 1. Policy performance (closed loop)

All policies are evaluated from the same initial states: eval seeds 42, 43, 44 × 64 episodes = 192 episodes per policy. Control runs at 20 Hz (one step = 50 ms); an episode lasts at most 400 steps (20 s). Joint observation noise is on (PenSpin's model: std 0.01 resampled every step plus std 0.02 fixed per episode); no external forces or action noise.

| Metric | Definition | How to read it |
|---|---|---|
| **Rotation reward** (main metric) | PenSpin's rotation reward term: the sum over control steps of the pen's angular velocity about the spin axis, clipped to [−0.5, 0.5] rad/s per step. | Higher = the pen keeps rotating in the right direction for longer. It combines speed and survival; the maximum for a 400-step episode is 200. The privileged teacher scores ~136 in Isaac Gym. |
| **Duration** | Episode length in seconds until termination (pen falls below a height threshold or a pen end leaves the allowed height range), at most 20 s. | How long the grasp survives. Most of the gap between students and the teacher is here (students drop the pen early). |
| **≥π / ≥2π episodes** | Number of episodes whose integrated rotation about the spin axis reaches π / 2π rad. | ≥2π is the proposal's "success" (one full turn). Every student scores 0 at ≥2π in SuperDex, so it does not separate methods; ≥π is reported instead. |
| **Rotation per step** | Rotation reward / steps. | Separates "spins slowly" from "drops early". Students and the teacher have similar rotation per step; they differ in duration. |

**Aggregation.** For each policy, the rotation reward is averaged over the 64 episodes of each eval seed and then over the 3 eval seeds. For methods with 3 training seeds, tables report **mean ± sample sd across training seeds**. Where only one training seed exists, ± is the sd across eval seeds (marked in the table).

**Decision rule** (fixed before results, used throughout): with A and B each having 3 training seeds, d = mean_A − mean_B and SE = sqrt(sd_A²/3 + sd_B²/3). A is higher than B only if d > 2·SE; |d| ≤ 2·SE counts as inseparable.

**Where.** "IG" = Isaac Gym (training simulator, PhysX). "SuperDex" / "SDX" = primary target simulator, default contact, friction μ = 1.0 unless stated (sweeps at 0.5 and 1.5). "MuJoCo" / "M" = second target, default contact and limits.

## 2. Contact (sensor-level) metrics

The contact observation is a 32-channel binary vector: channel c is on if the contact force between the pen and hand link c is ≥ 0.05 N. Channel 11 (Isaac Gym index −1, the total pen contact force, on in both simulators almost always) is excluded from every contact metric.

| Metric | Definition | How to read it |
|---|---|---|
| **Micro F1** | TP, FP, FN pooled over the 31 channels and all steps of a split; F1 = 2TP / (2TP + FP + FN). | Agreement between predicted (or Isaac Gym) contact and the target simulator's contact. "No alignment" = use Isaac Gym contact as is. |
| Precision / recall | TP / (TP + FP), TP / (TP + FN), same pooling. | Isaac Gym over-reports contact relative to SuperDex (recall high, precision low). |
| On-rate | Fraction of channel-steps that are on. | IG ~8%, SuperDex ~4.8%, MuJoCo ~7%. |
| **Onset match rate** | An onset is a 0→1 transition of one channel. Each true target-sim onset is matched to the nearest predicted onset of the same channel within ±5 steps (250 ms). Match rate = matched / true onsets. | The fraction of contact events whose timing is captured. f has a high F1 but a low match rate. |
| Onset \|Δt\|, signed Δt | Mean absolute and signed time difference (predicted − true, ms) over matched onsets. | Positive = predicted late. |
| Extra onsets per true onset | (predicted onsets − matched) / true onsets. | Spurious contact events; f has very few. |

**Splits** of the paired data (held out by whole recording, never by time step): `train` (teacher replays, budget = first N episodes), `val` (held-out teacher recording), `shift` (B+tactile student rollouts), `shift_p` (proprio student rollouts), `shift_f` (f-student rollouts), `train_bt` / `train_p` (extra student rollouts added to f's training set).

**Pairing.** "Resync" pairs: before every step the target simulator is reset to the Isaac Gym state, then one step is taken with the same target (needs privileged state). "Open-loop" pairs: the target simulator replays the same targets from the same initial state without resets (deployable, but the states drift apart).

## 3. Diagnostics

| Metric | Definition |
|---|---|
| State divergence | Pen position error (cm) between Isaac Gym and the target simulator during open-loop replay, binned by step. |
| Observation share s | In the IG loss decomposition: (IG reward with raw contact − IG reward with f/calibrated contact) / (IG reward − target reward). The share of the IG→target loss reproduced by changing only the contact observation. |
| Pen pose error | Mean L1 error (cm) of the student's estimated pen endpoints, symmetric in the two ends. |
| Max penetration | Deepest contact penetration (most negative contact distance) over all episodes, mm. Reported, not a pass/fail gate. |
| Joint-limit excess | Largest amount a joint goes past the Isaac Gym limit, rad. Reported, not a gate. |
| Substep convergence | Teacher reward when each 5 ms physics step is split into n target-simulator steps; converged if R(n) and R(2n) differ by < 2·SE. |

## 4. Training losses

**Students (DAgger).** Each round, the student controls 48 parallel Isaac Gym envs for 512 steps while the frozen teacher labels every state (24,576 labels per round; 400 rounds = 9,830,400 labels). Labels go into a 196,608-sample reservoir; 30 updates per round on minibatches of 4,096, Adam, lr 1e-3. Logged per round (`CONTINUATION` lines in the training logs; curves in `results/all_runs/training_curves/`):

| Field | Meaning |
|---|---|
| `loss_l1_sum` (**training loss**) | L1 between the student action (clamped to [−1, 1]) and the teacher action, summed over the 16 joint dimensions, averaged over the round's minibatches. |
| `rollout_l1_sum` (**held-out loss**) | The same L1 measured during that round's rollout, i.e. on fresh on-policy states the current model has not been trained on yet. This is the validation loss for DAgger. |
| `pose_l1_cm`, `rollout_pose_l1_cm` | Pen-endpoint estimate error (cm) on training minibatches and on the fresh rollout (estimator students only). The estimator's loss is `loss_l1_sum + 1.0 × pose_l1_cm`. |
| `completed_training_episode_length_steps` | Mean length of episodes that ended during the rollout. |

Reading: held-out loss falling and close to training loss = no overfitting. For the B+tactile student it falls from 7.2 to 2.1 by round 400 (train 1.97); continuing to round 1200, training loss keeps falling (1.76) while held-out loss and closed-loop reward stay flat, i.e. an information limit rather than overfitting. The same trainer with privileged inputs reaches 0.29 and matches the teacher.

**f.** Binary cross-entropy on the 32 channels, AdamW (lr 1e-3, weight decay 1e-4), batch 512, a fixed 4,000 steps, no model selection on held-out data. `results/f_v4_overfit_curve_20261127.json` re-trains the f v4 setting to 16,000 steps and logs train/held-out BCE and F1 every 250 steps: held-out BCE is lowest around 2,000–3,000 steps, so 4,000 is a slight over-train; early stopping would change F1 by < 0.004.

**Fine-tuning baseline.** L1 between the clamped student action and the demo action (mean over dimensions), Adam lr 1e-3, batch 512, 3,000 epochs, final epoch used. Validation demos are held out only when there are ≥ 10 demos.

**Teacher.** PPO in Isaac Gym with privileged state, PenSpin's reward and settings (500M steps); the checkpoint with the best training reward is used.
