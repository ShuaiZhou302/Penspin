# Finger "rebound" reward in RLFT: pre-registered comparison (written 2026-11-30 23:25:07 ET = 2026-12-01 04:25:07 UTC, before launch)
Motivation (step 0, runs/review/finger_naturalness_evalFB_s42.json): the teacher itself deviates most from the reset pose when a finger
does not touch the pen (rebound term/step: teacher 0.53, students 0.39-0.43); joint limits are rarely approached (<= 3.8 % of joint-steps).
Arm: rlft_reb_t{0,1} (rl3_chain.sh): RLFT 1e8 checkpoint -> +5e7 steps with REWARD_REBOUND_W = 0.15, i.e. env reward minus
0.15 * sum_f (1 - c_f) ||q_f - q_f,init||^2 (c_f = raw contact >= 0.05 N on any FSR of finger f; pen-total channel excluded).
Control: rlft2_t{0,1} (rl2_chain.sh) at the same step count (150M): identical start, config, env seeds (100+seed), beta 0.1; only the reward term differs.
In IG the term is ~0.40-0.54 per step vs rotation reward ~0.41-0.43 per step (smoke test), i.e. ~16 % of the rotation reward at w = 0.15.
Primary (naturalness): MuJoCo rollouts evalFB seed 42 x 64 episodes (runs/review/finger_naturalness.py): rebound term per step
(= sum over fingers of the squared non-contact deviation) and per-finger dev_free. "Improved" if the rebound term per step is >= 20 % lower
than the control for both seeds.
Secondary (cost): IG rotation reward (eval seeds 42/43/44 x 64) and MuJoCo evalFB (3 seeds), each paired with the control 150M checkpoint
over eval seeds. "Acceptable" if not significantly worse: d > -2SE for both seeds in both simulators.
Claim "the rebound reward makes the grasp more natural at acceptable cost" only if primary improved and secondary acceptable for both seeds.
Also reported: videos (same start states) of control vs rebound.

## Addendum (written 2026-12-01 11:50:33 ET, before launch): w = 0.3, seed t0 only (exploratory, rl3b_chain.sh, NAME rlft_reb03_t0, GPU2)
Same comparison as above against control rlft2_t0 150M and the w = 0.15 arm; user goal: MuJoCo should also improve. Single seed: descriptive only.
