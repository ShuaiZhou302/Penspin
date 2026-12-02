# DR-RLFT v1 (wider PD-gain randomization in RL fine-tuning): pre-registered comparison (written 2026-12-01 17:40:41 ET = 2026-12-01 22:40:41 UTC, before launch)
Motivation: teammates' fit of IG to MuJoCo transitions (origin/main docs/design/DYNAMICS_ALIGNMENT.md) puts MuJoCo at D gain x1.33 / P x1.07
of IG; IG training randomizes D only in 0.09-0.11 (MuJoCo-equivalent ~0.133 is outside). DAgger in aligned IG did not transfer; RL can re-optimize
the policy under the new dynamics, DAgger cannot. The RLFT student keeps 53-61 % of its IG score in MuJoCo, the teacher 81 %.
Arm: rlft_dr_t{0,1} (rl_dr_chain.sh): RLFT 1e8 checkpoint -> +5e7 steps, identical to the control rl2_chain.sh (beta 0.1, learned logstd, trained
critic, fresh Adam, env seed 100+seed) except task.env.randomization P gain 2.3-3.9 (default 2.5-3.5) and D gain 0.08-0.16 (default 0.09-0.11).
t0 on GPU2 now; t1 on GPU0 after the attribution control finishes.
Control: rlft2_t{0,1} at the same step counts (125M and 150M checkpoints).
Primary (MuJoCo, user's goal): evalFB:783809, eval seeds 42/43/44 x 64. Per training seed, per eval seed s: d_s = mean over the 125M and 150M
checkpoints of (DR - control); d = mean_s d_s, SE = sd(d_s)/sqrt(3). "DR improves MuJoCo transfer" if d > 2SE for both seeds.
Secondary (cost): default IG protocol eval, same pairing: "acceptable" if d > -2SE for both seeds.
