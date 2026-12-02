# RLFT attribution control (PPO actor loss off): pre-registered comparison (written 2026-12-01 11:52:37 ET = 2026-12-01 16:52:37 UTC, before launch)
Question: is the RLFT gain (IG 51.6 -> 106.3 / 45.5 -> 105.6 at 1e8 steps) due to the RL objective, or to large-scale on-policy BC to the
teacher (4096 envs of fresh teacher labels every 65,536 steps)?
Arm: rlft_noppo_t{0,1} (rl_noppo_chain.sh): identical to rlft_t{0,1} (rl_chain.sh: init S3 tacdirect_t{0,1}, 4096 envs x horizon 16, 1e8 steps,
Gaussian sampling noise with the teacher's logstd, beta 1.0 -> 0.1 over 10M-50M, pose loss 1.0, critic + 20-iteration warm-up, env seed = t)
except (1) RLFT_PPO_COEF = 0 (no PPO actor loss; logstd then stays at the teacher's) and (2) RLFT_FIXED_LR = 1 with lr 1e-5: without PPO the
KL rule pins lr at its 1e-6 floor (smoke test: KL 0.42 at lr 1e-5 on the first actor update), which would starve BC; 1e-5 is the typical lr of
the RLFT runs. Decided with the user before launch.
Primary: IG (eval seeds 42/43/44 x 64) of the 1e8 checkpoints, RLFT final vs control final, paired over eval seeds, per training seed.
"RL contributes beyond on-policy BC" if RLFT - control > 2SE for both seeds; "on-policy BC explains the gain" if, in addition, the control
is within 2SE of RLFT for both seeds; anything else is mixed. Also reported: control vs its init (how much large-scale on-policy BC alone gives),
the 25/50/75M curve, MuJoCo evalFB 3v3 (secondary), BC L1 to the teacher.
