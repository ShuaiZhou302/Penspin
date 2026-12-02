# RLFT pre-registered decision rule (written 2026-11-30 15:17:12 ET = 2026-11-30 20:17:12 UTC, before launch / any RLFT result)
Runs: rlft_t0 (GPU0, init S3 tacdirect_t0) and rlft_t1 (GPU1, init tacdirect_t1); rl_finetune.py via rl_chain.sh. Same config:
PPO, 4096 envs x horizon 16 (65,536 steps/iteration), 1e8 steps, minibatch 4096 x 5 epochs, lr 1e-5 KL-adaptive (thr 0.008, max 1e-4),
clip 0.2, gamma 0.99, lambda 0.95, reward x0.01 + timeout bootstrap, critic warmup 20 iterations (asymmetric critic on obs96+priv61+critic_info100),
loss = PPO + beta*L1(clamp(mu), teacher) [beta 1.0 to 10M, linear to 0.1 at 50M] + pose aux loss 1.0; logstd init = teacher; dropout off.
Primary (per run, paired with its own init): IG rotation reward (run_ig_eval_local.sh, eval seeds 42/43/44 x 64) of final.pth (1e8 steps)
vs the init checkpoint's S3 IG JSONs; diff_s = IG_final(s) - IG_init(s) per eval seed s; d = mean(diff), SE = sd(diff)/sqrt(3); a run passes if d > 2*SE.
Claim "RL fine-tuning improves the student in IG" only if BOTH runs pass; one = mixed; none = no improvement shown.
Secondary / descriptive: IG of the 25M/50M/75M checkpoints (learning curve); MuJoCo evalFB:783809 of final vs init; training-log episode length and reward;
common-state BC vs teacher (expected to rise if RL departs from the teacher; descriptive only).
