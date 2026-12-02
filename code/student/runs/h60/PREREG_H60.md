# H60 pre-registered decision rule (written 2026-11-30 02:38:53 ET = 2026-11-30 07:38:53 UTC, before any H60 training metric / IG / BC / MuJoCo result exists)
Arm: h60_t{0,1,2} = tacdirect (INPUT_MODE proprio_tactile_direct_ends_est) with 60-frame proprio_hist and tactile_hist
(task.env.hora.propHistoryLen=60, train.ppo.proprio_len=60; PE table 61 rows; trainable params 826,543 = tacdirect). Launched 02:36 ET 11-30 via runs/h60/h60_chain.sh.
Control: tacdirect_t{0,1,2} (S2/S3, 30 frames). Only the history length differs (same recipe: 400 rounds, 48 envs, reservoir 196608, pose weight 1.0, raw contact, TRAIN_SEED t).
Primary 1 (IG): per training seed, mean rotation reward over eval seeds 42/43/44 x 64 (run_ig_eval_local.sh, PROPRIO_LEN=60 for h60). d = mean(h60) - mean(tacdirect); SE = sqrt(s_a^2/3 + s_b^2/3). Pass if d > 2*SE.
Primary 2 (common-state BC): new common set runs/h60/common_set_pw01_t0_h60.pt (pw01_t0 policy drives the training env, env seed 5, 48 envs x 2048 steps, teacher labels; none of the 6 checkpoints trained on it).
40,000 samples, torch.randperm seed 5. BC L1 sum over 16 joints of clamp(mu) vs teacher label; h60 reads all 60 frames, tacdirect reads the last 30 frames of the same states. Pass if -d > 2*SE.
Claim "60-frame history improves over tacdirect" only if both primaries pass; one pass = mixed/inconclusive; none = no improvement shown.
Decision at n=3 vs 3 (all three h60 seeds run in parallel).
Secondary: MuJoCo evalFB:783809 (run_zero_shot_local.sh, history length read from the checkpoint) 3v3 same rule; descriptive: training-log held-out L1 (rollout_l1_sum) and episode length, mean of rounds 311-330; BC on the S3 common set is not possible (30 frames only).
2026-11-30 02:59:55 ET amendment (before any H60 result): first launch OOM at round-1 backward (runs/h60/failed_oom/); relaunched with GRAD_ACCUM=2 (2 x 2048 gradient accumulation, same minibatch 4096 / lr / updates; memory only). User approved.
