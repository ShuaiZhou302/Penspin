# S3 pre-registered decision rule (written 2026-11-29 22:20:28 UTC, before any S3 IG/MuJoCo result exists)
Arms: tacdirect_t{0,1,2} (proprio_tactile_direct_ends_est) vs raw_t{0,1,2}_local (proprio_tactile_ends_est); same machine/code/recipe, only INPUT_MODE differs.
Primary 1 (IG): per training seed, mean rotation reward over eval seeds 42/43/44 x 64 (run_ig_eval_local.sh). d = mean(tacdirect) - mean(raw); SE = sqrt(s_a^2/3 + s_b^2/3) over training seeds. Pass if d > 2*SE.
Primary 2 (common-state BC): BC L1 sum over 16 joints of clamp(mu) vs teacher label, 40,000 samples (torch.randperm seed 5) from outputs/AllegroHandHora/objpose_proprio_tactile_ends_est_pw01_t0/stage1_nn/continuation_state.pt reservoir (none of the 6 trained on it). Pass if -d > 2*SE (lower is better).
Claim "tacdirect improves IG distillation" only if both primaries pass; one pass = mixed/inconclusive.
Secondary: MuJoCo evalFB:783809 (run_zero_shot_local.sh) 3v3 same rule; IG with pooled control (raw_t0-2_local + teammate btactile_t0-2, 6 ckpts).
