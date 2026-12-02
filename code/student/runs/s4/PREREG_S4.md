# S4 pre-registered decision rule (written 2026-11-29 19:45:33 ET = 2026-11-30 00:45:33 UTC, before any S4 IG/BC/MuJoCo eval result exists)
Only training-log metrics up to round ~40 had been looked at when this was written (no difference from tacdirect visible).
Control: tacdirect_t{0,1,2} (proprio_tactile_direct_ends_est, S2/S3 checkpoints). Arms, each judged SEPARATELY vs the control:
- S4a emb_t{0,1,2} (proprio_tactile_direct_ends_est_emb): only difference = Linear(32->32)+ReLU token embedding in both temporal encoders (block.py pre_ffn).
- S4b xmod_t{0,1,2} (proprio_tactile_direct_ends_est_xmod): only difference = both encoders read cat(proprio_hist, tactile_hist) 30x64 + Linear(64->32)+ReLU.
Same machine/code/recipe as S3 (400 rounds, 48 envs, reservoir 196608, pose weight 1.0, raw contact); only INPUT_MODE differs.
emb_t2: the first attempt was killed at round 25 (switch to 2+2 seed order, runs/s4/killed/); the from-scratch rerun is the one analysed.
Primary 1 (IG): per training seed, mean rotation reward over eval seeds 42/43/44 x 64 (run_ig_eval_local.sh). d = mean(arm) - mean(tacdirect); SE = sqrt(s_a^2/3 + s_b^2/3) over training seeds. Pass if d > 2*SE.
Primary 2 (common-state BC): BC L1 sum over 16 joints of clamp(mu) vs teacher label, the same 40,000 samples as S3 (torch.randperm seed 5) from outputs/AllegroHandHora/objpose_proprio_tactile_ends_est_pw01_t0/stage1_nn/continuation_state.pt. Pass if -d > 2*SE (lower is better).
Claim "<arm> improves over tacdirect" only if both primaries pass; one pass = mixed/inconclusive; none = no improvement shown.
Decision only at n=3 per arm. Wave-1 results (2 seeds per arm, ~02:00 ET 11-30) are interim and descriptive only; no rule is applied to them.
Two arms are tested against the same control (2 comparisons); no multiplicity correction, stated in the report.
Secondary: MuJoCo evalFB:783809 (run_zero_shot_local.sh) 3v3, same rule; descriptive: emb vs xmod, training-log held-out L1 (rollout_l1_sum) and episode length, mean of rounds 311-330.
2026-11-30 02:35:15 ET: S4 wave 2 (emb_t2 GPU0, xmod_t2 GPU1) stopped by user decision (2 seeds/arm judged enough; GPUs for hist60). S4 stays interim n=2.
