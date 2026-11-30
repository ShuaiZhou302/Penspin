# TF (tacforce) pre-registered decision rule (written 2026-11-30 12:43:40 ET = 2026-11-30 17:43:40 UTC, before launch / any TF result)
Arm: tacforce_t{0,1,2}, INPUT_MODE proprio_tactile_direct_ends_est_force: network identical to tacdirect (826,543 params, same init at the same seed);
only the student tactile channel differs: log1p(F/0.05)/log1p(20) (F = per-FSR net contact force norm, 1 N -> 1.0) where the binary channel is on, else 0.
Same 32 sensors, same 0.05 N threshold, same latency/dropout samples (no new random draws; env asserts (force>0) == binary every step); teacher priv tactile stays binary.
Control: tacdirect_t{0,1,2} (S2/S3). Same recipe (30 frames, 400 rounds, 48 envs, reservoir 196608, pose weight 1.0, TRAIN_SEED t).
Hypothesis: force magnitude (e.g. grip pressure; FSR 11 is on 99% of the time, so its binary value carries ~no information) lets the student infer object state better.
Primary 1 (IG): per training seed, mean rotation reward over eval seeds 42/43/44 x 64 (run_ig_eval_local.sh; TACTILE_FORCE=1 derived from the mode name; checked in the eval log). Pass if d > 2*SE.
Primary 2 (common-state BC): new set runs/tf/common_set_pw01_t0_force.pt (pw01_t0 drives the training env reading (force>0), env seed 5, 48 envs x 2048 steps, teacher labels; none of the 6 trained on it).
40,000 samples, torch.randperm seed 5; tacforce reads the force channel, tacdirect reads (force>0). Pass if -d > 2*SE (lower is better).
Claim "force-magnitude tactile improves over tacdirect" only if both primaries pass; one pass = mixed/inconclusive; none = no improvement shown. Decision at n=3 vs 3.
Early readout (descriptive only, no decision): held-out L1 (rollout_l1_sum) and episode length, mean of rounds 51-100 vs tacdirect, reported at round 100.
Secondary: MuJoCo evalFB:783809 3v3 (force channel built the same way in MuJoCo); interpreted only after comparing IG vs MuJoCo on-contact force quantiles (scale gap risk; "no touch gap" was shown for binary only).
Descriptive: held-out L1 and episode length, mean of rounds 311-330.
2026-11-30 12:49:03 ET correction (before any TF result; rule unchanged): FSR index 11 (link_13.0_fsr) is absent from the URDF; IG handle -1 = |total contact force on the pen| (mj_env.py:10-11 ports this), not grip pressure on one link. Its force value therefore encodes the pen net contact force magnitude.
2026-11-30 14:32:09 ET: stopped by user decision at round ~100 after the descriptive early readout (held-out L1 r51-100 tacforce 2.153 vs tacdirect 2.186, d -0.033, 2SE 0.029; ep len 86.9 vs 87.7). No IG/BC/MuJoCo result; the pre-registered rule was not applied.
