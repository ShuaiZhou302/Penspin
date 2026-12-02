# MuJoCo-side sensitivity diagnostic (written 2026-12-01 23:37:07 ET = 2026-12-02 04:37:07 UTC, before launch; user approved 2026-12-01 "开始吧")
Question: which MuJoCo-vs-IG difference costs the RLFT student its IG performance? Move MuJoCo toward IG one parameter at a time
and see whether the RLFT score (and its rotation rate, IG 8.6-8.7/s vs MuJoCo 7.5/s) comes back. Complements runs/igsens (IG->MuJoCo:
the 7 fitted parameters explain only f = 0.17 / 0.16 of the RLFT gap).
Configs (sens_run.py CFG; one change vs default MuJoCo eval = run_zero_shot_local.sh settings):
  P/D/joint friction/armature: MJ_DYN (new, mj_env.py; unset = constants), friction: closed_loop friction= (also enters the teacher's
  privileged obs, as in IG); toward-IG = reciprocal of the teammates' fit (first order), away = the fit itself; ALL_toIG = the five
  toward-IG values together. Contact / solver (existing knobs, no IG value known, both directions): SOLREF 0.01 / 0.04 (default 0.02),
  SOLIMP hard 0.95,0.99,0.001 / soft 0.8,0.9,0.001 (default 0.9,0.95,0.001), cone elliptic, condim 4, noslip 10, substeps 2 / 4.
Policies: teacher, tacdirect_t0/t1 (final), RLFT rlft2_t0/t1 rlft_150M. Eval: evalFB:783809 seeds 42/43/44 x 64 = 192 episodes.
Regression (done before launch): tacdirect_t0 default s42 with the new code = existing runs/zs JSON episode for episode.
Statistics: per policy and config, per episode e (same record initial state and seed): delta_e = rot_reward(config) - rot_reward(default);
Delta = mean over 192, 2SE = 2 sd / sqrt(192). Also hold time (mean steps x 0.05 s) and rate = sum reward / sum hold time.
Reading:
  - "candidate source": Delta > 2SE for BOTH RLFT t0 and t1.
  - "RLFT-specific" (descriptive): candidate AND relative change Delta/default larger for RLFT than for the teacher.
  - candidate among P/D/JF/ARM/FR/ALL -> a dynamics parameter (v2 = DR on it, range covering IG default and the fitted value);
    candidate only among contact / solver rows -> contact model (separate design, discuss first); no candidate -> not in these
    parameters -> observation side next.
  - descriptive: which config brings the RLFT rotation rate back toward its IG value (8.6-8.7/s), and DAgger vs RLFT sensitivity.
