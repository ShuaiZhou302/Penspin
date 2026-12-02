# IG-side sensitivity diagnostic (written 2026-12-01 21:57:20 ET = 2026-12-02 02:57:20 UTC, before launch; user approved the design table 2026-12-01)
Question: which simulator / protocol difference makes the RLFT student lose ~half of its IG score in MuJoCo (rlft_t0_150M IG 113.8 ->
MuJoCo 57.9; rlft_t1_150M 104.9 -> 63.5)? Reverse direction: move IG toward MuJoCo one parameter at a time and measure the IG drop.
Rows (each = default IG protocol run_ig_eval_local.sh + only this change; exact strings in igsens_jobs.py, values from
origin/main results/dynalign_20261128.json A_param_fit.fitted, formula of origin/main dynalign_overrides.py):
  A1 friction fixed 1.0 (MuJoCo eval value; IG default U(0.3,3.0) per env)   A2 P/D fixed 3.0/0.1 (MuJoCo eval; IG default U(2.5,3.5)/U(0.09,0.11))
  A3 random pen forces off (randomForceProbScalar 0.25 -> 0; MuJoCo eval has none)   A4 = A1+A2+A3 (IG eval protocol matched to MuJoCo eval)
  B1 friction 0.6165-0.9247   B2 restitution 0.0917 (hook)   B3 P 2.6734-3.7427   B4 D 0.1200-0.1467   B5 joint friction 0.00392 (hook)
  B6 armature 0.000437 (hook)   B7 rest offset -0.000163 (hook)   B8 = B1..B7 (= teammates' A-aligned IG; compliance not applied, as theirs)
Hook = PENSPIN_DYNALIGN_PARAMS, ported verbatim from origin/main allegro_hand_hora.py (56-61, 276-292, 1176-1177); unset = unchanged.
Policies (all rows): tacdirect_t0/t1 (final), rlft2_t0/t1 rlft_150M, rlft_dr_t0/t1 final (150M). btactile_t0 (cluster) on B8 only.
Checks (stage 1, before stage 2): (i) igs_0_rlft_t0_150M with no override must equal the existing rlft_t0_150M IG JSONs exactly
(per eval seed mean_rotation_reward_after_warmup); (ii) igs_B8_btactile_t0 is compared with the teammates' 32.0 (their machine,
seed 0; descriptive); (iii) A3 resolved config shows randomForceProbScalar 0 (hydra 1.3.7: last duplicate override wins).
Statistics: per policy and row, drop_s = IG_default(s) - IG_row(s) per eval seed s in 42/43/44 (default = existing JSONs of the same
checkpoint); drop = mean, 2SE = 2 sd/sqrt(3); "drops" if drop > 2SE. Gap fraction for RLFT: f = drop / (IG_default - MuJoCo_default)
with the existing values (t0 113.81 - 57.93, t1 104.93 - 63.45).
Reading (operationalized here before results; RLFT t0 AND t1 both must meet a condition):
  - A4: f >= 0.5 -> most of the IG-MuJoCo gap is the eval protocol, not the simulator -> re-baseline before any new DR.
  - B8: f >= 0.75 -> the fitted parameters reproduce the gap. Then a single B row with f >= 0.5 -> that parameter is the main source
    (v2 = DR on it); no single row >= 0.5 -> interaction (v2 = RLFT in the A-aligned IG, untested combination).
  - B8: f < 0.25 -> the fitted parameters do not explain the RLFT gap -> no DR v2; look at the observation side.
  - otherwise partial; reported as numbers only.
  - DR vs RLFT on B3/B4/A2 (descriptive): DR dropping less than RLFT while its MuJoCo score did not rise -> PD robustness is not the
    bottleneck. Teammates' caveat: reproducing a fixed-policy drop does not imply that training there transfers (their A students).
