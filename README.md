# PenSpin: A Sim-to-Sim Study of Tactile Observation Alignment (CMU 16-831 Course Project)

**Mind the Touch Gap: Real-to-Sim Contact Alignment for Dexterous Pen Spinning**

This repository collects the project's code, design documents, experiment logs, and result summaries for review. The libraries for Isaac Gym (used for training) and SuperDex (the target simulator) are not included here (see Section 6).

## 1. Summary (as of 2026-12-02)

**Setup.** Building on [PenSpin](https://github.com/HaozhiQi/penspin), we distill a privileged teacher into a student policy that sees only proprioception and binary touch, train it in Isaac Gym (IG, PhysX), and test it zero-shot in other simulators: SuperDex (primary target) and MuJoCo (second target). The question is what closes the student's sim-to-sim gap. The original idea (the proposal) was to align the student's touch signal to the target; the later experiments test the dynamics, the student's inputs and the training objective.

**What we found, in order:**

1. **Aligning the touch signal fixes the sensor, not the policy.** A small model f, learned from paired replays, maps IG contact to the target's contact and raises contact F1 (SuperDex 0.64 → 0.83, MuJoCo 0.79 → 0.85). Students re-distilled with the aligned touch are not better in either target (findings 1–4, 6). A touch student trained in MuJoCo itself is no better than the IG student transferred zero-shot (about 31 % of the teacher in both), so IG → MuJoCo leaves no touch headroom to recover. In a synthetic MuJoCo target with softer contacts, where there is a real touch gap, a perfect contact mapping recovers about half of it and our learned f none of it (1–2 training seeds; finding 14).
2. **Aligning the dynamics does not help the student either.** IG physics parameters fitted to MuJoCo, or an ASAP-style learned residual, leave the MuJoCo reward unchanged (29.6 and 29.0 vs 29.9, 3 training seeds; finding 8).
3. **The gap is in what the student observes.** The teacher keeps about 100 in MuJoCo and a student given the teacher's privileged inputs keeps 96–97, while every touch student sits near 30 (finding 10). Changing the student's inputs or encoders (60-frame history, extra token embeddings, touch force instead of binary touch, touch fed straight into the policy) does not move this plateau (finding 11).
4. **Changing the training objective to RL does.** PPO fine-tuning of the student in IG (RLFT, 2 runs starting from the touch student) raises IG 51.6 → 113.8 and 45.5 → 111.0 (teacher 123.5 with the same eval script) and MuJoCo 33.0 → 60.3 and 32.7 → 61.4 (teacher about 100) after 2e8 steps; the gain flattens after about 1.5e8. The 1e8 checkpoints were re-evaluated on a second machine with the same result. A control that keeps everything but turns the PPO loss off (same on-policy data, same imitation loss) reaches only 65.6 and 64.0 in IG, so the gain comes from the RL objective, not from more on-policy imitation (finding 11). RLFT never sees MuJoCo, yet it beats online DAgger run directly in MuJoCo with the privileged teacher there (37.0 after 2,048 episodes; finding 10). RL also works in the target itself without any teacher: PPO in MuJoCo from the B+tactile student goes from 35.7 to 63–91 after 25,600 MuJoCo episodes (6 runs from one start checkpoint; finding 13).
5. **About half of the MuJoCo score is still lost, and the cause is not found.** The fitted IG → MuJoCo parameters explain only 16–17 % of RLFT's IG–MuJoCo gap; none of 20 single MuJoCo parameter changes recovers it; PD-gain randomization and a finger "rebound" reward during RLFT do not raise MuJoCo. In MuJoCo every student fails the same way: the ring (and middle) finger loses contact, then the pen tilts, speeds up and drops (finding 12).

**Open questions:** how much a better contact mapping recovers in the synthetic touch-gap target, judged by closed-loop score rather than F1 (finding 14); whether the same finger-contact losses happen in IG and the student recovers there (needs IG-side traces); the MuJoCo episode-end rule uses a slightly different pen length than IG (finding 12); RLFT from the original B+tactile students and with more seeds; why B+tactile students trained on one local machine score lower in IG than the cluster ones with identical code (finding 11).

## 2. Detailed findings

1. **Effective at the sensor level:** On SuperDex, f raises the micro F1 of IG→SDX contact from 0.64 to 0.83 (teacher states), and to 0.74–0.78 on student states; simple threshold/delay calibration only reaches 0.69.
2. **No improvement in transfer at the policy level:** On SuperDex at μ=1, all four tactile students (raw contact, randomization, calibration, f) fall within 15.7–17.1 and cannot be separated across 3 training seeds. They all score above the proprioception-only student (11.7), showing that touch itself helps, but the alignment quality does not show up.
3. **Alignment depends on privileged pairs:** f must be trained on per-step resync (state-matched, requires privileged state) pairs; when trained on deployable open-loop pairs, F1 is only 0.11–0.50, worse than no alignment.
4. **High F1 does not mean accurate timing:** f has high F1, but misses 55–60% of SDX contact onsets, and is on average 15–33 ms late.
5. **The SuperDex dynamics gap is large, and the default 5 ms step has not converged:** The teacher with privileged state drops from 136 in IG to 49; when each physics step is split finer, teacher reward keeps falling (10/20/40 substeps: 47→29→13).
6. **MuJoCo as the second target (default parameters, substep count converged):** The teacher retains 97.7. Students largely keep their IG ranking; the contact gap itself is much smaller (no-alignment F1 0.79, f_M 0.85). The student aligned specifically to MuJoCo (f_M, 400 DAgger rounds like every other student) scores 29.9±1.9, inseparable from raw contact (30.2±1.5), calib_M (30.2±0.3) and randomization (27.7±0.9), so by the pre-fixed rule: on both targets, alignment did not improve the policy.
7. **PenSpin-style fine-tuning cannot be run as in the paper on either target:** open-loop replays reach 2π in 0/119 attempts on both SuperDex and MuJoCo. Relaxed variants (BC on closed-loop oracle demos in SuperDex, π filter in MuJoCo) lower the reward at every budget.
8. **Dynamics alignment of Isaac Gym to MuJoCo (2026-11-29, 3 training seeds):**
   - Methods: (A) physics parameters fitted to MuJoCo transitions; (B) an ASAP-style learned residual on the PD target.
   - Neither improves the student in MuJoCo. Rotation reward: baseline 29.9 ± 2.4, A 29.6 ± 0.8, B 29.0 ± 4.9 (d = −0.3 and −1.0, both within 2·SE). With f_M contact (1 seed): A 29.1, B 30.7.
   - The A students master their own aligned sim (44.3, vs 32.0 for the baseline there), but this does not transfer, and they lose default-IG robustness (33.4 vs 42.9).
   - Online DAgger directly in MuJoCo reached 41 in a first single-seed run; over 3 training seeds it gives 37.0 ± 3.6 at 2,048 MuJoCo episodes (finding 10). It needs the privileged teacher in MuJoCo, so it is an upper reference.
   - Details, fitted values and training settings: `docs/design/DYNAMICS_ALIGNMENT.md`. Video: `results/videos/`.
9. **Evaluation notes (2026-11-28/29):**
   - The MuJoCo eval takes its initial observation history from the record, so all students are now compared on the same record (`results/mujoco_same_record_matrix_20261128.json`). The conclusions are unchanged.
   - The episode-end rule (pen centre about 1 cm below its start, or the pen tipped) is strict for holding, but it barely changes the rotation reward or the ranking (`results/termination_audit_20261129.json`).

10. **Online DAgger in MuJoCo and the privileged student (2026-11-29; `results/mujoco_online_dagger_seeds_20261129.json`, run on a local workstation and compared within that file only):**
   - Online DAgger from each of the 3 B+tactile students: zero-shot 29.6 ± 2.9 → 22.2 ± 2.6 / 29.5 ± 2.7 / 37.0 ± 3.6 after 128 / 512 / 2,048 MuJoCo episodes. By the 2·SE rule it is worse at 128 (d = −7.4), inseparable at 512, and better at 2,048 (d = +7.4, 2·SE 5.3; all 3 seeds improve). It needs the privileged teacher in the target, so it is an upper reference.
   - Low budget: lr 1e-4 reduces the drop at 128 episodes (29.4 vs 25.8 from the seed-0 student); keeping the observation normalizer fixed does not.
   - The privileged-input student (distilled like the other students) scores 95.7–97.4 zero-shot in MuJoCo, against 100.7 for the teacher and 32.9 for B+tactile seed 0 on the same machine (1 checkpoint). The distillation transfers; the student gap is in what the student observes.
   - Details and how to reproduce: `docs/design/ONLINE_DAGGER.md`; run script `code/mujoco/run_online_dagger_local.sh`.

11. **Student-side changes and RL fine-tuning in Isaac Gym (merged from branch `yuan`, 2026-11-30 .. 12-02; details `docs/HANDOFF_YUAN_20261130.md`; pre-registered rules and results `code/student/runs/<experiment>/`):**
   - Input and encoder changes to the touch student (pose-loss weight, touch fed straight into the policy "tacdirect", token embeddings, cross-modal tokens, 60-frame history, touch force instead of binary): none gives a gain that holds up, and all stay on the same imitation-error plateau. Tacdirect, replicated on the cluster with 3 training seeds: IG 46.6 ± 4.7 vs 42.9 ± 2.3, MuJoCo 31.3 ± 2.2 vs 29.9 ± 2.4, within 2·SE on both (`results/tacdirect_20261130.json`). Not established.
   - **RLFT** (`code/student/rl_finetune.py`): PPO fine-tuning of the tacdirect student in IG; the deployed network and its inputs are unchanged. 4096 environments, the teacher's action as an extra imitation loss whose weight falls from 1 to 0.1, and a new critic used only in training. Pre-registered rule (each run paired with its own start, over eval seeds 42–44): both runs pass in IG and MuJoCo. At 1e8 steps: IG 51.6 → 106.3 and 45.5 → 105.6, MuJoCo 33.0 → 55.4 and 32.7 → 56.6. Re-evaluated on a second machine: IG 50.8 → 104.0 and 43.1 → 105.4, MuJoCo 31.9 → 55.5 and 32.3 → 61.1 (`results/yuan_xeval_20261201.json`; 25M checkpoints `results/yuan_rlft_check_20261130.json`).
   - Continued to 2e8 steps (descriptive, no pre-registered rule): IG 113.8 and 111.0, MuJoCo 60.3 and 61.4 (hold about 8 s of 20; teacher about 11 s); flat after about 1.5e8. Checkpoints `models/students/yuan/rlft_t{0,1}_200M.pth`.
   - **Attribution control** (pre-registered, `code/student/runs/rl/PREREG_NOPPO.md`): the identical run with only the PPO loss off (`RLFT_PPO_COEF=0`). Without PPO the KL-based learning-rate rule drives the learning rate to its floor, so the control fixes it at 1e-5, where RLFT's own learning rate stays (median 1e-5, range 2e-6 to 1.5e-5 in `code/student/runs/metrics/rlft_t*.jsonl`). At 1e8 steps IG 65.6 / 64.0 vs RLFT 106.3 / 105.6 (d +40.7 / +41.6, 2·SE 10.1 / 8.7) and MuJoCo 36.9 / 38.9 vs 55.4 / 56.6: passed. On-policy imitation alone adds IG +14 / +19 over the start; the RL objective adds about +41 on top, although the control imitates the teacher at least as closely.
   - B+tactile students trained on one local machine score lower in IG than the cluster ones with identical code, config, assets and teacher. Evaluated side by side on a second machine, the gap stays with the checkpoints (IG 35.8 vs 42.4, d 6.6, 2·SE 4.8), so it comes from training; the training curves match the cluster round by round, and in MuJoCo the two groups are inseparable (29.1 vs 29.9). Cause not found. RLFT is not affected (each run is paired with its own start).

12. **Why RLFT still loses about half its score in MuJoCo (2026-12-01/02; `docs/HANDOFF_YUAN_20261130.md` Section 6):**
   - Most of the loss is hold time: 7.7–8.5 s in MuJoCo vs 12–13 s in IG; the rotation per second held drops less (7.5 vs 8.7).
   - IG side: re-running the IG eval with all fitted IG → MuJoCo parameters lowers RLFT by 9.2 / 6.5, i.e. 17 % / 16 % of its IG–MuJoCo gap (pre-registered: not the cause). For the DAgger students the same change explains most of their smaller gap (tacdirect 55–76 %, B+tactile 108 %), consistent with finding 8. Matching the IG eval settings to MuJoCo's (friction 1, fixed PD gains, no external forces) raises IG, so the eval protocol is not the cause.
   - MuJoCo side: none of 20 single changes (PD gains, joint friction, armature, friction, contact softness, cone type, extra substeps) recovers RLFT in both runs.
   - In RLFT itself, randomizing the PD gains (P 2.3–3.9, D 0.08–0.16) or adding a reward that keeps the fingers not touching the pen near their grasp pose does not raise MuJoCo.
   - Failure traces (192 MuJoCo episodes per policy): for every student, ring (and middle) finger contact is lost 1–2 s before the failure, then the pen tilts, speeds up and drops. The teacher loses ring contact the same way but brings the thumb in and survives 90 of 192 episodes. The student's pen-end estimate stays accurate in MuJoCo (median about 0.5 cm).
   - Found on the way: the MuJoCo episode-end rule uses 0.52 × the record's last pen scale as the pen length, while IG uses each episode's own length; this ends 5–18 of 192 episodes per policy early. It lowers every policy a little but is not the main gap.

13. **Online student RL fine-tuning in MuJoCo, no teacher (branch `xinyao/online-student-rl`, 2026-11-30; `results/online_rl_finetune_20261130.json`, one local workstation, compared within that file only):**
   - PPO on the student network itself (learned action std, privileged critic, frozen observation normalizer), started from `btactile_t0`, 64 MuJoCo episodes per iteration, 400 iterations (25,600 episodes). 6 runs = 2 groups × 3 PPO seeds from the same checkpoint.
   - Start 35.65 on evalFB (this machine). Budget curve: 35.3 / 41.9 / 51–57 at 512 / 2,048 / 8,192 episodes; final 70.3 / 75.8 / 90.7 (grasp-cache initial states + rotation reward) and 66.2 / 65.5 / 63.0 (IG pairT initial states + PenSpin's full teacher reward). Every run passes the paired 2·SE rule from 2,048 episodes on; ≥ 2π rises from 4% to 30–58%, hold from 4.4 s to 7–10 s, but almost no episode is held the full 20 s.
   - The full teacher reward with IG initial states ends lower than the rotation-only reward (64.9 ± 1.7 vs 78.9 ± 10.6, d = 14.0, 2·SE 12.4); the two groups differ in two factors.
   - Details, caveats and how to reproduce: `docs/design/ONLINE_STUDENT_RL_FINETUNE.md`; run script `code/mujoco/run_online_rl_local.sh`.

14. **Touch gap in MuJoCo with a perfect contact mapping, no Isaac Gym (branch `wenhan/touchgap-mj`, 2026-12-01; `results/touchgap_mj_20261201.json`, one local workstation; details `docs/design/TOUCH_GAP_MJ.md`):**
   - Students trained by DAgger from scratch in MuJoCo itself (same recipe and IG training randomization, synthetic initial states from the grasp cache, so the numbers are compared within this study only; teacher 140 there). Touch student 42.9 ± 1.3 (3 seeds) = 31 % of the teacher, proprio 24.6 = 18 %: the same fractions as the IG students (32 % in IG, 31 % zero-shot in MuJoCo). Training in the target does not beat transferring from IG.
   - A controlled touch gap: target T = MuJoCo with softer contacts (`solimp`), everything else identical. Evaluated in T: touch student trained in the source 26.0 ± 2.2 (3 seeds), with the learned contact mapping f (F1 0.73) 26.0 ± 3.1 (2 seeds), with a perfect contact mapping (T's real contact from a resynced copy of the target) 31.6 (1 seed), trained in T 37.0 (1 seed). The proprio student loses nothing (18.9 vs 17.8).
   - Reading: where a touch gap exists, even a perfect mapping recovers only about half of it (the rest is the softer contact changing the dynamics), and our f recovers none. Preliminary: perfect f and trained-in-T are single seeds.
   - Videos (real time, same initial state in every panel, the first 8 eval episodes, not selected; an end card puts the 8-episode means next to the full-eval means; details in the `.json` next to each): `results/videos/touchgap_mj_default_s42_ep0-7.mp4` (default MuJoCo: teacher | touch | proprio) and `results/videos/touchgap_mj_softT_s42_ep0-7.mp4` (in T: teacher; touch student with no mapping, learned f, perfect f, trained in T; proprio trained in the source and in T). 8 episodes are too few to rank the students: the videos show how they fail, the numbers above rank them.

### Key numbers

μ=1.0; mean±sd is across 3 training seeds (each seed is first averaged over evaluation seeds 42–44 × 64 episodes).

| Student | IG | SuperDex | MuJoCo (zero-shot) |
|---|---|---|---|
| Teacher (privileged) | 136.3 | 49.2±3.7 | 97.7±18.9 (across eval seeds) |
| B+tactile (raw contact) | 42.9±2.3 | 15.7±2.0 | 30.2±1.5 |
| Calibration v4 | 35.4±3.7 | 17.1±0.9 | 30.3±1.2 |
| Contact randomization | 26.1±0.9 | 16.6±1.5 | 27.7±0.9 |
| f v4 (aligned to SDX) | 25.7±0.5 | 15.9±1.6 | 26.9±1.1 |
| f v5 (+ f-student pairs) | 24.7±1.4 | 15.3±0.8 | 24.0±0.9 |
| calib_M (aligned to MuJoCo, round 400) | — | — | 30.2±0.3 |
| f_M (aligned to MuJoCo, round 400) | — | — | 29.9±1.9 |
| Proprio only (1 seed) | 14.2 | 11.7 | 15.2 |
| tacdirect (touch fed into the policy) | 46.6±4.7 | — | 31.3±2.2 |
| RLFT from tacdirect, 2e8 steps (2 runs)\* | 113.8 / 111.0 | — | 60.3 / 61.4 |
| Control: RLFT with the PPO loss off, 1e8 steps (2 runs)\* | 65.6 / 64.0 | — | 36.9 / 38.9 |
| Privileged-input student (1 checkpoint) | — | — | 95.7–97.4 |
| Online PPO in MuJoCo, no teacher, 25,600 episodes (6 runs from B+tactile t0)\*\* | — | — | 63.0–90.7 |

\* Per run, measured on the `yuan` branch's machine with the repo IG eval script (`code/student/run_ig_eval_local.sh`; teacher 123.5 there) and the MuJoCo evalFB protocol; start points IG 51.6 / 45.5, MuJoCo 33.0 / 32.7.
\*\* Trained and measured on another machine, where the start checkpoint scores 35.7 (32.7 on the cluster); see finding 13.

Contact micro F1 (excluding the "pen total contact" channel), in the order val (teacher states) / shift (B+tactile student states) / shift_p (proprioception-only student states):

| Method | SuperDex | MuJoCo |
|---|---|---|
| No alignment | 0.636 / 0.646 / 0.631 | 0.790 / 0.796 / 0.792 |
| Threshold/delay calibration | 0.687 / 0.685 / 0.656 | 0.800 / 0.798 / 0.790 |
| f (budget 100 + student replays) | 0.826 / 0.775 / 0.737 | 0.848 / 0.838 / 0.830 |

More results and the decision rule for each step are in `docs/design/`.

## 3. Repository structure

```
results/all_runs/      every training run (with per-round loss curves), every evaluation (IG / SuperDex / MuJoCo), every f fit and fine-tuning run as CSV tables (see its README)
models/students/       final weights of every student in the main tables (~3 MB each); yuan/ = tacdirect, RLFT and local B+tactile checkpoints
docs/METRICS.md        definition and reading of every metric and loss
docs/HANDOFF_GPU_RUNS.md  setup, training/eval commands and open experiments for running on a local GPU machine
docs/HANDOFF_YUAN_20261130.md  student-side changes, RLFT, attribution control and MuJoCo-gap diagnostics (findings 11-12): results table, exact changes, code checks
docs/
  proposal/            2-page proposal (tex + pdf), references, pipeline figure
  design/              design + pre-fixed decision rules + results for each experiment (chronological)
    PROPOSAL_REVIEW_20261107.md   status, observations, and improvement plan for each proposal item, plus the compliance sweep and SuperDex/MuJoCo physics checks
    DECOMPOSITION_DESIGN_20261105.md  loss decomposition in IG (observation vs dynamics), accuracy of f on the student's own states
    FINETUNE_DESIGN_20261102.md       PenSpin-style target-domain fine-tuning baseline
    FV5_DESIGN_20261106.md            f v5 (one DAgger round adding f-student pairs)
    MUJOCO_DESIGN_20261107.md         MuJoCo as the second target simulator
    ONLINE_STUDENT_RL_FINETUNE.md     PPO fine-tuning of the student directly in MuJoCo (no teacher)
    TOUCH_GAP_MJ.md                   touch gap in MuJoCo: students trained in MuJoCo, perfect vs learned contact mapping
  RUN_LOG.md           full experiment log (10-17 to 10-20 is mostly earlier WuJi reproduction; from 10-22 PenSpin students; from 10-28 SuperDex)
results/               per-stage result summary JSON (numbers in RUN_LOG and the design docs come from here)
models/                small models: teacher weights (numpy export), f v4/v5/f_M, calibration parameters, f fit results
code/
  student/             student training code: PenSpin upstream (MIT) + our patches, fully readable
    rl_finetune.py     RLFT: PPO fine-tuning of a DAgger student (findings 11-12)
    runs/              findings 11-12: launch scripts, pre-registered rules (PREREG_*.md), analysis scripts, result files, eval outputs, training curves
    *_patch.py         per-feature patches (object pose estimation, tactile channels, f alignment, randomization/calibration baselines, noise, etc.)
    student_vs_penspin_upstream_5035c52.diff   changes relative to upstream PenSpin 5035c52
    GIT_HISTORY.txt, OTHER_STUDENT_REPOS_HISTORY.txt   commit history of each student repo
  isaac_recorder_patches/   git patches for the IG-side recorder (teacher/student replay recording, per-step velocity, tactile channels)
  superdex/
    tools/             SuperDex port and experiment tools (see Section 4)
    tools_diag/        decomposition, own-state accuracy, summary scripts
    scripts/           per-stage automation scripts (step7–10, rebuild, fv5, fine-tuning) and code SHA manifests
    jobs/              list of commands actually run in each stage
    compliance/        compliance sweep (only changed files + diff relative to the penlen version)
    admissible/        search for settings that "can pass the physics checks" (changed files + diff + diagnostic scripts)
  mujoco/
    tools/             MuJoCo port (mj_env.py, closed_loop_mj.py, collect_pairs_mj.py, etc.); ppo_mj.py = online PPO in MuJoCo (finding 13)
    touchgap/          DAgger from scratch in MuJoCo and the perfect-contact-mapping study (finding 14)
    scripts/, jobs/    run scripts and command lists
```

## 4. Pipeline and corresponding code

| Step | Content | Main code |
|---|---|---|
| 0 | Reproduce the PenSpin teacher (privileged, trained in IG) and the proprioception-only student | upstream PenSpin; `code/student/dagger_train.py` |
| 1 | Record teacher/student replays in IG (initial state, per-step q/qd/target/action/contact/pen pose) | `code/isaac_recorder_patches/` |
| 2 | SuperDex port: Allegro + pen, IG's PD control and 32-channel tactile | `code/superdex/tools/sdx_env.py`, `convert_urdf.py`, `teacher_np.py`, `student_policy.py`; port tests `test_*_port.py` |
| 3 | Paired data: per-step resync (state-matched) and open-loop replay | `collect_pairs.py`, `pair_stats.py` |
| 4 | Alignment model f and calibration baseline | `train_f.py`, `calib_thresh_delay.py`; open-loop version `compliance/train_f_open.py` |
| 5 | Re-distill students in IG with f/calibration/randomization tactile channels (DAgger, 400 iterations) | `code/student/falign_patch.py`, `tacbase_patch.py`, `scratch.sbatch` |
| 6 | Zero-shot evaluation: SuperDex / MuJoCo closed loop | `closed_loop.py`, `code/mujoco/tools/closed_loop_mj.py` |
| 7 | Diagnostics: loss decomposition, own-state accuracy, onset timing, divergence, compliance, step-size convergence | `tools_diag/`, `compliance/`, `admissible/` |
| 8 | Second target MuJoCo: pairs, f_M/calib_M, aligned students | `code/mujoco/` |

## 5. Where review help is most wanted

1. **Fidelity of the SuperDex port** (`sdx_env.py`): PD control (including the detail that in IG the D term is 0 on the first substep of each control step), joint limits, tactile computation (the resultant force of the pen on each link; in IG the index −1 channel is the pen's total contact force), pen length, and termination conditions.
2. **Whether f's training and evaluation have leakage or unfairness** (`train_f.py`): input features, data split (val/shift are both held-out recordings), and the definition of budget.
3. **Whether the student's f channel exactly matches the offline f** (`falign_patch.py` + `test_falign_port.py`; the logs show 0 mismatches).
4. **Whether the conclusions hold up:** especially "alignment improves F1 but not policy performance", and how the non-convergence of the SuperDex step size affects the conclusions.
5. **MuJoCo port** (`mj_env.py`): whether geometry, soft-contact parameters, and self-collision settings match IG.

## 6. Not included

- **Isaac Gym Preview 4:** an NVIDIA library; download it yourself.
- **SuperDex (Mochi physics engine):** not public; the code only contains the parts that call it.
- **Full PenSpin upstream repository:** only the files actually used by the student code are here; for the upstream license see `code/student/LICENSE_PenSpin_upstream_MIT.txt`.
- **Large files:** IG recordings (npz), pair datasets, most videos. Student checkpoints (~3 MB each) are in `models/students/`.
- **Machine-specific settings:** absolute paths, user and account names, and Slurm partitions are replaced with placeholders (`<PROJECT_ROOT>`, `<USER>`, `<ACCOUNT>`, `<PARTITION>`, `${MAIN_PARTITION}`, `${DEBUG_PARTITION}`). Set them for your own machine; the scripts are mainly for reading the logic.

## 7. Dependency versions

- **Isaac Gym side:** Isaac Gym Preview 4 (Python 3.8, PyTorch 2.2.2), PenSpin upstream 5035c52.
- **SuperDex side:** Python 3.12, NumPy 2.5.4, PyTorch 2.7.1 (CPU for student inference).
- **MuJoCo side:** `mujoco` 4.0.0 (official pip package).
