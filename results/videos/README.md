# Videos

All videos are MuJoCo (target M unless noted), real time (20 fps, one frame per control step), rendered on the CPU.
Each `.json` next to a video lists the checkpoints and the per-episode hold time, turns and rotation reward of the
episodes shown.

## Comparison videos (2026-12-02)

`compare_*.mp4`: several policies side by side from the **same start state and observation noise** (exact replay of
the `closed_loop_mj.py` eval loop). Episodes 0–5 of record `evalFB:783809`, eval seed 42, not selected. Green = finger
touching the pen; a panel turns grey when its episode ends (pen sank too low, or tipped over). Each video ends with a
card of the full evaluation (192 episodes, eval seeds 42–44 × 64) of the same policies, so a few clips are not
over-read. All numbers were measured on one workstation (`results/compare_videos_evalFB_20261202.json`,
`results/online_rl_finetune_20261130.json`) and are compared with each other only.

| Video | Panels | Rotation reward, full eval |
|---|---|---|
| `compare_01_online_ppo` | zero-shot B+tactile t0 / + PPO in MuJoCo, rotation reward (PPO seed 2) / + PPO in MuJoCo, teacher reward (seed 0) / teacher | 35.7 / 90.7 / 66.2 / 97.9 |
| `compare_02_same_budget_dagger_vs_ppo` | zero-shot / + online DAgger, 2,048 episodes (teacher labels) / + online PPO, 2,048 episodes (no teacher) / + online PPO, 25,600 episodes | 35.7 / 38.1 / 41.5 / 75.8 |
| `compare_03_rlft_in_isaacgym` | tacdirect student t0 / + RLFT in IG, 25M steps / + RLFT, 200M steps / teacher | 31.7 / 42.9 / 58.0 / 97.9 |
| `compare_04_touch_vs_no_touch` | proprioception only / + binary touch / touch + online PPO / teacher | 16.6 / 35.7 / 90.7 / 97.9 |
| `compare_05_contact_alignment` | raw IG contact / calib_M / f_M (training seed 0) | 35.7 / 29.9 / 30.4 |
| `compare_06_softcontact_touchgap` | in soft-contact MuJoCo (target T of `docs/design/TOUCH_GAP_MJ.md`): student trained in default MuJoCo / + learned contact mapping f / trained in T / teacher | 24.2 / 24.3 / 28.8 / 96.0 |
| `compare_07_default_vs_soft_contact` | teacher, B+tactile, B+tactile + PPO, each in default and soft contact (6 panels) | 97.9 → 96.0, 35.7 → 16.8, 90.7 → 35.7 |

Reading notes:

- Six episodes are anecdotes; the card at the end is the evidence. Compare-02 is one run per method; at 2,048
  episodes DAgger and PPO are within noise of each other.
- Compare-06: those students were trained on grasp-cache start states (`code/mujoco/touchgap/`), here they start from
  the record's states, so the numbers differ from `TOUCH_GAP_MJ.md`.
- Compare-07: soft contact barely affects the teacher but halves both students; the PPO student was fine-tuned in
  default contact only.

Reproduce (from the MuJoCo workspace root, records in `isaac/runs/`): `bash scripts/compare_videos_20261202.sh <repo>`
(`evals`, `videos` or `all`; about 5 min of evals and 5 min of rendering on 12 cores). Re-rendering on the same machine
gives identical per-episode JSONs. `tools/render_rollouts_mixed_mj.py` is `render_rollouts_mj.py` with a per-panel
contact setting (used by compare-07). The 2,048-episode PPO checkpoint is
`models/students/btactile_t0_ppo_synth_s1_eps2048.pth`.

## Earlier

- `dynalign_mujoco_s42_ep0-7`: dynamics-alignment students against the baseline (`docs/design/DYNAMICS_ALIGNMENT.md`).
