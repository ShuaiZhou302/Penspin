# Student checkpoints

Final weights of every student in the main result tables (`model`, `running_mean_std`, `priv_mean_std`; ~3 MB each). File names: `<method>_<training seed>_<training job>[_r400].pth`. Checksums in `SHA256SUMS`. Load with the student code in `code/student` (`input_mode` below).

| Files | Method | `input_mode` | Student contact channel during training |
|---|---|---|---|
| `proprio_t0_713476_r400`, `proprio_t1_867247` | Proprioception only (PenSpin's student) | `proprio` | none |
| `btactile_t{0,1,2}_*` | B+tactile, raw contact | `proprio_tactile_ends_est` | raw Isaac Gym contact |
| `rand_t{0,1,2}_*` | Contact randomization | `proprio_tactile_ends_est` | randomized (noise, dropout, delay) |
| `calibv4_t{0,1,2}_*` | Threshold/delay calibration v4 | `proprio_tactile_ends_est` | `models/calib_v4.npz` |
| `fv4_t{0,1,2}_*` | Learned alignment f v4 | `proprio_tactile_ends_est` | `models/f_v4_b100_s0.pt` |
| `fv5_t{0,1,2}_*` | Learned alignment f v5 | `proprio_tactile_ends_est` | `models/f_v5_b100_s0.pt` |
| `fM_t{0,1,2}_*_r400` | Aligned to MuJoCo | `proprio_tactile_ends_est` | `models/f_M_b100_s0.pt` |
| `calibM_t{0,1,2}_*_r400` | Calibrated to MuJoCo | `proprio_tactile_ends_est` | `models/calib_M.npz` |
| `btactile_t{0,1,2}_mjdagger2048` | B+tactile after online DAgger in MuJoCo, 2,048 target episodes (upper reference; needs the privileged teacher in the target) | `proprio_tactile_ends_est` | MuJoCo contact (target M); start = `btactile_t{0,1,2}_*` |
| `btactile_t0_ppo_{synth_s0_it400,synth_s1_it400,synth_s2_it380,pairTteach_s{0,1,2}_it400}`, `btactile_t0_ppo_synth_s1_eps2048` (2,048 episodes, used in `results/videos/compare_02_*`) | B+tactile t0 after online PPO fine-tuning in MuJoCo, no teacher (synth = grasp-cache initial states + rotation reward; pairTteach = IG pairT initial states + PenSpin teacher reward; s = PPO seed; it = PPO iteration, 64 episodes each). Extra key `logstd`; see `docs/design/ONLINE_STUDENT_RL_FINETUNE.md` | `proprio_tactile_ends_est` | MuJoCo contact (target M); start = `btactile_t0_758850` |
| `privileged_upper_bound_774499` | Privileged-input upper bound (not deployable) | `proprio_priv_gt` | n/a |
| `touchgap_mj/*` (checksums in `touchgap_mj/SHA256SUMS`) | Touch-gap study (`docs/design/TOUCH_GAP_MJ.md`): DAgger from scratch directly in MuJoCo (`code/mujoco/touchgap/dagger_mj.py`, 400 rounds, IG student-training randomization, synthetic init states). `mjR_*`: default MuJoCo; `tgt_imp05_*`: trained in target T (`MJ_CONTACT=solimp=0.5,0.95,0.005`); `falign_imp05_*`: learned contact mapping; `oracle_imp05_*`: perfect contact mapping. Keys `model`, `running_mean_std`, `iter`, `mode` (no `priv_mean_std`) | `proprio_tactile_ends_est` or `proprio` (in the file name) | MuJoCo contact (`mjR_*`, `tgt_*`); `models/f_mm_imp05_b150_s0.pt` (`falign_*`); T's real contact from a resynced target env (`oracle_*`) |

All are taken after 400 DAgger rounds (9,830,400 labels). `_r400` marks students whose training ran longer and whose round-400 checkpoint is used (the proprio student ran 2,401 rounds; f_M / calib_M ran 2,401 rounds by mistake). At evaluation in SuperDex / MuJoCo every student reads the target simulator's own contact; f and calibration are never applied there.
