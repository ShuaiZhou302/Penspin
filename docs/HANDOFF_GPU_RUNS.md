# Handoff: running the remaining experiments on a local GPU machine

For a collaborator with local GPUs (e.g. 4× RTX 3090) and a clone of this repo. It covers environment setup, how to train and evaluate students, which checkpoints and data to use, and which experiments are still open. Background: `README.md` (findings), `docs/METRICS.md` (what every number means), `results/all_runs/` (every run so far).

## 0. What you get and what you do not

| Item | Where |
|---|---|
| Student training / Isaac Gym eval code (PenSpin + all our patches) | `code/student/` (overlay on upstream PenSpin) |
| Local run scripts (no Slurm) | `code/student/run_train_local.sh`, `code/student/run_ig_eval_local.sh`, `code/mujoco/run_zero_shot_local.sh` |
| Teacher (privileged oracle) checkpoint for Isaac Gym | `models/teacher_705613_best_reward_86.48.pth` (and its numpy export `models/teacher_705613.npz` for MuJoCo) |
| f models and calibration files | `models/f_*.pt`, `models/calib_*.npz` |
| All student checkpoints in the result tables | `models/students/` (see its README) |
| MuJoCo target tools | `code/mujoco/tools/` |
| Isaac Gym recordings needed by MuJoCo evals and replay experiments (12 files, 521 MB) | shared separately as `isaac_records/` with `SHA256SUMS` (not in git) |
| **Not available:** SuperDex (the primary target simulator) is not distributed with this repo. | Send us student checkpoints; we run the SuperDex evals. |

## 1. Setup A: Isaac Gym student repo (training and IG evals)

Versions we used: Ubuntu, Python 3.8, PyTorch 2.2.2 + CUDA 12.1, Isaac Gym Preview 4 (`isaacgym 1.0rc4`), `hydra-core 1.3.7`, `omegaconf 2.3.1`, `gym 0.26.2`, `numpy 1.22.4`, `scipy 1.10.1`, `trimesh 4.12.2`, `termcolor`, `wandb` (off). Isaac Gym builds its `gymtorch` extension on first use, so `gcc` and `ninja` must be on the path.

```bash
# 1) upstream PenSpin at the exact commit we started from (it ships assets/ and the grasp cache cache/allegro_round_tip_thin)
git clone https://github.com/HaozhiQi/penspin.git penspin_student && cd penspin_student && git checkout 5035c52
# 2) overlay our patched code (penspin/ package, configs/, train.py, dagger_train.py, patches, local scripts, f/calib files)
cp -r <this repo>/code/student/. .
# 3) env (Isaac Gym Preview 4 is downloaded from NVIDIA; install its python/ package into this env)
conda create -n penspin python=3.8 -y && conda activate penspin
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
pip install -e <isaacgym>/python
pip install hydra-core==1.3.7 omegaconf==2.3.1 gym==0.26.2 numpy==1.22.4 scipy==1.10.1 trimesh termcolor wandb ninja
```

Sanity check (should take a few minutes): evaluate our B+tactile seed-0 student in Isaac Gym and compare with our numbers (per eval seed 41.4 / 47.3 / 42.9, mean 43.9; small differences from GPU nondeterminism are fine):

```bash
GPU=0 RUN_NAME=check_btactile_t0 INPUT_MODE=proprio_tactile_ends_est TEACHER=<repo>/models/teacher_705613_best_reward_86.48.pth \
  STUDENT_CHECKPOINT=<repo>/models/students/btactile_t0_758850.pth bash run_ig_eval_local.sh
```

## 2. Setup B: MuJoCo workspace (zero-shot evals in the second target)

Versions: Python 3.12, `mujoco==4.0.0` (official pip), `numpy`, `torch` (CPU is enough for student inference; we used 2.7.1).

```
mujoco_ws/
  tools/                      <- copy of code/mujoco/tools
  run_zero_shot_local.sh      <- code/mujoco/run_zero_shot_local.sh
  assets/teacher_705613.npz   <- models/teacher_705613.npz
  isaac -> ../penspin_student <- symlink to the Setup-A repo (student network code + assets/round_tip URDF)
  isaac/runs/record_*.npz     <- the shared Isaac Gym recordings (put them in penspin_student/runs/)
  runs/
```

```bash
python3.12 -m venv .venv && . .venv/bin/activate && pip install mujoco==4.0.0 numpy torch
# sanity check: B+tactile seed 0 in MuJoCo with record evalFB:783809; expected mean over the 3 eval seeds 32.66 (34.55 / 30.85 / 32.57). The 31.88 in results/all_runs/target_sim_evals.csv was evaluated on evalBT:777024 (the eval takes its initial observation history from the record); see results/mujoco_same_record_matrix_20261128.json
bash run_zero_shot_local.sh runs/zsM_check_btactile_t0 evalFB:783809 policy=student mode=proprio_tactile_ends_est \
  ckpt=<repo>/models/students/btactile_t0_758850.pth
```

Use record `evalP:777023` for proprio students (`mode=proprio`), `evalFB:783809` for tactile students, `evalT:777022` for the teacher (no policy args). The URDF path can be overridden with `PENSPIN_IG_URDF`.

## 3. How to train a student

One training = one GPU, 400 DAgger rounds (9,830,400 teacher labels), about 5.5 h on our GPUs, ~11 GB peak GPU memory. **Always 400 rounds** (`CONTINUE_ITERS=400`, the default in `run_train_local.sh`); our MuJoCo-aligned students accidentally ran the old default of 2,401.

```bash
T=<repo>/models/teacher_705613_best_reward_86.48.pth
# proprioception-only student
GPU=0 RUN_NAME=proprio_t2 INPUT_MODE=proprio TRAIN_SEED=2 TEACHER=$T bash run_train_local.sh
# tactile student with raw contact / randomization / calibration / f (pick at most one channel variable)
GPU=1 RUN_NAME=raw_t0   INPUT_MODE=proprio_tactile_ends_est TRAIN_SEED=0 TEACHER=$T bash run_train_local.sh
GPU=2 RUN_NAME=rand_t0  INPUT_MODE=proprio_tactile_ends_est TRAIN_SEED=0 TACTILE_RAND=1 TEACHER=$T bash run_train_local.sh
GPU=3 RUN_NAME=fv4_t0   INPUT_MODE=proprio_tactile_ends_est TRAIN_SEED=0 TACTILE_ALIGN_F=<repo>/models/f_v4_b100_s0.pt TEACHER=$T bash run_train_local.sh
```

Each round prints a `CONTINUATION {...}` line in `runs/train_<RUN_NAME>.out` (training loss, held-out loss on the fresh rollout, pose error; see `docs/METRICS.md` §4). Then run `run_ig_eval_local.sh` with the same `RUN_NAME`, `INPUT_MODE` and channel variable, and `run_zero_shot_local.sh` for MuJoCo.

## 4. Experiments to run

### P1. Close the queued gaps (highest priority, ~6 h on 4 GPUs)

These are queued on our cluster but blocked by other groups' deadline jobs. All with `TRAIN_SEED` as listed, 400 rounds, then IG eval + MuJoCo zero-shot; send back checkpoints for SuperDex.

| RUN_NAME | INPUT_MODE | TRAIN_SEED | Channel | Purpose |
|---|---|---|---|---|
| `proprio_t2` | `proprio` | 2 | — | third training seed of the proprio baseline (t0, t1 in `models/students/`) |
| `fT10_t0` | `proprio_tactile_ends_est` | 0 | `TACTILE_ALIGN_F=<repo>/models/f_e2teacher_b10_s0.pt` | policy-level budget point: f from 10 teacher replays only |
| `fT100_t0` | `proprio_tactile_ends_est` | 0 | `TACTILE_ALIGN_F=<repo>/models/f_e2teacher_b100_s0.pt` | equal-attempt f at budget 100 (f v4 also used 241 student replays) |
| `cT10_t0` | `proprio_tactile_ends_est` | 0 | `TACTILE_CALIB=<repo>/models/calib_e2teacher_b10.npz` | calibration from 10 teacher replays |

Also, no training needed:
- IG eval of `models/students/proprio_t1_867247.pth` (`INPUT_MODE=proprio`).
- IG evals of the round-400 MuJoCo-aligned students: `fM_t{0,1,2}_*_r400.pth` with `TACTILE_ALIGN_F=<repo>/models/f_M_b100_s0.pt`, `calibM_t{0,1,2}_*_r400.pth` with `TACTILE_CALIB=<repo>/models/calib_M.npz` (we only have IG numbers for their round-2,401 checkpoints).

### P2. Dynamics alignment (main new experiment)

Question: our contact alignment f fixes the observation but not the dynamics, and the dynamics gap is large. Does using the same paired replays to align the training simulator's dynamics help, alone or together with f?

What we know (details in `docs/design/PROPOSAL_REVIEW_20261107.md`, `MUJOCO_DESIGN_20261107.md`):
- Teacher rotation reward: Isaac Gym 136 → MuJoCo 98 (keeps 72%) → SuperDex 49 (36%).
- Open-loop replays of teacher actions last 305 steps in Isaac Gym but 49 in MuJoCo and 31 in SuperDex; in SuperDex the pen drifts > 1 cm within ~20 steps.
- The teacher relies on the pen slipping between the fingers: in SuperDex it does best at friction 0.5 (77) and collapses with low-speed stiction (19). Students fail in a different way (worst at friction 0.5).

Data: `isaac_records/record_pairT_seed{100,101,102}_777112.npz` are teacher rollouts in Isaac Gym with per-step `q`, `target`, `action`, `obj_pose`, `contact_norm`, and the initial states (`init_*`). Use seeds 100/101 for fitting and 102 for validation (as in all our pair datasets). `code/mujoco/tools/collect_replays_mj.py` replays their targets open-loop in MuJoCo; `collect_pairs_mj.py` gives per-step resync and open-loop contact and pen errors.

Suggested plan (target = MuJoCo, since that is what you can run; we evaluate the same students in SuperDex):
1. **Objective.** Replay the same targets open-loop in Isaac Gym under parameters θ and in MuJoCo; minimise trajectory divergence (e.g. pen position/orientation error over the first 20–50 steps, plus the joint error), reported together with the open-loop survival length. You will need a small Isaac Gym replay script (the recorder patches in `code/isaac_recorder_patches/` show how states are logged).
2. **Parameters θ** (all in `configs/task/AllegroHandHora.yaml` or `penspin/tasks/allegro_hand_hora.py`): pen and hand friction (training randomizes friction in [0.3, 3.0]), PD gains (`pgain` 3, `dgain` 0.1; randomized P 2.5–3.5, D 0.09–0.11), torque limit 0.7, joint friction / armature / damping of the hand asset, PhysX `contact_offset` (0.002), `rest_offset` (0), `num_position_iterations` (8), `dt` 0.005 with 10 physics steps per 20 Hz control step. Start with a coarse search over 3–5 of these (CMA-ES or a grid).
3. **Students under aligned dynamics.** Re-distill students in Isaac Gym with θ* and the existing teacher (cheapest: same 400-round recipe, only the simulator parameters change). Optionally fine-tune the teacher with PPO under θ* if its reward drops a lot there.
4. **2×2 table**, 3 training seeds each: {raw contact, f} × {default dynamics, aligned dynamics}. The default-dynamics column already exists (B+tactile and f_M / f v4 students). Evaluate in MuJoCo zero-shot; send checkpoints for SuperDex.
5. **Reading** (fix before looking at results): use the same rule as everywhere, d > 2·SE across 3 training seeds (`docs/METRICS.md` §1). Report the divergence objective on the held-out record (seed 102) before and after alignment, so a failure of the policy can be told apart from a failure of the fit.

### P3. Optional: online DAgger in MuJoCo

Teammates suggested training the student online in the target. A DAgger variant that fits our tools: run the current student in MuJoCo (`closed_loop_mj.py` contains the numpy teacher `teacher_np.TeacherNP` and the privileged-observation builder `TeacherObs`, so the teacher can be queried on every state the student visits), label every visited state with the teacher's action, aggregate, and fine-tune the student on the aggregate (the trainer in `code/superdex/tools/finetune_student.py` takes this format). Match the number of target-simulator episodes to the replay budgets (10/25/50/100) so it compares fairly with f, which uses the same amount of target data. Note it needs a privileged teacher in the target, which a real robot would not have, so it is an upper reference rather than a deployable method.

## 5. What to send back

For every run: `outputs/AllegroHandHora/objpose_<INPUT_MODE>_<RUN_NAME>/stage1_nn/final.pth`, `runs/train_<RUN_NAME>.out`, the IG eval JSONs (`runs/objpose_*_local.json`) and MuJoCo JSONs (`runs/zsM_*_s4?.json`). Keep the `RUN_NAME`s above so they can be matched to the tables.

## 6. Pitfalls we hit

- `CONTINUE_ITERS` must be 400 (see §3).
- `gymtorch` compile failures: set `TMPDIR` and `TORCH_EXTENSIONS_DIR` to a writable local directory (the scripts do this) and make sure `gcc`/`ninja` are available.
- At evaluation in SuperDex / MuJoCo the student always reads the target simulator's own contact; f and calibration are training-time channels only. In Isaac Gym evals, pass the same channel variable as in training.
- One GPU per training (48 envs); evaluation uses 64 envs and three eval seeds.
