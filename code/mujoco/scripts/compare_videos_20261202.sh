#!/bin/bash
# Comparison videos results/videos/compare_*.mp4 and their evals results/compare_videos_evalFB_20261202.json.
# Run from the MuJoCo workspace root (code/mujoco, records in isaac/runs/, see docs/HANDOFF_GPU_RUNS.md section 2) with its
# Python environment active. CPU only; rendering needs MUJOCO_GL=egl with Mesa (software EGL).
#   usage: bash scripts/compare_videos_20261202.sh <repo root> [evals|videos|all]
# Videos: first 6 episodes (0-5, not selected) of record evalFB seed 42; same start state and noise in all panels; real time.
# End cards show the full 192-episode evals (numbers from results/compare_videos_evalFB_20261202.json and
# results/online_rl_finetune_20261130.json; edit them if you re-run on another machine).
set -uo pipefail
cd "$(dirname "$0")/.."
REPO=$(cd "$1" && pwd); WHAT=${2:-all}
S=$REPO/models/students; G=$S/touchgap_mj; TN=assets/teacher_705613.npz; TD=proprio_tactile_direct_ends_est
SOFTC=solimp=0.5,0.95,0.005
unset MJ_LIMIT MJ_OPT MJ_DYN MJ_CONTACT; export MJ_SUBSTEPS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
mkdir -p runs/compare_videos/ev

ev() {  # name contact args...
  n=$1; c=$2; shift 2
  for s in 42 43 44; do
    MJ_CONTACT=$c python -W ignore tools/closed_loop_mj.py isaac/runs/record_evalFB_seed${s}_783809.npz $TN runs/compare_videos/ev/${n}_s$s all \
      inertia=mesh friction=1.0 noise_t=0.01 noise_e=0.02 seed=$s penlen=ig "$@" > runs/compare_videos/ev/${n}_s$s.log 2>&1 &
  done; wait
}
if [ "$WHAT" != videos ]; then
  ev teacher ""
  ev proprio_t0 "" policy=student mode=proprio ckpt=$S/proprio_t0_713476_r400.pth
  ev fM_t0 "" policy=student mode=proprio_tactile_ends_est ckpt=$S/fM_t0_807066_r400.pth
  ev calibM_t0 "" policy=student mode=proprio_tactile_ends_est ckpt=$S/calibM_t0_807072_r400.pth
  ev dagger2048_t0 "" policy=student mode=proprio_tactile_ends_est ckpt=$S/btactile_t0_mjdagger2048.pth
  ev ppo2048_s1 "" policy=student mode=proprio_tactile_ends_est ckpt=$S/btactile_t0_ppo_synth_s1_eps2048.pth
  ev tacdirect_t0 "" policy=student mode=proprio_tactile_direct_ends_est ckpt=$S/yuan/tacdirect_t0.pth
  ev rlft25M_t0 "" policy=student mode=proprio_tactile_direct_ends_est ckpt=$S/yuan/rlft_t0_25M.pth
  ev rlft200M_t0 "" policy=student mode=proprio_tactile_direct_ends_est ckpt=$S/yuan/rlft_t0_200M.pth
  ev T_teacher $SOFTC
  ev T_btactile_t0 $SOFTC policy=student mode=proprio_tactile_ends_est ckpt=$S/btactile_t0_758850.pth
  ev T_ppo_s2 $SOFTC policy=student mode=proprio_tactile_ends_est ckpt=$S/btactile_t0_ppo_synth_s2_it380.pth
  ev T_mjR_s0 $SOFTC policy=student mode=proprio_tactile_ends_est ckpt=$G/mjR_proprio_tactile_ends_est_s0.pth
  ev T_falign_s0 $SOFTC policy=student mode=proprio_tactile_ends_est ckpt=$G/falign_imp05_proprio_tactile_ends_est_s0.pth
  ev T_tgt_s0 $SOFTC policy=student mode=proprio_tactile_ends_est ckpt=$G/tgt_imp05_proprio_tactile_ends_est_s0.pth
  ev mjR_s0 "" policy=student mode=proprio_tactile_ends_est ckpt=$G/mjR_proprio_tactile_ends_est_s0.pth
fi
[ "$WHAT" = evals ] && exit 0

export MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}
R=isaac/runs/record_evalFB_seed42_783809.npz; EPS=0,1,2,3,4,5; O=runs/compare_videos
H="Full evaluation (192 episodes) ~ Rot. reward ~ Avg hold ~ Held 20 s ~ >= 2 pi"
CARD1="$H|Zero-shot student (B+tactile t0) ~ 35.7 ~ 4.4 s ~ 0 ~ 4%|+ PPO in MuJoCo, rotation reward (seed 2) ~ 90.7 ~ 10.0 s ~ 1 ~ 58%|+ PPO in MuJoCo, teacher reward (seed 0) ~ 66.2 ~ 7.1 s ~ 0 ~ 43%|Teacher (privileged state) ~ 97.9 ~ 11.0 s ~ 85 ~ 48%| |PPO = 25,600 MuJoCo episodes, no teacher. 3 PPO seeds per reward: rotation 70.3 / 75.8 / 90.7, teacher reward 66.2 / 65.5 / 63.0.|All numbers: record evalFB, eval seeds 42-44 x 64 episodes, MuJoCo, on this workstation."
CARD2="$H|Zero-shot student (B+tactile t0) ~ 35.7 ~ 4.4 s ~ 0 ~ 4%|+ online DAgger, 2,048 eps (teacher labels) ~ 38.1 ~ 5.2 s ~ 0 ~ 8%|+ online PPO, 2,048 eps (no teacher) ~ 41.5 ~ 5.5 s ~ 0 ~ 6%|+ online PPO, 25,600 eps (no teacher) ~ 75.8 ~ 9.0 s ~ 0 ~ 54%| |1 run each from the same start checkpoint; at 2,048 episodes the two are within noise of each other.|All numbers: record evalFB, eval seeds 42-44 x 64 episodes, MuJoCo, on this workstation."
CARD3="$H|Tacdirect student (DAgger in IG) ~ 31.7 ~ 4.0 s ~ 0 ~ 3%|+ RLFT in IG, 25M steps ~ 42.9 ~ 5.3 s ~ 1 ~ 10%|+ RLFT in IG, 200M steps ~ 58.0 ~ 7.8 s ~ 15 ~ 22%|Teacher (privileged state) ~ 97.9 ~ 11.0 s ~ 85 ~ 48%| |RLFT = PPO fine-tuning in Isaac Gym (branch yuan), evaluated zero-shot in MuJoCo; run t0 shown.|All numbers: record evalFB, eval seeds 42-44 x 64 episodes, MuJoCo, on this workstation."
CARD4="$H|Proprioception only (no touch) ~ 16.6 ~ 2.7 s ~ 0 ~ 0%|Proprioception + binary touch ~ 35.7 ~ 4.4 s ~ 0 ~ 4%|Touch + online PPO in MuJoCo ~ 90.7 ~ 10.0 s ~ 1 ~ 58%|Teacher (privileged state) ~ 97.9 ~ 11.0 s ~ 85 ~ 48%| |Students trained by DAgger in Isaac Gym, zero-shot in MuJoCo (training seed 0).|All numbers: record evalFB, eval seeds 42-44 x 64 episodes, MuJoCo, on this workstation."
CARD5="$H|Raw IG contact (no alignment) ~ 35.7 ~ 4.4 s ~ 0 ~ 4%|Calibrated to MuJoCo (calib_M) ~ 29.9 ~ 3.8 s ~ 0 ~ 2%|Learned alignment to MuJoCo (f_M) ~ 30.4 ~ 3.9 s ~ 0 ~ 2%| |Training seed 0. Over 3 training seeds (cluster): 30.2 / 30.2 / 29.9, inseparable.|All numbers: record evalFB, eval seeds 42-44 x 64 episodes, MuJoCo, on this workstation."
CARD6="Soft contact, full eval (192 eps) ~ Rot. reward ~ Avg hold ~ Held 20 s ~ >= 2 pi|Trained in default MuJoCo ~ 24.2 ~ 3.2 s ~ 0 ~ 2%|+ learned contact mapping f ~ 24.3 ~ 3.2 s ~ 0 ~ 1%|Trained in soft-contact MuJoCo ~ 28.8 ~ 3.7 s ~ 0 ~ 6%|Teacher (privileged state) ~ 96.0 ~ 10.5 s ~ 90 ~ 47%| |Soft contact = solimp 0.5, 0.95, 0.005 (Wenhan's target T). Students trained by DAgger in MuJoCo, seed 0, on grasp-cache starts.|All numbers: record evalFB, eval seeds 42-44 x 64 episodes, MuJoCo, on this workstation."
CARD7="Full evaluation (192 episodes) ~ Rot. reward ~ Avg hold ~ Held 20 s ~ >= 2 pi|Teacher, default contact ~ 97.9 ~ 11.0 s ~ 85 ~ 48%|Teacher, soft contact ~ 96.0 ~ 10.5 s ~ 90 ~ 47%|B+tactile, default contact ~ 35.7 ~ 4.4 s ~ 0 ~ 4%|B+tactile, soft contact ~ 16.8 ~ 2.3 s ~ 0 ~ 0%|B+tactile + PPO, default contact ~ 90.7 ~ 10.0 s ~ 1 ~ 58%|B+tactile + PPO, soft contact ~ 35.7 ~ 4.4 s ~ 1 ~ 10%| |Soft contact = solimp 0.5, 0.95, 0.005 on hand and pen (Wenhan's target T); PPO was trained in default contact only.|All numbers: record evalFB, eval seeds 42-44 x 64 episodes, MuJoCo, on this workstation."
r() { card=$1; out=$2; tool=$3; shift 3
  END_CARD="$card" python -W ignore tools/$tool $R $TN $O/compare_$out.mp4 $EPS 42 "$@" > $O/compare_$out.log 2>&1 && echo "OK $out" || echo "FAIL $out"; }
r "$CARD1" 01_online_ppo render_rollouts_mj.py \
  "Zero-shot student (B+tactile)=$S/btactile_t0_758850.pth" \
  "+ PPO in MuJoCo, rotation reward=$S/btactile_t0_ppo_synth_s2_it380.pth" \
  "+ PPO in MuJoCo, teacher reward=$S/btactile_t0_ppo_pairTteach_s0_it400.pth" \
  "Teacher (privileged state)=teacher" &
r "$CARD2" 02_same_budget_dagger_vs_ppo render_rollouts_mj.py \
  "Zero-shot student (B+tactile)=$S/btactile_t0_758850.pth" \
  "+ online DAgger, 2,048 eps (teacher labels)=$S/btactile_t0_mjdagger2048.pth" \
  "+ online PPO, 2,048 eps (no teacher)=$S/btactile_t0_ppo_synth_s1_eps2048.pth" \
  "+ online PPO, 25,600 eps (no teacher)=$S/btactile_t0_ppo_synth_s1_it400.pth" &
r "$CARD3" 03_rlft_in_isaacgym render_rollouts_mj.py \
  "Tacdirect student (DAgger in IG)=$S/yuan/tacdirect_t0.pth@$TD" \
  "+ RLFT in IG, 25M steps=$S/yuan/rlft_t0_25M.pth@$TD" \
  "+ RLFT in IG, 200M steps=$S/yuan/rlft_t0_200M.pth@$TD" \
  "Teacher (privileged state)=teacher" &
wait
r "$CARD4" 04_touch_vs_no_touch render_rollouts_mj.py \
  "Proprioception only (no touch)=$S/proprio_t0_713476_r400.pth@proprio" \
  "Proprioception + binary touch=$S/btactile_t0_758850.pth" \
  "Touch + online PPO in MuJoCo=$S/btactile_t0_ppo_synth_s2_it380.pth" \
  "Teacher (privileged state)=teacher" &
r "$CARD5" 05_contact_alignment render_rollouts_mj.py \
  "Raw IG contact (no alignment)=$S/btactile_t0_758850.pth" \
  "Calibrated to MuJoCo (calib_M)=$S/calibM_t0_807072_r400.pth" \
  "Learned alignment to MuJoCo (f_M)=$S/fM_t0_807066_r400.pth" &
MJ_CONTACT=$SOFTC r "$CARD6" 06_softcontact_touchgap render_rollouts_mj.py \
  "Trained in default MuJoCo=$G/mjR_proprio_tactile_ends_est_s0.pth" \
  "+ learned contact mapping f=$G/falign_imp05_proprio_tactile_ends_est_s0.pth" \
  "Trained in soft-contact MuJoCo=$G/tgt_imp05_proprio_tactile_ends_est_s0.pth" \
  "Teacher (privileged state)=teacher" &
r "$CARD7" 07_default_vs_soft_contact render_rollouts_mixed_mj.py \
  "Teacher, default=teacher" "Soft: teacher=teacher" "B+tactile, default=$S/btactile_t0_758850.pth" "Soft: B+tactile=$S/btactile_t0_758850.pth" \
  "B+tactile+PPO, default=$S/btactile_t0_ppo_synth_s2_it380.pth" "Soft: B+tactile+PPO=$S/btactile_t0_ppo_synth_s2_it380.pth" &
wait
