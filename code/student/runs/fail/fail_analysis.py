"""Failure-mode analysis of MuJoCo zero-shot rollouts (descriptive; traces from closed_loop_mj.py trace=, runs/fail/<policy>_s<seed>.npy,
rollouts identical to runs/zs evals). From code/student: python runs/fail/fail_analysis.py
Definitions
  termination (closed_loop_mj.py = IG check_termination rule): center = pen z < 0.605; endpoint = pen end z < 0.56 or > 0.71 with the
    MuJoCo scalar length (0.52 x last record scale); timeout = 400 steps. IG-length counterfactual: same endpoint rule with the IG eval's
    legacy scalar length of that eval seed (protocol JSON legacy_scalar_length_m).
  pre-failure windows (terminated episodes lasting >= 60 steps): mean over steps [f-40, f-20), [f-20, f-10), [f-10, f] before the
    failure step f; healthy = steps [20, 60) of episodes lasting >= 120 steps.
  fingers in contact: finger with any FSR >= 0.05 N (pen-total channel link_13.0_fsr excluded).
  tilt = |shaft z| (0 = pen horizontal). rate = angvel z (rad/s; the reward clips at 0.5 per step).
  ends error = dagger_train.ends_l1_cm (mean per-coordinate L1, cm, symmetric in end order, 3 frames) between the student's ends estimate
    at step t and the noise-free truth (hand-root relative, IG legacy length) at the 3 post-step states it estimates (t-3, t-2, t-1).
"""
import json
import statistics as st
import sys
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
S = D.parents[1]
sys.path.insert(0, str(S.parent / 'mujoco' / 'tools'))
from mj_env import SENSOR_NAMES, PEN_SENSOR  # noqa: E402

POLS = ['teacher', 'tacdirect_t0', 'tacdirect_t1', 'rlft_t0_150M', 'rlft_t1_150M']
SEEDS = (42, 43, 44)
HAND = np.array([0, 0, 0.5])
T = 400
IG_LEN = {s: json.load(open(S / f'runs/objpose_proprio_tactile_direct_ends_est_pilotrlft_t0_150M_seed{s}_local.json'))['legacy_scalar_length_m']
          for s in SEEDS}
FING = {}
for i, n in enumerate(SENSOR_NAMES):
    if n != PEN_SENSOR:
        k = int(float(n.split('_')[1]))
        FING.setdefault('index' if k < 4 else 'middle' if k < 8 else 'ring' if k < 12 else 'thumb', []).append(i)


def shaft(qxyzw):
    x, y, z, w = qxyzw.T
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def ends(pos, quat, L):
    a = shaft(quat) * (L / 2)
    return np.concatenate([pos - a - HAND, pos + a - HAND], -1)  # [n, 6]: end1 (-z local), end2


def ends_err(ep, L):
    pos = np.concatenate([ep['init_pen_pos'][None], ep['pen_pos']]); quat = np.concatenate([ep['init_pen_quat'][None], ep['pen_quat']])
    tru = ends(pos.astype(float), quat.astype(float), L)  # index k+1 = post-step state k; index 0 = reset state
    out = []
    for t in range(len(ep['ends_pred'])):
        idx = [max(0, t - 3 + j + 1) for j in range(3)]
        tg, pr = tru[idx], ep['ends_pred'][t].reshape(3, 6)
        a = np.abs(pr - tg).mean(-1); b = np.abs(pr - np.concatenate([tg[:, 3:], tg[:, :3]], -1)).mean(-1)
        out.append(100 * np.minimum(a, b).mean())
    return np.array(out)


def per_step(ep, L):
    n = len(ep['pen_pos'])
    cn = ep['cn'] >= 0.05
    nf = sum(cn[:, idx].any(1).astype(int) for idx in FING.values())
    d = {'z': ep['pen_pos'][:, 2], 'tilt': np.abs(shaft(ep['pen_quat'].astype(float))[:, 2]), 'rate': ep['angvel'][:, 2], 'fingers': nf}
    for f, idx in FING.items():
        d['c_' + f] = cn[:, idx].any(1).astype(float)
    if len(ep['ends_pred']):
        d['ends_err'] = ends_err(ep, L)
    return {k: np.asarray(v, float)[:n] for k, v in d.items()}


def win(x, a, b):
    return float(np.mean(x[max(0, a):b])) if b > max(0, a) else np.nan


ig_json = {'tacdirect_t0': 'tacdirect_t0', 'tacdirect_t1': 'tacdirect_t1', 'rlft_t0_150M': 'rlft_t0_150M', 'rlft_t1_150M': 'rlft_t1_150M'}
print('IG legacy scalar length per eval seed:', {s: round(v, 4) for s, v in IG_LEN.items()})
print('== 1. Termination causes (192 episodes; MuJoCo rule) and the IG-length counterfactual')
print('policy         | timeout | center only | endpoint only (low/high) | both | endpoint-only ends NOT fired with IG length | IG eval: timeout / center / legacy endpoint')
for p in POLS:
    c = dict(timeout=0, center=0, endpoint=0, low=0, high=0, both=0, ig_no=0)
    for s in SEEDS:
        for ep in np.load(D / f'{p}_s{s}.npy', allow_pickle=True):
            ca = ep['cause']
            if not ca:
                c['timeout'] += 1; continue
            end = ca['end_low'] or ca['end_high']
            if ca['center'] and end:
                c['both'] += 1
            elif ca['center']:
                c['center'] += 1
            else:
                c['endpoint'] += 1; c['low'] += ca['end_low']; c['high'] += ca['end_high']
                pz, sz = float(ep['pen_pos'][-1, 2]), abs(float(shaft(ep['pen_quat'][-1:].astype(float))[0, 2]))
                h = IG_LEN[s] / 2 * sz
                c['ig_no'] += not (pz - h < 0.56 or pz + h > 0.71)
    ig = ''
    if p in ig_json:
        J = [json.load(open(S / f'runs/objpose_proprio_tactile_direct_ends_est_pilot{ig_json[p]}_seed{s}_local.json')) for s in SEEDS]
        ig = f"{sum(j['actual_timeout_count'] for j in J)} / {sum(j['center_termination_count'] for j in J)} / {sum(j['legacy_endpoint_termination_count'] for j in J)} (of {sum(j['n'] for j in J)})"
    print(f"{p:14s} | {c['timeout']:7d} | {c['center']:11d} | {c['endpoint']:4d} ({c['low']}/{c['high']}) | {c['both']:4d} | {c['ig_no']:3d} of {c['endpoint']} | {ig}")

print('== 2. Before failure vs healthy (means; terminated episodes lasting >= 60 steps; healthy = steps 20-59 of episodes >= 120 steps)')
keys = ['z', 'tilt', 'rate', 'fingers', 'c_index', 'c_middle', 'c_ring', 'c_thumb', 'ends_err']
for p in POLS:
    acc = {k: {w: [] for w in ('healthy', '-2..-1s', '-1..-0.5s', 'last 0.5s')} for k in keys}
    for s in SEEDS:
        for ep in np.load(D / f'{p}_s{s}.npy', allow_pickle=True):
            ps = per_step(ep, IG_LEN[s]); n = len(ep['pen_pos'])
            for k in keys:
                if k not in ps:
                    continue
                if n >= 120:
                    acc[k]['healthy'].append(win(ps[k], 20, 60))
                if ep['cause'] and n >= 60:
                    f = n - 1
                    acc[k]['-2..-1s'].append(win(ps[k], f - 40, f - 20)); acc[k]['-1..-0.5s'].append(win(ps[k], f - 20, f - 10))
                    acc[k]['last 0.5s'].append(win(ps[k], f - 10, f + 1))
    print(f'-- {p}')
    for k in keys:
        if acc[k]['healthy'] or acc[k]['last 0.5s']:
            print(f'   {k:9s} ' + ' | '.join(f'{w} {np.nanmean(v):6.3f} (n={len(v)})' if v else f'{w} -' for w, v in acc[k].items()))

print('== 3. Student ends-estimate error over all steps (cm, ends_l1_cm; IG training reference pose_cm: RLFT log ~2.0 incl. target noise)')
for p in POLS[1:]:
    e = np.concatenate([per_step(ep, IG_LEN[s])['ends_err'] for s in SEEDS for ep in np.load(D / f'{p}_s{s}.npy', allow_pickle=True)])
    print(f'   {p:14s} mean {e.mean():.2f} | median {np.median(e):.2f} | p90 {np.percentile(e, 90):.2f}')
