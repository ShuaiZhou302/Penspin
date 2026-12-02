"""Collect the online-RL (ppo_mj.py) runs into one results JSON.

usage: summarize_online_rl.py <out.json> <runs_dir> [run_name ...]
Reads <runs_dir>/<run>/config.json and iters.jsonl (training log, in-training synthetic evals) and the record evals
<runs_dir>/rec/<run>_<ckpt>_s{42,43,44}.json written by eval_records.sh (evalFB:783809), plus the zero-shot start
<runs_dir>/rec/zs_btactile_t0_s{42,43,44}.json. Paired rule per run: diff per eval seed (checkpoint - zero-shot),
d = mean(diff), 2SE = 2 * sd(diff) / sqrt(3).
"""
import json
import sys
from pathlib import Path
import numpy as np

EVAL_SEEDS = (42, 43, 44)
CKPTS = ('iter2_eps128', 'iter8_eps512', 'iter32_eps2048', 'iter128_eps8192', 'eval_it30', 'eval_it60', 'eval_it130', 'eval_it380',
         'eval_it400')


def record_eval(prefix):
    files = [Path(f'{prefix}_s{s}.json') for s in EVAL_SEEDS]
    if not all(f.exists() for f in files):
        return None
    eps = [json.loads(f.read_text())['episodes'] for f in files]
    steps = np.array([e['sdx_steps'] for ep in eps for e in ep])
    per_seed = [float(np.mean([e['sdx_rot_reward'] for e in ep])) for ep in eps]
    return {'rot_reward_per_eval_seed': [round(x, 3) for x in per_seed], 'mean': round(float(np.mean(per_seed)), 3),
            'se_over_eval_seeds': round(float(np.std(per_seed, ddof=1) / np.sqrt(3)), 3),
            'frac_ge_2pi': round(float(np.mean([e['sdx_rot_rad'] >= 2 * np.pi for ep in eps for e in ep])), 3),
            'steps_mean': round(float(steps.mean()), 1), 'steps_median': float(np.median(steps)),
            'steps_p90': float(np.percentile(steps, 90)), 'steps_max': int(steps.max()),
            'hold_s_mean': round(float(steps.mean()) * 0.05, 2), 'frac_full_400': round(float(np.mean(steps >= 400)), 3)}


def paired(a, base):
    d = np.array(a['rot_reward_per_eval_seed']) - np.array(base['rot_reward_per_eval_seed'])
    return {'d': round(float(d.mean()), 2), 'two_se': round(float(2 * d.std(ddof=1) / np.sqrt(3)), 2)}


def main(out, runs_dir, *runs):
    runs_dir = Path(runs_dir)
    zs = record_eval(runs_dir / 'rec/zs_btactile_t0')
    res = {'zero_shot_btactile_t0_evalFB': zs, 'runs': {}}
    for name in runs:
        cfg = json.loads((runs_dir / name / 'config.json').read_text())
        cfg['init_ckpt'] = '<repo>/models/students/' + Path(cfg['init_ckpt']).name
        log = [json.loads(line) for line in (runs_dir / name / 'iters.jsonl').read_text().splitlines()]
        it = [x for x in log if 'iter' in x]
        ev = [x for x in log if 'eval_iter' in x]
        r = {'config': cfg, 'iters_done': it[-1]['iter'], 'episodes_done': it[-1]['episodes'],
             'env_steps_done': it[-1]['env_steps'], 'wall_s': round(it[-1]['elapsed_s'], 1),
             'synthetic_eval_curve': {x['eval_iter']: round(x['rot_reward_mean'], 2) for x in ev},
             'train_rot_reward_last10': round(float(np.mean([x['train_rot_reward'] for x in it[-10:]])), 2),
             'kl_mean_last50': round(float(np.mean([x['kl'] for x in it[-50:] if x['kl'] is not None])), 4),
             'std_last': round(it[-1]['std'], 4), 'record_evals_evalFB': {}}
        for ck in CKPTS:
            e = record_eval(runs_dir / f'rec/{name}_{ck}')
            if e is not None:
                e['vs_zero_shot'] = paired(e, zs)
                r['record_evals_evalFB'][ck] = e
        res['runs'][name] = r
    Path(out).write_text(json.dumps(res, indent=1))
    print(out, len(res['runs']), 'runs')


if __name__ == '__main__':
    main(*sys.argv[1:])
