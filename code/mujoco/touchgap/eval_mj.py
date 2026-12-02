"""Closed-loop evaluation in MuJoCo on synthetic initial states (gen_init.py), teacher or student, same episode rules
and per-episode RNG as dagger_mj.py / mj_vec.py. One JSON per init file plus a combined summary.

usage: eval_mj.py <out.json> policy=teacher|<student.pth> [mode=proprio_tactile_ends_est] [inits=data/init_s42.npz,...]
       [workers=16] [k=4]
Metrics per episode: rot_reward (IG rotation reward, sum clip(w_z, -0.5, 0.5)), steps (duration = steps x 0.05 s),
rot_rad (net rotation), success >= 2pi, half >= pi.
"""
import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'tools'))  # mj_env, teacher_np, student_policy
from mj_vec import VecMJ  # noqa: E402
from dagger_mj import TEACHER, student_inputs  # noqa: E402


def run(init, policy, mode, workers, k, seed):
    n_eps = len(np.load(init)['obj_scale'])
    vec = VecMJ(init, workers, k, 'eval', seed, TEACHER, episodes=list(range(n_eps)))
    student = None
    if policy != 'teacher':
        from student_policy import NET
        from penspin.algo.models.models import ActorCritic
        from penspin.algo.models.running_mean_std import RunningMeanStd
        ck = torch.load(policy, map_location='cpu')
        mode = ck.get('mode', mode)
        student = ActorCritic(dict(NET, input_mode=mode)).eval()
        student.load_state_dict(ck['model'], strict=True)
        rms = RunningMeanStd((96,)).eval(); rms.load_state_dict(ck['running_mean_std'], strict=True)
    eps = []; x = vec.last
    while x['active'].any() or len(eps) < n_eps:
        if student is None:
            a = x['teacher']
        else:
            with torch.no_grad():
                xt = {kk: torch.as_tensor(x[kk]) for kk in ('obs', 'proprio', 'tactile', 'ends')}
                a = student.act_inference(student_inputs(rms, xt, mode))[0].clamp(-1, 1).numpy()
        x = vec.step(a); eps += x['finished']
        if len(eps) >= n_eps:
            break
    vec.close()
    eps.sort(key=lambda e: e['episode'])
    return eps


def summarize(eps):
    r = np.array([e['rot_reward'] for e in eps]); s = np.array([e['steps'] for e in eps]); rad = np.array([e['rot_rad'] for e in eps])
    return {'episodes': len(eps), 'rot_reward': float(r.mean()), 'duration_s': float(s.mean() * 0.05),
            'success_2pi': float((rad >= 2 * np.pi).mean()), 'half_pi': float((rad >= np.pi).mean()),
            'full_400': float((s >= 400).mean()), 'contact_on_rate': float(np.mean([e['contact_on_rate'] for e in eps]))}


def main(out, policy, mode='proprio_tactile_ends_est', inits='data/init_s42.npz,data/init_s43.npz,data/init_s44.npz', workers=16, k=4):
    torch.set_num_threads(4)
    per = {}
    for init in inits.split(','):
        seed = int(''.join(c for c in Path(init).stem.split('_s')[-1] if c.isdigit()))
        eps = run(init, policy, mode, int(workers), int(k), seed)
        per[init] = {'summary': summarize(eps), 'episodes': eps}
        print(init, json.dumps(per[init]['summary']), flush=True)
    keys = ['rot_reward', 'duration_s', 'success_2pi', 'half_pi', 'full_400', 'contact_on_rate']
    total = {kk: {'mean': float(np.mean([p['summary'][kk] for p in per.values()])),
                  'sd_over_seeds': float(np.std([p['summary'][kk] for p in per.values()], ddof=1)) if len(per) > 1 else None} for kk in keys}
    Path(out).write_text(json.dumps({'policy': policy, 'mode': mode, 'total': total, 'per_init': per}, indent=1))
    print('EVAL_SUMMARY', json.dumps(total), flush=True)


if __name__ == '__main__':
    kv = dict(a.split('=', 1) for a in sys.argv[2:])
    main(sys.argv[1], **kv)
