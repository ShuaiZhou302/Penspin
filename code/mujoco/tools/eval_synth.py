"""Closed-loop evaluation in MuJoCo from grasp-cache initial states (synth_init), teacher or student.

usage: eval_synth.py <out.json> [policy=teacher|student] [ckpt=..] [mode=..] [seeds=42,43,44] [n=64] [workers=12]
Rotation reward and episode termination follow closed_loop_mj.py; the episode cap is 400 steps.
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def run(job):
    import torch
    torch.set_num_threads(1)
    from synth_init import Episode
    from teacher_np import TeacherNP, CONTROL_DT
    teacher = student = None
    if job['policy'] == 'teacher':
        teacher = TeacherNP(str(HERE.parent / 'assets/teacher_705613.npz'))
    else:
        from student_policy import StudentPolicy
        student = StudentPolicy(job['ckpt'], job['mode'])
    out = []
    for i, spec in job['specs']:
        ep = Episode(spec)
        rot = 0.0
        while True:
            if teacher is not None:
                a = teacher.act(ep.obs[None], ep.priv[None], ep.pc[None])[0]
            else:
                a = student.act(ep.obs, ep.ob.proprio_hist, ep.ob.tactile_hist)
            r, fell, trunc, _ = ep.step(a)
            rot += r
            if fell or trunc:
                break
        out.append({'episode': i, 'steps': ep.t if not fell else ep.t - 1, 'rot_reward': rot,
                    'duration_s': (ep.t if not fell else ep.t - 1) * CONTROL_DT})
    return out


def evaluate(policy='teacher', ckpt=None, mode=None, seeds=(42, 43, 44), n=64, workers=12, pool=None):
    from synth_init import eval_specs
    res = {}
    for s in seeds:
        specs = list(enumerate(eval_specs(s, n)))
        jobs = [{'policy': policy, 'ckpt': ckpt, 'mode': mode, 'specs': specs[k::workers]} for k in range(workers)]
        if pool is None:
            with mp.get_context('spawn').Pool(workers) as p:
                eps = [e for r in p.map(run, jobs) for e in r]
        else:
            eps = [e for r in pool.map(run, jobs) for e in r]
        eps.sort(key=lambda e: e['episode'])
        res[s] = {'rot_reward': float(np.mean([e['rot_reward'] for e in eps])),
                  'duration_s': float(np.mean([e['duration_s'] for e in eps])), 'episodes': eps}
    means = [res[s]['rot_reward'] for s in seeds]
    return {'rot_reward_mean': float(np.mean(means)), 'rot_reward_per_seed': means,
            'se': float(np.std(means, ddof=1) / np.sqrt(len(means))) if len(means) > 1 else None,
            'duration_s_mean': float(np.mean([res[s]['duration_s'] for s in seeds])), 'per_seed': res}


if __name__ == '__main__':
    kv = dict(a.split('=', 1) for a in sys.argv[2:])
    t0 = time.time()
    r = evaluate(kv.get('policy', 'teacher'), kv.get('ckpt'), kv.get('mode'),
                 tuple(int(x) for x in kv.get('seeds', '42,43,44').split(',')), int(kv.get('n', 64)), int(kv.get('workers', 12)))
    r['wall_s'] = round(time.time() - t0, 1); r['args'] = kv
    Path(sys.argv[1]).write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != 'per_seed'}))
