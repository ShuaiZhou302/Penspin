"""MuJoCo-side sensitivity diagnostic (PREREG_SENS.md): move MuJoCo toward Isaac Gym one parameter at a time and re-run the
zero-shot eval (same command line as code/mujoco/run_zero_shot_local.sh: record evalFB:783809, eval seeds 42/43/44 x 64,
inertia=mesh noise_t=0.01 noise_e=0.02 penlen=ig, 1 substep, OMP_NUM_THREADS=1, CPU only).
toward-IG values = reciprocal of the teammates' IG->MuJoCo fit (origin/main results/dynalign_20261128.json, first order);
contact / solver rows have no known IG value and are scanned both ways.
usage (from code/student, penspin-mj env): python runs/sens/sens_run.py [n_workers=24] [dry]"""
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

D = Path(__file__).resolve().parent
S = D.parents[1]
MJ = S.parent / 'mujoco'
OUT = D / 'zs'
f = json.load(open(S / 'runs/igsens/A_fitted.json'))['fitted']
P0, D0, JF0, ARM0 = 3.0, 0.1, 0.01, 0.001  # mj_env.py:27-28


def dyn(**k):
    return {'MJ_DYN': ';'.join(f'{a}={b:.6g}' for a, b in k.items())}


TO_IG = dict(p_gain=P0 / f['p_mult'], d_gain=D0 / f['d_mult'], joint_friction=JF0 * JF0 / f['joint_friction'],
             armature=ARM0 * ARM0 / f['armature'])
FR_TO_IG, FR_AWAY = 1.0 / f['friction'], f['friction']
CFG = {  # name: (env vars, friction)
    'default': ({}, 1.0),
    'P_toIG': (dyn(p_gain=TO_IG['p_gain']), 1.0), 'P_away': (dyn(p_gain=P0 * f['p_mult']), 1.0),
    'D_toIG': (dyn(d_gain=TO_IG['d_gain']), 1.0), 'D_away': (dyn(d_gain=D0 * f['d_mult']), 1.0),
    'JF_toIG': (dyn(joint_friction=TO_IG['joint_friction']), 1.0), 'JF_away': (dyn(joint_friction=f['joint_friction']), 1.0),
    'ARM_toIG': (dyn(armature=TO_IG['armature']), 1.0), 'ARM_away': (dyn(armature=f['armature']), 1.0),
    'FR_toIG': ({}, FR_TO_IG), 'FR_away': ({}, FR_AWAY),
    'ALL_toIG': (dyn(**TO_IG), FR_TO_IG),
    'SOLREF_0.01': ({'MJ_CONTACT': 'solref=0.01,1'}, 1.0), 'SOLREF_0.04': ({'MJ_CONTACT': 'solref=0.04,1'}, 1.0),
    'SOLIMP_hard': ({'MJ_CONTACT': 'solimp=0.95,0.99,0.001'}, 1.0), 'SOLIMP_soft': ({'MJ_CONTACT': 'solimp=0.8,0.9,0.001'}, 1.0),
    'CONE_elliptic': ({'MJ_OPT': 'cone=elliptic'}, 1.0), 'CONDIM_4': ({'MJ_OPT': 'condim=4'}, 1.0),
    'NOSLIP_10': ({'MJ_OPT': 'noslip=10'}, 1.0),
    'SUBSTEPS_2': ({'MJ_SUBSTEPS': '2'}, 1.0), 'SUBSTEPS_4': ({'MJ_SUBSTEPS': '4'}, 1.0),
}
TD = 'proprio_tactile_direct_ends_est'
O = S / 'outputs/AllegroHandHora'
POL = {  # policy: (extra args, label of its existing default MuJoCo eval in runs/zs)
    'teacher': ([], 'teacher'),
    'tacdirect_t0': ([f'policy=student', f'mode={TD}', f'ckpt={O}/objpose_{TD}_tacdirect_t0/stage1_nn/final.pth'], 'tacdirect_t0'),
    'tacdirect_t1': ([f'policy=student', f'mode={TD}', f'ckpt={O}/objpose_{TD}_tacdirect_t1/stage1_nn/final.pth'], 'tacdirect_t1'),
    'rlft_t0_150M': ([f'policy=student', f'mode={TD}', f'ckpt={O}/objpose_{TD}_rlft2_t0/stage1_nn/rlft_150M.pth'], 'rlft_t0_150M'),
    'rlft_t1_150M': ([f'policy=student', f'mode={TD}', f'ckpt={O}/objpose_{TD}_rlft2_t1/stage1_nn/rlft_150M.pth'], 'rlft_t1_150M'),
}


def job(a):
    pol, cfg, seed = a
    env_vars, fr = CFG[cfg]
    out = OUT / f'{pol}__{cfg}_s{seed}'
    if (out.parent / (out.name + '.json')).exists():
        return a, 0
    env = {k: v for k, v in os.environ.items() if k not in ('MJ_CONTACT', 'MJ_LIMIT', 'MJ_OPT', 'MJ_DYN', 'MJ_SUBSTEPS')}
    env.update({'MJ_SUBSTEPS': '1', 'OMP_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': ''})
    env.update(env_vars)
    cmd = [sys.executable, 'tools/closed_loop_mj.py', f'isaac/runs/record_evalFB_seed{seed}_783809.npz', 'assets/teacher_705613.npz',
           str(out), 'all', 'inertia=mesh', f'friction={fr:.6g}', 'noise_t=0.01', 'noise_e=0.02', f'seed={seed}', 'penlen=ig', *POL[pol][0]]
    with open(str(out) + '.log', 'w') as lo, open(str(out) + '.err', 'w') as le:
        rc = subprocess.call(cmd, cwd=MJ, env=env, stdout=lo, stderr=le)
    return a, rc


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 24
    jobs = [(p, c, s) for c in CFG for p in POL for s in (42, 43, 44)]
    jobs.sort(key=lambda j: -int(CFG[j[1]][0].get('MJ_SUBSTEPS', '1')))  # long substep jobs first
    if 'dry' in sys.argv:
        for c, (e, fr) in CFG.items():
            print(f'{c:14s} friction={fr:.6g} {e}')
        print(len(jobs), 'jobs'); sys.exit(0)
    with Pool(n) as pool:
        for (p, c, s), rc in pool.imap_unordered(job, jobs):
            print(f'{p} {c} s{s} rc={rc}', flush=True)
    print('SENS_DONE', flush=True)
