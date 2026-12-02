"""MuJoCo-side sensitivity analysis exactly as pre-registered in runs/sens/PREREG_SENS.md (CPU; from code/student).
usage: python runs/sens/sens_analysis.py"""
import json
import math
import statistics as st
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from sens_run import CFG, POL  # noqa: E402

DT = 0.05


def load(pol, cfg):
    eps, sums = [], []
    for s in (42, 43, 44):
        j = json.load(open(D / 'zs' / f'{pol}__{cfg}_s{s}.json'))
        sm = j['summary']; env, fr = CFG[cfg]
        # the run used the intended configuration
        assert float(sm['options']['friction']) == float(f'{fr:.6g}'), (pol, cfg, sm['options'])
        assert sm['sdx_substeps'] == int(env.get('MJ_SUBSTEPS', '1')), (pol, cfg)
        if 'MJ_DYN' in env:
            for kv in env['MJ_DYN'].split(';'):
                k, v = kv.split('='); assert math.isclose(sm['mj_dyn'][k], float(v)), (pol, cfg, k)
        if 'MJ_OPT' in env:
            k, v = env['MJ_OPT'].split('='); got = sm['mj_opt'][k]
            assert (got == v) if k == 'cone' else math.isclose(got[0], float(v)), (pol, cfg, got)
        if 'MJ_CONTACT' in env:
            k, v = env['MJ_CONTACT'].split('='); assert sm['sdx_contact'][k][:3] == [float(x) for x in v.split(',')][:3], (pol, cfg)
        eps += [(s, e['episode'], e['sdx_rot_reward'], e['sdx_steps']) for e in j['episodes']]
        sums.append(sm['sdx_rot_reward_mean'])
    return eps, sums


R = {}
print('== Regression: default vs existing runs/zs evals (per-seed means)')
for p, (_, lab) in POL.items():
    eps, sums = load(p, 'default')
    old = [json.load(open(D.parent / 'zs' / f'{lab}_evalFB_s{s}.json'))['summary']['sdx_rot_reward_mean'] for s in (42, 43, 44)]
    print(f'  {p}: {"identical" if sums == old else "DIFFERENT " + str((sums, old))}')

print('== Per config: score | Delta vs default, 2SE (192 episode pairs; * = Delta > 2SE, - * = Delta < -2SE) | hold s | rate /s')
for p in POL:
    base, _ = load(p, 'default'); bmap = {(s, e): (r, n) for s, e, r, n in base}
    b_r = st.mean(r for *_, r, _ in base); b_h = st.mean(n for *_, n in base) * DT
    print(f'-- {p}: default {b_r:.1f} | hold {b_h:.2f} s | rate {sum(r for *_, r, _ in base) / (sum(n for *_, n in base) * DT):.2f}')
    for c in CFG:
        if c == 'default':
            continue
        eps, _ = load(p, c)
        d = [r - bmap[(s, e)][0] for s, e, r, _ in eps]
        m, se2 = st.mean(d), 2 * st.stdev(d) / len(d) ** .5
        sc = st.mean(r for *_, r, _ in eps); hold = st.mean(n for *_, n in eps) * DT
        rate = sum(r for *_, r, _ in eps) / (sum(n for *_, n in eps) * DT)
        R[(p, c)] = dict(score=sc, delta=m, se2=se2, rel=m / b_r, hold=hold, rate=rate)
        flag = '*' if m > se2 else ('-*' if m < -se2 else '')
        print(f'   {c:14s} {sc:6.1f} | {m:+6.1f}{flag:2s} {se2:4.1f} | {hold:5.2f} | {rate:5.2f}')

print('== Pre-registered reading')
cand = [c for c in CFG if c != 'default' and all(R[(f'rlft_t{s}_150M', c)]['delta'] > R[(f'rlft_t{s}_150M', c)]['se2'] for s in (0, 1))]
dyn_rows = {'P_toIG', 'P_away', 'D_toIG', 'D_away', 'JF_toIG', 'JF_away', 'ARM_toIG', 'ARM_away', 'FR_toIG', 'FR_away', 'ALL_toIG'}
print('  candidate sources (RLFT t0 AND t1 Delta > 2SE):', cand or 'none')
for c in cand:
    rl = st.mean(R[(f'rlft_t{s}_150M', c)]['rel'] for s in (0, 1)); te = R[('teacher', c)]['rel']
    print(f'    {c}: RLFT rel {rl:+.1%} vs teacher {te:+.1%} ->', 'RLFT-specific' if rl > te else 'not RLFT-specific')
if not cand:
    print('  -> not in these parameters -> observation side next')
elif any(c in dyn_rows for c in cand):
    print('  -> dynamics parameter(s):', [c for c in cand if c in dyn_rows], '-> v2 = DR on it')
else:
    print('  -> contact / solver only -> separate design (discuss first)')
print('== Descriptive: RLFT rotation rate by config (IG 8.68 / 8.64)')
for c in CFG:
    if c != 'default':
        print(f'   {c:14s} ' + ' | '.join(f't{s} {R[(f"rlft_t{s}_150M", c)]["rate"]:.2f}' for s in (0, 1)))
