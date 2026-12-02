"""IG-side sensitivity analysis exactly as pre-registered in runs/igsens/PREREG_IGSENS.md.
usage: python runs/igsens/igsens_analysis.py   (from code/student; CPU, no isaacgym needed)"""
import json
import os
import statistics as st
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
S = D.parents[1]
sys.path.insert(0, str(D))
from igsens_jobs import ROWS, POL  # noqa: E402

os.chdir(S)


def ig(mode, label):
    fs = [f'runs/objpose_{mode}_pilot{label}_seed{e}_local.json' for e in (42, 43, 44)]
    if not all(os.path.exists(f) for f in fs):
        return None
    return [json.load(open(f))['mean_rotation_reward_after_warmup'] for f in fs]


def mj(label):
    return st.mean(json.load(open(f'runs/zs/{label}_evalFB_s{e}.json'))['summary']['sdx_rot_reward_mean'] for e in (42, 43, 44))


print('== Stage-1 checks')
reg_new, reg_old = ig(POL['rlft_t0_150M'][0], 'igs_0_rlft_t0_150M'), ig(POL['rlft_t0_150M'][0], 'rlft_t0_150M')
print(f'  (i) regression rlft_t0_150M no override: {reg_new} vs existing {reg_old} ->', 'IDENTICAL' if reg_new == reg_old else 'DIFFERENT')
bt0, bt8 = ig(POL['btactile_t0'][0], 'check_btactile_t0'), ig(POL['btactile_t0'][0], 'igs_B8_btactile_t0')
if bt8:
    print(f'  (ii) btactile_t0 default {st.mean(bt0):.2f} -> B8 {st.mean(bt8):.2f} (per seed {", ".join(f"{x:.2f}" for x in bt8)}); teammates 43.6 -> 32.0')

res = {}
print('== Per policy and row: IG mean | drop = default - row (2SE over eval seeds 42/43/44); * = drop > 2SE')
for p, (mode, _, dlab) in POL.items():
    if p == 'btactile_t0':
        continue
    base = ig(mode, dlab)
    line = [f'{p:16s} default {st.mean(base):6.1f}']
    for row in ROWS:
        x = ig(mode, f'igs_{row}_{p}')
        if x is None:
            line.append(f'{row} -'); continue
        d = [b - a for a, b in zip(x, base)]
        m, se2 = st.mean(d), 2 * st.stdev(d) / 3 ** .5
        res[(p, row)] = (st.mean(x), m, se2)
        line.append(f'{row} {st.mean(x):5.1f} ({m:+.1f}{"*" if m > se2 else ""}, {se2:.1f})')
    print('  ' + ' | '.join(line))

print('== Gap fraction f = drop / (IG_default - MuJoCo_default), RLFT 150M')
F = {}
for s in (0, 1):
    p = f'rlft_t{s}_150M'
    gap = st.mean(ig(POL[p][0], POL[p][2])) - mj(p)
    F[s] = {row: res[(p, row)][1] / gap for row in ROWS if (p, row) in res}
    print(f'  t{s} (gap {gap:.1f}): ' + ' | '.join(f'{r} {v:+.2f}' for r, v in F[s].items()))

if all(len(F[s]) == len(ROWS) for s in (0, 1)):
    both = lambda r, c: all(c(F[s][r]) for s in (0, 1))
    print('== Pre-registered reading')
    print('  A4 (eval protocol matched):', 'f >= 0.5 both -> gap is mostly the eval protocol; re-baseline' if both('A4', lambda v: v >= 0.5) else 'not >= 0.5 for both')
    if both('B8', lambda v: v >= 0.75):
        single = [r for r in ROWS if r.startswith('B') and r != 'B8' and both(r, lambda v: v >= 0.5)]
        print('  B8 reproduces the gap (f >= 0.75 both);', f'main source: {single} -> v2 = DR on it' if single else
              'no single row >= 0.5 -> interaction -> v2 = RLFT in the A-aligned IG')
    elif both('B8', lambda v: v < 0.25):
        print('  B8 f < 0.25 both -> fitted parameters do not explain the RLFT gap -> no DR v2; observation side')
    else:
        print('  B8 partial (numbers only):', {s: round(F[s]['B8'], 2) for s in (0, 1)})
    print('== DR vs RLFT drop on A2/B3/B4 (descriptive)')
    for row in ('A2', 'B3', 'B4'):
        print(f'  {row}: ' + ' | '.join(f't{s} RLFT {res[(f"rlft_t{s}_150M", row)][1]:+.1f} vs DR {res[(f"rlft_dr_t{s}_150M", row)][1]:+.1f}' for s in (0, 1)))
