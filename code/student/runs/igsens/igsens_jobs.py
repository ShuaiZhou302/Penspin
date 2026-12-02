"""IG-side sensitivity diagnostic (PREREG_IGSENS.md): writes the per-row hook JSONs and the job list runs/igsens/jobs.tsv.
Rows: default IG protocol + one change each (A = match the MuJoCo eval's nominal settings, B = teammates' fitted values,
origin/main results/dynalign_20261128.json via A_fitted.json; B8 = teammates' A-aligned IG, same formula as
origin/main code/student/dynalign_overrides.py). usage: python runs/igsens/igsens_jobs.py   (from code/student)"""
import json
from pathlib import Path

D = Path(__file__).resolve().parent
S = D.parents[1]
O = S / 'outputs/AllegroHandHora'
f = json.load(open(D / 'A_fitted.json'))['fitted']
r = 'task.env.randomization.'
FRIC1 = f'{r}randomizeFrictionLower=1.0 {r}randomizeFrictionUpper=1.0'
PD_FIXED = f'{r}randomizePGainLower=3.0 {r}randomizePGainUpper=3.0 {r}randomizeDGainLower=0.1 {r}randomizeDGainUpper=0.1'
NOFORCE = 'task.env.randomForceProbScalar=0'
# dynalign_overrides.py (origin/main), split into its three parts
FRIC_A = f"{r}randomizeFrictionLower={0.8 * f['friction']:.4f} {r}randomizeFrictionUpper={1.2 * f['friction']:.4f}"
P_A = f"{r}randomizePGainLower={2.5 * f['p_mult']:.4f} {r}randomizePGainUpper={3.5 * f['p_mult']:.4f}"
D_A = f"{r}randomizeDGainLower={0.09 * f['d_mult']:.4f} {r}randomizeDGainUpper={0.11 * f['d_mult']:.4f}"
HOOK_KEYS = ('restitution', 'rest_offset', 'joint_friction', 'armature')


def hook(*keys):
    p = D / f"params_{'_'.join(keys)}.json"
    p.write_text(json.dumps({'fitted': {k: f[k] for k in keys}}, indent=1))
    return str(p)


ROWS = {  # row: (EXTRA_OVERRIDES, PENSPIN_DYNALIGN_PARAMS)
    'A1': (FRIC1, ''), 'A2': (PD_FIXED, ''), 'A3': (NOFORCE, ''), 'A4': (' '.join([FRIC1, PD_FIXED, NOFORCE]), ''),
    'B1': (FRIC_A, ''), 'B2': ('', hook('restitution')), 'B3': (P_A, ''), 'B4': (D_A, ''),
    'B5': ('', hook('joint_friction')), 'B6': ('', hook('armature')), 'B7': ('', hook('rest_offset')),
    'B8': (' '.join([FRIC_A, P_A, D_A]), hook(*HOOK_KEYS)),
}
TD = 'proprio_tactile_direct_ends_est'
POL = {  # policy: (input_mode, checkpoint, label of its existing default-IG result)
    'tacdirect_t0': (TD, O / f'objpose_{TD}_tacdirect_t0/stage1_nn/final.pth', 'tacdirect_t0'),
    'tacdirect_t1': (TD, O / f'objpose_{TD}_tacdirect_t1/stage1_nn/final.pth', 'tacdirect_t1'),
    'rlft_t0_150M': (TD, O / f'objpose_{TD}_rlft2_t0/stage1_nn/rlft_150M.pth', 'rlft_t0_150M'),
    'rlft_t1_150M': (TD, O / f'objpose_{TD}_rlft2_t1/stage1_nn/rlft_150M.pth', 'rlft_t1_150M'),
    'rlft_dr_t0_150M': (TD, O / f'objpose_{TD}_rlft_dr_t0/stage1_nn/final.pth', 'rlft_dr_t0_150M'),
    'rlft_dr_t1_150M': (TD, O / f'objpose_{TD}_rlft_dr_t1/stage1_nn/final.pth', 'rlft_dr_t1_150M'),
    'btactile_t0': ('proprio_tactile_ends_est', S.parents[1] / 'models/students/btactile_t0_758850.pth', 'check_btactile_t0'),
}
if __name__ == '__main__':
    jobs = [('stage1', 'igs_0_rlft_t0_150M', *POL['rlft_t0_150M'][:2], '', ''),  # regression: no overrides, must equal existing
            ('stage1', 'igs_B8_btactile_t0', *POL['btactile_t0'][:2], *ROWS['B8']),  # hook check vs teammates' 32.0
            ('stage1', 'igs_A3_rlft_t0_150M', *POL['rlft_t0_150M'][:2], *ROWS['A3'])]  # duplicate-override check
    for row in ROWS:
        for p in POL:
            if p == 'btactile_t0':
                continue
            lab = f'igs_{row}_{p}'
            if lab != 'igs_A3_rlft_t0_150M':
                jobs.append(('stage2', lab, *POL[p][:2], *ROWS[row]))
    for j in jobs:
        assert Path(j[3]).is_file(), j
    # empty fields are written as '-' (bash `read` with IFS=tab merges consecutive tabs); hook-only rows B2/B5/B6/B7 failed in
    # stage2 because of that (hydra parse error, no result) and are re-run as stage2b
    jobs = [(('stage2b' if j[1].split('_')[1] in ('B2', 'B5', 'B6', 'B7') else j[0]), *j[1:4], j[4] or '-', j[5] or '-') for j in jobs]
    (D / 'jobs.tsv').write_text(''.join('\t'.join(map(str, j)) + '\n' for j in jobs))
    print(len(jobs), 'jobs;', sum(j[0] == 'stage1' for j in jobs), 'in stage1')
    for k, v in ROWS.items():
        print(k, '|', v[0] or '-', '|', Path(v[1]).name if v[1] else '-')
