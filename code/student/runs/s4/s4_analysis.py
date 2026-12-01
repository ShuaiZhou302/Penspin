"""S4 analysis exactly as pre-registered in runs/s4/PREREG_S4.md (CPU only; run in the penspin-mj env).
usage: python runs/s4/s4_analysis.py   (from code/student)
Arms with fewer than 3 finished checkpoints are printed as interim (descriptive only, no rule applied)."""
import json, os, statistics as st, sys
import torch
R = str(__import__('pathlib').Path(__file__).resolve().parents[4])  # repo root
S = R + '/code/student'
sys.path.insert(0, S)
from penspin.algo.models.models import ActorCritic
from penspin.algo.models.running_mean_std import RunningMeanStd

O = S + '/outputs/AllegroHandHora/'
TD = 'proprio_tactile_direct_ends_est'
GROUPS = {'tacdirect': (TD, 'tacdirect'), 'S4a emb': (TD + '_emb', 'emb'), 'S4b xmod': (TD + '_xmod', 'xmod')}


def runs(group):
    mode, stem = GROUPS[group]
    out = []
    for t in (0, 1, 2):
        name = f'{stem}_t{t}'
        ig = [f'runs/objpose_{mode}_pilot{name}_seed{s}_local.json' for s in (42, 43, 44)]
        ck = O + f'objpose_{mode}_{name}/stage1_nn/final.pth'
        if os.path.exists(ck) and all(os.path.exists(S + '/' + j) for j in ig):
            out.append((name, mode, ck, ig))
    return out


def rule(label, a, b, higher_better=True):
    d = st.mean(a) - st.mean(b)
    se = (st.variance(a) / len(a) + st.variance(b) / len(b)) ** 0.5
    ok = (d > 2 * se) if higher_better else (-d > 2 * se)
    print(f'  {label}: arm {st.mean(a):.3f} vs tacdirect {st.mean(b):.3f} | d = {d:+.3f}, 2SE = {2 * se:.3f} -> {"PASS" if ok else "no pass"}')
    return ok


os.chdir(S)
R_ = {g: runs(g) for g in GROUPS}
assert len(R_['tacdirect']) == 3, R_['tacdirect']
NET = dict(actor_units=[512, 256, 128], priv_mlp_units=[256, 128, 8], actions_num=16, input_shape=(96,), priv_info=False,
           proprio_adapt=False, priv_info_dim=61, critic_info_dim=0, asymm_actor_critic=False, point_mlp_units=[32, 32, 32],
           use_fine_contact=False, contact_mlp_units=[32, 32, 32], use_point_transformer=False, proprio_mode=True,
           proprio_len=30, student=True, use_point_cloud_info=False)
torch.set_num_threads(12)
st_ = torch.load(O + 'objpose_proprio_tactile_ends_est_pw01_t0/stage1_nn/continuation_state.pt', map_location='cpu', weights_only=False)
D = st_['reservoir']; N = 40000
ids = torch.randperm(len(D['obs']), generator=torch.Generator().manual_seed(5))[:N]
D = {k: v[ids] for k, v in D.items()}; del st_

ig, bc, mj, ho, ep = {}, {}, {}, {}, {}
for g, rs in R_.items():
    for name, mode, ck, igj in rs:
        ig[name] = st.mean(json.load(open(j))['mean_rotation_reward_after_warmup'] for j in igj)
        c = torch.load(ck, map_location='cpu', weights_only=False)
        m = ActorCritic(dict(NET, input_mode=mode)).eval(); m.load_state_dict(c['model'], strict=True)
        rms = RunningMeanStd((96,)).eval(); rms.load_state_dict(c['running_mean_std'], strict=True)
        tot = 0.
        with torch.no_grad():
            for i in range(0, N, 4000):
                s = slice(i, i + 4000)
                mu = m._actor_critic({'obs': rms(D['obs'][s]), 'proprio_hist': D['proprio'][s], 'tactile_hist': D['tactile'][s],
                                      'obj_ends': torch.zeros(len(D['obs'][s]), 3, 6)})[0].clamp(-1, 1)
                tot += float((mu - D['target'][s]).abs().sum())
        bc[name] = tot / N
        js = [f'{S}/runs/zs/{name}_evalFB_s{s}.json' for s in (42, 43, 44)]
        if all(os.path.exists(j) for j in js):
            mj[name] = st.mean(json.load(open(j))['summary']['sdx_rot_reward_mean'] for j in js)
        it = {}
        for l in open(f'{S}/runs/train_{name}.out'):
            if l.startswith('CONTINUATION '):
                d = json.loads(l.split(' ', 1)[1]); it[d['iteration']] = d
        ho[name] = st.mean(it[i]['rollout_l1_sum'] for i in range(311, 331))
        ep[name] = st.mean(it[i]['completed_training_episode_length_steps'] for i in range(311, 331))

print('== Per checkpoint: IG (mean eval seeds 42/43/44) | common-state BC L1 | MuJoCo evalFB | held-out L1 r311-330 | ep len r311-330')
for g, rs in R_.items():
    for name, *_ in rs:
        print(f'  {g:10s} {name:13s} IG {ig[name]:6.2f} | BC {bc[name]:.4f} | MJ {mj.get(name, float("nan")):6.2f} | '
              f'held-out {ho[name]:.3f} | ep {ep[name]:6.1f}')
ctl = [r[0] for r in R_['tacdirect']]
for g in ('S4a emb', 'S4b xmod'):
    arm = [r[0] for r in R_[g]]
    print(f'== {g} vs tacdirect (n = {len(arm)} vs 3)')
    if len(arm) < 2:
        print('  not enough checkpoints'); continue
    if len(arm) < 3:
        print('  INTERIM (n < 3): descriptive only, pre-registered rule NOT applied')
    p1 = rule('IG (primary 1)', [ig[n] for n in arm], [ig[n] for n in ctl])
    p2 = rule('BC (primary 2)', [bc[n] for n in arm], [bc[n] for n in ctl], higher_better=False)
    if all(n in mj for n in arm + ctl):
        rule('MuJoCo (secondary)', [mj[n] for n in arm], [mj[n] for n in ctl])
    else:
        print('  MuJoCo: missing', [n for n in arm + ctl if n not in mj])
    rule('held-out L1 r311-330 (descriptive)', [ho[n] for n in arm], [ho[n] for n in ctl], higher_better=False)
    rule('ep len r311-330 (descriptive)', [ep[n] for n in arm], [ep[n] for n in ctl])
    if len(arm) == 3:
        print(f'  == Pre-registered claim ({g}):', 'improves over tacdirect' if (p1 and p2) else
              ('mixed / inconclusive' if (p1 or p2) else 'no improvement shown'))
print('Note: 2 arms vs the same control, no multiplicity correction (PREREG_S4.md).')
