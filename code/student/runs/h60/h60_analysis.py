"""H60 analysis exactly as pre-registered in runs/h60/PREREG_H60.md (CPU only; run in the penspin-mj env, from code/student).
usage: python runs/h60/h60_analysis.py [control_only]"""
import json, os, statistics as st, sys
import torch
R = str(__import__('pathlib').Path(__file__).resolve().parents[4])  # repo root
S = R + '/code/student'
sys.path.insert(0, S)
from penspin.algo.models.models import ActorCritic
from penspin.algo.models.running_mean_std import RunningMeanStd

O = S + '/outputs/AllegroHandHora/'
TD = 'proprio_tactile_direct_ends_est'
CTL = ['tacdirect_t0', 'tacdirect_t1', 'tacdirect_t2']
ARM = [] if 'control_only' in sys.argv else ['h60_t0', 'h60_t1', 'h60_t2']
NET = dict(actor_units=[512, 256, 128], priv_mlp_units=[256, 128, 8], actions_num=16, input_shape=(96,), priv_info=False,
           proprio_adapt=False, priv_info_dim=61, critic_info_dim=0, asymm_actor_critic=False, point_mlp_units=[32, 32, 32],
           use_fine_contact=False, contact_mlp_units=[32, 32, 32], use_point_transformer=False, proprio_mode=True,
           student=True, use_point_cloud_info=False, input_mode=TD)


def rule(label, a, b, higher_better=True):
    d = st.mean(a) - st.mean(b)
    se = (st.variance(a) / len(a) + st.variance(b) / len(b)) ** 0.5
    ok = (d > 2 * se) if higher_better else (-d > 2 * se)
    print(f'  {label}: h60 {st.mean(a):.3f} vs tacdirect {st.mean(b):.3f} | d = {d:+.3f}, 2SE = {2 * se:.3f} -> {"PASS" if ok else "no pass"}')
    return ok


os.chdir(S)
torch.set_num_threads(12)
cs = torch.load(S + '/runs/h60/common_set_pw01_t0_h60.pt', map_location='cpu')
print('common set meta:', cs['meta'])
D = cs['data']; N = 40000
ids = torch.randperm(len(D['obs']), generator=torch.Generator().manual_seed(5))[:N]
D = {k: v[ids] for k, v in D.items()}; del cs
assert D['proprio'].shape[1:] == (60, 32) and D['tactile'].shape[1:] == (60, 32), (D['proprio'].shape, D['tactile'].shape)

ig, bc, mj, ho, ep, hl = {}, {}, {}, {}, {}, {}
for name in CTL + ARM:
    igj = [f'runs/objpose_{TD}_pilot{name}_seed{s}_local.json' for s in (42, 43, 44)]
    ig[name] = st.mean(json.load(open(j))['mean_rotation_reward_after_warmup'] for j in igj)
    c = torch.load(O + f'objpose_{TD}_{name}/stage1_nn/final.pth', map_location='cpu', weights_only=False)
    L = c['model']['adapt_tconv.position_encoder.pe'].shape[1] - 1
    hl[name] = L
    m = ActorCritic(dict(NET, proprio_len=L)).eval(); m.load_state_dict(c['model'], strict=True)
    rms = RunningMeanStd((96,)).eval(); rms.load_state_dict(c['running_mean_std'], strict=True)
    tot = 0.
    with torch.no_grad():
        for i in range(0, N, 4000):
            s = slice(i, i + 4000)
            mu = m._actor_critic({'obs': rms(D['obs'][s]), 'proprio_hist': D['proprio'][s][:, -L:], 'tactile_hist': D['tactile'][s][:, -L:],
                                  'obj_ends': torch.zeros(len(D['obs'][s]), 3, 6)})[0].clamp(-1, 1)
            tot += float((mu - D['target'][s]).abs().sum())
    bc[name] = tot / N
    js = [f'{S}/runs/zs/{name}_evalFB_s{s}.json' for s in (42, 43, 44)]
    if all(os.path.exists(j) for j in js):
        mj[name] = st.mean(json.load(open(j))['summary']['sdx_rot_reward_mean'] for j in js)
    it = {}
    for line in open(f'{S}/runs/train_{name}.out'):
        if line.startswith('CONTINUATION '):
            d = json.loads(line.split(' ', 1)[1]); it[d['iteration']] = d
    ho[name] = st.mean(it[i]['rollout_l1_sum'] for i in range(311, 331))
    ep[name] = st.mean(it[i]['completed_training_episode_length_steps'] for i in range(311, 331))

print('== Per checkpoint: history | IG (mean eval seeds 42/43/44) | common-set BC L1 | MuJoCo evalFB | held-out L1 r311-330 | ep len r311-330')
for name in CTL + ARM:
    print(f'  {name:13s} hist {hl[name]} | IG {ig[name]:6.2f} | BC {bc[name]:.4f} | MJ {mj.get(name, float("nan")):6.2f} | '
          f'held-out {ho[name]:.3f} | ep {ep[name]:6.1f}')
if ARM:
    print('== h60 vs tacdirect (n = 3 vs 3)')
    p1 = rule('IG (primary 1)', [ig[n] for n in ARM], [ig[n] for n in CTL])
    p2 = rule('BC (primary 2)', [bc[n] for n in ARM], [bc[n] for n in CTL], higher_better=False)
    if all(n in mj for n in ARM + CTL):
        rule('MuJoCo (secondary)', [mj[n] for n in ARM], [mj[n] for n in CTL])
    else:
        print('  MuJoCo: missing', [n for n in ARM + CTL if n not in mj])
    rule('held-out L1 r311-330 (descriptive)', [ho[n] for n in ARM], [ho[n] for n in CTL], higher_better=False)
    rule('ep len r311-330 (descriptive)', [ep[n] for n in ARM], [ep[n] for n in CTL])
    print('== Pre-registered claim:', '60-frame history improves over tacdirect' if (p1 and p2) else
          ('mixed / inconclusive' if (p1 or p2) else 'no improvement shown'))
