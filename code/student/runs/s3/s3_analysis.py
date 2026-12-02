"""S3 analysis exactly as pre-registered in runs/s3/PREREG_S3.md (CPU only; run in the penspin-mj env).
usage: python s3_analysis.py            -> prints IG, common-state BC and (if present) MuJoCo 3-vs-3 tables."""
import json, os, statistics as st, sys
import torch
R = str(__import__('pathlib').Path(__file__).resolve().parents[4])  # repo root
S = R + '/code/student'
sys.path.insert(0, S)
from penspin.algo.models.models import ActorCritic
from penspin.algo.models.running_mean_std import RunningMeanStd

O = S + '/outputs/AllegroHandHora/'
T, TD = 'proprio_tactile_ends_est', 'proprio_tactile_direct_ends_est'
ARMS = {  # name -> (ig json pattern with {s} = eval seed, checkpoint, mode, mujoco summary prefix)
    'raw_t0_local': (f'runs/objpose_{T}_pilotraw_t0_local_seed{{s}}_local.json', O + f'objpose_{T}_raw_t0_local/stage1_nn/final.pth', T),
    'raw_t1_local': (f'runs/objpose_{T}_pilotraw_t1_local_seed{{s}}_local.json', O + f'objpose_{T}_raw_t1_local/stage1_nn/final.pth', T),
    'raw_t2_local': (f'runs/objpose_{T}_pilotraw_t2_local_seed{{s}}_local.json', O + f'objpose_{T}_raw_t2_local/stage1_nn/final.pth', T),
    'tacdirect_t0': (f'runs/objpose_{TD}_pilottacdirect_t0_seed{{s}}_local.json', O + f'objpose_{TD}_tacdirect_t0/stage1_nn/final.pth', TD),
    'tacdirect_t1': (f'runs/objpose_{TD}_pilottacdirect_t1_seed{{s}}_local.json', O + f'objpose_{TD}_tacdirect_t1/stage1_nn/final.pth', TD),
    'tacdirect_t2': (f'runs/objpose_{TD}_pilottacdirect_t2_seed{{s}}_local.json', O + f'objpose_{TD}_tacdirect_t2/stage1_nn/final.pth', TD),
    'btactile_t0': (f'runs/objpose_{T}_pilotcheck_btactile_t0_seed{{s}}_local.json', R + '/models/students/btactile_t0_758850.pth', T),
    'btactile_t1': (f'runs/objpose_{T}_pilotcheck_btactile_t1_seed{{s}}_local.json', R + '/models/students/btactile_t1_772991.pth', T),
    'btactile_t2': (f'runs/objpose_{T}_pilotcheck_btactile_t2_seed{{s}}_local.json', R + '/models/students/btactile_t2_772994.pth', T),
}
TAC = ['tacdirect_t0', 'tacdirect_t1', 'tacdirect_t2']
RAW = ['raw_t0_local', 'raw_t1_local', 'raw_t2_local']
TEAM = ['btactile_t0', 'btactile_t1', 'btactile_t2']


def rule(name, a, b, higher_better=True):
    d = st.mean(a) - st.mean(b)
    se = (st.variance(a) / len(a) + st.variance(b) / len(b)) ** 0.5
    ok = (d > 2 * se) if higher_better else (-d > 2 * se)
    print(f'{name}: tacdirect {st.mean(a):.3f} vs control {st.mean(b):.3f} | d = {d:+.3f}, 2SE = {2 * se:.3f} -> {"PASS" if ok else "no pass"}')
    return ok


os.chdir(S)
print('== Primary 1: IG rotation reward (mean of eval seeds 42/43/44 per training seed)')
ig = {}
for n, (pat, _, _) in ARMS.items():
    v = [json.load(open(pat.format(s=s)))['mean_rotation_reward_after_warmup'] for s in (42, 43, 44)]
    ig[n] = st.mean(v); print(f'  {n:14s} {" / ".join(f"{x:.2f}" for x in v)}  mean {ig[n]:.2f}')
p1 = rule('  IG', [ig[n] for n in TAC], [ig[n] for n in RAW])

print('== Primary 2: common-state BC L1 sum on pw01_t0 reservoir (40,000 samples, randperm seed 5)')
NET = dict(actor_units=[512, 256, 128], priv_mlp_units=[256, 128, 8], actions_num=16, input_shape=(96,), priv_info=False,
           proprio_adapt=False, priv_info_dim=61, critic_info_dim=0, asymm_actor_critic=False, point_mlp_units=[32, 32, 32],
           use_fine_contact=False, contact_mlp_units=[32, 32, 32], use_point_transformer=False, proprio_mode=True,
           proprio_len=30, student=True, use_point_cloud_info=False)
torch.set_num_threads(12)
st_ = torch.load(O + f'objpose_{T}_pw01_t0/stage1_nn/continuation_state.pt', map_location='cpu', weights_only=False)
D = st_['reservoir']; N = 40000
ids = torch.randperm(len(D['obs']), generator=torch.Generator().manual_seed(5))[:N]
D = {k: v[ids] for k, v in D.items()}; del st_
bc = {}
for n, (_, ck, mode) in ARMS.items():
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
    bc[n] = tot / N; print(f'  {n:14s} {bc[n]:.4f}')
p2 = rule('  BC', [bc[n] for n in TAC], [bc[n] for n in RAW], higher_better=False)
print('== Pre-registered claim:', 'tacdirect improves IG distillation' if (p1 and p2) else ('mixed / inconclusive' if (p1 or p2) else 'no improvement shown'))

print('== Secondary: IG with pooled control (local raw + teammate btactile, 6 ckpts)')
rule('  IG pooled', [ig[n] for n in TAC], [ig[n] for n in RAW + TEAM])
rule('  BC pooled', [bc[n] for n in TAC], [bc[n] for n in RAW + TEAM], higher_better=False)
mj = {}
for n in ARMS:
    js = [f'{S}/runs/zs/{n}_evalFB_s{s}.json' for s in (42, 43, 44)]
    if all(os.path.exists(j) for j in js):
        mj[n] = st.mean(json.load(open(j))['summary']['sdx_rot_reward_mean'] for j in js)
if all(n in mj for n in TAC + RAW):
    print('== Secondary: MuJoCo evalFB:783809 (mean of eval seeds 42/43/44)')
    for n in TAC + RAW + TEAM:
        if n in mj: print(f'  {n:14s} {mj[n]:.2f}')
    rule('  MuJoCo', [mj[n] for n in TAC], [mj[n] for n in RAW])
    if all(n in mj for n in TEAM):
        rule('  MuJoCo pooled', [mj[n] for n in TAC], [mj[n] for n in RAW + TEAM])
else:
    print('== MuJoCo: missing', [n for n in TAC + RAW if n not in mj])
