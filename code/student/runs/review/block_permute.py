"""CPU-only, read-only. Permutation importance of the policy-input blocks on held-out (other run's) reservoir states.
Forward path re-assembled from models.py:268-308,329-332; one block is permuted across the batch, the rest untouched."""
import sys, numpy as np, torch
R = str(__import__('pathlib').Path(__file__).resolve().parents[4])  # repo root
sys.path.insert(0, R + '/code/student')
from penspin.algo.models.models import ActorCritic
from penspin.algo.models.running_mean_std import RunningMeanStd
torch.set_num_threads(12)
NET = dict(actor_units=[512, 256, 128], priv_mlp_units=[256, 128, 8], actions_num=16, input_shape=(96,), priv_info=False,
           proprio_adapt=False, priv_info_dim=61, critic_info_dim=0, asymm_actor_critic=False, point_mlp_units=[32, 32, 32],
           use_fine_contact=False, contact_mlp_units=[32, 32, 32], use_point_transformer=False, proprio_mode=True,
           proprio_len=30, student=True, use_point_cloud_info=False)
O = R + '/code/student/outputs/AllegroHandHora/'
RES = {'raw_t0_local': O + 'objpose_proprio_tactile_ends_est_raw_t0_local/stage1_nn/continuation_state.pt',
       'tacdirect_t0': O + 'objpose_proprio_tactile_direct_ends_est_tacdirect_t0/stage1_nn/continuation_state.pt'}
MODELS = [('raw_t0_local', O + 'objpose_proprio_tactile_ends_est_raw_t0_local/stage1_nn/final.pth', 'proprio_tactile_ends_est', 'tacdirect_t0'),
          ('btactile_t0', R + '/models/students/btactile_t0_758850.pth', 'proprio_tactile_ends_est', 'raw_t0_local'),
          ('pw0_t0', O + 'objpose_proprio_tactile_ends_est_pw0_t0/stage1_nn/final.pth', 'proprio_tactile_ends_est', 'raw_t0_local'),
          ('tacdirect_t0', O + 'objpose_proprio_tactile_direct_ends_est_tacdirect_t0/stage1_nn/final.pth', 'proprio_tactile_direct_ends_est', 'raw_t0_local')]
N = 40000; cache = {}
for mn, mp, mode, rn in MODELS:
    if rn not in cache:
        st = torch.load(RES[rn], map_location='cpu', weights_only=False); D = st['reservoir']
        ids = torch.randperm(len(D['obs']), generator=torch.Generator().manual_seed(2))[:N]
        cache = {rn: {k: v[ids] for k, v in D.items()}}; del st, D
    D = cache[rn]
    ck = torch.load(mp, map_location='cpu', weights_only=False)
    m = ActorCritic(dict(NET, input_mode=mode)).eval(); m.load_state_dict(ck['model'], strict=True)
    rms = RunningMeanStd((96,)).eval(); rms.load_state_dict(ck['running_mean_std'], strict=True)
    if mn == 'raw_t0_local':
        l = m.adapt_tconv.transformer_encoder.layers[0]
        print('encoder layer linear1', tuple(l.linear1.weight.shape), 'params per TemporalTransformer', sum(p.numel() for p in m.adapt_tconv.parameters()),
              '| actor_mlp', sum(p.numel() for p in m.actor_mlp.parameters()), '| total', sum(p.numel() for p in m.parameters()))
    blocks = {}
    with torch.no_grad():
        obs, ph, th, pf, ef, tf = [], [], [], [], [], []
        for i in range(0, N, 4000):
            s = slice(i, i + 4000)
            o = rms(D['obs'][s]); p = m.adapt_tconv(D['proprio'][s]); t = m.tactile_tconv(D['tactile'][s])
            ends = m.ends_head(torch.cat([p, t], -1)).view(-1, 3, 6)
            f = torch.max(torch.cat([m.end_feat_extractor(ends[..., :3]).unsqueeze(-1), m.end_feat_extractor(ends[..., 3:]).unsqueeze(-1)], -1), -1)[0].view(len(o), -1)
            obs.append(o); pf.append(m.all_fuse(p)); ef.append(f)
            if mode == 'proprio_tactile_direct_ends_est': tf.append(m.tac_fuse(t))
        blocks['obs96'] = torch.cat(obs); blocks['proprio40'] = torch.cat(pf); blocks['ends18'] = torch.cat(ef)
        if tf: blocks['tacdirect40'] = torch.cat(tf)
        def bc(b):
            ex = torch.cat([b[k] for k in b if k != 'obs96'], -1)
            mu = m.mu(m.actor_mlp(torch.cat([b['obs96'], torch.tanh(ex)], -1))).clamp(-1, 1)
            return float((mu - D['target']).abs().sum(-1).mean())
        base = bc(blocks); perm = torch.randperm(N, generator=torch.Generator().manual_seed(3))
        out = [f'{mn:13s} on {rn:12s} states: BC L1sum {base:.3f}']
        for k in blocks:
            b = dict(blocks); b[k] = blocks[k][perm]; out.append(f'perm {k}: +{bc(b) - base:.3f}')
        if 'tacdirect40' in blocks:
            b = dict(blocks); b['ends18'] = blocks['ends18'][perm]; b['tacdirect40'] = blocks['tacdirect40'][perm]; out.append(f'perm ends18+tacdirect40: +{bc(b) - base:.3f}')
        b = dict(blocks); b['ends18'] = blocks['ends18'][perm]; b['proprio40'] = blocks['proprio40'][perm]; out.append(f'perm proprio40+ends18: +{bc(b) - base:.3f}')
        sat = float((torch.tanh(torch.cat([blocks[k] for k in blocks if k != "obs96"], -1)).abs() > 0.99).float().mean())
        out.append(f'|tanh|>0.99 frac {sat:.2f}; ends18 feat std {float(blocks["ends18"].std(0).mean()):.3f}')
        print(' | '.join(out), flush=True)
