"""CPU-only, read-only. BC L1 (sum over 16 joints) and noise-corrected pose RMS of several checkpoints on common reservoirs."""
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
O = R + '/code/student/outputs/AllegroHandHora/'; S = R + '/models/students/'
T = 'proprio_tactile_ends_est'
MODELS = [('btactile_t0', S + 'btactile_t0_758850.pth', T), ('btactile_t1', S + 'btactile_t1_772991.pth', T), ('btactile_t2', S + 'btactile_t2_772994.pth', T),
          ('raw_t0_local', O + f'objpose_{T}_raw_t0_local/stage1_nn/final.pth', T), ('pw01_t0', O + f'objpose_{T}_pw01_t0/stage1_nn/final.pth', T),
          ('pw0_t0', O + f'objpose_{T}_pw0_t0/stage1_nn/final.pth', T),
          ('tacdirect_t0', O + 'objpose_proprio_tactile_direct_ends_est_tacdirect_t0/stage1_nn/final.pth', 'proprio_tactile_direct_ends_est')]
RES = [('raw_t0_local', O + f'objpose_{T}_raw_t0_local/stage1_nn/continuation_state.pt'), ('pw0_t0', O + f'objpose_{T}_pw0_t0/stage1_nn/continuation_state.pt'),
       ('tacdirect_t0', O + 'objpose_proprio_tactile_direct_ends_est_tacdirect_t0/stage1_nn/continuation_state.pt')]
N = 40000; tab = {}
for rn, rp in RES:
    st = torch.load(rp, map_location='cpu', weights_only=False); D = st['reservoir']
    ids = torch.randperm(len(D['obs']), generator=torch.Generator().manual_seed(5))[:N]; D = {k: v[ids] for k, v in D.items()}; del st
    for mn, mp, mode in MODELS:
        ck = torch.load(mp, map_location='cpu', weights_only=False)
        m = ActorCritic(dict(NET, input_mode=mode)).eval(); m.load_state_dict(ck['model'], strict=True)
        rms = RunningMeanStd((96,)).eval(); rms.load_state_dict(ck['running_mean_std'], strict=True)
        tot = 0.
        with torch.no_grad():
            for i in range(0, N, 4000):
                s = slice(i, i + 4000)
                mu = m._actor_critic({'obs': rms(D['obs'][s]), 'proprio_hist': D['proprio'][s], 'tactile_hist': D['tactile'][s],
                                      'obj_ends': torch.zeros(len(D['obs'][s]), 3, 6)})[0].clamp(-1, 1)
                tot += float((mu - D['target'][s]).abs().sum())
        tab[(mn, rn)] = tot / N
        print(rn, mn, round(tot / N, 3), flush=True)
print('\nmodel \\ reservoir   ' + '  '.join(f'{r:>13s}' for r, _ in RES) + '   (* = own training reservoir, in-sample)')
for mn, _, _ in MODELS:
    print(f'{mn:18s} ' + '  '.join(f'{tab[(mn, r)]:12.3f}{"*" if mn == r else " "}' for r, _ in RES))
