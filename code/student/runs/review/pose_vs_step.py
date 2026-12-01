"""CPU-only, read-only. Held-out (cross-reservoir) true pose error and BC error vs episode step index and vs each other."""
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
pairs = [('raw_t0_local', O + 'objpose_proprio_tactile_ends_est_raw_t0_local/stage1_nn/final.pth', 'proprio_tactile_ends_est',
          'tacdirect_t0', O + 'objpose_proprio_tactile_direct_ends_est_tacdirect_t0/stage1_nn/continuation_state.pt'),
         ('tacdirect_t0', O + 'objpose_proprio_tactile_direct_ends_est_tacdirect_t0/stage1_nn/final.pth', 'proprio_tactile_direct_ends_est',
          'raw_t0_local', O + 'objpose_proprio_tactile_ends_est_raw_t0_local/stage1_nn/continuation_state.pt')]
N = 80000; A2 = 16 / 3
sw = lambda x: torch.cat([x[..., 3:], x[..., :3]], -1)
for mn, mp, mode, rn, rp in pairs:
    st = torch.load(rp, map_location='cpu', weights_only=False)
    D = st['reservoir']; ids = torch.randperm(len(D['obs']), generator=torch.Generator().manual_seed(1))[:N]
    D = {k: v[ids] for k, v in D.items()}; del st
    ck = torch.load(mp, map_location='cpu', weights_only=False)
    m = ActorCritic(dict(NET, input_mode=mode)).eval(); m.load_state_dict(ck['model'], strict=True)
    rms = RunningMeanStd((96,)).eval(); rms.load_state_dict(ck['running_mean_std'], strict=True)
    P, MU = [], []
    with torch.no_grad():
        for i in range(0, N, 4000):
            s = slice(i, i + 4000)
            mu, _, _, _, aux = m._actor_critic({'obs': rms(D['obs'][s]), 'proprio_hist': D['proprio'][s], 'tactile_hist': D['tactile'][s],
                                                'obj_ends': torch.zeros(len(D['obs'][s]), 3, 6)})
            P.append(aux.reshape(-1, 3, 6) * 100); MU.append(mu.clamp(-1, 1))
    P = torch.cat(P); MU = torch.cat(MU); E = D['ends'] * 100
    a = P - E; b = P - sw(E); e = torch.where((b.abs().mean(-1) < a.abs().mean(-1))[..., None], b, a)[:, 2]  # current frame (N,6)
    se = (e ** 2).mean(-1)  # per-sample noisy MSE over 6 coords
    bc = (MU - D['target']).abs().sum(-1)
    # episode step index: frames padded with the init pose are identical rows (q==target==init) at reset (allegro_hand_hora.py:455-456)
    H = D['proprio']; same = (H[:, 1:] == H[:, :1]).all(-1)  # (N,29) frame j+1 identical to frame 0
    lead = torch.cumprod(same.int(), 1).sum(1) + 1  # number of leading identical frames (>=1)
    padded = (H[:, 0, :16] == H[:, 0, 16:]).all(-1) & (lead >= 2)
    step = torch.where(padded, 30 - lead, torch.full_like(lead, 99))
    print(f'\n== model {mn} on reservoir {rn} (held-out states), N={N}; overall BC {bc.mean():.3f}, true pose RMS/coord (frame t) {np.sqrt(max(float(se.mean()) - A2, 0)):.2f} cm')
    print('step-bin | frac | BC L1sum | true pose RMS/coord cm | tactile on-rate (last frame)')
    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (99, 100)]:
        k = (step >= lo) & (step < hi)
        if k.sum() < 200: continue
        print(f'  [{lo:2d},{hi:3d}) | {float(k.float().mean()):.3f} | {float(bc[k].mean()):.3f} | {np.sqrt(max(float(se[k].mean()) - A2, 0)):.2f} | {float(D["tactile"][k][:, -1].mean()):.3f}')
    print('BC-error quintile (steps>=30 only) | BC L1sum | true pose RMS/coord cm | #contacts on (last frame) | teacher |a| mean')
    k30 = step == 99; q = torch.quantile(bc[k30], torch.tensor([0, .2, .4, .6, .8, 1.0]))
    for i in range(5):
        k = k30 & (bc >= q[i]) & (bc <= q[i + 1])
        print(f'  Q{i+1} | {float(bc[k].mean()):.3f} | {np.sqrt(max(float(se[k].mean()) - A2, 0)):.2f} | {float(D["tactile"][k][:, -1].sum(-1).mean()):.2f} | {float(D["target"][k].abs().mean()):.3f}')
    # per-joint BC error and fraction of saturated teacher targets
    print('per-joint BC L1:', (MU - D['target']).abs().mean(0).numpy().round(3))
    print('teacher target |a|==1 fraction per joint:', (D['target'].abs() >= 0.999).float().mean(0).numpy().round(2), ' student |mu|==1:', float((MU.abs() >= 0.999).float().mean()))
