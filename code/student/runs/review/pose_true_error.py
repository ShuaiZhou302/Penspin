"""CPU-only, read-only. True (noise-corrected) endpoint error of existing estimators on saved DAgger reservoirs.
Labels = truth + U(-a,a) per coordinate with a = pen_radius = 0.04 m (allegro_hand_hora.py:431-432), independent of the
estimator inputs, so E[(pred-label)^2] = E[(pred-truth)^2] + a^2/3."""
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
models = {'raw_t0_local': (O + 'objpose_proprio_tactile_ends_est_raw_t0_local/stage1_nn/final.pth', 'proprio_tactile_ends_est'),
          'btactile_t0(teammate)': (R + '/models/students/btactile_t0_758850.pth', 'proprio_tactile_ends_est'),
          'pw01_t0': (O + 'objpose_proprio_tactile_ends_est_pw01_t0/stage1_nn/final.pth', 'proprio_tactile_ends_est'),
          'tacdirect_t0': (O + 'objpose_proprio_tactile_direct_ends_est_tacdirect_t0/stage1_nn/final.pth', 'proprio_tactile_direct_ends_est')}
res = {'raw_t0_local': O + 'objpose_proprio_tactile_ends_est_raw_t0_local/stage1_nn/continuation_state.pt',
       'tacdirect_t0': O + 'objpose_proprio_tactile_direct_ends_est_tacdirect_t0/stage1_nn/continuation_state.pt'}
N = 40000
A2 = 4.0 ** 2 / 3  # cm^2
for rn, rp in res.items():
    st = torch.load(rp, map_location='cpu', weights_only=False)
    D = st['reservoir']; g = torch.Generator().manual_seed(0); ids = torch.randperm(len(D['obs']), generator=g)[:N]
    D = {k: v[ids] for k, v in D.items()}; del st
    E = D['ends'] * 100
    med = E.reshape(-1, 6).median(0).values
    sw = lambda x: torch.cat([x[..., 3:], x[..., :3]], -1)
    def stats(pred):  # pred (N,3,6) cm
        a = (pred - E); b = (pred - sw(E))
        use_b = (b.abs().mean(-1) < a.abs().mean(-1))[..., None]
        e = torch.where(use_b, b, a)
        l1 = e.abs().mean(); mse = (e ** 2).mean((0,))  # (3,6)
        true_mse = mse - A2
        return float(l1), true_mse.mean(-1).numpy(), float(use_b.float().mean())
    l1c, tmc, _ = stats(med.expand_as(E))
    print(f'\n== reservoir {rn} (N={N}) | constant(median) predictor: L1 {l1c:.2f} cm, true RMS/coord per frame {np.sqrt(np.maximum(tmc,0)).round(2)} cm')
    for mn, (mp, mode) in models.items():
        ck = torch.load(mp, map_location='cpu', weights_only=False)
        m = ActorCritic(dict(NET, input_mode=mode)).eval(); m.load_state_dict(ck['model'], strict=True)
        rms = RunningMeanStd((96,)).eval(); rms.load_state_dict(ck['running_mean_std'], strict=True)
        P, MU = [], []
        with torch.no_grad():
            for i in range(0, N, 4000):
                s = slice(i, i + 4000)
                mu, _, _, _, aux = m._actor_critic({'obs': rms(D['obs'][s]), 'proprio_hist': D['proprio'][s],
                                                    'tactile_hist': D['tactile'][s], 'obj_ends': torch.zeros(len(D['obs'][s]), 3, 6)})
                P.append(aux.reshape(-1, 3, 6) * 100); MU.append(mu.clamp(-1, 1))
        P = torch.cat(P); MU = torch.cat(MU)
        l1, tm, swf = stats(P)
        bc = float((MU - D['target']).abs().sum(-1).mean())
        print(f'{mn:24s} BC L1sum {bc:.3f} | pose L1 vs noisy label {l1:.3f} cm (floor 2.000) | true RMS/coord frames[t-2,t-1,t] {np.sqrt(np.maximum(tm,0)).round(2)} cm | swap-frac {swf:.2f}', flush=True)
