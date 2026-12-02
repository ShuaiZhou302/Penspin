import sys, torch
sys.path.insert(0, sys.argv[1])
from penspin.algo.models.models import ActorCritic
NET = dict(actor_units=[512, 256, 128], priv_mlp_units=[256, 128, 8], actions_num=16, input_shape=(96,), priv_info=False,
           proprio_adapt=False, priv_info_dim=61, critic_info_dim=0, asymm_actor_critic=False, point_mlp_units=[32, 32, 32],
           use_fine_contact=False, contact_mlp_units=[32, 32, 32], use_point_transformer=False, proprio_mode=True,
           student=True, use_point_cloud_info=False, input_mode='proprio_tactile_direct_ends_est')
torch.manual_seed(0); m30 = ActorCritic(dict(NET, proprio_len=30)).eval()
torch.manual_seed(0); m60 = ActorCritic(dict(NET, proprio_len=60)).eval()
np_ = lambda m: sum(p.numel() for p in m.parameters())
print('params h30', np_(m30), 'h60', np_(m60))
for k in ('adapt_tconv.position_encoder.pe', 'tactile_tconv.position_encoder.pe'):
    a, b = m30.state_dict()[k], m60.state_dict()[k]
    print(k, tuple(a.shape), tuple(b.shape), 'first 31 rows identical:', torch.equal(a[0], b[0, :31]))
diff = [k for k in m30.state_dict() if 'position_encoder' not in k and not torch.equal(m30.state_dict()[k], m60.state_dict()[k])]
print('non-PE tensors differing at same init seed:', diff)
g = torch.Generator().manual_seed(1); B = 64
inp = {'obs': torch.randn(B, 96, generator=g), 'proprio_hist': torch.randn(B, 60, 32, generator=g),
       'tactile_hist': (torch.rand(B, 60, 32, generator=g) < 0.08).float(), 'obj_ends': torch.randn(B, 3, 6, generator=g)}
with torch.no_grad():
    mu = m60.act_inference(inp)[0]
    e2 = dict(inp); e2['obj_ends'] = inp['obj_ends'] + 1; print('obj_ends dependency', float((m60.act_inference(e2)[0] - mu).abs().max()))
    e3 = dict(inp); e3['proprio_hist'] = inp['proprio_hist'].clone(); e3['proprio_hist'][:, :30] += 1.0
    print('output change when ONLY frames 1-30 (oldest half) change:', float((m60.act_inference(e3)[0] - mu).abs().max()), '(> 0 = old frames are used)')
    try:
        m30.act_inference(inp); print('h30 model accepted 60 frames ?!')
    except Exception as ex: print('h30 model rejects 60 frames:', type(ex).__name__)
