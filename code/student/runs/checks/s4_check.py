"""usage: s4_check.py <code_root> <mode> <out.pt> [compare.pt]  -- CPU; build as student_policy.py (seed 0), fixed inputs.
Saves state_dict + outputs; with compare.pt asserts bit-identical. For S4 modes also prints params/ffn/gradient/dependency checks."""
import sys, torch
root, mode, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root)
from penspin.algo.models.models import ActorCritic
NET = dict(actor_units=[512, 256, 128], priv_mlp_units=[256, 128, 8], actions_num=16, input_shape=(96,), priv_info=False,
           proprio_adapt=False, priv_info_dim=61, critic_info_dim=0, asymm_actor_critic=False, point_mlp_units=[32, 32, 32],
           use_fine_contact=False, contact_mlp_units=[32, 32, 32], use_point_transformer=False, proprio_mode=True,
           proprio_len=30, student=True, use_point_cloud_info=False)
torch.manual_seed(0)
m = ActorCritic(dict(NET, input_mode=mode)).eval()
g = torch.Generator().manual_seed(1); B = 64
inp = {'obs': torch.randn(B, 96, generator=g), 'proprio_hist': torch.randn(B, 30, 32, generator=g),
       'tactile_hist': (torch.rand(B, 30, 32, generator=g) < 0.08).float(), 'obj_ends': torch.randn(B, 3, 6, generator=g)}
with torch.no_grad():
    mu, ext, aux = m.act_inference(inp)
sd = {k: v.clone() for k, v in m.state_dict().items()}
nparam = sum(p.numel() for p in m.parameters())
print(mode, 'params', nparam, 'actor_in', m.actor_mlp.mlp[0].in_features)
torch.save({'sd': sd, 'mu': mu, 'ext': ext, 'aux': aux}, out)
if len(sys.argv) > 4:
    ref = torch.load(sys.argv[4])
    assert list(ref['sd']) == list(sd), 'keys differ'
    for k in sd: assert ref['sd'][k].shape == sd[k].shape and torch.equal(ref['sd'][k], sd[k]), k
    for k, v in (('mu', mu), ('ext', ext), ('aux', aux)):
        assert (ref[k] is None and v is None) or torch.equal(ref[k], v), k
    print('  BIT_IDENTICAL old vs new code')
if mode.endswith(('_emb', '_xmod')):
    for name in ('adapt_tconv', 'tactile_tconv'):
        t = getattr(m, name); print(f'  {name}.pre_ffn={t.pre_ffn} ffn={t.ffn[0]}')
    with torch.no_grad():
        p0 = m.adapt_tconv(torch.cat([inp['proprio_hist'], inp['tactile_hist']], -1) if mode.endswith('_xmod') else inp['proprio_hist'])
        t2 = dict(inp); t2['tactile_hist'] = 1 - inp['tactile_hist']
        p1 = m.adapt_tconv(torch.cat([t2['proprio_hist'], t2['tactile_hist']], -1) if mode.endswith('_xmod') else t2['proprio_hist'])
        e2 = dict(inp); e2['obj_ends'] = inp['obj_ends'] + 1.0
        mu_e = m.act_inference(e2)[0]
    print('  proprio encoder output change when tactile flipped:', float((p0 - p1).abs().max()), '(emb should be 0, xmod > 0)')
    print('  obj_ends dependency:', float((mu_e - mu).abs().max()), '(should be 0)')
    m.train(); m.zero_grad()
    mu_t, _, _, _, aux_t = m._actor_critic(inp)
    (mu_t.abs().sum() + 0 * aux_t.sum()).backward()
    for n in ('adapt_tconv.ffn.0.weight', 'tactile_tconv.ffn.0.weight', 'tac_fuse.weight', 'all_fuse.weight'):
        print(f'  BC grad |{n}| =', float(dict(m.named_parameters())[n].grad.abs().sum()))
