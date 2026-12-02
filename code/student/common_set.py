"""Common-state set with long (agent.proprio_len, e.g. 60-frame) history, for comparing students with different history lengths.

Entered from dagger_train.run when COMMON_SET_OUT is set (launched through run_train_local.sh, so env/teacher settings are the
training ones). A fixed, already-trained 30-frame student (COMMON_SET_POLICY, mode COMMON_SET_POLICY_MODE) drives the env on the
LAST 30 frames of the history (= exactly what a propHistoryLen=30 env gives); the pretrained teacher labels every state, exactly as
in dagger_train (teacher_in identical). No training. Saves raw obs96, proprio (L,32), tactile (L,32), teacher target (16) for all
num_envs x COMMON_SET_STEPS states.
"""
import json
import os
import time
import torch
from penspin.algo.models.models import ActorCritic
from penspin.algo.models.running_mean_std import RunningMeanStd

NET30 = dict(actor_units=[512, 256, 128], priv_mlp_units=[256, 128, 8], actions_num=16, input_shape=(96,), priv_info=False,
             proprio_adapt=False, priv_info_dim=61, critic_info_dim=0, asymm_actor_critic=False, point_mlp_units=[32, 32, 32],
             use_fine_contact=False, contact_mlp_units=[32, 32, 32], use_point_transformer=False, proprio_mode=True,
             proprio_len=30, student=True, use_point_cloud_info=False)


def collect(agent):
    out = os.environ['COMMON_SET_OUT']
    ck_path, pmode = os.environ['COMMON_SET_POLICY'], os.environ['COMMON_SET_POLICY_MODE']
    steps = int(os.environ.get('COMMON_SET_STEPS', '2048'))
    env, dev, L = agent.env, agent.device, agent.proprio_len
    n = env.num_envs
    assert L >= 30, L
    force = env._tactile_force() is not None  # TF set: stored tactile = force channel; the binary driver policy reads (force > 0)
    ck = torch.load(ck_path, map_location='cpu')
    pol = ActorCritic(dict(NET30, input_mode=pmode)).to(dev).eval()
    pol.load_state_dict(ck['model'], strict=True)
    rms = RunningMeanStd((96,)).to(dev).eval()
    rms.load_state_dict(ck['running_mean_std'], strict=True)
    for module in (agent.demon_model, agent.running_mean_std_demon, agent.priv_mean_std_demon, agent.point_cloud_mean_std_demon):
        module.eval()
    print('COMMON_SET_CONFIG', json.dumps({'out': out, 'policy': ck_path, 'policy_mode': pmode, 'steps': steps, 'num_envs': n,
          'history_len': L, 'normalize_priv': bool(agent.normalize_priv), 'normalize_point_cloud': bool(agent.normalize_point_cloud)}), flush=True)
    data = {k: [] for k in ('obs', 'proprio', 'tactile', 'target')}
    lengths, done_lengths, bc = torch.zeros(n, device=dev), [], 0.
    obs = env.reset()
    started = time.time()
    with torch.no_grad():
        for t in range(steps):
            hist = obs['proprio_hist'][..., -L:, :agent.proprio_dim]
            tac = obs['tactile_hist']
            assert hist.shape[1] == L and tuple(tac.shape) == (n, L, 32), (hist.shape, tac.shape)
            s_in = {'obs': rms(obs['obs']), 'proprio_hist': hist[:, -30:],
                    'tactile_hist': (tac[:, -30:] > 0).float() if force else tac[:, -30:],
                    'obj_ends': torch.zeros(n, 3, 6, device=dev)}
            student, extrin, _ = pol.act_inference(s_in)
            pc = obs['point_cloud_info']
            if agent.normalize_point_cloud:
                pc = agent.point_cloud_mean_std_demon(pc.reshape(-1, 3)).reshape(n, -1, 3)
            priv = agent.priv_mean_std_demon(obs['priv_info']) if agent.normalize_priv else obs['priv_info']
            t_in = {'obs': agent.running_mean_std_demon(obs['obs']), 'priv_info': priv, 'point_cloud_info': pc, 'proprio_hist': hist}
            teacher = agent.demon_model.act_inference(t_in)[0]
            if t == 0:
                t30 = agent.demon_model.act_inference(dict(t_in, proprio_hist=hist[:, -30:]))[0]
                assert torch.equal(teacher, t30), 'teacher label depends on history length'
                print('COMMON_SET_TEACHER_HISTORY_INDEPENDENT', True, flush=True)
            student, teacher = student.clamp(-1, 1), teacher.clamp(-1, 1)
            bc += float((student - teacher).abs().sum(-1).mean())
            data['obs'].append(obs['obs'].cpu()); data['proprio'].append(hist.cpu()); data['tactile'].append(tac.cpu())
            data['target'].append(teacher.cpu())
            obs, _, done, _ = env.step(student, extrin_record=extrin)
            lengths += 1
            ids = done.bool()
            done_lengths.extend(lengths[ids].cpu().tolist())
            lengths[ids] = 0
            if (t + 1) % 256 == 0:
                print('COMMON_SET_PROGRESS', json.dumps({'step': t + 1, 'elapsed_s': time.time() - started,
                      'policy_bc_l1_sum': bc / (t + 1), 'episodes_done': len(done_lengths)}), flush=True)
    data = {k: torch.cat(v) for k, v in data.items()}
    meta = {'policy': ck_path, 'policy_mode': pmode, 'steps': steps, 'num_envs': n, 'history_len': L, 'samples': len(data['obs']),
            'tactile_channel': 'force' if force else 'binary',
            'policy_bc_l1_sum': bc / steps, 'episodes_done': len(done_lengths),
            'mean_done_episode_length': sum(done_lengths) / max(1, len(done_lengths))}
    torch.save({'data': data, 'meta': meta}, out + '.tmp')
    os.replace(out + '.tmp', out)
    print('COMMON_SET_DONE', json.dumps(meta), flush=True)
