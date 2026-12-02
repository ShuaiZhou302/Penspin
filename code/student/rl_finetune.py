"""RLFT: PPO fine-tuning of a DAgger student (proprio_tactile_direct_ends_est) in Isaac Gym.

Entered from dagger_train.run when RLFT_INIT is set (launched through run_train_local.sh with NUM_ENVS / HORIZON overrides).
Actor  = the student ActorCritic loaded from RLFT_INIT (all parameters trainable; observation normalizer frozen; logstd initialised to
         the teacher's per-joint logstd; dropout off in rollouts AND updates so PPO ratios are exact).
Critic = new MLP [512,256,128]->1 on cat(student-normalized obs96, teacher-normalized priv61, normalized critic_info100), value
         normalization as rl_games/ppo.py. Not part of the saved actor checkpoint (saved separately as *_critic.pth).
Loss   = PPO clip 0.2 + beta_t * L1(clamp(mu), teacher action) on the rollout states + pose aux loss (weight 1, as in DAgger)
         critic: 0.5 * 4 * clipped value loss (separate optimizer). beta_t: 1.0 until 10M steps, linear to 0.1 at 50M, then 0.1.
Reward = env reward x 0.01, timeout bootstrap gamma * V (ppo.py convention); gamma 0.99, GAE lambda 0.95.
LR     = RLFT_LR (1e-5) adapted by KL (threshold 0.008, /1.5 or x1.5, capped at RLFT_LR_MAX 1e-4), first RLFT_CRITIC_WARMUP
         iterations critic only. (Smoke test: lr 3e-4 gave KL 4.5 on the first actor iteration; teacher logstd ~ -2.77.)
Checkpoints: every 25M steps rlft_<M>M.pth and final.pth, same format as DAgger checkpoints (IG eval / MuJoCo unchanged).
Continuation (all off by default): RLFT_STEP_OFFSET (steps already done; beta schedule and checkpoint tags use the absolute count),
RLFT_KEEP_LOGSTD=1 (keep the checkpoint's logstd instead of the teacher's), RLFT_RESUME_CRITIC=<*_critic.pth> (critic + normalizers).
Adam moments are not saved, so a continuation starts a fresh optimizer.
Attribution control: RLFT_PPO_COEF (default 1) scales the PPO actor loss; 0 = same pipeline (4096 envs, Gaussian sampling noise,
beta schedule, pose loss, critic) with only the on-policy BC + pose terms (logstd then receives no gradient). With PPO off the KL rule
drives lr to its 1e-6 floor (BC-only gradients are consistent), so the control also sets RLFT_FIXED_LR=1 (lr fixed at RLFT_LR = 1e-5,
the typical lr of the RLFT runs).
"""
import json
import os
import time
from pathlib import Path
import torch
from penspin.algo.models.models import MLP
from penspin.algo.models.running_mean_std import RunningMeanStd

MODE = 'proprio_tactile_direct_ends_est'


def ends_l1_cm(pred, target):  # identical to dagger_train.ends_l1_cm
    pred, target = pred.reshape(-1, 3, 6), target.reshape(-1, 3, 6)
    a = (pred - target).abs().mean(-1)
    b = (pred - torch.cat([target[..., 3:], target[..., :3]], -1)).abs().mean(-1)
    return 100 * torch.minimum(a, b).mean()


def beta_at(steps):
    if steps <= 10e6:
        return 1.0
    if steps >= 50e6:
        return 0.1
    return 1.0 + (0.1 - 1.0) * (steps - 10e6) / 40e6


def run(agent):
    env, dev = agent.env, agent.device
    assert agent.input_mode == MODE and agent.proprio_len == 30, (agent.input_mode, agent.proprio_len)
    n = env.num_envs
    H = int(os.environ.get('RLFT_HORIZON', '16'))
    total = int(float(os.environ.get('RLFT_STEPS', '1e8')))
    mb = int(os.environ.get('RLFT_MINIBATCH', '4096'))
    epochs = int(os.environ.get('RLFT_EPOCHS', '5'))
    lr = float(os.environ.get('RLFT_LR', '1e-5'))
    lr_max = float(os.environ.get('RLFT_LR_MAX', '1e-4'))
    warm = int(os.environ.get('RLFT_CRITIC_WARMUP', '20'))
    save_every = int(float(os.environ.get('RLFT_SAVE_EVERY', '25e6')))
    offset = int(float(os.environ.get('RLFT_STEP_OFFSET', '0')))
    keep_logstd = os.environ.get('RLFT_KEEP_LOGSTD') == '1'
    resume_critic = os.environ.get('RLFT_RESUME_CRITIC')
    ppo_coef = float(os.environ.get('RLFT_PPO_COEF', '1'))
    adapt_lr = os.environ.get('RLFT_FIXED_LR') != '1'  # RLFT_FIXED_LR=1: keep RLFT_LR fixed (no KL adaptation)
    kl_thr, gamma, lam, e_clip, critic_coef, gnorm = 0.008, 0.99, 0.95, 0.2, 4.0, 1.0
    B = n * H
    assert B % mb == 0, (B, mb)
    torch.manual_seed(int(os.environ.get('TRAIN_SEED', '0')) + 4242)

    # ---- actor: student from the DAgger checkpoint
    ck = torch.load(os.environ['RLFT_INIT'], map_location=dev)
    agent.model.load_state_dict(ck['model'], strict=True)
    agent.running_mean_std.load_state_dict(ck['running_mean_std'], strict=True)
    model, rms = agent.model, agent.running_mean_std
    model.eval(); rms.eval()
    if not keep_logstd:
        with torch.no_grad():
            model.sigma.copy_(agent.demon_model.sigma)
    init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for m in (agent.demon_model, agent.running_mean_std_demon, agent.priv_mean_std_demon, agent.point_cloud_mean_std_demon):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    teacher_before = {k: v.detach().clone() for k, v in agent.demon_model.state_dict().items()}

    obs = env.reset()
    cdim, pdim = obs['critic_info'].shape[-1], obs['priv_info'].shape[-1]
    critic = MLP(units=[512, 256, 128, 1], input_size=96 + pdim + cdim, with_last_activation=False).to(dev)
    crms, vrms = RunningMeanStd((cdim,)).to(dev), RunningMeanStd((1,)).to(dev)
    if resume_critic:
        cs = torch.load(resume_critic, map_location=dev)
        critic.load_state_dict(cs['critic']); crms.load_state_dict(cs['crms']); vrms.load_state_dict(cs['vrms'])
        assert cs['steps'] <= offset + 65536, (cs['steps'], offset)
    vrms.eval()
    a_opt = torch.optim.Adam(model.parameters(), lr)
    c_opt = torch.optim.Adam(critic.parameters(), 3e-4)
    print('RLFT_CONFIG', json.dumps({'init': os.environ['RLFT_INIT'], 'num_envs': n, 'horizon': H, 'batch': B, 'minibatch': mb,
          'epochs': epochs, 'lr': lr, 'kl_threshold': kl_thr, 'lr_max': lr_max, 'critic_warmup_iters': warm, 'total_steps': total,
          'beta': '1.0 to 10M, linear to 0.1 at 50M, 0.1 after', 'pose_weight': 1.0, 'gamma': gamma, 'lambda': lam,
          'init_logstd_mean': float(model.sigma.mean()), 'critic_in': [96, pdim, cdim], 'step_offset': offset,
          'keep_logstd': keep_logstd, 'resume_critic': resume_critic, 'ppo_coef': ppo_coef,
          'adapt_lr': adapt_lr}), flush=True)

    def student_in(o):
        return {'obs': rms(o['obs']), 'proprio_hist': o['proprio_hist'][..., -30:, :32], 'tactile_hist': o['tactile_hist'],
                'obj_ends': o['obj_ends']}

    def priv_of(o):
        return agent.priv_mean_std_demon(o['priv_info']) if agent.normalize_priv else o['priv_info']

    def teacher_act(o, hist, priv):
        pc = o['point_cloud_info']
        if agent.normalize_point_cloud:
            pc = agent.point_cloud_mean_std_demon(pc.reshape(-1, 3)).reshape(n, -1, 3)
        t_in = {'obs': agent.running_mean_std_demon(o['obs']), 'priv_info': priv, 'point_cloud_info': pc, 'proprio_hist': hist}
        return agent.demon_model.act_inference(t_in)[0].clamp(-1, 1)

    z = lambda *s: torch.zeros((H, n) + s, device=dev)
    buf = {'obs': z(96), 'proprio': z(30, 32), 'tactile': z(30, 32), 'ends': z(3, 6), 'cin': z(96 + pdim + cdim), 'act': z(16),
           'mu': z(16), 'logp': z(), 'val': z(), 'rew': z(), 'done': z(), 'teacher': z(16)}
    out = Path(agent.nn_dir); out.mkdir(parents=True, exist_ok=True)
    ep_ret, ep_len = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    steps, it, next_save, started = offset, 0, offset + save_every, time.time()
    while steps < offset + total:
        it += 1
        beta = beta_at(steps)
        done_ret, done_len = [], []
        env_terms = {}
        with torch.no_grad():
            crms.train()
            for t in range(H):
                s_in = student_in(obs)
                mu, logstd, _, extrin, _ = model._actor_critic(s_in)
                std = logstd.exp().expand_as(mu)
                act = mu + std * torch.randn_like(mu)
                priv = priv_of(obs)
                cin = torch.cat([s_in['obs'], priv, crms(obs['critic_info'])], -1)
                val = vrms(critic(cin), unnorm=True).squeeze(-1)
                buf['teacher'][t] = teacher_act(obs, s_in['proprio_hist'], priv)
                buf['obs'][t], buf['proprio'][t], buf['tactile'][t] = obs['obs'], s_in['proprio_hist'], obs['tactile_hist']
                buf['ends'][t], buf['cin'][t], buf['act'][t], buf['mu'][t] = obs['obj_ends'], cin, act, mu
                buf['logp'][t] = torch.distributions.Normal(mu, std).log_prob(act).sum(-1)
                buf['val'][t] = val
                obs, r, done, info = env.step(act.clamp(-1, 1), extrin_record=extrin)
                rew = 0.01 * r
                if 'time_outs' in info:
                    rew = rew + gamma * val * info['time_outs'].float()
                buf['rew'][t], buf['done'][t] = rew, done.float()
                for k in ('rebound_penalty', 'rotation_reward'):
                    if k in info:
                        env_terms.setdefault(k, []).append(float(info[k]))
                ep_ret += r; ep_len += 1
                ids = done.bool()
                done_ret.extend(ep_ret[ids].tolist()); done_len.extend(ep_len[ids].tolist())
                ep_ret[ids] = 0; ep_len[ids] = 0
            crms.eval()
            cin_last = torch.cat([rms(obs['obs']), priv_of(obs), crms(obs['critic_info'])], -1)
            v_last = vrms(critic(cin_last), unnorm=True).squeeze(-1)
            adv, gae = torch.zeros_like(buf['rew']), torch.zeros(n, device=dev)
            for t in reversed(range(H)):
                nxt = v_last if t == H - 1 else buf['val'][t + 1]
                nonterm = 1.0 - buf['done'][t]
                delta = buf['rew'][t] + gamma * nxt * nonterm - buf['val'][t]
                gae = delta + gamma * lam * nonterm * gae
                adv[t] = gae
            ret = adv + buf['val']
            vrms.train(); ret_n = vrms(ret.reshape(-1, 1)).squeeze(-1); vrms.eval()
            val_n = vrms(buf['val'].reshape(-1, 1)).squeeze(-1)
            adv = adv.reshape(-1); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        steps += B
        flat = {k: v.reshape((B,) + v.shape[2:]) for k, v in buf.items()}
        old_logstd = model.sigma.detach().clone()
        stats = {k: [] for k in ('a_loss', 'c_loss', 'bc_l1', 'pose_cm', 'kl')}
        actor_on = it > warm
        for _ in range(epochs):
            perm = torch.randperm(B, device=dev)
            ep_kl = []
            for i in range(0, B, mb):
                idx = perm[i:i + mb]
                mu, logstd, _, _, aux = model._actor_critic({'obs': rms(flat['obs'][idx]), 'proprio_hist': flat['proprio'][idx],
                                                            'tactile_hist': flat['tactile'][idx], 'obj_ends': flat['ends'][idx]})
                v_n = critic(flat['cin'][idx]).squeeze(-1)
                v_clip = val_n[idx] + (v_n - val_n[idx]).clamp(-e_clip, e_clip)
                c_loss = torch.max((v_n - ret_n[idx]) ** 2, (v_clip - ret_n[idx]) ** 2).mean()
                c_opt.zero_grad(); (0.5 * critic_coef * c_loss).backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), gnorm); c_opt.step()
                stats['c_loss'].append(float(c_loss))
                std = logstd.exp().expand_as(mu)
                logp = torch.distributions.Normal(mu, std).log_prob(flat['act'][idx]).sum(-1)
                ratio = torch.exp(logp - flat['logp'][idx])
                a_loss = torch.max(-adv[idx] * ratio, -adv[idx] * ratio.clamp(1 - e_clip, 1 + e_clip)).mean()
                bc = (mu.clamp(-1, 1) - flat['teacher'][idx]).abs().sum(-1).mean()
                pose = ends_l1_cm(aux, flat['ends'][idx])
                with torch.no_grad():  # KL(old || new) of diagonal Gaussians, as ppo.py policy_kl
                    os_, ns_ = old_logstd.exp(), logstd.exp()
                    kl = (logstd - old_logstd + (os_ ** 2 + (flat['mu'][idx] - mu) ** 2) / (2 * ns_ ** 2) - 0.5).sum(-1).mean()
                ep_kl.append(float(kl))
                stats['a_loss'].append(float(a_loss)); stats['bc_l1'].append(float(bc)); stats['pose_cm'].append(float(pose))
                if actor_on:
                    loss = (a_loss if ppo_coef == 1 else ppo_coef * a_loss) + beta * bc + 1.0 * pose
                    assert torch.isfinite(loss)
                    a_opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gnorm); a_opt.step()
            ekl = sum(ep_kl) / len(ep_kl)
            stats['kl'].append(ekl)
            if actor_on and adapt_lr:
                lr = max(lr / 1.5, 1e-6) if ekl > 2 * kl_thr else (min(lr * 1.5, lr_max) if ekl < 0.5 * kl_thr else lr)
                for g in a_opt.param_groups:
                    g['lr'] = lr
        row = {'iteration': it, 'steps': steps, 'beta': beta, 'actor_on': actor_on, 'lr': lr,
               **{k: sum(v) / len(v) for k, v in stats.items()}, 'logstd_mean': float(model.sigma.mean()),
               'episodes_done': len(done_ret), 'ep_reward_mean': sum(done_ret) / len(done_ret) if done_ret else None,
               'ep_len_mean': sum(done_len) / len(done_len) if done_len else None, 'elapsed_s': time.time() - started,
               'gpu_peak_allocated_mb': torch.cuda.max_memory_allocated() / 2 ** 20,
               **{f'env_{k}': sum(v) / len(v) for k, v in env_terms.items()}}
        print('RLFT', json.dumps(row), flush=True)
        if it == 1 and warm >= 1:
            assert all(torch.equal(v, init_sd[k]) for k, v in model.state_dict().items()), 'actor changed during critic warmup'
        if steps >= next_save or steps >= offset + total:
            tag = 'final' if steps >= offset + total else f'rlft_{steps // 1000000}M'
            agent.save(str(out / tag))
            torch.save({'critic': critic.state_dict(), 'crms': crms.state_dict(), 'vrms': vrms.state_dict(), 'steps': steps}, out / f'{tag}_critic.pth')
            print('RLFT_SAVED', tag, steps, flush=True)
            next_save += save_every
    for k, v in agent.demon_model.state_dict().items():
        assert torch.equal(v, teacher_before[k]), ('teacher changed', k)
    if not (out / 'final.pth').exists():
        agent.save(str(out / 'final'))
