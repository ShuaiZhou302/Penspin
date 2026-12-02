"""Online RL (PPO) fine-tuning of a PenSpin student directly in MuJoCo (target M), from grasp-cache initial states.

Actor  = the student network (ActorCritic, unchanged architecture) initialised from an Isaac Gym DAgger checkpoint;
         Gaussian policy around its mean with a learned state-independent log-std (init LOGSTD0); the executed action is
         clamp(sample, -1, 1), as everywhere else. The student's observation normaliser stays frozen.
Critic = a separate MLP on privileged simulator inputs [obs96, priv61, t/400] (asymmetric actor-critic; it is only
         used in training, the deployed policy reads the same inputs as before).
Reward = reward=simple: clip(pen angvel_z, -0.5, 0.5) (the evaluation's rotation reward) + z_w * (-pen end z-extent);
         reward=teacher: PenSpin's full teacher reward (synth_init.teacher_reward). Falling ends the episode (no bootstrap); the 400-step
         cap is a truncation (bootstrapped).
Estimator modes keep their auxiliary pen-endpoint loss (labels from the simulator, as in DAgger training).
No teacher is used anywhere.

usage: ppo_mj.py <init_ckpt> <mode> <out_dir> [iters=200] [eps_per_iter=64] [workers=20] [seed=0] [lr=3e-5]
       [critic_lr=1e-3] [logstd0=-2.0] [epochs=5] [mb=4096] [clip=0.2] [target_kl=0.02] [gamma=0.99] [lam=0.95]
       [z_w=1.0] [pose_w=1.0] [warmup=3] [eval_every=10] [eval_seeds=42,43,44] [eval_n=64] [micro=512]
       [init=synth|<record_init.npz from make_record_init.py>] [save_iters=2,8,32,128]
       [reward=simple|teacher]  simple = rotation - z_w * pen end z-extent; teacher = PenSpin's full teacher reward
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def critic_input(ep):
    return np.concatenate([ep.obs, ep.priv, [ep.t / 400.0]]).astype(np.float32)


def rollout_worker(job):
    """Run episodes with the current stochastic policy; return per-step training data."""
    import torch
    torch.set_num_threads(1)
    from synth_init import Episode, teacher_reward
    from student_policy import NET
    from penspin.algo.models.models import ActorCritic
    from penspin.algo.models.running_mean_std import RunningMeanStd
    ck = torch.load(job['ckpt'], map_location='cpu')
    model = ActorCritic(dict(NET, input_mode=job['mode'])).eval(); model.load_state_dict(ck['model'])
    rms = RunningMeanStd((96,)).eval(); rms.load_state_dict(ck['running_mean_std'])
    std = np.exp(ck['logstd'].numpy().astype(np.float64))
    rng = np.random.default_rng(job['seed'])
    tactile = 'tactile' in job['mode']
    keys = ('obs', 'proprio', 'tactile', 'ends', 'cin', 'act', 'logp', 'rew', 'rot', 'fell', 'trunc', 'cin_next')
    out = {k: [] for k in keys}
    eps = []
    for spec in job['specs']:
        ep = Episode(spec)
        ends_hist = np.repeat(ep.ends()[None], 3, 0)
        rot_sum = 0.0
        while True:
            inp = {'obs': rms(torch.as_tensor(ep.obs)[None]), 'proprio_hist': torch.as_tensor(ep.ob.proprio_hist)[None]}
            if job['mode'] != 'proprio':
                inp['obj_ends'] = torch.zeros(1, 3, 6)
            if tactile:
                inp['tactile_hist'] = torch.as_tensor(ep.ob.tactile_hist)[None]
            with torch.no_grad():
                mu = model._actor_critic(inp)[0][0].numpy()
            a = mu + std * rng.standard_normal(16)
            logp = float(-0.5 * (((a - mu) / std) ** 2).sum() - np.log(std).sum() - 8 * np.log(2 * np.pi))
            out['obs'].append(ep.obs.copy()); out['proprio'].append(ep.ob.proprio_hist.copy())
            out['tactile'].append(ep.ob.tactile_hist.copy()); out['ends'].append(ends_hist.astype(np.float32))
            out['cin'].append(critic_input(ep)); out['act'].append(a.astype(np.float32)); out['logp'].append(logp)
            r_rot, fell, trunc, info = ep.step(a)
            rew = teacher_reward(info)[0] if job['reward'] == 'teacher' else r_rot - job['z_w'] * info['z_extent']
            out['rew'].append(rew); out['rot'].append(r_rot)
            out['fell'].append(fell); out['trunc'].append(trunc and not fell); out['cin_next'].append(critic_input(ep))
            ends_hist = np.concatenate([ends_hist[1:], ep.ends()[None]], 0)
            if not fell:
                rot_sum += r_rot
            if fell or trunc:
                break
        eps.append({'steps': ep.t - int(fell), 'rot_reward': rot_sum})  # rotation reward = the evaluation metric
    return {k: np.asarray(v) for k, v in out.items()}, eps


def main(init_ckpt, mode, out_dir, **o):
    import torch
    import torch.nn as nn
    from synth_init import sample_spec, record_spec
    from student_policy import NET
    from penspin.algo.models.models import ActorCritic
    from penspin.algo.models.running_mean_std import RunningMeanStd
    from eval_synth import evaluate
    d = dict(iters=200, eps_per_iter=64, workers=20, seed=0, lr=3e-5, critic_lr=1e-3, logstd0=-2.0, epochs=5, mb=4096,
             clip=0.2, target_kl=0.02, gamma=0.99, lam=0.95, z_w=1.0, pose_w=1.0, warmup=3, eval_every=10, micro=512,
             eval_seeds='42,43,44', eval_n=64, init='synth', save_iters='2,8,32,128', reward='simple')
    o = {k: type(v)(o[k]) if k in o else v for k, v in d.items()}
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    json.dump({'init_ckpt': init_ckpt, 'mode': mode, **o}, open(out / 'config.json', 'w'), indent=1)
    torch.manual_seed(o['seed']); rng = np.random.default_rng(o['seed'])
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(init_ckpt, map_location='cpu')
    model = ActorCritic(dict(NET, input_mode=mode)).to(dev); model.load_state_dict(ck['model'], strict=True)
    rms = RunningMeanStd((96,)).to(dev).eval(); rms.load_state_dict(ck['running_mean_std'], strict=True)
    logstd = nn.Parameter(torch.full((16,), o['logstd0'], device=dev))
    critic = nn.Sequential(nn.Linear(96 + 61 + 1, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                           nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1)).to(dev)
    c_rms = RunningMeanStd((96 + 61 + 1,)).to(dev)
    ret_scale = 1.0  # running std of returns for value normalisation
    a_opt = torch.optim.Adam(list(model.parameters()) + [logstd], o['lr'])
    c_opt = torch.optim.Adam(critic.parameters(), o['critic_lr'])
    estimate = mode in ('proprio_ends_est', 'proprio_tactile_ends_est', 'proprio_tactile_ends_est_sg', 'proprio_extra_ends_est')
    tactile = 'tactile' in mode
    cur = out / 'current.pth'

    def save(path):
        torch.save({'model': {k: v.cpu() for k, v in model.state_dict().items()},
                    'running_mean_std': {k: v.cpu() for k, v in rms.state_dict().items()},
                    'logstd': logstd.detach().cpu()}, path)

    def values(cin):
        c_rms.eval()
        with torch.no_grad():
            return critic(c_rms(torch.as_tensor(cin, device=dev))).squeeze(-1).cpu().numpy() * ret_scale

    def actor_forward(b, ids):
        g = lambda k: torch.as_tensor(b[k][ids], device=dev)
        inp = {'obs': rms(g('obs')), 'proprio_hist': g('proprio')}
        if mode != 'proprio':
            inp['obj_ends'] = torch.zeros(len(ids), 3, 6, device=dev)
        if tactile:
            inp['tactile_hist'] = g('tactile')
        mu, _, _, _, aux = model._actor_critic(inp)
        return mu, aux

    eval_seeds = tuple(int(x) for x in o['eval_seeds'].split(','))
    W = o['workers']; t0 = time.time(); env_steps = 0; done_eps = 0
    log = open(out / 'iters.jsonl', 'a')
    with mp.get_context('spawn').Pool(W) as pool:
        def run_eval(it):
            save(out / f'eval_it{it}.pth')
            r = evaluate('student', str(out / f'eval_it{it}.pth'), mode, eval_seeds, o['eval_n'], W, pool=pool)
            row = {'eval_iter': it, 'env_steps': env_steps, 'episodes': done_eps, 'rot_reward_mean': r['rot_reward_mean'],
                   'rot_reward_per_seed': r['rot_reward_per_seed'], 'se': r['se'], 'duration_s_mean': r['duration_s_mean'],
                   'elapsed_s': round(time.time() - t0, 1)}
            log.write(json.dumps(row) + '\n'); log.flush(); print('EVAL', json.dumps(row), flush=True)
        save(cur)
        run_eval(0)
        for it in range(1, o['iters'] + 1):
            specs = [sample_spec(rng, 'train') if o['init'] == 'synth' else record_spec(rng, o['init'])
                     for _ in range(o['eps_per_iter'])]
            jobs = [{'ckpt': str(cur), 'mode': mode, 'specs': specs[k::W], 'seed': int(rng.integers(1 << 31)),
                     'z_w': o['z_w'], 'reward': o['reward']} for k in range(W) if specs[k::W]]
            res = pool.map(rollout_worker, jobs)
            b = {k: np.concatenate([r[0][k] for r in res]) for k in res[0][0]}
            eps = [e for r in res for e in r[1]]
            n = len(b['rew']); env_steps += n; done_eps += len(eps)
            # critic input normalisation statistics
            c_rms.train(); c_rms(torch.as_tensor(b['cin'], device=dev)); c_rms.eval()
            # GAE (episodes are contiguous inside each worker's arrays; an episode ends at fell or trunc)
            v, v_next = values(b['cin']), values(b['cin_next'])
            adv = np.zeros(n, np.float32); last = 0.0
            for t in reversed(range(n)):
                end = b['fell'][t] or b['trunc'][t]
                nv = 0.0 if b['fell'][t] else v_next[t]
                delta = b['rew'][t] + o['gamma'] * nv - v[t]
                last = delta + o['gamma'] * o['lam'] * (0.0 if end else last)
                adv[t] = last
            ret = adv + v
            ret_scale = 0.9 * ret_scale + 0.1 * float(np.std(ret) + 1e-6) if it > 1 else float(np.std(ret) + 1e-6)
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
            tr = lambda x: torch.as_tensor(x, device=dev)
            T_adv, T_ret, T_logp, T_act = tr(adv_n), tr(ret / ret_scale), tr(b['logp'].astype(np.float32)), tr(b['act'])
            T_cin = c_rms(tr(b['cin']))
            update_actor = it > o['warmup']
            model.eval(); kls, pls, vls, poses, clipfr = [], [], [], [], []  # eval mode: no dropout, same policy as the rollouts
            stop = False
            for _ in range(o['epochs']):
                perm = rng.permutation(n)
                for s in range(0, n, o['mb']):
                    ids = perm[s:s + o['mb']]
                    vl = ((critic(T_cin[ids]).squeeze(-1) - T_ret[ids]) ** 2).mean()
                    c_opt.zero_grad(); vl.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 1.0); c_opt.step()
                    vls.append(float(vl))
                    if not update_actor or stop:
                        continue
                    # micro-batches with gradient accumulation (same update as one minibatch, less memory)
                    a_opt.zero_grad(); kl = pl_m = pose_m = cf = 0.0
                    for mids in np.array_split(ids, max(1, len(ids) // o['micro'])):
                        w = len(mids) / len(ids)
                        mu, aux = actor_forward(b, mids)
                        std = logstd.exp()
                        logp = (-0.5 * ((T_act[mids] - mu) / std) ** 2 - logstd - 0.5 * np.log(2 * np.pi)).sum(-1)
                        ratio = (logp - T_logp[mids]).exp()
                        pl = -torch.min(ratio * T_adv[mids], ratio.clamp(1 - o['clip'], 1 + o['clip']) * T_adv[mids]).mean()
                        loss = pl
                        if estimate:
                            pred, tgt = aux.reshape(-1, 3, 6), tr(b['ends'][mids])
                            e1 = (pred - tgt).abs().mean(-1); e2 = (pred - torch.cat([tgt[..., 3:], tgt[..., :3]], -1)).abs().mean(-1)
                            pose = 100 * torch.minimum(e1, e2).mean(); loss = loss + o['pose_w'] * pose; pose_m += w * float(pose)
                        (w * loss).backward()
                        with torch.no_grad():
                            kl += w * float(((ratio - 1) - (logp - T_logp[mids])).mean())
                            cf += w * float(((ratio - 1).abs() > o['clip']).float().mean())
                        pl_m += w * float(pl)
                    nn.utils.clip_grad_norm_(list(model.parameters()) + [logstd], 1.0); a_opt.step()
                    kls.append(kl); pls.append(pl_m); clipfr.append(cf)
                    if estimate:
                        poses.append(pose_m)
                    if kl > o['target_kl']:
                        stop = True
            model.eval(); save(cur)
            row = {'iter': it, 'env_steps': env_steps, 'episodes': done_eps, 'samples': n,
                   'train_rot_reward': float(np.mean([e['rot_reward'] for e in eps])), 'train_return': float(b['rew'].sum() / len(eps)),
                   'train_steps': float(np.mean([e['steps'] for e in eps])), 'value_loss': float(np.mean(vls)),
                   'policy_loss': float(np.mean(pls)) if pls else None, 'kl': float(np.mean(kls)) if kls else None, 'kl_first': kls[0] if kls else None,
                   'clip_frac': float(np.mean(clipfr)) if clipfr else None, 'pose_l1_cm': float(np.mean(poses)) if poses else None,
                   'std': float(logstd.exp().mean()), 'actor_updated': update_actor, 'elapsed_s': round(time.time() - t0, 1)}
            log.write(json.dumps(row) + '\n'); log.flush(); print('ITER', json.dumps(row), flush=True)
            if str(it) in o['save_iters'].split(','):
                save(out / f'iter{it}_eps{done_eps}.pth')
            if it % o['eval_every'] == 0 or it == o['iters']:
                run_eval(it)
    print('PPO_DONE', flush=True)


if __name__ == '__main__':
    kv = dict(a.split('=', 1) for a in sys.argv[4:])
    main(sys.argv[1], sys.argv[2], sys.argv[3], **kv)
