"""Online DAgger in the target simulator (MuJoCo target M) - upper-bound experiment, 2026-11-28.

The student acts in MuJoCo (beta = 0, as in the Isaac Gym DAgger trainer); the frozen privileged teacher labels every
visited state using the MuJoCo state (teacher_np.TeacherNP on TeacherObs inputs, exactly as closed_loop_mj.py builds them).
Labels go into a random-priority reservoir and the student is trained with the Isaac Gym trainer's update:
  loss = sum_a |clamp(mu,-1,1) - teacher| (mean over batch) + POSE_W * symmetric endpoint L1 (cm)  [estimator modes]
  Adam lr 1e-3, grad-norm clip 1.0, minibatch 4096, mini_epochs 5 x (new samples // 4096) updates per round,
  student running_mean_std in train mode (updated), reservoir capacity 196608.
Pen-endpoint labels follow allegro_hand_hora.py: ends = pen_pos +- R(q) [0,0,pen_length/2*scale] - hand_root_pos
+ U(-pen_radius, pen_radius) per coordinate, 3-frame history, refilled with the current ends at reset; pen_length and
pen_radius are the Isaac Gym scalars read from the last loaded pen asset (passed in as arguments).
Initial states come from Isaac Gym records (training records only; evaluation records are never used here).
The target-data budget is counted in MuJoCo episodes; checkpoints are saved at the requested cumulative episode counts.

usage: mj_dagger.py <init_ckpt> <mode> <out_dir> records=a.npz,b.npz [eps_per_round=64] [budgets=128,512,2048]
       [workers=16] [seed=0] [pose_w=1.0] [pen_length=..] [pen_radius=..] [friction=1.0] [noise_t=0.01] [noise_e=0.02]
"""
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def quat_apply(q, v):  # xyzw
    xyz, w = q[:3], q[3]
    t = 2 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def worker(job):
    """Run a list of episodes with the given student weights; return per-step student inputs and teacher labels."""
    import torch
    torch.set_num_threads(1)
    from mj_env import PenSpinMJ, IG_LOWER, IG_UPPER, HAND_POS
    from teacher_np import TeacherNP, TeacherObs, ACTION_SCALE, CONTROL_DT
    from student_policy import StudentPolicy
    from closed_loop_mj import RESET_Z, END_Z
    o_ = job['opt']
    student = StudentPolicy(job['ckpt'], job['mode']); teacher = TeacherNP(job['teacher'])
    rng = np.random.default_rng(job['seed'])
    hand = np.asarray(HAND_POS, float)
    L_ig, r_ig = float(o_['pen_length']), float(o_['pen_radius'])
    out = {k: [] for k in ('obs', 'proprio', 'tactile', 'target', 'ends')}
    eps = []
    for rec_path, e in job['episodes']:
        r = job['records'][rec_path]
        names = [str(x) for x in r['dof_names']]
        pc_local = r['obj_point_cloud_local']; scale = r['obj_scale'].astype(float)
        ratio = np.round((pc_local[..., 2].max(1) - pc_local[..., 2].min(1)) / scale, 2)
        lens = ratio * scale; term = 0.52 * scale[-1]
        T = r['target'].shape[1]; mu = float(o_['friction'])
        env = PenSpinMJ(None, names, pen_scale=float(scale[e]), pen_mass=float(r['obj_mass'][e]), friction=mu,
                        pen_length=float(lens[e]), term_length=term)
        o = r['init_obj'][e]
        env.reset(r['init_q'][e], o[:3], o[3:7], r['init_qd'][e], o[7:10], o[10:13])
        init_pose = r['in_obs'][e, 1, :16] if r['lengths'][e] > 1 else r['init_q'][e]
        ob = TeacherObs(init_pose, r['in_obs'][e, 0], r['in_priv'][e, 0], pc_local[e], float(scale[e]), float(r['obj_mass'][e]),
                        mu, float(r['obj_restitution'][e]), rng, obs_noise_t=float(o_['noise_t']), obs_noise_e=float(o_['noise_e']))
        obs, priv, pc = r['in_obs'][e, 0], r['in_priv'][e, 0], r['in_pc'][e, 0]
        target = r['init_target'][e].astype(float)

        def cur_ends(pos, quat):
            off = np.array([0, 0, L_ig / 2 * float(scale[e])])
            e1 = pos + quat_apply(quat, -off) - hand + (rng.random(3) - 0.5) * (2 * r_ig)
            e2 = pos + quat_apply(quat, off) - hand + (rng.random(3) - 0.5) * (2 * r_ig)
            return np.concatenate([e1, e2])
        ends_hist = np.repeat(cur_ends(o[:3], o[3:7])[None], 3, 0)
        prev_quat = o[3:7]; rot_reward = 0.0; steps = T; l1 = 0.0
        for t in range(T):
            a_s = student.act(obs, ob.proprio_hist, ob.tactile_hist)
            a_t = teacher.act(obs[None], priv[None], pc[None])[0]
            out['obs'].append(np.asarray(obs, np.float32)); out['proprio'].append(ob.proprio_hist.astype(np.float32))
            out['tactile'].append(ob.tactile_hist.astype(np.float32)); out['target'].append(np.clip(a_t, -1, 1).astype(np.float32))
            out['ends'].append(ends_hist.astype(np.float32))
            l1 += float(np.abs(np.clip(a_s, -1, 1) - np.clip(a_t, -1, 1)).sum())
            target = np.clip(target + ACTION_SCALE * a_s, IG_LOWER, IG_UPPER)
            cn = env.control_step(target); pose = env.pen_pose()
            obs, priv, pc, angvel = ob.update(env.q(), target, cn, env.fingertips(), pose[:3], pose[3:7], prev_quat)
            prev_quat = pose[3:7]; rot_reward += float(np.clip(float(angvel[2]), -0.5, 0.5))
            ends_hist = np.concatenate([ends_hist[1:], cur_ends(pose[:3], pose[3:7])[None]], 0)
            zmin, zmax = env.pen_ends_z()
            if pose[2] < RESET_Z or zmin < END_Z[0] or zmax > END_Z[1]:
                steps = t
                break
        env.close()
        eps.append({'record': Path(rec_path).name, 'episode': int(e), 'steps': steps, 'rot_reward': rot_reward,
                    'rollout_l1_sum': l1 / (t + 1)})
    return {k: np.stack(v) if v else None for k, v in out.items()}, eps


def main(init_ckpt, mode, out_dir, **o):
    import torch
    from student_policy import NET
    from penspin.algo.models.models import ActorCritic
    from penspin.algo.models.running_mean_std import RunningMeanStd
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    o = {'eps_per_round': '64', 'budgets': '128,512,2048', 'workers': '16', 'seed': '0', 'pose_w': '1.0', 'friction': '1.0',
         'noise_t': '0.01', 'noise_e': '0.02', 'teacher': str(HERE.parent / 'assets/teacher_705613.npz'), **o}
    for k in ('records', 'pen_length', 'pen_radius'):
        assert k in o, f'missing {k}'
    json.dump({'init_ckpt': init_ckpt, 'mode': mode, **o}, open(out / 'config.json', 'w'), indent=1)
    seed = int(o['seed']); E = int(o['eps_per_round']); budgets = sorted(int(b) for b in o['budgets'].split(','))
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    records = {p: dict(np.load(p)) for p in o['records'].split(',')}
    pool_eps = [(p, e) for p, r in records.items() for e in range(len(r['lengths'])) if r['lengths'][e] >= 1]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(init_ckpt, map_location='cpu')
    model = ActorCritic(dict(NET, input_mode=mode)).to(dev); model.load_state_dict(ck['model'], strict=True)
    rms = RunningMeanStd((96,)).to(dev); rms.load_state_dict(ck['running_mean_std'], strict=True)
    opt = torch.optim.Adam(model.parameters(), float(o.get('lr', '1e-3')), weight_decay=0.0)  # lr=: ablation option
    estimate = mode in ('proprio_ends_est', 'proprio_tactile_ends_est', 'proprio_tactile_ends_est_sg', 'proprio_extra_ends_est')
    tactile = 'tactile' in mode; pose_w = float(o['pose_w'])
    cap = 196608; prio = np.zeros(0); data = None
    cur_ckpt = out / 'current.pth'
    def save(path):
        torch.save({'model': {k: v.cpu() for k, v in model.state_dict().items()},
                    'running_mean_std': {k: v.cpu() for k, v in rms.state_dict().items()}}, path)
    save(cur_ckpt)
    done_eps, rnd, t0 = 0, 0, time.time()
    ctx = mp.get_context('spawn'); W = int(o['workers'])
    with ctx.Pool(W) as pool:
        while done_eps < budgets[-1]:
            rnd += 1
            n = min(E, budgets[-1] - done_eps)
            pick = [pool_eps[i] for i in rng.choice(len(pool_eps), n, replace=n > len(pool_eps))]
            chunks = [pick[i::W] for i in range(W) if pick[i::W]]
            jobs = [{'ckpt': str(cur_ckpt), 'mode': mode, 'teacher': o['teacher'], 'seed': int(rng.integers(1 << 31)),
                     'episodes': c, 'records': {p: records[p] for p in {x[0] for x in c}}, 'opt': o} for c in chunks]
            res = pool.map(worker, jobs)
            batch = {k: np.concatenate([x[0][k] for x in res if x[0][k] is not None]) for k in res[0][0]}
            eps = [e for x in res for e in x[1]]
            nb = len(batch['obs']); done_eps += n
            # reservoir (random priority, as dagger_train.Reservoir)
            sc = np.concatenate([prio, rng.random(nb)])
            keep = np.argsort(-sc)[:min(cap, len(sc))]
            data = batch if data is None else {k: np.concatenate([data[k], batch[k]]) for k in batch}
            data = {k: v[keep] for k, v in data.items()}; prio = sc[keep]
            # updates
            model.train(); rms.train(o.get('rms_update', '1') == '1')  # rms_update=0 keeps the IG observation normalizer fixed
            ups = 5 * max(1, nb // 4096); losses, poses = [], []
            MB = int(o.get('micro', '1'))  # micro-batches per 4096 minibatch, gradients accumulated (same update, less memory)
            for _ in range(ups):
                ids_all = rng.integers(0, len(prio), 4096)
                opt.zero_grad(); bc_sum = pl_sum = 0.0
                for ids in np.array_split(ids_all, MB):
                    g = lambda k: torch.as_tensor(data[k][ids], device=dev)
                    inp = {'obs': rms(g('obs')), 'proprio_hist': g('proprio')}
                    if mode != 'proprio':
                        inp['obj_ends'] = torch.zeros(len(ids), 3, 6, device=dev)
                    if tactile:
                        inp['tactile_hist'] = g('tactile')
                    mu_, _, _, _, aux = model._actor_critic(inp)
                    bc = (mu_.clamp(-1, 1) - g('target')).abs().sum(-1).mean(); loss = bc
                    if estimate:
                        pred, tgt = aux.reshape(-1, 3, 6), g('ends')
                        a = (pred - tgt).abs().mean(-1); b = (pred - torch.cat([tgt[..., 3:], tgt[..., :3]], -1)).abs().mean(-1)
                        pl = 100 * torch.minimum(a, b).mean(); loss = bc + pose_w * pl; pl_sum += float(pl) / MB
                    (loss / MB).backward(); bc_sum += float(bc) / MB
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                losses.append(bc_sum)
                if estimate:
                    poses.append(pl_sum)
            model.eval(); rms.eval(); save(cur_ckpt)
            row = {'round': rnd, 'target_episodes': done_eps, 'new_samples': nb, 'reservoir': len(prio), 'updates': ups,
                   'loss_l1_sum': float(np.mean(losses)), 'pose_l1_cm': float(np.mean(poses)) if poses else None,
                   'rollout_l1_sum': float(np.mean([e['rollout_l1_sum'] for e in eps])),
                   'rollout_rot_reward': float(np.mean([e['rot_reward'] for e in eps])),
                   'rollout_steps': float(np.mean([e['steps'] for e in eps])), 'elapsed_s': round(time.time() - t0, 1)}
            with open(out / 'rounds.jsonl', 'a') as f:
                f.write(json.dumps(row) + '\n')
            print('ROUND', json.dumps(row), flush=True)
            for b in budgets:
                if done_eps >= b and not (out / f'budget_{b}.pth').exists():
                    save(out / f'budget_{b}.pth'); print('SAVED', b, flush=True)
    print('MJ_DAGGER_DONE', flush=True)


if __name__ == '__main__':
    kv = dict(a.split('=', 1) for a in sys.argv[4:])
    main(sys.argv[1], sys.argv[2], sys.argv[3], **kv)
