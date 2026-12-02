"""DAgger for PenSpin students directly in MuJoCo (target-domain student = upper bound for any Isaac Gym -> MuJoCo
alignment). Mirrors code/student/dagger_train.py: beta=0 (student executes its mean), frozen teacher labels every
visited state, random-priority reservoir (196608), 48 envs x 512 steps per round, 5 mini-epochs x (24576/4096) = 30
Adam updates per round, lr 1e-3, grad-norm 1.0, loss = L1 over 16 clamped actions (+ 1.0 x endpoint L1 in cm for
*_ends_est modes). Student network = patched PenSpin ActorCritic (code/mujoco/isaac), same NET as ../tools/student_policy.py.
Checkpoints {'model', 'running_mean_std'} load with student_policy.StudentPolicy.

usage: dagger_mj.py <init_pool.npz> <out_dir> mode=<proprio|proprio_tactile_ends_est> [iters=400] [seed=0]
       [workers=12] [k=4] [horizon=512] [rand=0|1] [falign=<f.pt>|oracle:<MJ_CONTACT spec>] [micro=1]
falign: student tactile = contact alignment model f's prediction of target contacts (mj_vec.Episode._align).
rand=1: Isaac Gym student-training randomization during rollouts (mj_vec.IG_RAND); evaluation never randomizes.
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'tools'))  # mj_env, teacher_np, student_policy
from student_policy import NET  # noqa: E402  (also puts code/mujoco/isaac on sys.path)
from penspin.algo.models.models import ActorCritic  # noqa: E402
from penspin.algo.models.running_mean_std import RunningMeanStd  # noqa: E402
from mj_vec import VecMJ  # noqa: E402

_HERE = Path(__file__).resolve().parent
# teacher: $PENSPIN_TEACHER, else the repo copy (models/), else the MuJoCo-workspace copy (assets/, docs/HANDOFF_GPU_RUNS.md)
TEACHER = os.environ.get('PENSPIN_TEACHER') or next(
    (str(p) for p in (_HERE.parents[2] / 'models/teacher_705613.npz', _HERE.parent / 'assets/teacher_705613.npz') if p.exists()),
    str(_HERE.parent / 'assets/teacher_705613.npz'))


def ends_l1_cm(pred, target):
    pred, target = pred.reshape(-1, 3, 6), target.reshape(-1, 3, 6)
    a = (pred - target).abs().mean(-1)
    b = (pred - torch.cat([target[..., 3:], target[..., :3]], -1)).abs().mean(-1)
    return 100 * torch.minimum(a, b).mean()


class Reservoir:
    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.g = torch.Generator().manual_seed(seed)
        self.priority = torch.empty(0, dtype=torch.float64); self.data = {}

    def add(self, batch):
        n = next(iter(batch.values())).shape[0]
        scores = torch.cat((self.priority, torch.rand(n, generator=self.g, dtype=torch.float64)))
        keep = scores.topk(min(self.capacity, len(scores)), sorted=False).indices
        self.data = {k: torch.cat((self.data[k], v), 0)[keep] if k in self.data else v[keep] for k, v in batch.items()}
        self.priority = scores[keep]

    def sample(self, n, device):
        ids = torch.randint(len(self.priority), (n,), generator=self.g)
        return {k: v[ids].to(device, non_blocking=True) for k, v in self.data.items()}


def student_inputs(rms, x, mode):
    d = {'obs': rms(x['obs']), 'proprio_hist': x['proprio']}
    if 'ends' in mode:
        d['obj_ends'] = x['ends']  # estimator modes must ignore it (checked below)
    if 'tactile' in mode:
        d['tactile_hist'] = x['tactile']
    return d


def main(pool, out, mode, iters=400, seed=0, workers=12, k=4, horizon=512, rand=False, falign=None, micro=1):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ActorCritic(dict(NET, input_mode=mode)).to(dev)
    rms = RunningMeanStd((96,)).to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    estimate = mode.endswith('_ends_est')
    res = Reservoir(196608, 13001 + seed)
    vec = VecMJ(pool, workers, k, 'train', seed, TEACHER, rand=rand, falign=falign)
    n = workers * k
    keys = ['obs', 'proprio', 'target'] + (['ends'] if 'ends' in mode else []) + (['tactile'] if 'tactile' in mode else [])
    log = (out / 'train.jsonl').open('a')
    print('CONFIG', json.dumps({'mode': mode, 'envs': n, 'horizon': horizon, 'iters': iters, 'seed': seed, 'rand': rand, 'falign': falign, 'micro': micro,
                                'params': sum(p.numel() for p in model.parameters()), 'device': str(dev)}), flush=True)
    t0 = time.time(); steps = 0
    for it in range(1, iters + 1):
        model.eval(); rms.eval()
        buf = {key: [] for key in keys}; lengths, rewards = [], []; roll_l1 = 0.0; tr = time.time()
        x = vec.last
        for t in range(horizon):
            xt = {kk: torch.as_tensor(x[kk], device=dev) for kk in ('obs', 'proprio', 'tactile', 'ends')}
            with torch.no_grad():
                inp = student_inputs(rms, xt, mode)
                a = model.act_inference(inp)[0].clamp(-1, 1)
                if it == 1 and t == 0 and estimate:
                    moved = dict(inp); moved['obj_ends'] = inp['obj_ends'] + 0.05
                    assert float((model.act_inference(moved)[0].clamp(-1, 1) - a).abs().max()) == 0.0, 'estimator read sim ends'
            teacher = torch.as_tensor(x['teacher'], device=dev)
            roll_l1 += float((a - teacher).abs().sum(-1).mean())
            for kk in keys:
                buf[kk].append(torch.as_tensor(x['teacher' if kk == 'target' else kk]))
            x = vec.step(a.cpu().numpy())
            for f in x['finished']:
                lengths.append(f['steps']); rewards.append(f['rot_reward'])
        steps += n * horizon
        res.add({kk: torch.cat(v) for kk, v in buf.items()})
        roll_s = time.time() - tr
        model.train(); rms.train(); losses, plosses = [], []
        for _ in range(5 * max(1, n * horizon // 4096)):
            b = res.sample(4096, dev)
            opt.zero_grad(); bc_sum = pl_sum = 0.0
            for c in range(micro):  # micro > 1: same 4096 batch, gradient accumulated in equal chunks (less GPU memory)
                bb = b if micro == 1 else {kk: v[c * 4096 // micro:(c + 1) * 4096 // micro] for kk, v in b.items()}
                mu = model._actor_critic(student_inputs(rms, bb, mode))
                loss = bc = (mu[0].clamp(-1, 1) - bb['target']).abs().sum(-1).mean()
                if estimate:
                    pl = ends_l1_cm(mu[-1], bb['ends']); loss = bc + pl; pl_sum += float(pl) / micro
                (loss / micro).backward(); bc_sum += float(bc) / micro
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(bc_sum)
            if estimate:
                plosses.append(pl_sum)
        row = {'iter': it, 'labels': steps, 'loss_l1': float(np.mean(losses)), 'pose_l1_cm': float(np.mean(plosses)) if plosses else None,
               'rollout_l1': roll_l1 / horizon, 'ep_len': float(np.mean(lengths)) if lengths else None,
               'ep_reward': float(np.mean(rewards)) if rewards else None, 'episodes': len(lengths),
               'rollout_s': round(roll_s, 1), 'elapsed_s': round(time.time() - t0, 1)}
        log.write(json.dumps(row) + '\n'); log.flush()
        print('ITER', json.dumps(row), flush=True)
        if it in (25, 50, 100, 200, 300) or it == iters:
            torch.save({'model': model.state_dict(), 'running_mean_std': rms.state_dict(), 'iter': it, 'mode': mode},
                       out / f'iter_{it}.pth')
    vec.close()
    torch.save({'model': model.state_dict(), 'running_mean_std': rms.state_dict(), 'iter': iters, 'mode': mode}, out / 'final.pth')
    print('DONE', out / 'final.pth', flush=True)


if __name__ == '__main__':
    kv = dict(a.split('=', 1) for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], kv['mode'], int(kv.get('iters', 400)), int(kv.get('seed', 0)),
         int(kv.get('workers', 12)), int(kv.get('k', 4)), int(kv.get('horizon', 512)), bool(int(kv.get('rand', 0))), kv.get('falign'), int(kv.get('micro', 1)))
