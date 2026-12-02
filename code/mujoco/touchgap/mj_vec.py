"""Multi-process MuJoCo PenSpin rollouts (one round trip per 20 Hz control step) for DAgger training and evaluation.

Each worker owns k episode slots. Per step it returns, for every slot: student inputs (obs96, proprio_hist 30x32,
tactile_hist 30x32), the obj_ends label (3 frames x 2 ends, hand-root frame), and the frozen teacher's action.
The main process decides the executed action (student or teacher) and sends it back.

Physics/observations are mj_env.PenSpinMJ + teacher_np.TeacherObs, exactly as closed_loop_mj.py. Episode rules as
closed_loop_mj.py: cap 400 steps, terminate if pen z < 0.605 or a pen end leaves z in (0.56, 0.71); here the ends use the
env's TRUE pen length (closed_loop_mj penlen=asset), not the Isaac Gym 0.52 x last-env-scale quirk.
obj_ends label as Isaac Gym compute_observations: ends at +-(0.52 x scale)/2 along the pen axis (IG uses the longest asset
length for every env), minus hand root (0, 0, 0.5), plus U(-0.04, 0.04) noise per coordinate; history of 3 frames,
refilled with the current frame at reset.
rand=False (default, all evaluation): no randomization, as the author's MuJoCo zero-shot protocol (friction 1.0, no forces).
rand=True (training only): the Isaac Gym student-training randomization (code/student/scratch.sbatch + task yaml):
  per-episode friction U(0.3, 3.0) on hand and pen (teacher priv sees it), per-joint PD gains p U(2.5, 3.5), d U(0.09, 0.11),
  action noise on the PD target (per-episode N(0, 0.01) + per-substep N(0, 0.005)), random pen forces (forceScale 2,
  prob 0.25, decay 0.9 per 0.08 s) applied at 2 random substeps per control step (vec_task.step random.choices k=2).
  Not modeled: COM offset (+-1 mm), restitution (MuJoCo has none).
falign (training only): contact alignment model f (train_f.py checkpoint). The student's tactile history is built from
f's prediction of target-simulator binary contact (inputs log1p(|F|/0.05) at t, t-1, t-2, q_t, q_{t-1}, target_t,
clamped action_t, as train_f.features / repo falign_patch.py) through its own latency/dropout state; the teacher's
privileged tactile stays the simulator's own sensed contact.
falign='oracle:<MJ_CONTACT spec>' (training only): a perfect f. Every control step a target env (same pen, friction, PD
gains, action noise and pen forces; only the contact parameters differ) is resynced to the source state and stepped with
the same joint target and random draws (as collect_pairs_mm.py); the student's tactile is the target's binary contact
through the same latency/dropout. Upper bound of what any contact mapping f can do.
"""
import copy
import json
import os
import sys
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'tools'))  # mj_env, teacher_np, student_policy
from mj_env import PenSpinMJ, IG_LOWER, IG_UPPER, CONTACT_THRESH, CONTROL_INV, TORQUE_LIMIT, SUBSTEPS  # noqa: E402
from teacher_np import TeacherNP, TeacherObs, ACTION_SCALE, CONTROL_DT, quat_apply  # noqa: E402

LEN_UNITS = np.array([5.0, 5.5, 6.0, 6.5]) * 0.08
RESET_Z, END_Z, T_MAX = 0.605, (0.56, 0.71), 400
HAND_ROOT = np.array([0.0, 0.0, 0.5])
LATENCY, DROPOUT = 0.2, 0.1


def load_falign(path):
    """train_f.py checkpoint -> numpy weights (picklable for the spawn workers)."""
    import torch
    ck = torch.load(path, map_location='cpu'); sd = ck['state_dict']
    assert ck['din'] == 3 * 32 + 4 * 16, ck['din']
    w = {k: v.numpy().astype(np.float64) for k, v in sd.items()}
    return {'mean': w['mean'], 'std': w['std'], 'W': [w[f'mlp.{i}.weight'] for i in (0, 2, 4)], 'b': [w[f'mlp.{i}.bias'] for i in (0, 2, 4)]}


def make_oracle_target(ep, spec):
    from mj_env import CONTACT_OVERRIDE, _kv
    os.environ['_MJ_ORACLE'] = spec
    saved = dict(CONTACT_OVERRIDE); CONTACT_OVERRIDE.clear(); CONTACT_OVERRIDE.update(_kv('_MJ_ORACLE'))
    try:
        if ep.rand:
            return PenSpinMJRand(None, ep.names, friction=ep.mu, rng=np.random.default_rng(0), **ep.env_kw)
        return PenSpinMJ(None, ep.names, friction=ep.mu, **ep.env_kw)
    finally:
        CONTACT_OVERRIDE.clear(); CONTACT_OVERRIDE.update(saved)


def falign_predict(fa, x):
    elu = lambda z: np.where(z > 0, z, np.expm1(np.minimum(z, 0)))  # noqa: E731
    h = (x - fa['mean']) / fa['std']
    h = elu(fa['W'][0] @ h + fa['b'][0]); h = elu(fa['W'][1] @ h + fa['b'][1])
    return (fa['W'][2] @ h + fa['b'][2]) > 0
KEEP = [i for i in range(32) if i != 11]
IG_RAND = dict(friction=(0.3, 3.0), kp=(2.5, 3.5), kd=(0.09, 0.11), act_noise_e=0.01, act_noise_t=0.005,
               force_scale=2.0, force_prob=0.25, force_decay=0.9, force_decay_interval=0.08)
IG_RAND.update(json.loads(os.environ.get('MJ_IG_RAND', '{}')))  # ablations only, e.g. '{"force_scale": 0}'


class PenSpinMJRand(PenSpinMJ):
    """PenSpinMJ with Isaac Gym training randomization: per-joint PD gains, PD-target action noise, random pen forces."""

    def __init__(self, *a, rng, **kw):
        super().__init__(*a, **kw)
        self.rng, self.pen_mass = rng, kw['pen_mass']
        self.kp = rng.uniform(*IG_RAND['kp'], 16); self.kd = rng.uniform(*IG_RAND['kd'], 16)
        self.act_e = rng.normal(0, IG_RAND['act_noise_e'], 16)
        self.force = np.zeros(3)
        self.decay = IG_RAND['force_decay'] ** (self.dt / IG_RAND['force_decay_interval'])

    def control_step(self, target_ig):
        target_ig = np.clip(np.asarray(target_ig, float), IG_LOWER, IG_UPPER)
        self.q_prev = self.q(); d = self.data
        force_at = set(self.rng.integers(CONTROL_INV, size=2).tolist())
        for i in range(CONTROL_INV):
            q = self.q()
            noisy = target_ig + self.act_e + self.rng.normal(0, IG_RAND['act_noise_t'], 16)
            tau = np.clip(self.kp * (noisy - q) - self.kd * (q - self.q_prev) / self.dt, -TORQUE_LIMIT, TORQUE_LIMIT)
            self.q_prev = q
            if i in force_at:  # IG: decay, maybe resample, apply for this one physics step (ENV_SPACE, at COM)
                self.force = self.force * self.decay
                if self.rng.random() < IG_RAND['force_prob']:
                    self.force = self.rng.normal(0, 1, 3) * self.pen_mass * IG_RAND['force_scale']
                d.xfrc_applied[self.pen_body, :3] = self.force
            for _ in range(SUBSTEPS):
                d.qfrc_applied[:] = 0; d.qfrc_applied[self.vadr] = tau
                mujoco.mj_step(self.model, d)
            d.xfrc_applied[self.pen_body, :3] = 0
            self.k += 1
        return self.contact_norms()


class Episode:
    def __init__(self, r, e, rng, noise_t, noise_e, mu, rand=False, falign=None):
        scale, mass = float(r['obj_scale'][e]), float(r['obj_mass'][e])
        length = float(LEN_UNITS[r['asset_id'][e]] * scale)
        names = [str(x) for x in r['dof_names']]
        kw = dict(pen_scale=scale, pen_mass=mass, pen_length=length, term_length=length)
        if rand:
            mu = float(rng.uniform(*IG_RAND['friction']))
            self.env = PenSpinMJRand(None, names, friction=mu, rng=rng, **kw)
        else:
            self.env = PenSpinMJ(None, names, friction=mu, **kw)
        self.mu, self.env_kw, self.names, self.rand = mu, kw, names, rand
        self.fa = falign
        if falign is not None:
            self.fa_c = [np.zeros(32), np.zeros(32)]; self.fa_q = None; self.fa_last = np.zeros(32)
            self.aligned_hist = np.zeros((30, 32), np.float32)
        o = r['init_obj'][e]
        self.env.reset(r['init_q'][e], o[:3], o[3:7])
        self.oracle = None
        if isinstance(falign, str) and falign.startswith('oracle:'):
            self.oracle = make_oracle_target(self, falign.split(':', 1)[1])
            self.oracle.reset(r['init_q'][e], o[:3], o[3:7])  # bookkeeping; state is overwritten every step
        self.ob = TeacherObs(r['init_q'][e], r['in_obs'][e, 0], r['in_priv'][e, 0], r['obj_point_cloud_local'][e], scale, mass,
                             mu, float(r['obj_restitution'][e]), rng, obs_noise_t=noise_t, obs_noise_e=noise_e)
        self.rng = rng
        self.obs, self.priv, self.pc = r['in_obs'][e, 0], r['in_priv'][e, 0].copy(), r['in_pc'][e, 0]
        self.priv[5] = mu  # step-0 priv friction (gen_init writes the pool friction)
        self.target = r['init_q'][e].astype(float).copy()
        self.prev_quat = o[3:7]
        self.ends_half = 0.52 * scale / 2
        f = self._ends(o[:3], o[3:7]); self.ends = [f, f, f]
        self.t, self.rot_reward, self.rot_rad, self.on, self.ep = 0, 0.0, 0.0, 0, e

    def _ends(self, pos, quat):
        ax = quat_apply(np.asarray(quat, float), np.array([0.0, 0.0, self.ends_half]))
        e1, e2 = pos - ax - HAND_ROOT, pos + ax - HAND_ROOT
        e1 = e1 + (self.rng.random(3) - 0.5) * 0.08; e2 = e2 + (self.rng.random(3) - 0.5) * 0.08
        return np.concatenate([e1, e2])

    def _oracle_step(self):
        S, T = self.env, self.oracle
        T.data.qpos[:] = S.data.qpos; T.data.qvel[:] = S.data.qvel; T.data.qacc_warmstart[:] = S.data.qacc_warmstart
        mujoco.mj_forward(T.model, T.data)
        if self.rand:
            T.kp, T.kd, T.act_e, T.force = S.kp, S.kd, S.act_e, S.force.copy()
            T.rng = copy.deepcopy(S.rng)  # same action-noise / force draws inside this control step
        return np.asarray(T.control_step(self.target), float)

    def _align(self, cn, q, a, pred=None):
        if pred is None:
            c = np.log1p(cn / CONTACT_THRESH)
            qp = q if self.fa_q is None else self.fa_q
            pred = falign_predict(self.fa, np.concatenate([c, self.fa_c[0], self.fa_c[1], q, qp, self.target, a])).astype(float)
            self.fa_c = [c, self.fa_c[0]]; self.fa_q = q.copy()
        lat = (self.rng.random(32) < LATENCY).astype(float)
        self.fa_last = self.fa_last * lat + pred * (1 - lat)
        mask = (self.rng.random(32) >= DROPOUT).astype(float)
        sensed = np.where(self.fa_last > 0.1, mask * self.fa_last, self.fa_last)
        self.aligned_hist = np.concatenate([self.aligned_hist[1:], sensed[None]]).astype(np.float32)

    def step(self, a):
        self.target = np.clip(self.target + ACTION_SCALE * np.asarray(a, float), IG_LOWER, IG_UPPER)
        cn_t = self._oracle_step() if self.oracle is not None else None  # before the source step (uses a copy of its rng)
        cn = self.env.control_step(self.target)
        if cn_t is not None:
            self._align(None, None, None, pred=(cn_t >= CONTACT_THRESH).astype(float))
        elif self.fa is not None:
            self._align(np.asarray(cn, float), self.env.q(), np.clip(np.asarray(a, float), -1, 1))
        self.on += int((np.asarray(cn)[KEEP] >= CONTACT_THRESH).sum())
        pose = self.env.pen_pose(); ft = self.env.fingertips()
        self.obs, self.priv, self.pc, angvel = self.ob.update(self.env.q(), self.target, cn, ft, pose[:3], pose[3:7], self.prev_quat)
        self.prev_quat = pose[3:7]
        vz = float(angvel[2]); self.rot_reward += float(np.clip(vz, -0.5, 0.5)); self.rot_rad += vz * CONTROL_DT
        self.ends = self.ends[1:] + [self._ends(pose[:3], pose[3:7])]
        self.t += 1
        zmin, zmax = self.env.pen_ends_z()
        fell = pose[2] < RESET_Z or zmin < END_Z[0] or zmax > END_Z[1]
        if fell or self.t >= T_MAX:
            return {'episode': self.ep, 'steps': self.t - 1 if fell else self.t, 'rot_reward': self.rot_reward,
                    'rot_rad': self.rot_rad, 'contact_on_rate': self.on / (31 * self.t)}
        return None


def worker(conn, init_npz, k, mode, seed, noise_t, noise_e, mu, teacher_npz, episodes=None, rand=False, falign=None):
    """mode 'train': slots draw random states from init_npz forever. mode 'eval': slots run the given episode ids
    in order (per-episode RNG seed*100000+e, so results do not depend on slot assignment), then go idle."""
    r = dict(np.load(init_npz)); teacher = TeacherNP(teacher_npz)
    pool_rng = np.random.default_rng(seed)
    queue = list(episodes) if episodes is not None else None

    def new_episode():
        if mode == 'train':
            e = int(pool_rng.integers(len(r['obj_scale'])))
            return Episode(r, e, np.random.default_rng(pool_rng.integers(2**63)), noise_t, noise_e, mu, rand, falign)
        if not queue:
            return None
        e = queue.pop(0)
        return Episode(r, e, np.random.default_rng(seed * 100000 + e), noise_t, noise_e, mu)

    slots = [new_episode() for _ in range(k)]

    def pack():
        act = np.array([s is not None for s in slots])
        z = lambda shape: np.zeros(shape, np.float32)  # noqa: E731
        obs = np.stack([s.obs if s else z(96) for s in slots]).astype(np.float32)
        priv = np.stack([s.priv if s else z(61) for s in slots]).astype(np.float32)
        pc = np.stack([s.pc if s else z((100, 3)) for s in slots]).astype(np.float32)
        out = {'active': act, 'obs': obs,
               'proprio': np.stack([s.ob.proprio_hist if s else z((30, 32)) for s in slots]).astype(np.float32),
               'tactile': np.stack([(s.aligned_hist if s.fa is not None else s.ob.tactile_hist) if s else z((30, 32))
                                    for s in slots]).astype(np.float32),
               'ends': np.stack([np.stack(s.ends) if s else z((3, 6)) for s in slots]).astype(np.float32),
               'teacher': teacher.act(obs, priv, pc).astype(np.float32)}
        return out

    conn.send(pack())
    while True:
        cmd, actions = conn.recv()
        if cmd == 'close':
            break
        finished = []
        for i, s in enumerate(slots):
            if s is None:
                continue
            res = s.step(actions[i])
            if res is not None:
                finished.append(res)
                slots[i] = new_episode()
        out = pack(); out['finished'] = finished
        conn.send(out)
    conn.close()


class VecMJ:
    def __init__(self, init_npz, n_workers, k, mode, seed, teacher_npz, noise_t=0.01, noise_e=0.02, mu=1.0, episodes=None, rand=False, falign=None):
        assert not (rand and mode != 'train'), "randomization is for training only"
        assert not (falign and mode != 'train'), "contact alignment is for training only (deployment sees real contacts)"
        fa = (falign if falign.startswith('oracle:') else load_falign(falign)) if falign else None
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe()
            eps = None if episodes is None else episodes[w::n_workers]
            wseed = seed * 1000 + w if mode == 'train' else seed  # eval: per-episode RNG must not depend on the worker
            p = ctx.Process(target=worker, args=(b, init_npz, k, mode, wseed, noise_t, noise_e, mu, teacher_npz, eps, rand, fa), daemon=True)
            p.start(); self.conns.append(a); self.procs.append(p)
        self.k = k
        self.last = self._gather([c.recv() for c in self.conns])

    @staticmethod
    def _gather(outs):
        g = {key: np.concatenate([o[key] for o in outs]) for key in outs[0] if key != 'finished'}
        g['finished'] = [f for o in outs for f in o.get('finished', [])]
        return g

    def step(self, actions):
        actions = np.asarray(actions, np.float32)
        for w, c in enumerate(self.conns):
            c.send(('step', actions[w * self.k:(w + 1) * self.k]))
        self.last = self._gather([c.recv() for c in self.conns])
        return self.last

    def close(self):
        for c in self.conns:
            c.send(('close', None))
        for p in self.procs:
            p.join(timeout=5)
