"""Paired contact data for the contact alignment model f, source = default MuJoCo, target = MuJoCo with a contact override.

Step-wise resync, as the author's collect_pairs (Isaac Gym -> target): a policy runs in the SOURCE env (mj_vec.Episode,
optionally with the training randomization). Before every control step the TARGET env (same pen, friction, PD gains,
action-noise offset, pen force state; only geom solref/solimp differ) is set to the source state (qpos, qvel, solver
warmstart) and both take one control step with the same joint target and the same random draws (per-substep action
noise and pen forces come from a copy of the source generator). The pair (source |F|, target |F|) then differs only by
the contact model, not by trajectory drift.

Output keys match train_f.py: split, episode, t, ig_contact (source |F|, 32), resync_contact (target |F|, 32), q (after
the step), target, action (clamped), plus pen_pos_err (always 0 before the step; kept for format) and the policy name.

usage: collect_pairs_mm.py <pool.npz> <out.npz> target="solimp=0.5,0.95,0.005" split=train policy=teacher|<ckpt>
       episodes=100 seed=1 [rand=1] [workers=4] [ep_offset=0]
"""
import copy
import sys
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'tools'))  # mj_env, teacher_np, student_policy
import mj_env  # noqa: E402
from mj_vec import Episode, PenSpinMJRand, PenSpinMJ  # noqa: E402
from dagger_mj import TEACHER  # noqa: E402


def parse_override(spec):
    out = {}
    for part in [p for p in spec.split(';') if p]:
        k, v = part.split('=', 1)
        out[k] = [float(x) for x in v.split(',')]
        if k == 'solimp' and len(out[k]) == 3:
            out[k] += [0.5, 2.0]
    return out


def make_target(ep, override):
    saved = dict(mj_env.CONTACT_OVERRIDE)
    mj_env.CONTACT_OVERRIDE.clear(); mj_env.CONTACT_OVERRIDE.update(override)
    try:
        if ep.rand:
            return PenSpinMJRand(None, ep.names, friction=ep.mu, rng=np.random.default_rng(0), **ep.env_kw)
        return PenSpinMJ(None, ep.names, friction=ep.mu, **ep.env_kw)
    finally:
        mj_env.CONTACT_OVERRIDE.clear(); mj_env.CONTACT_OVERRIDE.update(saved)


def run_episode(args):
    pool, e, seed, policy, target_spec, rand = args
    import torch
    torch.set_num_threads(1)
    r = dict(np.load(pool))
    assert not mj_env.CONTACT_OVERRIDE, 'source must be default MuJoCo (unset MJ_CONTACT)'
    ep = Episode(r, e, np.random.default_rng(seed), 0.01, 0.02, 1.0, rand)
    S, T = ep.env, make_target(ep, parse_override(target_spec))
    T.reset(r['init_q'][e], r['init_obj'][e][:3], r['init_obj'][e][3:7])  # initialises bookkeeping; state is overwritten each step
    if policy == 'teacher':
        from teacher_np import TeacherNP
        teacher = TeacherNP(TEACHER)
        act = lambda: teacher.act(*(np.asarray(v, np.float32)[None] for v in (ep.obs, ep.priv, ep.pc)))[0]  # noqa: E731
    else:
        from render_mj import Policy
        pol = Policy(policy)
        act = lambda: pol.act(ep)  # noqa: E731
    rows = {k: [] for k in ('ig_contact', 'resync_contact', 'q', 'target', 'action')}
    orig = S.control_step

    def paired(target):
        T.data.qpos[:] = S.data.qpos; T.data.qvel[:] = S.data.qvel
        T.data.qacc_warmstart[:] = S.data.qacc_warmstart
        mujoco.mj_forward(T.model, T.data)
        if ep.rand:
            T.kp, T.kd, T.act_e, T.force = S.kp, S.kd, S.act_e, S.force.copy()
            T.rng = copy.deepcopy(S.rng)  # identical action-noise / force draws inside this control step
        cn_t = T.control_step(target)
        cn_s = orig(target)
        rows['ig_contact'].append(np.asarray(cn_s, np.float32)); rows['resync_contact'].append(np.asarray(cn_t, np.float32))
        rows['q'].append(S.q().astype(np.float32)); rows['target'].append(np.asarray(target, np.float32))
        return cn_s

    S.control_step = paired
    while True:
        a = np.clip(np.asarray(act(), float), -1, 1)
        rows['action'].append(a.astype(np.float32))
        if ep.step(a) is not None:
            break
    n = len(rows['q'])
    return {k: np.stack(v) for k, v in rows.items()} | {'t': np.arange(n), 'n': n}


def main(pool, out, target='solimp=0.5,0.95,0.005', split='train', policy='teacher', episodes=100, seed=1, rand=1,
         workers=4, ep_offset=0):
    import multiprocessing as mp
    episodes, seed, workers, ep_offset = int(episodes), int(seed), int(workers), int(ep_offset)
    n_pool = len(np.load(pool)['obj_scale'])
    rng = np.random.default_rng(seed)
    jobs = [(pool, int(rng.integers(n_pool)), int(rng.integers(2**62)), policy, target, bool(int(rand))) for _ in range(episodes)]
    with mp.get_context('spawn').Pool(workers) as p:
        res = p.map(run_episode, jobs, chunksize=1)
    d = {k: np.concatenate([x[k] for x in res]) for k in ('ig_contact', 'resync_contact', 'q', 'target', 'action', 't')}
    d['episode'] = np.concatenate([np.full(x['n'], ep_offset + i) for i, x in enumerate(res)])
    d['split'] = np.array([split] * len(d['t']))
    d['pool_index'] = np.array([j[1] for j in jobs]); d['target_spec'] = np.array(target); d['policy'] = np.array(policy)
    np.savez_compressed(out, **d)
    on = lambda c: float((c[:, [i for i in range(32) if i != 11]] >= 0.05).mean())  # noqa: E731
    print(f'{split}: {episodes} episodes, {len(d["t"])} steps, mean length {len(d["t"]) / episodes:.1f}; '
          f'on-rate source {on(d["ig_contact"]):.3f} target {on(d["resync_contact"]):.3f}', flush=True)


if __name__ == '__main__':
    kv = dict(a.split('=', 1) for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], **kv)
