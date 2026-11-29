"""Dynamics-alignment targets: MuJoCo next states from Isaac Gym record states (experiment 1, step a).

For every step t of every episode of an Isaac Gym record, MuJoCo (target M, default parameters) is reset to the Isaac Gym
state before step t (init state for t=0, else q/qd/pen pose/pen velocity after step t-1) and then runs the recorded joint
targets target[t .. t+K-1] open loop (K = 5). The MuJoCo state after 1 and after K control steps is stored, together with
the start state and the targets, so an Isaac Gym harness can be reset to the same start state, stepped with the same
targets, and compared (no action noise, no random forces on either side).
State layout (29): q (16), qd (16 -> stored separately), pen pos (3), pen quat xyzw (4), pen linvel (3), pen angvel world (3).

usage: collect_nextstate_mj.py <record.npz> <out.npz> [K=5] [workers=12] [friction=1.0]
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mj_env import PenSpinMJ  # noqa: E402


def _state(env):
    d = env.data
    pose = env.pen_pose()
    lin = d.qvel[env.pv:env.pv + 3].copy()
    w, x, y, z = d.qpos[env.pq + 3:env.pq + 7]
    import mujoco
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.array([w, x, y, z], float)); R = R.reshape(3, 3)
    ang_world = R @ d.qvel[env.pv + 3:env.pv + 6]  # free-joint angular velocity is body-frame
    return np.concatenate([env.q(), d.qvel[env.vadr].copy(), pose, lin, ang_world])  # 16+16+7+3+3 = 45


def _episode(args):
    record, e, K, mu = args
    r = np.load(record)
    names = [str(x) for x in r['dof_names']]
    scale = r['obj_scale'].astype(float); pc = r['obj_point_cloud_local']
    pen_len = float(np.round((pc[e, :, 2].max() - pc[e, :, 2].min()) / scale[e], 2) * scale[e])
    L = int(r['lengths'][e])
    env = PenSpinMJ(None, names, pen_scale=float(scale[e]), pen_mass=float(r['obj_mass'][e]), friction=mu, pen_length=pen_len)
    o = r['init_obj'][e]
    s0, tg, s1, sK, valid = [], [], [], [], []
    for t in range(L):
        if t == 0:
            st = np.concatenate([r['init_q'][e], r['init_qd'][e], o[:7], o[7:10], o[10:13]])
        else:
            st = np.concatenate([r['q'][e, t - 1], r['qd'][e, t - 1], r['obj_pose'][e, t - 1], r['obj_vel'][e, t - 1]])
        kk = min(K, L - t)
        env.reset(st[:16], st[32:35], st[35:39], st[16:32], st[39:42], st[42:45])
        tgt = np.zeros((K, 16), np.float32); tgt[:kk] = r['target'][e, t:t + kk]
        out1 = outK = None
        for k in range(kk):
            env.control_step(tgt[k])
            if k == 0:
                out1 = _state(env)
            if k == kk - 1:
                outK = _state(env)
        s0.append(st); tg.append(tgt); s1.append(out1); sK.append(outK); valid.append(kk)
    return e, np.array(s0, np.float32), np.array(tg, np.float32), np.array(s1, np.float32), np.array(sK, np.float32), np.array(valid)


def main(record, out, K='5', workers='12', friction='1.0'):
    K, W, mu = int(K), int(workers), float(friction)
    r = np.load(record); n = len(r['lengths'])
    t0 = time.time()
    with Pool(W) as p:
        res = p.map(_episode, [(record, e, K, mu) for e in range(n) if int(r['lengths'][e]) > 0])
    res.sort(key=lambda x: x[0])
    ep = np.concatenate([np.full(len(x[1]), x[0]) for x in res])
    tt = np.concatenate([np.arange(len(x[1])) for x in res])
    s0, tg, s1, sK, kv = (np.concatenate([x[i] for x in res]) for i in range(1, 6))
    # IG's own next state after one step (from the record, includes IG action noise and random forces)
    ig1 = np.stack([np.concatenate([r['q'][e, t], r['qd'][e, t], r['obj_pose'][e, t], r['obj_vel'][e, t]]) for e, t in zip(ep, tt)]).astype(np.float32)
    np.savez_compressed(out, record=str(record), friction=mu, K=K, episode=ep, t=tt, state0=s0, targets=tg, mj_next1=s1,
                        mj_nextK=sK, k_valid=kv, ig_next1_record=ig1, obj_scale=r['obj_scale'], obj_mass=r['obj_mass'],
                        obj_friction=r['obj_friction'], obj_com=r['obj_com'], obj_restitution=r['obj_restitution'])
    d1 = s1[:, 32:35] - ig1[:, 32:35]
    print('NEXTSTATE_DONE', json.dumps({'out': out, 'states': int(len(ep)), 'episodes': len(res), 'wall_s': round(time.time() - t0, 1),
                                        'mj_vs_igrecord_q_err_med': float(np.median(np.abs(s1[:, :16] - ig1[:, :16]).max(1))),
                                        'mj_vs_igrecord_pen_pos_err_med_cm': float(np.median(np.linalg.norm(d1, axis=1)) * 100)}), flush=True)


if __name__ == '__main__':
    kv = dict(x.split('=', 1) for x in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], **kv)
