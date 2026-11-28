"""PenSpin-official-style replay demos in MuJoCo (target M) for the fine-tuning baseline.

Open-loop replay as tools/collect_replays_mj.py (the record's joint targets from its initial state, pen length and termination
of closed_loop.py penlen=ig), but each attempt stores what finetune_student.py reads, in collect_oracle.py's format: the
student's inputs before every action (obs96, proprio_hist, tactile_hist, built from the MuJoCo state) and the replayed oracle
action as the label. This is PenSpin's real-world recipe (replay oracle actions, keep successful attempts, fine-tune on the
observations seen during the replay); the success filter is applied later by finetune_student.py (thresh=...).
usage: collect_replay_demos_mj.py <record.npz> <out.npz> [episodes=a:b] [friction=1.0] [seed=0]"""
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mj_env import PenSpinMJ  # noqa: E402
from teacher_np import TeacherObs, CONTROL_DT  # noqa: E402
from closed_loop_mj import URDF, RESET_Z, END_Z  # noqa: E402


def main(record, out, episodes=None, friction='1.0', seed='0'):
    r = dict(np.load(record)); names = [str(x) for x in r['dof_names']]
    n = len(r['lengths']); a, b = (int(x) for x in episodes.split(':')) if episodes else (0, n)
    mu = float(friction); rng = np.random.default_rng(int(seed))
    scale = r['obj_scale'].astype(float); pc_local = r['obj_point_cloud_local']
    pen_lens = np.round((pc_local[..., 2].max(1) - pc_local[..., 2].min(1)) / scale, 2) * scale; term = 0.52 * scale[-1]
    keep = {k: [] for k in ('episode', 'ig_steps', 'steps', 'n_frames', 'rot_rad', 'rot_reward')}
    fr = {k: [] for k in ('obs', 'proprio_hist', 'tactile_hist', 'action')}
    t0 = time.time()
    for e in range(a, b):
        L = int(r['lengths'][e])
        if L < 1:  # same attempts as collect_replays_mj.py
            continue
        env = PenSpinMJ(URDF, names, pen_scale=float(scale[e]), pen_mass=float(r['obj_mass'][e]), friction=mu,
                        pen_length=float(pen_lens[e]), term_length=term)
        o = r['init_obj'][e]
        env.reset(r['init_q'][e], o[:3], o[3:7], r['init_qd'][e], o[7:10], o[10:13])
        init_pose = r['in_obs'][e, 1, :16] if L > 1 else r['init_q'][e]
        ob = TeacherObs(init_pose, r['in_obs'][e, 0], r['in_priv'][e, 0], pc_local[e], float(scale[e]), float(r['obj_mass'][e]),
                        mu, float(r['obj_restitution'][e]), rng, obs_noise_t=0.01, obs_noise_e=0.02)
        obs = r['in_obs'][e, 0]; prev = o[3:7]; rot_rad = rot_reward = 0.0; steps = L; frames = 0
        for t in range(L):
            fr['obs'].append(np.asarray(obs, np.float32)); fr['proprio_hist'].append(ob.proprio_hist.copy())
            fr['tactile_hist'].append(ob.tactile_hist.copy())
            fr['action'].append(np.clip(r['action'][e, t], -1, 1).astype(np.float32)); frames += 1
            cn = env.control_step(r['target'][e, t]); pose = env.pen_pose()
            obs, _, _, angvel = ob.update(env.q(), r['target'][e, t], cn, env.fingertips(), pose[:3], pose[3:7], prev)
            prev = pose[3:7]; vz = float(angvel[2]); rot_rad += vz * CONTROL_DT; rot_reward += float(np.clip(vz, -0.5, 0.5))
            zmin, zmax = env.pen_ends_z()
            if pose[2] < RESET_Z or zmin < END_Z[0] or zmax > END_Z[1]:
                steps = t
                break
        env.close()
        row = dict(episode=e, ig_steps=L, steps=steps, n_frames=frames, rot_rad=rot_rad, rot_reward=rot_reward)
        for k, v in row.items():
            keep[k].append(v)
        print(json.dumps({**row, 'wall_s': round(time.time() - t0, 1)}), flush=True)
    np.savez_compressed(out, record=str(record), friction=mu, **{k: np.array(v, np.float32) for k, v in fr.items()},
                        **{k: np.array(v) for k, v in keep.items()})
    print('REPLAY_DEMOS_DONE', out, len(keep['episode']), 'frames', len(fr['action']), flush=True)


if __name__ == '__main__':
    kv = dict(x.split('=', 1) for x in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], **kv)
