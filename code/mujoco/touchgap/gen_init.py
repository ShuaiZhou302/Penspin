"""Synthetic Isaac-Gym-style initial states for MuJoCo-only experiments (no Isaac Gym record needed).

Mimics penspin/tasks/allegro_hand_hora.py (_create_envs + reset_idx) with the teacher config of
scripts/train_teacher.sh (randomizeScaleList=[0.28,0.29], grasp_cache_name=allegro_round_tip_thin, cylinder_pencil-5-7):
  env i: scale ~ U(list[i%2] +- 0.025); pencil asset uniform over 4 lengths (0.40/0.44/0.48/0.52 x scale);
  mass ~ U(0.01, 0.02); restitution ~ U(0, 1); friction = given mu (eval protocol, as closed_loop friction=<mu>);
  grasp = random row of cache s0{28,29}_50k.npy (16 q in IG DOF order + pen pos3 + quat4 xyzw), pose noise 0;
  point cloud = sample_cylinder(h) * 0.08 * scale (100 points), sampled once per asset like IG.
Writes an npz with the record keys that closed_loop_mj.py reads. The step-0 observation is the reset observation:
obs96 = 3 x [init_q, init_q]; priv61 = [pos, scale, mass, friction, com 0, quat, angvel 0, fingertips, restitution, tactile 0].
Fingertip positions come from MuJoCo forward kinematics at the grasp pose.
NOT identical to the original records (different random draws, COM randomization not modeled, obs-noise RNG differs),
so numbers are comparable only to other runs on these synthetic states.

usage: PENSPIN_UPSTREAM=<PenSpin checkout> gen_init.py <out.npz> <n> <seed> [mu=1.0]
       (data/init_s4{2,3,4}.npz here = gen_init.py <out> 64 {42,43,44}; training pool = gen_init.py data/pool_train.npz 4096 1000)
"""
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'tools'))  # mj_env, teacher_np, student_policy
from mj_env import PenSpinMJ  # noqa: E402

ROOT = Path(os.environ.get('PENSPIN_UPSTREAM', 'upstream'))  # original PenSpin checkout (grasp cache); only gen_init needs it
# IG DOF order (HORA convention: index 0-3, thumb 12-15, middle 4-7, ring 8-11); matches IG_LOWER/IG_UPPER in mj_env
DOF_NAMES = [f'joint_{j}.0' for j in (0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7, 8, 9, 10, 11)]
SCALES = [0.28, 0.29]
LEN_UNITS = [5.0, 5.5, 6.0, 6.5]  # size_info[0]; length = units * 0.08


def sample_cylinder(h, rng, num_points=100, num_circle_points=15, side_points=70):
    pcs = np.zeros((num_points, 3))
    for k, z in ((0, 0.5 * h), (1, -0.5 * h)):
        r = np.sqrt(rng.random(num_circle_points)); th = rng.random(num_circle_points) * 2 * np.pi
        sl = slice(k * num_circle_points, (k + 1) * num_circle_points)
        pcs[sl, 0] = r * np.cos(th) * 0.5; pcs[sl, 1] = r * np.sin(th) * 0.5; pcs[sl, 2] = z
    vec = rng.random((side_points, 2)) - 0.5
    vec /= np.linalg.norm(vec, axis=1, keepdims=True); vec *= 0.5
    pcs[2 * num_circle_points:, :2] = vec
    pcs[2 * num_circle_points:, 2] = h * (rng.random(side_points) - 0.5)
    return pcs


def main(out, n, seed, mu=1.0):
    rng = np.random.default_rng(seed)
    cache = {s: np.load(ROOT / f'cache/allegro_round_tip_thin/pencil/s0{int(round(s * 100))}_50k.npy') for s in SCALES}
    asset_pc = [sample_cylinder(u, rng) * 0.08 for u in LEN_UNITS]
    T = 400
    rec = {k: [] for k in ('obj_scale', 'obj_mass', 'obj_friction', 'obj_restitution', 'init_q', 'init_obj',
                           'obj_point_cloud_local', 'in_obs', 'in_priv', 'in_pc', 'asset_id')}
    for i in range(n):
        base = SCALES[i % 2]
        scale = rng.uniform(base - 0.025, base + 0.025)
        a = int(rng.integers(4)); mass = rng.uniform(0.01, 0.02); rest = rng.uniform(0, 1)
        g = cache[base][rng.integers(len(cache[base]))].astype(float)
        q, pos, quat = g[:16], g[16:19], g[19:23] / np.linalg.norm(g[19:23])
        pc_local = asset_pc[a] * scale
        env = PenSpinMJ(None, DOF_NAMES, pen_scale=scale, pen_mass=mass, friction=mu, pen_length=LEN_UNITS[a] * 0.08 * scale)
        env.reset(q, pos, quat)
        ft = env.fingertips().ravel()
        obs96 = np.tile(np.concatenate([q, q]), 3)
        priv = np.concatenate([pos, [scale, mass, mu], np.zeros(3), quat, np.zeros(3), ft, [rest], np.zeros(32)])
        from teacher_np import quat_apply
        pc = quat_apply(quat, pc_local) + pos
        for k, v in (('obj_scale', scale), ('obj_mass', mass), ('obj_friction', mu), ('obj_restitution', rest),
                     ('init_q', q), ('init_obj', np.concatenate([pos, quat, np.zeros(6)])), ('obj_point_cloud_local', pc_local),
                     ('in_obs', obs96[None]), ('in_priv', priv[None]), ('in_pc', pc[None]), ('asset_id', a)):
            rec[k].append(v)
    rec = {k: np.asarray(v, np.float32 if k != 'asset_id' else np.int64) for k, v in rec.items()}
    rec['init_qd'] = np.zeros((n, 16), np.float32)
    rec['init_target'] = rec['init_q'].copy()
    rec['dof_names'] = np.array(DOF_NAMES)
    rec['lengths'] = np.ones(n, np.int64)          # no IG episode to compare against
    rec['rot_rad'] = np.zeros((n, 1), np.float32)
    rec['target'] = np.zeros((n, T, 1), np.float32)  # only shape[1] (= episode cap) is read
    np.savez_compressed(out, **rec)
    print('wrote', out, n, 'states; scales', np.round(rec['obj_scale'][:4], 3), 'assets', np.bincount(rec['asset_id'], minlength=4))


if __name__ == '__main__':
    kv = dict(a.split('=', 1) for a in sys.argv[4:])
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(kv.get('mu', 1.0)))
