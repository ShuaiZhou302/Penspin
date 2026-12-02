"""Per-finger posture / 'rebound' statistics of MuJoCo closed-loop rollouts (step 0 of the finger-constraint study).

Runs code/mujoco/tools/render_rollouts_mj.rollouts (the closed_loop_mj.py loop, same RNG) for each policy on one record and
eval seed, then reports per finger (index / middle / ring / thumb):
  dev        mean ||q_f - q_f,init|| (rad, L2 over the finger's 4 joints; q_init = hand joints at reset, as pose_diff in IG)
  contact    fraction of steps with any FSR of that finger in contact (pen-total channel link_13.0_fsr excluded)
  dev_free   mean ||q_f - q_f,init|| over steps when the finger is NOT in contact  ("does it spring back after pushing")
  near_limit fraction of joint-steps beyond 90 % of the joint's half range from the range centre
plus action rate mean ||a_t - a_{t-1}||, action magnitude mean ||a_t||, and per-step magnitudes of candidate reward terms:
  rebound = sum_f (1 - c_f) ||q_f - q_f,init||^2,  limit = sum_j relu(|q_j - mid_j| / half_j - 0.9)^2,
  pose_diff (existing IG term) = ||q - q_init||^2,  rot = clip(angvel_z, -0.5, 0.5) per step.
usage (from code/mujoco, penspin-mj env, CPU): python ../student/runs/review/finger_naturalness.py <record.npz> <seed> <n_eps> <out.json> <label>=<ckpt|teacher>[@<mode>] ...
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

TOOLS = Path(__file__).resolve().parents[3] / 'mujoco' / 'tools'
sys.path.insert(0, str(TOOLS))
from render_rollouts_mj import rollouts  # noqa: E402
from mj_env import IG_LOWER, IG_UPPER, SENSOR_NAMES, PEN_SENSOR  # noqa: E402
from teacher_np import CONTROL_DT  # noqa: E402

FINGER_DOFS = {'index': [0, 1, 2, 3], 'thumb': [4, 5, 6, 7], 'middle': [8, 9, 10, 11], 'ring': [12, 13, 14, 15]}  # record dof order


def finger_of_link(k):
    return 'index' if k < 4 else 'middle' if k < 8 else 'ring' if k < 12 else 'thumb'


SENSOR_FINGER = {}
for i, n in enumerate(SENSOR_NAMES):
    if n == PEN_SENSOR:
        continue
    SENSOR_FINGER.setdefault(finger_of_link(int(float(n.split('_')[1]))), []).append(i)
LO, HI = np.array(IG_LOWER), np.array(IG_UPPER)
MID, HALF = (LO + HI) / 2, (HI - LO) / 2


def job(args):
    record, seed, n_eps, label, spec, teacher_npz = args
    r = dict(np.load(record))
    names = [str(x) for x in r['dof_names']]
    ckpt, mode = (spec.rsplit('@', 1) + ['proprio_tactile_ends_est'])[:2]
    runs = rollouts(r, names, ckpt, int(seed), int(n_eps) - 1, mode, teacher_npz)
    acc = {k: [] for k in ('rebound', 'limit', 'pose_diff', 'act_rate', 'act_mag')}
    fin = {f: {'dev': [], 'contact': [], 'dev_free': [], 'near_limit': []} for f in FINGER_DOFS}
    hold, rot = [], []
    for ep in runs:
        q = ep['q'][1:]; c = ep['contact'][1:]; a = ep['act']; q0 = ep['init_q']
        n = min(len(q), len(c), len(a))
        q, c, a = q[:n], c[:n], a[:n]
        hold.append(ep['steps'] * CONTROL_DT); rot.append(ep['rot_reward'] / max(1, n))
        reb = np.zeros(n)
        for f, d in FINGER_DOFS.items():
            dev = np.linalg.norm(q[:, d] - q0[d], axis=1)
            cf = c[:, SENSOR_FINGER[f]].any(1)
            fin[f]['dev'] += dev.tolist(); fin[f]['contact'] += cf.astype(float).tolist()
            fin[f]['dev_free'] += dev[~cf].tolist()
            fin[f]['near_limit'] += (np.abs(q[:, d] - MID[d]) / HALF[d] > 0.9).astype(float).ravel().tolist()
            reb += (~cf) * dev ** 2
        acc['rebound'] += reb.tolist()
        acc['limit'] += (np.clip(np.abs(q - MID) / HALF - 0.9, 0, None) ** 2).sum(1).tolist()
        acc['pose_diff'] += ((q - q0) ** 2).sum(1).tolist()
        acc['act_mag'] += np.linalg.norm(a, axis=1).tolist()
        acc['act_rate'] += np.linalg.norm(np.diff(a, axis=0), axis=1).tolist() if n > 1 else []
    m = lambda v: float(np.mean(v)) if len(v) else float('nan')
    return label, {'spec': spec, 'episodes': len(runs), 'hold_s': m(hold), 'rot_per_step': m(rot),
                   **{k: m(v) for k, v in acc.items()},
                   'fingers': {f: {k: m(v) for k, v in d.items()} for f, d in fin.items()}}


if __name__ == '__main__':
    record, seed, n_eps, out = sys.argv[1:5]
    teacher_npz = str(Path('assets/teacher_705613.npz').resolve())
    jobs = [(record, seed, n_eps, *p.split('=', 1), teacher_npz) for p in sys.argv[5:]]
    with Pool(len(jobs)) as pool:
        res = dict(pool.map(job, jobs))
    Path(out).write_text(json.dumps({'record': record, 'seed': int(seed), 'episodes': int(n_eps), 'results': res}, indent=1))
    print(json.dumps(res, indent=1)[:200])
