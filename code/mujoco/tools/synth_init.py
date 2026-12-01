"""Initial states and rewards for MuJoCo training episodes (ppo_mj.py, eval_synth.py).

Two sources of initial states:
  * record specs (record_spec): step 0 of Isaac Gym record episodes, extracted by make_record_init.py (as mj_dagger.py);
  * synthetic specs (sample_spec), which need no Isaac Gym records: episodes start from PenSpin's own grasp cache
(isaac/cache/allegro_round_tip_thin/pencil/s029_50k.npy: 50k rows of [hand q (16, IG dof order), pen pos (3),
pen quat xyzw (4)]), sampled the way allegro_hand_hora.reset_idx does for the eval protocol
(scale 0.29, cylinder_pencil-5-7 = pen lengths 0.40/0.44/0.48/0.52 x scale, mass U(0.01, 0.02), restitution U(0, 1),
zero velocities, targets = grasp pose). MuJoCo friction is fixed to the target value (default 1.0, as target M).

Differences from the record-based evals (so numbers are NOT comparable to the repo's 30.2 / 32.66 / 41):
  * the step-0 teacher observation is the refilled history [grasp pose, grasp pose] x 3 (IG's first obs after a reset
    can contain stale frames from the previous episode, which the records capture);
  * initial states are fresh cache samples, not the IG episodes in evalFB / evalBT.
Cache rows are split once: rows [0, 40000) for training, [40000, 50000) for evaluation.
"""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'isaac'))
from mj_env import PenSpinMJ, IG_LOWER, IG_UPPER, HAND_POS, CONTROL_INV  # noqa: E402
from teacher_np import TeacherObs, ACTION_SCALE, CONTROL_DT, quat_apply  # noqa: E402
from closed_loop_mj import RESET_Z, END_Z  # noqa: E402
from penspin.utils.point_cloud_prep import sample_cylinder  # noqa: E402

# Isaac Gym dof order: index (0-3), thumb (12-15), middle (4-7), ring (8-11); matches IG_LOWER/IG_UPPER and FINGERTIPS
DOF_NAMES = [f'joint_{i}.0' for i in (0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7, 8, 9, 10, 11)]
CACHE = HERE.parent / 'isaac/cache/allegro_round_tip_thin/pencil/s029_50k.npy'
SCALE, PEN_RADIUS, IG_PEN_LENGTH = 0.29, 0.04, 0.52  # IG scalars (last loaded asset) used for termination and ends
LENGTH_RATIOS = (0.40, 0.44, 0.48, 0.52)
TRAIN_ROWS, EVAL_ROWS = (0, 40000), (40000, 50000)
T_MAX = 400

_cache = None


def cache():
    global _cache
    if _cache is None:
        _cache = np.load(CACHE)
    return _cache


def sample_spec(rng, split):
    """One episode's initial-state spec (all randomness drawn here, so specs can be saved and replayed)."""
    lo, hi = TRAIN_ROWS if split == 'train' else EVAL_ROWS
    return {'row': int(rng.integers(lo, hi)), 'ratio': float(rng.choice(LENGTH_RATIOS)),
            'mass': float(rng.uniform(0.01, 0.02)), 'restitution': float(rng.uniform(0, 1)),
            'seed': int(rng.integers(1 << 31))}


_records = {}


def record_init(path):
    """Step-0 initial states extracted from Isaac Gym records by make_record_init.py."""
    if path not in _records:
        _records[path] = dict(np.load(path))
    return _records[path]


def record_spec(rng, path):
    return {'rec_file': str(path), 'rec': int(rng.integers(len(record_init(path)['scale']))), 'seed': int(rng.integers(1 << 31))}


def eval_specs(seed, n=64):
    rng = np.random.default_rng(seed)
    return [sample_spec(rng, 'eval') for _ in range(n)]


class Episode:
    """A MuJoCo episode in the IG observation pipeline (TeacherObs), started from a grasp-cache state."""

    def __init__(self, spec, friction=1.0, noise_t=0.01, noise_e=0.02):
        if 'rec' in spec:
            return self._init_record(spec, friction, noise_t, noise_e)
        self.scale = SCALE
        c = cache()[spec['row']]
        self.rng = np.random.default_rng(spec['seed'])
        q0, pos, quat = c[:16].astype(float), c[16:19].astype(float), c[19:23].astype(float)
        self.length = spec['ratio'] * SCALE
        self.env = PenSpinMJ(None, DOF_NAMES, pen_scale=SCALE, pen_mass=spec['mass'], friction=friction,
                             pen_length=self.length, term_length=IG_PEN_LENGTH * SCALE)
        self.env.reset(q0, pos, quat)
        np.random.seed(spec['seed'] % (1 << 32))  # sample_cylinder uses the global numpy RNG
        self.pc_local = sample_cylinder(spec['ratio'] / 0.08) * PEN_RADIUS * 2 * SCALE
        obs0 = np.tile(np.concatenate([q0, q0]), 3)
        priv0 = np.concatenate([pos, [SCALE, spec['mass'], friction], np.zeros(3), quat, np.zeros(3),
                                np.ravel(self.env.fingertips()), [spec['restitution']], np.zeros(32)])
        self.ob = TeacherObs(q0, obs0, priv0, self.pc_local, SCALE, spec['mass'], friction, spec['restitution'],
                             self.rng, obs_noise_t=noise_t, obs_noise_e=noise_e)
        self.obs, self.priv = obs0.astype(np.float32), priv0.astype(np.float32)
        self.pc = (quat_apply(quat, self.pc_local) + pos).astype(np.float32)
        self.target = q0.copy()
        self.prev_quat = quat
        self.init_q, self.prev_pos = q0.copy(), np.asarray(pos, float)
        self.t = 0
        self.hand = np.asarray(HAND_POS, float)

    def _init_record(self, spec, friction, noise_t, noise_e):
        """Start from step 0 of an Isaac Gym record episode, as mj_dagger.py / closed_loop_mj.py do."""
        r = record_init(spec['rec_file']); e = spec['rec']
        self.rng = np.random.default_rng(spec['seed'])
        self.scale = float(r['scale'][e]); o = r['init_obj'][e].astype(float)
        self.env = PenSpinMJ(None, [str(x) for x in r['dof_names']], pen_scale=self.scale, pen_mass=float(r['mass'][e]),
                             friction=friction, pen_length=float(r['pen_length'][e]), term_length=float(r['term_length'][e]))
        self.env.reset(r['init_q'][e], o[:3], o[3:7], r['init_qd'][e], o[7:10], o[10:13])
        self.pc_local = r['pc_local'][e]
        self.ob = TeacherObs(r['init_pose'][e], r['obs0'][e], r['priv0'][e], self.pc_local, self.scale, float(r['mass'][e]),
                             friction, float(r['restitution'][e]), self.rng, obs_noise_t=noise_t, obs_noise_e=noise_e)
        self.obs, self.priv, self.pc = r['obs0'][e].astype(np.float32), r['priv0'][e].astype(np.float32), r['pc0'][e].astype(np.float32)
        self.target = r['init_target'][e].astype(float)
        self.prev_quat = o[3:7]
        self.init_q, self.prev_pos = r['init_q'][e].astype(float), o[:3].copy()
        self.t = 0
        self.hand = np.asarray(HAND_POS, float)

    def ends(self):
        """Pen endpoints relative to the hand root with IG's +-pen_radius uniform noise (estimator label)."""
        p = self.env.pen_pose(); off = np.array([0, 0, IG_PEN_LENGTH / 2 * self.scale])
        e1 = p[:3] + quat_apply(p[3:7], -off) - self.hand + (self.rng.random(3) - 0.5) * (2 * PEN_RADIUS)
        e2 = p[:3] + quat_apply(p[3:7], off) - self.hand + (self.rng.random(3) - 0.5) * (2 * PEN_RADIUS)
        return np.concatenate([e1, e2])

    def step(self, action):
        """Apply a clamped action. Returns (rotation reward, done, info)."""
        self.target = np.clip(self.target + ACTION_SCALE * np.clip(action, -1, 1), IG_LOWER, IG_UPPER)
        # = env.control_step, also keeping the last substep's torque and finite-difference joint velocity (IG reward inputs)
        env = self.env; tgt = np.clip(self.target, IG_LOWER, IG_UPPER)
        env.q_prev = env.q()
        for _ in range(CONTROL_INV):
            vel_last = (env.q() - env.q_prev) / env.dt
            tau_last = env.physics_step(tgt)
        cn = env.contact_norms()
        pose = self.env.pen_pose()
        self.obs, self.priv, self.pc, angvel = self.ob.update(self.env.q(), self.target, cn, self.env.fingertips(),
                                                              pose[:3], pose[3:7], self.prev_quat)
        self.prev_quat = pose[3:7]
        self.t += 1
        zmin, zmax = self.env.pen_ends_z()
        fell = bool(pose[2] < RESET_Z or zmin < END_Z[0] or zmax > END_Z[1])
        info = {'angvel_z': float(angvel[2]), 'pen_pos': pose[:3], 'pen_pos_prev': self.prev_pos, 'z_extent': zmax - zmin,
                'q': self.env.q(), 'init_q': self.init_q, 'tau_last': tau_last, 'vel_last': vel_last, 'pc': self.pc}
        self.prev_pos = pose[:3].copy()
        return float(np.clip(angvel[2], -0.5, 0.5)), fell, self.t >= T_MAX, info


# PenSpin teacher reward (allegro_hand_hora.compute_reward, configs/task/AllegroHandHora.yaml scales, rotation axis +z,
# reset_height_threshold 0.605 as in the eval protocol)
TEACHER_REWARD_SCALES = dict(rotate=1.0, obj_linvel=-0.3, pose_diff=-0.1, torque=-0.1, work=-1.0, z_dist=-1.0,
                             position=-0.1, rotate_penalty=-0.3)
ANGVEL_PENALTY_THRES, RESET_Z_THRESHOLD = 1.0, 0.605


def teacher_reward(info):
    """Returns (total, components) for one control step, from Episode.step's info."""
    vz = info['angvel_z']
    pc_z = np.asarray(info['pc'])[:, 2]
    z_dist = float(pc_z.max() - pc_z.min()); z_dist = 0.0 if z_dist <= 0.03 else z_dist
    p = np.asarray(info['pen_pos'])
    c = {'rotate': float(np.clip(vz, -0.5, 0.5)),
         'rotate_penalty': max(vz - ANGVEL_PENALTY_THRES, 0.0),
         'obj_linvel': float(np.abs((p - info['pen_pos_prev']) / CONTROL_DT).sum()),
         'pose_diff': float(((info['q'] - info['init_q']) ** 2).sum()),
         'torque': float((info['tau_last'] ** 2).sum()),
         'work': float((np.abs(info['tau_last']) * np.abs(info['vel_last'])).sum() ** 2),
         'z_dist': z_dist,
         'position': float(p[0] ** 2 + p[1] ** 2 + (p[2] - (RESET_Z_THRESHOLD + 0.01)) ** 2)}
    return sum(TEACHER_REWARD_SCALES[k] * v for k, v in c.items()), c
