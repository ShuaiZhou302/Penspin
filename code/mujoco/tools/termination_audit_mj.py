"""How strict is the episode-end rule? Re-run the MuJoCo closed-loop eval with termination switched off.

Same loop, env, observation noise and RNG stream as closed_loop_mj.py (policy=student), but every episode runs the full
T = 400 control steps (20 s). Per episode it records:
  - the step at which the eval's rule (the Isaac Gym PenSpin task rule) would have ended it, and which part fired:
      'low'  : pen centre below z = 0.605 (reset_height_threshold),
      'tilt' : a pen end below z = 0.56 or above z = 0.71 (pen tipped over / pointing up or down);
  - the first step at which the pen has left the hand: pen centre below the hand root, z < 0.5 (our choice; there is
    no table in the scene, so a pen that leaves the hand keeps falling);
  - the rotation reward accumulated until each of the two ends (and over all 400 steps).
Up to the eval's end step everything is identical to closed_loop_mj.py (rew_rule reproduces its per-episode reward): the
observation-noise RNG is restored to its state at that step before the next episode, as if the episode had stopped there.
usage: termination_audit_mj.py <record.npz> <teacher.npz> <out.json> <seed> <ckpt>  (settings as run_matrix.sh)
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mj_env import PenSpinMJ, IG_LOWER, IG_UPPER  # noqa: E402
from teacher_np import TeacherObs, ACTION_SCALE, CONTROL_DT  # noqa: E402
from closed_loop_mj import RESET_Z, END_Z  # noqa: E402
from student_policy import StudentPolicy  # noqa: E402

OUT_OF_HAND_Z = 0.5


def main(record, teacher_npz, out, seed, ckpt):
    r = dict(np.load(record)); names = [str(x) for x in r['dof_names']]
    rng = np.random.default_rng(int(seed)); student = StudentPolicy(ckpt, 'proprio_tactile_ends_est')
    pc = r['obj_point_cloud_local']; scale = r['obj_scale'].astype(float)
    lens = np.round((pc[..., 2].max(1) - pc[..., 2].min(1)) / scale, 2) * scale; term = 0.52 * scale[-1]
    T = r['target'].shape[1]; eps = []
    for e in range(len(r['lengths'])):
        env = PenSpinMJ(None, names, pen_scale=float(scale[e]), pen_mass=float(r['obj_mass'][e]), friction=1.0,
                        pen_length=float(lens[e]), term_length=term)
        o = r['init_obj'][e]
        env.reset(r['init_q'][e], o[:3], o[3:7], r['init_qd'][e], o[7:10], o[10:13])
        init_pose = r['in_obs'][e, 1, :16] if r['lengths'][e] > 1 else r['init_q'][e]
        ob = TeacherObs(init_pose, r['in_obs'][e, 0], r['in_priv'][e, 0], pc[e], float(scale[e]), float(r['obj_mass'][e]), 1.0,
                        float(r['obj_restitution'][e]), rng, obs_noise_t=0.01, obs_noise_e=0.02)
        obs = r['in_obs'][e, 0]; target = r['init_target'][e].astype(float); prev_quat = o[3:7]
        z0 = float(env.pen_pose()[2]); tip_z0 = float(env.fingertips()[:, 2].mean())
        rule_step, rule_why, out_step = T, None, T
        rew = 0.0; rew_rule = rew_out = None
        for t in range(T):
            a = student.act(obs, ob.proprio_hist, ob.tactile_hist)
            target = np.clip(target + ACTION_SCALE * a, IG_LOWER, IG_UPPER)
            cn = env.control_step(target)
            pose = env.pen_pose()
            obs, priv, pcl, angvel = ob.update(env.q(), target, cn, env.fingertips(), pose[:3], pose[3:7], prev_quat)
            prev_quat = pose[3:7]
            rew += float(np.clip(float(angvel[2]), -0.5, 0.5))
            zmin, zmax = env.pen_ends_z()
            if rule_why is None and (pose[2] < RESET_Z or zmin < END_Z[0] or zmax > END_Z[1]):
                rule_step, rule_why = t, ('low' if pose[2] < RESET_Z else 'tilt'); rew_rule = rew
                rng_at_rule = rng.bit_generator.state  # the eval would stop here: later episodes must see the eval's noise stream
            if pose[2] < OUT_OF_HAND_Z:
                out_step = t; rew_out = rew
                break
        if rule_why is not None:
            rng.bit_generator.state = rng_at_rule
        eps.append({'episode': e, 'pen_z0': z0, 'tip_z0': tip_z0, 'rule_step': rule_step, 'rule_why': rule_why or 'time',
                    'out_of_hand_step': out_step, 'rew_rule': rew if rew_rule is None else rew_rule,
                    'rew_out_of_hand': rew if rew_out is None else rew_out})
        print(json.dumps(eps[-1]), flush=True)
    Path(out).write_text(json.dumps({'record': record, 'seed': int(seed), 'ckpt': Path(ckpt).name, 'episodes': eps}, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
