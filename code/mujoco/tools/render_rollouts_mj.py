"""Side-by-side MuJoCo rollout video of several students from identical initial states (target M, CPU rendering).

Re-runs exactly the closed_loop_mj.py loop (same env, same observation noise RNG, episodes 0..max in order so the RNG
stream matches the eval), stores qpos + contact flags per step, then renders the chosen episodes offscreen.

usage: render_rollouts_mj.py <record.npz> <teacher.npz> <out.mp4> <episodes e.g. 0,1,2,3> <seed> <label1>=<ckpt1>[@<input_mode>] ...
<ckpt> = 'teacher' runs the privileged teacher (teacher.npz) with the same loop as closed_loop_mj.py policy=teacher.
Settings as run_matrix.sh: inertia=mesh friction=1.0 noise_t=0.01 noise_e=0.02 penlen=ig, mode=proprio_tactile_ends_est unless @<input_mode>.
Run with MUJOCO_GL=egl and the Mesa EGL vendor (software rendering) and CUDA_VISIBLE_DEVICES='' (CPU only).
"""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mj_env import PenSpinMJ, IG_LOWER, IG_UPPER, CONTACT_THRESH, SENSOR_NAMES, PEN_SENSOR  # noqa: E402
from teacher_np import TeacherNP, TeacherObs, ACTION_SCALE, CONTROL_DT  # noqa: E402
from closed_loop_mj import RESET_Z, END_Z  # noqa: E402
from student_policy import StudentPolicy  # noqa: E402

W = H = 480
NOISE_T, NOISE_E, FRICTION = 0.01, 0.02, 1.0


def env_args(r, e):
    pc = r['obj_point_cloud_local']; scale = r['obj_scale'].astype(float)
    ratio = np.round((pc[..., 2].max(1) - pc[..., 2].min(1)) / scale, 2)
    return dict(pen_scale=float(r['obj_scale'][e]), pen_mass=float(r['obj_mass'][e]), friction=FRICTION,
                pen_length=float(ratio[e] * scale[e]), term_length=0.52 * scale[-1])


def rollouts(r, names, ckpt, seed, last_ep, mode='proprio_tactile_ends_est', teacher_npz=None):
    """Same loop as closed_loop_mj.main (policy=student, or policy=teacher if ckpt == 'teacher'). Returns per-episode qpos,
    contact flags, turns, steps, and per-step hand joints q (16) and actions (16)."""
    rng = np.random.default_rng(seed)
    teacher = TeacherNP(teacher_npz) if ckpt == 'teacher' else None
    student = None if teacher is not None else StudentPolicy(ckpt, mode)
    T = r['target'].shape[1]; out = []
    for e in range(last_ep + 1):
        env = PenSpinMJ(None, names, **env_args(r, e))
        o = r['init_obj'][e]
        env.reset(r['init_q'][e], o[:3], o[3:7], r['init_qd'][e], o[7:10], o[10:13])
        init_pose = r['in_obs'][e, 1, :16] if r['lengths'][e] > 1 else r['init_q'][e]
        ob = TeacherObs(init_pose, r['in_obs'][e, 0], r['in_priv'][e, 0], r['obj_point_cloud_local'][e],
                        float(r['obj_scale'][e]), float(r['obj_mass'][e]), FRICTION, float(r['obj_restitution'][e]), rng,
                        obs_noise_t=NOISE_T, obs_noise_e=NOISE_E)
        obs, priv, pc = r['in_obs'][e, 0], r['in_priv'][e, 0], r['in_pc'][e, 0]
        target = r['init_target'][e].astype(float); prev_quat = o[3:7]
        jq, acts = [env.q().copy()], []
        qs, cs, turns = [env.data.qpos.copy()], [np.zeros(len(SENSOR_NAMES), bool)], [0.0]
        rot_reward, rot_rad, steps, why = 0.0, 0.0, T, 'time'
        for t in range(T):
            a = teacher.act(obs[None], priv[None], pc[None])[0] if teacher is not None else student.act(obs, ob.proprio_hist, ob.tactile_hist)
            acts.append(np.asarray(a, float).copy())
            target = np.clip(target + ACTION_SCALE * a, IG_LOWER, IG_UPPER)
            cn = env.control_step(target)
            pose = env.pen_pose()
            obs, priv, pc, angvel = ob.update(env.q(), target, cn, env.fingertips(), pose[:3], pose[3:7], prev_quat)
            prev_quat = pose[3:7]
            vz = float(angvel[2]); rot_reward += float(np.clip(vz, -0.5, 0.5)); rot_rad += vz * CONTROL_DT
            qs.append(env.data.qpos.copy()); cs.append(np.asarray(cn) >= CONTACT_THRESH); turns.append(rot_rad / (2 * np.pi))
            jq.append(env.q().copy())
            zmin, zmax = env.pen_ends_z()
            if pose[2] < RESET_Z or zmin < END_Z[0] or zmax > END_Z[1]:
                steps, why = t, ('low' if pose[2] < RESET_Z else 'tilt')
                break
        out.append(dict(qpos=np.array(qs), contact=np.array(cs), turns=np.array(turns), steps=steps, rot_reward=rot_reward, why=why,
                        q=np.array(jq), act=np.array(acts), init_q=np.asarray(r['init_q'][e], float)))
    return out


class Painter:
    def __init__(self, r, names, e):
        self.env = PenSpinMJ(None, names, **env_args(r, e)); m = self.env.model
        self.rend = mujoco.Renderer(m, H, W)
        self.base = m.geom_rgba.copy()
        hand = np.array([0.62, 0.64, 0.68, 1.0]); self.base[:] = hand
        self.base[self.env.pen_geom] = [0.95, 0.62, 0.15, 1.0]
        bid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i): i for i in range(m.nbody)}
        self.sensor_geoms = {}
        for k, n in enumerate(SENSOR_NAMES):
            if n == PEN_SENSOR:
                continue
            b = bid[n]; parent = m.body_parentid[b]  # colour the pad and the finger link it sits on, so contact is visible
            self.sensor_geoms[k] = np.where((m.geom_bodyid == b) | (m.geom_bodyid == parent))[0]
        self.cam = mujoco.MjvCamera(); self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [0.0, 0.0, 0.6]; self.cam.distance = 0.34; self.cam.azimuth = 135; self.cam.elevation = -35

    def frame(self, qpos, contact):
        m, d = self.env.model, self.env.data
        m.geom_rgba[:] = self.base
        for k, g in self.sensor_geoms.items():
            if contact[k]:
                m.geom_rgba[g] = [0.15, 0.85, 0.25, 1.0]
        d.qpos[:] = qpos; mujoco.mj_forward(m, d)
        self.rend.update_scene(d, camera=self.cam)
        img = self.rend.render().copy()
        img[(img == 0).all(-1)] = 236  # empty background (no skybox) -> light grey
        return img


def ts(sec):
    cs = int(round(sec * 100)); return f'{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}'


class Ass:
    """Text overlay as an ASS subtitle file (the env has no cv2/PIL); rendered by ffmpeg's libass filter."""
    def __init__(self, w, h):
        self.lines = ['[Script Info]', 'ScriptType: v4.00+', 'WrapStyle: 2', f'PlayResX: {w}', f'PlayResY: {h}', '',
                      '[V4+ Styles]', 'Format: Name, Fontname, Fontsize, PrimaryColour, Bold, Alignment, BorderStyle, Outline, Shadow',
                      'Style: D,DejaVu Sans,20,&H00141414,0,7,1,0,0', '',
                      '[Events]', 'Format: Layer, Start, End, Style, Text']

    def add(self, t0, t1, x, y, s, size=20, color='141414', bold=0):
        bb, gg, rr = color[4:6], color[2:4], color[0:2]
        tag = '{' + f'\\pos({x},{y})\\fs{size}\\b{bold}\\c&H{bb}{gg}{rr}&' + '}'
        self.lines.append(f'Dialogue: 0,{ts(t0)},{ts(t1)},D,{tag}{s}')

    def write(self, path):
        Path(path).write_text(chr(10).join(self.lines) + chr(10))


def main(record, teacher_npz, out_mp4, episodes, seed, *pairs):
    r = dict(np.load(record)); names = [str(x) for x in r['dof_names']]
    eps = [int(x) for x in episodes.split(',')]; seed = int(seed)
    labels, specs = zip(*[p.split('=', 1) for p in pairs])
    ckpts, modes = zip(*[(s.rsplit('@', 1) + ['proprio_tactile_ends_est'])[:2] for s in specs])
    runs = [rollouts(r, names, c, seed, max(eps), m, teacher_npz) for c, m in zip(ckpts, modes)]
    summary = {lab: [{'episode': e, 'hold_s': run[e]['steps'] * CONTROL_DT, 'turns': float(run[e]['turns'][-1]),
                      'rot_reward': run[e]['rot_reward']} for e in eps] for lab, run in zip(labels, runs)}
    Path(out_mp4).with_suffix('.json').write_text(json.dumps({'record': record, 'seed': seed, 'episodes': eps,
                                                               'ckpts': dict(zip(labels, specs)), 'per_episode': summary}, indent=1))
    n = len(ckpts); top, bot = 70, 62
    FW, FH = W * n, H + top + bot
    fps = int(round(1 / CONTROL_DT)); dt = 1.0 / fps
    T = r['target'].shape[1]
    ass = Ass(FW, FH); ass_path = str(Path(out_mp4).with_suffix('.ass'))
    raw = str(Path(out_mp4).with_suffix('.raw.mp4'))
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{FW}x{FH}',
                           '-r', str(fps), '-i', '-', '-pix_fmt', 'yuv420p', '-vcodec', 'libx264', '-crf', '16', raw],
                          stdin=subprocess.PIPE)
    clock = 0.0
    for k, e in enumerate(eps):
        painters = [Painter(r, names, e) for _ in ckpts]
        L = max(len(run[e]['qpos']) for run in runs) + fps  # hold the last frame 1 s
        c0 = clock
        for i, lab in enumerate(labels):
            ass.add(c0, c0 + L * dt, i * W + 14, 10, lab, 21, '141414', 1)
        ass.add(c0, c0 + L * dt, 14, FH - 54, f'MuJoCo, real time. Same start state in all panels (episode {k + 1} of {len(eps)}).   '
                'Green = finger touching pen', 17, '505050')
        ass.add(c0, c0 + L * dt, 14, FH - 30, 'Episode-end rule of the Isaac Gym task: pen centre more than ~1 cm below its start '
                'height (z < 0.605 m), or a pen end outside z = 0.56-0.71 m (tipped over).', 17, '505050')
        for t in range(L):
            canvas = np.full((FH, FW, 3), 255, np.uint8)
            for i, (run, p) in enumerate(zip(runs, painters)):
                ep = run[e]; j = min(t, len(ep['qpos']) - 1)
                img = p.frame(ep['qpos'][j], ep['contact'][j])
                if t >= len(ep['qpos']) - 1 and ep['steps'] < T:
                    img = (img * 0.55 + 255 * 0.45).astype(np.uint8)
                canvas[top:top + H, i * W:(i + 1) * W] = img
                if i:
                    canvas[:top + H, i * W - 1:i * W + 1] = 200
                ass.add(clock, clock + dt, i * W + 14, 40, f'Time {j * CONTROL_DT:4.1f} s     Turns {ep["turns"][j]:+.2f}', 19, '3C3C3C')
            ff.stdin.write(canvas.tobytes()); clock += dt
        for i, run in enumerate(runs):
            ep = run[e]
            if ep['steps'] < T:
                ass.add(c0 + (len(ep['qpos']) - 1) * dt, c0 + L * dt, i * W + 20, top + H - 44,
                        f'Ended at {ep["steps"] * CONTROL_DT:.1f} s: ' + ('pen sank too low' if ep['why'] == 'low' else 'pen tipped over'),
                        22, 'B41E1E', 1)
    card = [x for x in __import__('os').environ.get('END_CARD', '').split('|') if x]
    if card:  # closing text card (e.g. full-evaluation numbers, so a few clips are not over-read)
        n_card = 8 * fps
        cols = [60, 600, 800, 1000, 1200]  # '~' separates table cells
        for j, line in enumerate(card):
            for c, cell in enumerate(line.split('~')):
                ass.add(clock, clock + n_card * dt, cols[c], 60 + 46 * j, cell.strip(), 27 if j == 0 else 23, '141414',
                        1 if j == 0 or (c == 0 and '~' in line and j == card.index(line) and line.startswith(' ')) else 0)
        blank = np.full((FH, FW, 3), 255, np.uint8).tobytes()
        for _ in range(n_card):
            ff.stdin.write(blank); clock += dt
    ff.stdin.close(); ff.wait()
    ass.write(ass_path)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', raw, '-vf', f'ass={ass_path}', '-pix_fmt', 'yuv420p',
                    '-vcodec', 'libx264', '-crf', '20', out_mp4], check=True)
    Path(raw).unlink()
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
