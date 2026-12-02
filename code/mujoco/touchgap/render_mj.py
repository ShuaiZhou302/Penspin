"""Side-by-side MuJoCo videos: teacher | tactile student | proprio student, each from the same eval initial state.

Native MuJoCo rendering (mjr_render + mjr_overlay text): standard gradient skybox, checker floor, directional light with
shadows, the hand's own URDF colors. Visuals are added through mj_env.SPEC_HOOK (non-colliding floor; physics verified
bit-identical with and without the hook). Hand links touching the pen (contact force >= the tactile threshold, before
latency/dropout) are drawn green.

Episodes use the same Episode class, per-episode RNG (seed*100000+e) and policy inputs as eval_mj.py (no randomization,
friction 1.0). Not a bitwise replay of the eval episode: batch-1 float32 inference rounds differently from the batched
eval and the rollout diverges after a few seconds, so per-episode numbers differ from the eval JSON (statistics do not).
Real time: 20 fps = one frame per control step.

usage: MUJOCO_GL=egl render_mj.py <out.mp4> [init=data/init_s42.npz] [eps=0,17,37] [size=640]
       [teacher=teacher] [tactile=runs/mjR_proprio_tactile_ends_est_s0/final.pth] [proprio=runs/mjR_proprio_s0/final.pth]
       [panels='Title|second line@spec;...'] [cols=N] [heading=...] [endcard=0] [crf=18]
panels= replaces the default teacher | tactile | proprio row: one 'title@spec' per panel (spec = teacher or a student
.pth; '|' in a title starts a new line). cols= lays the panels out in a grid; an empty last slot holds a legend card
(heading, episode, MJ_CONTACT, colour key) instead of the per-panel key. Set MJ_CONTACT to render in a modified target.
endcard=1 appends a 3 s table: per panel, mean rotation reward and hold time over the episodes shown, next to the second
title line (used for the full-eval number).
"""
import os
import subprocess
import sys
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import mujoco
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'tools'))  # mj_env, teacher_np, student_policy
import mj_env  # noqa: E402
from mj_env import CONTACT_THRESH  # noqa: E402
from mj_vec import Episode  # noqa: E402
from dagger_mj import TEACHER, student_inputs  # noqa: E402
from teacher_np import TeacherNP  # noqa: E402

PEN, TOUCH = [0.95, 0.55, 0.1, 1], [0.1, 0.9, 0.2, 1]
FPS, T_MAX = 20, 400


def scene_hook(spec):
    """MuJoCo's standard scene look (as in the menagerie scene.xml files). Rendering only."""
    spec.compiler.discardvisual = False  # the URDF compiler block would drop the non-colliding floor and its material
    spec.add_texture(name='skybox', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.3, 0.5, 0.7], rgb2=[0, 0, 0], width=512, height=3072)
    spec.add_texture(name='grid', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     mark=mujoco.mjtMark.mjMARK_EDGE, rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], markrgb=[0.8, 0.8, 0.8],
                     width=300, height=300)
    mat = spec.add_material(name='grid', texrepeat=[10, 10], texuniform=True, reflectance=0.2)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'grid'
    spec.worldbody.add_geom(name='floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, 0.3],
                            material='grid', contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True)
    spec.visual.headlight.diffuse = [0.6] * 3; spec.visual.headlight.ambient = [0.3] * 3; spec.visual.headlight.specular = [0] * 3
    spec.visual.rgba.haze = [0.15, 0.25, 0.35, 1]
    spec.visual.global_.offwidth = 1024; spec.visual.global_.offheight = 1024
    spec.visual.quality.shadowsize = 4096; spec.visual.quality.offsamples = 8


class Policy:
    def __init__(self, spec):
        self.teacher = TeacherNP(TEACHER) if spec == 'teacher' else None
        if self.teacher is None:
            from student_policy import NET
            from penspin.algo.models.models import ActorCritic
            from penspin.algo.models.running_mean_std import RunningMeanStd
            ck = torch.load(spec, map_location='cpu')
            self.mode = ck['mode']
            self.net = ActorCritic(dict(NET, input_mode=self.mode)).eval(); self.net.load_state_dict(ck['model'], strict=True)
            self.rms = RunningMeanStd((96,)).eval(); self.rms.load_state_dict(ck['running_mean_std'], strict=True)

    def act(self, ep):
        f = lambda a: np.asarray(a, np.float32)[None]  # noqa: E731  (float32 batch, as mj_vec.pack)
        if self.teacher is not None:
            return self.teacher.act(f(ep.obs), f(ep.priv), f(ep.pc))[0]
        x = {'obs': f(ep.obs), 'proprio': f(ep.ob.proprio_hist), 'tactile': f(ep.ob.tactile_hist), 'ends': f(np.stack(ep.ends))}
        with torch.no_grad():
            x = {k: torch.as_tensor(v) for k, v in x.items()}
            return self.net.act_inference(student_inputs(self.rms, x, self.mode))[0].clamp(-1, 1).numpy()[0]


def rollout(policy, r, e, seed):
    """Run one episode; keep per-frame (qpos, touching sensor links, net rotation) for rendering afterwards."""
    ep = Episode(r, e, np.random.default_rng(seed * 100000 + e), 0.01, 0.02, 1.0)
    keys = list(ep.env.sensor_of_body.items())

    def snap():
        cn = ep.env.contact_norms()
        return ep.env.data.qpos.copy(), [b for b, k in keys if cn[k] >= CONTACT_THRESH], ep.rot_rad

    frames = [snap()]
    while True:
        res = ep.step(policy.act(ep))
        frames.append(snap())
        if res is not None:
            return ep, frames, res


class PanelRenderer:
    def __init__(self, ep, size):
        self.m, self.d, self.size = ep.env.model, ep.env.data, size
        self.m.geom_rgba[ep.env.pen_geom] = PEN
        self.base = self.m.geom_rgba.copy()
        self.geoms_of = {b: np.where(self.m.geom_bodyid == b)[0] for b in ep.env.sensor_of_body}
        self.con = mujoco.MjrContext(self.m, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.scn = mujoco.MjvScene(self.m, maxgeom=4000)
        self.opt, self.pert = mujoco.MjvOption(), mujoco.MjvPerturb()
        self.cam = mujoco.MjvCamera(); self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [0.0, -0.01, 0.6]; self.cam.distance = 0.32; self.cam.azimuth = 180; self.cam.elevation = -55
        self.vp = mujoco.MjrRect(0, 0, size, size)

    def render(self, qpos, touching, title, episode, t, turns, status=None, key=True):
        m, d, con, vp, s = self.m, self.d, self.con, self.vp, self.size
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, con)  # several contexts share one GL context: bind ours
        d.qpos[:] = qpos; mujoco.mj_kinematics(m, d)
        m.geom_rgba[:] = self.base
        for b in touching:
            m.geom_rgba[self.geoms_of[b]] = TOUCH
        mujoco.mjv_updateScene(m, d, self.opt, self.pert, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(vp, self.scn, con)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, vp, title.replace('|', '\n'), '', con)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPRIGHT, vp, f'Episode {episode}', '', con)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, vp, 'Time\nTurns', f'{t:4.1f} s\n{turns:.2f}', con)
        if key:
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT, vp, 'Real time\nGreen = finger touching pen', '', con)
        if status is not None:
            text, rgb = status
            mujoco.mjr_rectangle(mujoco.MjrRect(0, 80, s, 46), *rgb, 0.85)
            mujoco.mjr_text(mujoco.mjtFont.mjFONT_BIG, text, con, 0.03, 88 / s, 1, 1, 1)
        out = np.empty((s, s, 3), np.uint8); mujoco.mjr_readPixels(out, None, vp, con)
        return np.flipud(out)

    def card(self, text, text2='', w=None, h=None, big=False):
        """Plain text tile (legend, end card) drawn with this panel's GL context; at most 1024 x 1024."""
        con, w, h = self.con, w or self.size, h or self.size
        if big:
            con = mujoco.MjrContext(self.m, mujoco.mjtFontScale.mjFONTSCALE_200)
        vp = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, con)
        mujoco.mjr_rectangle(vp, 0.09, 0.12, 0.16, 1)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, vp, text, text2, con)
        out = np.empty((h, w, 3), np.uint8); mujoco.mjr_readPixels(out, None, vp, con)
        if big:
            con.free()
        return np.flipud(out)

    def close(self):
        self.con.free()


def main(out, init='data/init_s42.npz', eps='0,17,37', size=640, teacher='teacher',
         tactile='runs/mjR_proprio_tactile_ends_est_s0/final.pth', proprio='runs/mjR_proprio_s0/final.pth',
         panels=None, cols=None, heading='', endcard=0, crf=18):
    size = int(size); r = dict(np.load(init))
    seed = int(''.join(c for c in Path(init).stem.split('_s')[-1] if c.isdigit()))
    mj_env.SPEC_HOOK = scene_hook
    if panels is None:
        panels = [('Teacher (sees pen state)', Policy(teacher)), ('Student: proprio + tactile', Policy(tactile)),
                  ('Student: proprio only', Policy(proprio))]
    else:
        panels = [(t, Policy(sp)) for t, sp in (x.rsplit('@', 1) for x in panels.split(';'))]
    cols = int(cols or len(panels)); rows = -(-len(panels) // cols); legend = rows * cols > len(panels)
    gl = mujoco.GLContext(1024, 1024); gl.make_current()
    W, H = cols * size, rows * size
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                           '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', str(crf), out], stdin=subprocess.PIPE)
    eplist = [int(x) for x in eps.split(',')]; stats = {name: [] for name, _ in panels}
    for e in eplist:
        runs = []
        for name, pol in panels:
            ep, frames, res = rollout(pol, r, e, seed)
            stats[name].append(res)
            print(f'episode {e} {name}: steps {res["steps"]} rot_rad {res["rot_rad"]:.2f} reward {res["rot_reward"]:.1f}', flush=True)
            runs.append((name, PanelRenderer(ep, size), frames, res))
        n = max(len(f) for _, _, f, _ in runs) + FPS  # hold the end 1 s
        for i in range(n):
            row = []
            for name, pr, frames, res in runs:
                j = min(i, len(frames) - 1); qpos, touching, rad = frames[j]
                status = None
                if i >= len(frames) - 1:
                    status = ((f'FAILED at {j / FPS:.1f} s', (0.75, 0.1, 0.1)) if res['steps'] < T_MAX
                              else ('Held the full 20 s', (0.1, 0.55, 0.2)))
                row.append(pr.render(qpos, touching, name, e, j / FPS, rad / (2 * np.pi), status, key=not legend))
            if legend:
                if i == 0:
                    target = os.environ.get('MJ_CONTACT')
                    card = runs[0][1].card('\n'.join(
                        ([heading.replace('|', '\n'), ''] if heading else []) +
                        [f'Episode {e} of {Path(init).name}', 'Same initial state in every panel',
                         *(['Target: MJ_CONTACT', target] if target else ['Default MuJoCo']), '',
                         'Green = finger touching pen', 'Real time (20 fps)']))
                row += [card] * (rows * cols - len(panels))
            frame = np.concatenate([np.concatenate(row[k * cols:(k + 1) * cols], 1) for k in range(rows)], 0)
            ff.stdin.write(frame.tobytes())
        if int(endcard) and e == eplist[-1]:
            left = [f'Mean over the {len(eplist)} episodes shown', '', 'Panel'] + [n.split('|')[0] for n, _ in panels]
            right = ['', '', 'Reward   Held    Full eval'] + [
                f"{np.mean([x['rot_reward'] for x in stats[n]]):5.1f}   {np.mean([x['steps'] for x in stats[n]]) / FPS:4.1f} s   "
                + (n.split('|')[1] if '|' in n else '') for n, _ in panels]
            tile = runs[0][1].card('\n'.join(left), '\n'.join(right), min(W, 1024), min(H, 1024), big=True)
            bg = tile[-1, -1]; ys, xs = np.where((tile != bg).any(-1))  # crop to the text box, then centre it
            tile = tile[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; ch, cw = tile.shape[:2]
            frame = np.empty((H, W, 3), np.uint8); frame[:] = bg
            y0, x0 = (H - ch) // 2, (W - cw) // 2; frame[y0:y0 + ch, x0:x0 + cw] = tile
            for _ in range(3 * FPS):
                ff.stdin.write(frame.tobytes())
        for _, pr, _, _ in runs:
            pr.close()
    ff.stdin.close(); ff.wait(); gl.free()
    print('WROTE', out, flush=True)


if __name__ == '__main__':
    kv = dict(a.split('=', 1) for a in sys.argv[2:])
    main(sys.argv[1], **kv)
