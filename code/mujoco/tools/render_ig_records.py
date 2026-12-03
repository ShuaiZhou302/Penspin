"""Side-by-side video of Isaac Gym rollouts of several policies (teacher / students) from the saved recordings.

No simulation is run: the per-step joint angles and pen pose that the recorder saved in Isaac Gym are replayed
kinematically (qpos + mj_forward) and drawn with the MuJoCo renderer, same camera and colours as render_rollouts_mj.py.
Recordings of one eval seed share their initial states, so every panel starts from the same state. Only the first
episode of each env is shown (steps 0..lengths-1; the state after the end rule fires is not in the record).

usage: render_ig_records.py <out.mp4> <episodes e.g. 0,1,2,3> <label1>=<record1.npz> <label2>=<record2.npz> ...
  END_CARD_SEEDS=42,43,44  closing card with reward / hold time over all episodes of these eval seeds
                           (the seed number in each record path is substituted)
  END_CARD_NOTE="..."      extra lines for the card, separated by |
Needs Pillow and imageio-ffmpeg (text overlay and encoding) in addition to the MuJoCo workspace packages.
Run with MUJOCO_GL=egl.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mj_env import CONTACT_THRESH  # noqa: E402
from teacher_np import CONTROL_DT  # noqa: E402
from render_rollouts_mj import Painter, W, H  # noqa: E402

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf'


def font(size, bold=False):
    return ImageFont.truetype(FONT.format('-Bold' if bold else ''), size)


def episode_stats(r):
    """Rotation reward (same sum as the Isaac Gym protocol eval) and hold time of the first episode of every env."""
    L = r['lengths']
    rew = np.array([np.clip(r['rot_rad'][e, :L[e]] / CONTROL_DT, -0.5, 0.5).sum() for e in range(len(L))])
    return rew, L * CONTROL_DT


def main(out_mp4, episodes, *pairs):
    eps = [int(x) for x in episodes.split(',')]
    labels, paths = zip(*[p.split('=', 1) for p in pairs])
    recs = [dict(np.load(p)) for p in paths]
    r0 = recs[0]; names = [str(x) for x in r0['dof_names']]
    for r in recs[1:]:  # same initial states in every panel
        for k in ('init_q', 'init_obj', 'obj_scale', 'obj_mass'):
            assert np.array_equal(r[k], r0[k]), k
    T = r0['q'].shape[1]
    n = len(recs); top, bot = 70, 62
    FW, FH = W * n, H + top + bot
    fps = int(round(1 / CONTROL_DT))
    f_lab, f_stat, f_cap, f_end = font(20, True), font(18), font(15), font(20, True)
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{FW}x{FH}', '-r', str(fps), '-i', '-', '-pix_fmt', 'yuv420p', '-vcodec', 'libx264',
                           '-crf', '20', out_mp4], stdin=subprocess.PIPE)
    summary = {lab: [] for lab in labels}
    for k, e in enumerate(eps):
        painters = [Painter(r0, names, e) for _ in recs]
        for p in painters:  # brighter headlight: hardware EGL draws the default lighting much darker than software Mesa
            p.env.model.vis.headlight.ambient[:] = 0.45; p.env.model.vis.headlight.diffuse[:] = 0.75
        Ls = [int(r['lengths'][e]) for r in recs]
        turns = [np.cumsum(r['rot_rad'][e, :L]) / (2 * np.pi) for r, L in zip(recs, Ls)]
        for lab, r, L, tu in zip(labels, recs, Ls, turns):
            summary[lab].append({'episode': e, 'hold_s': L * CONTROL_DT, 'turns': float(tu[-1]),
                                 'rot_reward': float(np.clip(r['rot_rad'][e, :L] / CONTROL_DT, -0.5, 0.5).sum())})
        for t in range(max(Ls) + fps):  # hold the last frame 1 s
            canvas = Image.new('RGB', (FW, FH), (255, 255, 255)); d = ImageDraw.Draw(canvas)
            for i, (r, p, L) in enumerate(zip(recs, painters, Ls)):
                j = min(t, L - 1); o = r['obj_pose'][e, j]
                p.env.reset(r['q'][e, j], o[:3], o[3:7])
                img = p.frame(p.env.data.qpos.copy(), r['contact_norm'][e, j] >= CONTACT_THRESH)
                ended = t >= L - 1 and L < T - 2
                if ended:
                    img = (img * 0.55 + 255 * 0.45).astype(np.uint8)
                canvas.paste(Image.fromarray(img), (i * W, top))
                if i:
                    d.line([(i * W, 0), (i * W, top + H)], fill=(200, 200, 200), width=2)
                d.text((i * W + 14, 10), labels[i], font=f_lab, fill=(20, 20, 20))
                d.text((i * W + 14, 40), f'Time {(j + 1) * CONTROL_DT:4.1f} s     Turns {turns[i][j]:+.2f}', font=f_stat, fill=(60, 60, 60))
                if ended:
                    d.text((i * W + 20, top + H - 44), f'Ended at {L * CONTROL_DT:.1f} s: pen sank or tipped', font=f_end, fill=(180, 30, 30))
            d.text((14, FH - 54), f'Isaac Gym rollouts (recorded states, replayed without simulation), real time. Same start state in all '
                   f'panels (episode {k + 1} of {len(eps)}).   Green = finger touching pen', font=f_cap, fill=(80, 80, 80))
            d.text((14, FH - 30), 'Episode-end rule of the task: pen centre more than ~1 cm below its start height (z < 0.605 m), or a pen '
                   'end outside z = 0.56-0.71 m (tipped over). Episodes are capped at 20 s.', font=f_cap, fill=(80, 80, 80))
            ff.stdin.write(canvas.tobytes())
    card = None
    seeds = [s for s in os.environ.get('END_CARD_SEEDS', '').split(',') if s]
    if seeds:  # closing card over all episodes of the listed eval seeds, so a few clips are not over-read
        card = {}
        for lab, p in zip(labels, paths):
            rew, hold = zip(*[episode_stats(np.load(re.sub(r'seed\d+', f'seed{s}', p))) for s in seeds])
            card[lab] = {'rot_reward_per_seed': [float(x.mean()) for x in rew], 'rot_reward': float(np.mean([x.mean() for x in rew])),
                         'hold_s': float(np.concatenate(hold).mean()), 'episodes': int(sum(len(x) for x in rew))}
        canvas = Image.new('RGB', (FW, FH), (255, 255, 255)); d = ImageDraw.Draw(canvas)
        n_ep = next(iter(card.values()))['episodes']
        d.text((60, 60), f'Isaac Gym, all {n_ep} evaluation episodes of the policies shown (eval seeds {", ".join(seeds)})',
               font=font(27, True), fill=(20, 20, 20))
        cols = [60, 760, 1060]; y = 130
        for c, s in zip(cols, ['Policy', 'Rotation reward', 'Mean hold time']):
            d.text((c, y), s, font=font(23, True), fill=(20, 20, 20))
        for lab, v in card.items():
            y += 46
            for c, s in zip(cols, [lab, f'{v["rot_reward"]:.1f}', f'{v["hold_s"]:.1f} s']):
                d.text((c, y), s, font=font(23), fill=(20, 20, 20))
        y += 30
        for line in [x for x in os.environ.get('END_CARD_NOTE', '').split('|') if x]:
            y += 40
            d.text((60, y), line, font=font(20), fill=(80, 80, 80))
        for _ in range(8 * fps):
            ff.stdin.write(canvas.tobytes())
    ff.stdin.close(); ff.wait()
    Path(out_mp4).with_suffix('.json').write_text(json.dumps(
        {'records': dict(zip(labels, paths)), 'episodes': eps, 'per_episode': summary, 'end_card': card}, indent=1))
    print(json.dumps({'per_episode_rot_reward_mean': {k: float(np.mean([x['rot_reward'] for x in v])) for k, v in summary.items()},
                      'end_card': card}, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
