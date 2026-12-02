"""Check of the perfect-f (oracle) mode of mj_vec.Episode. Identity target (MuJoCo defaults) must reproduce the source
contacts exactly (max |cn_T - cn_S| = 0.0); target T (solimp=0.5,0.95,0.005) must lower the contact on-rate.
usage (from a workspace with data/pool_train.npz): python <this dir>/test_oracle_mm.py
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'tools'))
import mj_vec
from mj_vec import Episode, KEEP
from mj_env import CONTACT_THRESH
from dagger_mj import TEACHER
from teacher_np import TeacherNP
r = dict(np.load('data/pool_train.npz')); te = TeacherNP(TEACHER)
def run(spec, e, seed, steps=150):
    ep = Episode(r, e, np.random.default_rng(seed), 0.01, 0.02, 1.0, True, 'oracle:' + spec)
    orig = ep._oracle_step; diffs = []; on_s = []; on_t = []
    def wrapped():
        cn_t = orig(); diffs.append(cn_t); return cn_t
    ep._oracle_step = wrapped
    for t in range(steps):
        a = np.clip(te.act(*(np.asarray(v, np.float32)[None] for v in (ep.obs, ep.priv, ep.pc)))[0], -1, 1)
        res = ep.step(a)
        cn_s = ep.env.contact_norms(); cn_t = diffs[-1]
        on_s.append((cn_s[KEEP] >= CONTACT_THRESH).mean()); on_t.append((cn_t[KEEP] >= CONTACT_THRESH).mean())
        diffs[-1] = np.abs(cn_t - cn_s).max()
        if res is not None: break
    return ep, max(diffs), np.mean(on_s), np.mean(on_t), ep.aligned_hist[:, KEEP].mean(), len(diffs)
ep, d, a, b, h, n = run('solimp=0.9,0.95,0.001', 3, 11)
print('identity: max|cn_T - cn_S| =', d, 'steps', n, 'on S/T', round(a, 4), round(b, 4))
for e in (3, 8, 21):
    ep, d, a, b, h, n = run('solimp=0.5,0.95,0.005', e, 11 + e)
    print('imp05 ep', e, 'steps', n, 'on S', round(a, 4), 'on T', round(b, 4), 'aligned_hist mean', round(float(h), 4),
          'T solimp', ep.oracle.model.geom_solimp[ep.oracle.pen_geom].round(4), 'S solimp', ep.env.model.geom_solimp[ep.env.pen_geom].round(4))
