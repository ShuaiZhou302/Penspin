"""render_rollouts_mj.py with a per-panel contact setting: a label starting with 'soft' runs with solimp=0.5,0.95,0.005
(target T of docs/design/TOUCH_GAP_MJ.md, same as MJ_CONTACT="solimp=0.5,0.95,0.005"), the others with default contact.
Panels are 320 px so 6 fit in 1920; end labels are shortened to fit. Same arguments as render_rollouts_mj.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mj_env  # noqa: E402
import render_rollouts_mj as rr  # noqa: E402

SOFT = {'solimp': [0.5, 0.95, 0.005, 0.5, 2.0]}  # as mj_env._kv('MJ_CONTACT') parses it
rr.W = rr.H = 320
flags = [p.split('=', 1)[0].lower().startswith('soft') for p in sys.argv[6:]]
_roll = rr.rollouts


def rollouts(*a, **k):
    mj_env.CONTACT_OVERRIDE = dict(SOFT) if flags.pop(0) else {}
    out = _roll(*a, **k); mj_env.CONTACT_OVERRIDE = {}
    return out


rr.rollouts = rollouts
_add = rr.Ass.add


def add(self, t0, t1, x, y, s, size=20, color='141414', bold=0):
    if s.startswith('Ended at '):  # narrow panels: short form
        s = s.replace('Ended at ', 'End ').replace('pen sank too low', 'sank').replace('pen tipped over', 'tipped'); size = 18
    return _add(self, t0, t1, x, y, s, size, color, bold)


rr.Ass.add = add
rr.main(*sys.argv[1:])
