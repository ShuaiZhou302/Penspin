"""E1 stage 2 (compliance sweep, students): rebuild each student's existing SDX mu=1.0 eval command from its result JSON
and rerun it under contact config C4 (C-, lowest teacher reward). C+ does not exist (no config > C0 by 2 SE), so per the
pre-fixed rule only C0 (existing results) and C- are evaluated. One C0 rerun checks reproduction against the old JSON."""
import json, os, shlex

PEN = "<PROJECT_ROOT>/penspin-superdex-penlen-20261031"
CMP = "<PROJECT_ROOT>/penspin-superdex-compliance-20261107"
GROUPS = {"btactile": ["", "_t1", "_t2"], "trand": ["", "_t1", "_t2"], "cv4": ["", "_t1", "_t2"],
          "fv4": ["", "_t1", "_t2"], "fv5": ["_t0", "_t1", "_t2"], "proprio": [""]}
cfg = dict(l.split(None, 1) for l in open(f"{CMP}/configs.txt").read().strip().splitlines())
c4 = cfg["C4"].strip()
assert c4 != "none", c4

def cmd(src, out, contact):
    s = json.load(open(src))["summary"]
    o = dict(s["options"])
    rec = s["record"] if s["record"].startswith("/") else f"{PEN}/{s['record']}"
    assert os.path.exists(rec), rec
    assert os.path.exists(o["ckpt"]) or os.path.exists(f"<PROJECT_ROOT>/{o['ckpt']}"), o["ckpt"]
    args = " ".join(f"{k}={v}" for k, v in o.items())
    env = f"SDX_CONTACT={shlex.quote(contact)} " if contact else "SDX_CONTACT= "
    return (f"{env}OMP_NUM_THREADS=1 .venv/bin/python tools/closed_loop.py {rec} assets/teacher_705613.npz "
            f"{out} all {args} > {out}.log 2> {out}.err")

jobs = []
for g, ts in GROUPS.items():
    for t in ts:
        tt = t if t else "_t0"
        for s in (42, 43, 44):
            src = f"{PEN}/runs/zs_mu1.0_{g}{t}_s{s}.json"
            jobs.append(cmd(src, f"runs/stu_C4_{g}{tt}_s{s}", c4))
check = cmd(f"{PEN}/runs/zs_mu1.0_btactile_s42.json", "runs/stu_C0check_btactile_t0_s42", "")
open(f"{CMP}/jobs_students_C4.txt", "w").write("\n".join([check] + jobs) + "\n")
print(len(jobs) + 1, "jobs; C4 =", c4)
print(check)
