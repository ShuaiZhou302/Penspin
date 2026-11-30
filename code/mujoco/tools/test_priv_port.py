"""Record-free check of the privileged-student wiring: StudentPolicy (numpy teacher normalizers from teacher_705613.npz)
against a torch reference that follows dagger_train.py (RunningMeanStd modules loaded from the teacher .pth).
usage: test_priv_port.py <student ckpt> <teacher.pth> <teacher.npz>"""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from student_policy import StudentPolicy, RunningMeanStd  # noqa: E402
from teacher_np import TeacherNP  # noqa: E402

pol = StudentPolicy(sys.argv[1], 'proprio_priv_gt', teacher=TeacherNP(sys.argv[3]))
tk = torch.load(sys.argv[2], map_location='cpu')
print('teacher ckpt keys', list(tk.keys()))
priv_n = RunningMeanStd((61,)).eval(); priv_n.load_state_dict(tk['priv_mean_std'])
pc_n = RunningMeanStd((3,)).eval(); pc_n.load_state_dict(tk['point_cloud_mean_std'])
rng = np.random.default_rng(0); worst = 0.0; sens = 0.0
for i in range(200):
    obs = rng.normal(0, 0.5, 96).astype(np.float32); hist = rng.normal(0, 0.5, (30, 32)).astype(np.float32)
    priv = rng.normal(0, 1.0 if i % 2 else 0.2, 61).astype(np.float32); priv[2] += 0.62
    pc = (rng.normal(0, 0.05, (100, 3)) + [0, 0, 0.62]).astype(np.float32)
    a = pol.act(obs, hist, None, priv, pc)
    with torch.no_grad():
        ref = pol.model.act_inference({'obs': pol.rms(torch.as_tensor(obs)[None]), 'proprio_hist': torch.as_tensor(hist)[None],
                                       'priv_info': priv_n(torch.as_tensor(priv)[None]),
                                       'point_cloud_info': pc_n(torch.as_tensor(pc)).reshape(1, -1, 3)})[0].clamp(-1, 1)[0].numpy()
    worst = max(worst, float(np.abs(a - ref).max()))
    sens = max(sens, float(np.abs(a - pol.act(obs, hist, None, priv + 0.5, pc)).max()))
print('PRIV_ACTION_MAX_ABS_DIFF', worst, '| action change when priv shifts by 0.5:', sens)
assert worst < 1e-5 and sens > 1e-3
