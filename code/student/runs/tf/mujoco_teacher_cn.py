import sys, numpy as np
sys.path.insert(0, 'tools')
import closed_loop_mj as C
rec = []
orig = C.PenSpinSDX.control_step
def cs(self, target):
    cn = orig(self, target); rec.append(np.asarray(cn, float).copy()); return cn
C.PenSpinSDX.control_step = cs
seed, out = sys.argv[1], sys.argv[2]
C.main(f'isaac/runs/record_evalT_seed{seed}_777022.npz', 'assets/teacher_705613.npz', out, 'all', inertia='mesh', friction='1.0',
       noise_t='0.01', noise_e='0.02', seed=seed, penlen='ig')
np.save(out + '_cn.npy', np.array(rec))
