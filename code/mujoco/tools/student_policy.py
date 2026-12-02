"""PenSpin proprio-family student checkpoints run with torch on CPU inside the SuperDex environment.

The network code is imported unchanged from the frozen Isaac Gym copy (penspin.algo.models.models at fa99bdc+); inputs
mirror protocol_student_diagnostic: obs = student running_mean_std(obs96), proprio_hist (30, 32), tactile_hist (30, 32)
for tactile modes, obj_ends for ends modes (unused by estimator modes). Action = clamp(mu, -1, 1)."""
import os
import sys
from pathlib import Path
import numpy as np
import torch

# PENSPIN_ISAAC_DIR: another student-code copy whose models.py has extra input modes (e.g. the tacdirect copy);
# unset = the frozen copy used by every earlier evaluation.
ISAAC = Path(os.environ.get('PENSPIN_ISAAC_DIR') or Path(__file__).resolve().parent.parent / 'isaac')
sys.path.insert(0, str(ISAAC))
from penspin.algo.models.models import ActorCritic  # noqa: E402
from penspin.algo.models.running_mean_std import RunningMeanStd  # noqa: E402

NET = dict(actor_units=[512, 256, 128], priv_mlp_units=[256, 128, 8], actions_num=16, input_shape=(96,), priv_info=False,
           proprio_adapt=False, priv_info_dim=61, critic_info_dim=0, asymm_actor_critic=False, point_mlp_units=[32, 32, 32],
           use_fine_contact=False, contact_mlp_units=[32, 32, 32], use_point_transformer=False, proprio_mode=True,
           proprio_len=30, student=True, use_point_cloud_info=False)


class StudentPolicy:
    def __init__(self, checkpoint, input_mode, teacher=None):
        """teacher: TeacherNP, needed only for proprio_priv_gt* modes. As in dagger_train.py, the privileged student reads
        priv_info and the point cloud through the frozen teacher's normalizers (priv_mean_std, point_cloud_mean_std)."""
        torch.set_num_threads(1)
        self.priv_mode = str(input_mode).startswith('proprio_priv_gt')
        assert not self.priv_mode or teacher is not None, 'privileged modes need the teacher normalizers'
        self.teacher = teacher
        ck = torch.load(checkpoint, map_location='cpu')
        self.mode = input_mode
        # history length from the checkpoint's positional-encoding table (1 cls row + history); 30 for all pre-H60 students
        self.hist_len = ck['model']['adapt_tconv.position_encoder.pe'].shape[1] - 1
        self.tactile = 'force' if input_mode.endswith('_force') else 'binary'  # TF channel keyed on the mode name
        self.model = ActorCritic(dict(NET, input_mode=input_mode, proprio_len=self.hist_len)).eval()
        self.model.load_state_dict(ck['model'], strict=True)
        self.rms = RunningMeanStd((96,)).eval()
        self.rms.load_state_dict(ck['running_mean_std'], strict=True)

    @torch.no_grad()
    def act(self, obs96, proprio_hist, tactile_hist, priv61=None, pc=None):
        """priv61 (61,) and pc (N, 3) are the raw teacher inputs; used only by proprio_priv_gt* modes."""
        inp = {'obs': self.rms(torch.as_tensor(np.asarray(obs96, np.float32))[None]),
               'proprio_hist': torch.as_tensor(np.asarray(proprio_hist, np.float32))[None]}
        if self.mode != 'proprio':
            inp['obj_ends'] = torch.zeros(1, 3, 6)
        if 'tactile' in self.mode:
            inp['tactile_hist'] = torch.as_tensor(np.asarray(tactile_hist, np.float32))[None]
        if self.priv_mode:
            pc = np.asarray(pc, np.float32)
            inp['priv_info'] = torch.as_tensor(self.teacher._norm('priv_mean_std', np.asarray(priv61, np.float32)))[None]
            inp['point_cloud_info'] = torch.as_tensor(self.teacher._norm('point_cloud_mean_std', pc))[None]
        mu, _, extrin_gt = self.model.act_inference(inp)
        # estimator modes: extrin_gt = ends_pred (3 frames x [end1 xyz, end2 xyz], hand-root relative); kept for trace=
        self.last_ends = None if extrin_gt is None else extrin_gt[0].numpy().copy()
        return mu.clamp(-1, 1)[0].numpy()
