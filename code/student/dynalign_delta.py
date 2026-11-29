"""Residual action model for dynamics alignment of Isaac Gym to MuJoCo (experiment 1, variant B).

delta(s, a): a correction added to the joint PD target, trained (ig_dynalign.py delta_fit / delta_train) so that one
Isaac Gym control step from state s with target a + delta lands where MuJoCo lands with target a. The training env uses
it when PENSPIN_DELTA_NET=<net.pt> is set (allegro_hand_hora.py); the policy, its observations and its own target
integration are unchanged, only the simulator's response to the target changes.
State s (45): q (16), qd (16), pen pos (3), pen quat xyzw (4), pen linvel (3), pen angvel world (3); a: target (16).
"""
import torch


def delta_features(st, target):
    pos = st[:, 32:35] - torch.tensor([0.0, 0.0, 0.5], device=st.device)  # pen position relative to the hand root
    return torch.cat([st[:, :16], 0.1 * st[:, 16:32], 10 * pos, st[:, 35:39], st[:, 39:42], 0.1 * st[:, 42:45], target, target - st[:, :16]], 1)


class DeltaNet(torch.nn.Module):
    def __init__(self, fdim=77, hidden=256, bound=0.1):
        super().__init__()
        self.register_buffer('mu', torch.zeros(fdim)); self.register_buffer('sd', torch.ones(fdim))
        self.bound = bound
        self.net = torch.nn.Sequential(torch.nn.Linear(fdim, hidden), torch.nn.ELU(), torch.nn.Linear(hidden, hidden), torch.nn.ELU(),
                                       torch.nn.Linear(hidden, 16))

    def forward(self, st, target):
        x = (delta_features(st, target) - self.mu) / self.sd
        return self.bound * torch.tanh(self.net(x))


def load_delta_net(path, device):
    ck = torch.load(path, map_location=device)
    net = DeltaNet(bound=ck['bound']).to(device)
    net.load_state_dict(ck['state_dict']); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net
