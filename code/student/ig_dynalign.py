"""Isaac Gym one-step / K-step harness for dynamics alignment to MuJoCo (experiment 1, steps b/c).

Builds the AllegroHandHora task (same asset, sim and controller settings as student training; every randomization, the
action noise and the random pen forces off), with one env slot per (episode of a next-state file) x (candidate).
Each slot gets that episode's pen asset (length) and scale at creation. A batch resets every env to a recorded Isaac Gym
state, runs K control steps of the recorded joint targets with IG's own torque PD loop (D term 0 at the first substep,
clip +-torque_limit), and returns the state after step 1 and step K, for comparison with MuJoCo (collect_nextstate_mj.py).
Per-env parameters that can change at runtime: shape friction / restitution / compliance / rest_offset (hand and pen),
P / D gain multipliers, joint friction / armature. Pen angular damping is an asset option (one value per process,
env PENSPIN_OBJ_ANGDAMP, needs the falign/dynalign patch in allegro_hand_hora.py).

usage (student repo root, its env):
  python ig_dynalign.py check <next.npz> <out.json> [params=record|<prefix>_cem.json]
  python ig_dynalign.py cem <train_next.npz> <out_prefix> [pop=32] [gens=20] [batches=8]
  python ig_dynalign.py delta_fit <next.npz> <out.npz> [cands=32] [iters=6] [sd=0.03] [bound=0.1]
  python ig_dynalign.py delta_train <fit1.npz,fit2.npz> <out.pt> [steps=6000]
  python ig_dynalign.py delta_check <val_next.npz> <net.pt> <out.json>
"""
import json
import os
import sys
import time
import types
import isaacgym  # noqa: F401
from isaacgym import gymapi, gymtorch
import numpy as np
import torch
from hydra import compose, initialize
from omegaconf import OmegaConf

OmegaConf.register_new_resolver('eq', lambda x, y: x.lower() == y.lower())
OmegaConf.register_new_resolver('contains', lambda x, y: x.lower() in y.lower())
OmegaConf.register_new_resolver('if', lambda pred, a, b: a if pred else b)
OmegaConf.register_new_resolver('resolve_default', lambda default, arg: default if arg == '' else arg)

TASK_OVERRIDES = [  # = run_train_local.sh task arguments, randomization / noise / forces off
    'task.env.randomForceProbScalar=0.0', 'task.env.rotation_axis=+z', 'task.env.reward.pencil_z_dist_penalty_scale=-1.0',
    'task.env.forceScale=0', 'task.env.randomization.obs_noise_t_scale=0.0', 'task.env.randomization.obs_noise_e_scale=0.0',
    'task.env.randomization.action_noise_t_scale=0.0', 'task.env.randomization.action_noise_e_scale=0.0',
    'task.env.randomization.randomizeMass=False', 'task.env.randomization.randomizeCOM=False',
    'task.env.randomization.randomizeFriction=False', 'task.env.randomization.randomizePDGains=False',
    'task.env.object.type=cylinder_pencil-5-7', 'task.env.genGraspCategory=pencil', 'task.env.numObservations=276',
    'task.env.privInfo.enable_obj_orientation=True', 'task.env.privInfo.enable_ft_pos=True',
    'task.env.privInfo.enable_obj_angvel=True', 'task.env.privInfo.enable_tactile=True',
    'task.env.randomization.randomizeScaleList=[0.29]', 'task.env.grasp_cache_name=allegro_round_tip_thin',
    'task.env.hora.point_cloud_sampled_dim=100', 'task.env.initPoseMode=low', 'task.env.reset_height_threshold=0.605',
    'task.env.reward.angvelClipMax=0.5', 'task.env.enable_obj_ends=True']
PARAMS = {  # name: (default, low, high) searched by CEM (shape params apply to hand and pen shapes alike)
    'friction': (1.0, 0.3, 3.0), 'restitution': (0.0, 0.0, 1.0), 'compliance': (0.0, 0.0, 0.05), 'rest_offset': (0.0, -0.002, 0.0015),
    'p_mult': (1.0, 0.7, 1.3), 'd_mult': (1.0, 0.5, 2.0), 'joint_friction': (0.01, 0.0, 0.05), 'armature': (0.001, 0.0, 0.01)}


class IGDyn:
    def __init__(self, slots, device='cuda:0'):
        """slots: list of (obj_scale, pen_len_unscaled, obj_mass), one per env."""
        n = len(slots)
        with initialize(config_path='configs', version_base=None):
            cfg = compose(config_name='config', overrides=['task=AllegroHandHora', 'headless=True', f'task.env.numEnvs={n}',
                                                           f'sim_device={device}', f'rl_device={device}'] + TASK_OVERRIDES)
        from penspin.tasks import isaacgym_task_map
        from penspin.tasks import allegro_hand_hora as ahh
        from penspin.utils.reformat import omegaconf_to_dict
        task_cfg = omegaconf_to_dict(cfg.task)
        # per-env pen asset and scale: intercept the two numpy draws of _create_envs (object type, scale)
        real_np = ahh.np
        types_q, scales_q = [], [float(s[0]) for s in slots]
        proxy = types.SimpleNamespace(**{k: getattr(real_np, k) for k in dir(real_np) if not k.startswith('__')})
        state = {'lens': None}

        def choice(a, *args, **kw):
            if state['lens'] is None:  # first call: object assets are loaded, map pen lengths to type ids
                env_obj = state['env_ref']
                lens = []
                for t in env_obj.object_type_list:
                    si = real_np.load(os.path.join(os.path.dirname(ahh.__file__), '../../', env_obj.asset_files_dict[t].replace('.urdf', '.npy')))[0]
                    lens.append(round(float(si[0] * si[1] * 2), 2))
                state['lens'] = lens
                for s in slots:
                    m = [i for i, L in enumerate(lens) if abs(L - s[1]) < 1e-3]
                    assert m, (s, lens)
                    types_q.append(m[0])
            return types_q.pop(0)

        def uniform(lo=0.0, hi=1.0, size=None):
            if size is None and abs(hi - lo - 0.05) < 1e-6:  # the per-env scale draw
                return scales_q.pop(0)
            return real_np.random.uniform(lo, hi, size)
        proxy.random = types.SimpleNamespace(**{k: getattr(real_np.random, k) for k in dir(real_np.random) if not k.startswith('__')})
        proxy.random.choice = choice
        proxy.random.uniform = uniform
        orig_create = ahh.AllegroHandHora._create_envs

        def create_envs(self_, *a, **kw):
            state['env_ref'] = self_
            return orig_create(self_, *a, **kw)
        ahh.np = proxy; ahh.AllegroHandHora._create_envs = create_envs
        try:
            self.env = isaacgym_task_map['AllegroHandHora'](config=task_cfg, sim_device=device, graphics_device_id=cfg.graphics_device_id, headless=True)
        finally:
            ahh.np = real_np; ahh.AllegroHandHora._create_envs = orig_create
        e = self.env
        assert not types_q and not scales_q
        self.n, self.dev = n, e.device
        sc = e.priv_info_buf[:, e.priv_info_dict['obj_scale'][0]].cpu().numpy() if hasattr(e, 'priv_info_dict') else None
        self.gym, self.sim = e.gym, e.sim
        self.obj_h = [self.gym.find_actor_handle(ev, 'object') for ev in e.envs]
        self.hand_h = [self.gym.find_actor_handle(ev, 'hand') for ev in e.envs]
        for i, ev in enumerate(e.envs):  # pen mass from the record (as in MuJoCo)
            pr = self.gym.get_actor_rigid_body_properties(ev, self.obj_h[i]); pr[0].mass = float(slots[i][2])
            self.gym.set_actor_rigid_body_properties(ev, self.obj_h[i], pr, True)
        self.base_p = e.p_gain.clone(); self.base_d = e.d_gain.clone()
        self.scale_check = sc
        self.cur = {k: np.full(n, v[0]) for k, v in PARAMS.items()}

    def set_params(self, **kw):
        e, g = self.env, self.gym
        for k, v in kw.items():
            self.cur[k] = np.broadcast_to(np.asarray(v, float), (self.n,)).copy()
        c = self.cur
        for i, ev in enumerate(e.envs):
            for h in (self.hand_h[i], self.obj_h[i]):
                sp = g.get_actor_rigid_shape_properties(ev, h)
                for p in sp:
                    p.friction, p.restitution, p.compliance, p.rest_offset = float(c['friction'][i]), float(c['restitution'][i]), float(c['compliance'][i]), float(c['rest_offset'][i])
                g.set_actor_rigid_shape_properties(ev, h, sp)
            dp = g.get_actor_dof_properties(ev, self.hand_h[i])
            dp['friction'][:] = c['joint_friction'][i]; dp['armature'][:] = c['armature'][i]
            g.set_actor_dof_properties(ev, self.hand_h[i], dp)
        e.p_gain[:] = self.base_p * torch.as_tensor(c['p_mult'], device=self.dev, dtype=torch.float)[:, None]
        e.d_gain[:] = self.base_d * torch.as_tensor(c['d_mult'], device=self.dev, dtype=torch.float)[:, None]

    def _read(self):
        e = self.env
        self.gym.refresh_dof_state_tensor(self.sim); self.gym.refresh_actor_root_state_tensor(self.sim)
        r = e.root_state_tensor[e.object_indices]
        return torch.cat([e.allegro_hand_dof_pos, e.allegro_hand_dof_vel, r[:, :13]], 1).cpu().numpy().copy()

    @torch.no_grad()
    def run(self, state0, targets, delta=None, delta_fn=None):
        """state0 (n,45), targets (n,K,16) -> (next1, nextK) (n,45). delta: optional (n,K,16) added to the PD target."""
        e, g, dev = self.env, self.gym, self.dev
        s = torch.as_tensor(state0, device=dev, dtype=torch.float)
        tg = torch.as_tensor(targets, device=dev, dtype=torch.float)
        if delta is not None:
            tg = tg + torch.as_tensor(delta, device=dev, dtype=torch.float)
        lo, hi = e.allegro_hand_dof_lower_limits, e.allegro_hand_dof_upper_limits
        e.allegro_hand_dof_pos[:] = s[:, :16]; e.allegro_hand_dof_vel[:] = s[:, 16:32]
        e.root_state_tensor[e.object_indices, :13] = s[:, 32:45]
        oi = e.object_indices.to(torch.int32); hi_ = e.hand_indices.to(torch.int32)
        g.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(e.root_state_tensor), gymtorch.unwrap_tensor(oi), len(oi))
        g.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(e.dof_state), gymtorch.unwrap_tensor(hi_), len(hi_))
        out1 = None
        for k in range(tg.shape[1]):
            target = torch.max(torch.min(tg[:, k], hi), lo)
            if delta_fn is not None:  # residual action model: PD target = target + delta(state, target)
                g.refresh_dof_state_tensor(self.sim); g.refresh_actor_root_state_tensor(self.sim)
                st = torch.cat([e.allegro_hand_dof_pos, e.allegro_hand_dof_vel, e.root_state_tensor[e.object_indices, :13]], 1)
                target = torch.max(torch.min(target + delta_fn(st, target), hi), lo)
            g.refresh_dof_state_tensor(self.sim)
            prev = e.allegro_hand_dof_pos.clone()
            for _ in range(e.control_freq_inv):
                g.refresh_dof_state_tensor(self.sim)
                q = e.allegro_hand_dof_pos
                vel = (q - prev) / e.dt
                prev = q.clone()
                tau = torch.clip(e.p_gain * (target - q) - e.d_gain * vel, -e.torque_limit, e.torque_limit).contiguous()
                g.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(tau))
                g.simulate(self.sim)
            if k == 0:
                out1 = self._read()
        return out1, self._read()


def quat_err(a, b):  # xyzw
    return 2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1))


def errors(x, y):
    """per-sample errors between two (n,45) states."""
    return {'q_max_rad': np.abs(x[:, :16] - y[:, :16]).max(1), 'pen_pos_cm': np.linalg.norm(x[:, 32:35] - y[:, 32:35], axis=1) * 100,
            'pen_rot_rad': quat_err(x[:, 35:39], y[:, 35:39]), 'pen_linvel': np.linalg.norm(x[:, 39:42] - y[:, 39:42], axis=1),
            'pen_angvel': np.linalg.norm(x[:, 42:45] - y[:, 42:45], axis=1)}


def summarize(err):
    return {k: {'mean': round(float(v.mean()), 5), 'median': round(float(np.median(v)), 5)} for k, v in err.items()}


def load_next(path):
    d = dict(np.load(path, allow_pickle=True))
    pc_len = {}
    rp = str(d['record'])
    if not os.path.isabs(rp):  # record paths are relative to the MuJoCo workspace (<mj>/runs/dynalign/<file>.npz)
        rp = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(path)))), rp)
    rec = np.load(rp)
    scale = rec['obj_scale'].astype(float); pc = rec['obj_point_cloud_local']
    for e in np.unique(d['episode']):
        pc_len[int(e)] = round(float(np.round((pc[e, :, 2].max() - pc[e, :, 2].min()) / scale[e], 2)), 2)
    d['pen_len_unscaled'] = pc_len
    return d


def episode_slots(d):
    eps = sorted(int(e) for e in np.unique(d['episode']))
    return eps, [(float(d['obj_scale'][e]), d['pen_len_unscaled'][e], float(d['obj_mass'][e])) for e in eps]


def check(next_path, out, params=None):
    """params: None = defaults; 'record' = per-episode friction / restitution of the Isaac Gym record (harness sanity check);
    <file>_cem.json = its fitted parameters."""
    d = load_next(next_path)
    eps, slots = episode_slots(d)
    rows_by_ep = {e: np.nonzero(d['episode'] == e)[0] for e in eps}
    reps = max(1, 1024 // len(eps))
    sim = IGDyn(slots * reps)
    if params == 'record':
        sim.set_params(friction=np.tile([float(d['obj_friction'][e]) for e in eps], reps),
                       restitution=np.tile([float(d['obj_restitution'][e]) for e in eps], reps))
    elif params:
        sim.set_params(**json.load(open(params))['fitted'])
    T = max(len(v) for v in rows_by_ep.values())
    ig1, igK, idx = [], [], []
    t0 = time.time()
    for b in range(0, T, reps):
        rows = []
        for r in range(reps):
            for e in eps:
                ii = rows_by_ep[e]; rows.append(ii[(b + r) % len(ii)])
        rows = np.array(rows)
        a1, aK = sim.run(d['state0'][rows], d['targets'][rows])
        ig1.append(a1); igK.append(aK); idx.append(rows)
    idx = np.concatenate(idx); ig1 = np.concatenate(ig1); igK = np.concatenate(igK)
    _, first = np.unique(idx, return_index=True)
    idx, ig1, igK = idx[first], ig1[first], igK[first]
    full = d['k_valid'][idx] == int(d['K'])
    res = {'next': next_path, 'params': params or 'default', 'params_used': {k: float(np.mean(v)) for k, v in sim.cur.items()}, 'states': int(len(idx)), 'wall_s': round(time.time() - t0, 1), 'scale_check_ok': None,
           'ig_vs_mj_1step': summarize(errors(ig1, d['mj_next1'][idx])),
           'ig_vs_mj_Kstep': summarize(errors(igK[full], d['mj_nextK'][idx][full])),
           'harness_vs_igrecord_1step (record has action noise + random forces)': summarize(errors(ig1, d['ig_next1_record'][idx])),
           'mj_vs_igrecord_1step': summarize(errors(d['mj_next1'][idx], d['ig_next1_record'][idx]))}
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(out, 'w'), indent=1)


def cem(train_path, prefix, pop='32', gens='20', batches='8'):
    pop, gens, batches = int(pop), int(gens), int(batches)
    dtr = load_next(train_path)
    eps, slots = episode_slots(dtr)
    keep = [i for i, e in enumerate(eps) if np.any((dtr['episode'] == e) & (dtr['k_valid'] == int(dtr['K'])))]  # episodes with >= K steps
    eps, slots = [eps[i] for i in keep], [slots[i] for i in keep]
    sim = IGDyn(slots * pop)
    names = list(PARAMS)
    lo = np.array([PARAMS[k][1] for k in names]); hi = np.array([PARAMS[k][2] for k in names])
    mu = np.array([PARAMS[k][0] for k in names]); sd = (hi - lo) / 4
    full_rows = {e: np.nonzero((dtr['episode'] == e) & (dtr['k_valid'] == int(dtr['K'])))[0] for e in eps}
    rng = np.random.default_rng(0)
    scale = clip = None
    log = []

    def score(err):  # normalized by the default-parameter errors (set in generation 0)
        return sum(err[k] / scale[k] for k in ('q_max_rad', 'pen_pos_cm', 'pen_rot_rad'))

    def evaluate(cands, n_batch, d, rows_by_ep, eps_):
        sim.set_params(**{k: np.repeat(cands[:, j], len(eps_)) for j, k in enumerate(names)})
        tot = np.zeros(len(cands)); parts = []
        for b in range(n_batch):
            rows = np.array([rng.choice(rows_by_ep[e]) for e in eps_])
            rr = np.tile(rows, len(cands))
            a1, aK = sim.run(d['state0'][rr], d['targets'][rr])
            e1 = errors(a1, d['mj_next1'][rr]); eK = errors(aK, d['mj_nextK'][rr])
            parts.append((e1, eK))
        agg = {}
        for key in ('q_max_rad', 'pen_pos_cm', 'pen_rot_rad'):
            agg[key] = np.stack([np.concatenate([p[0][key] for p in parts]), np.concatenate([p[1][key] for p in parts])])  # (2, n)
        return agg

    # generation 0: default parameters define the error scale
    default = mu[None].repeat(pop, 0)
    agg = evaluate(default, batches, dtr, full_rows, eps)
    clip = {k: 10 * float(np.median(v)) for k, v in agg.items()}  # per-sample errors clipped at 10x the default median:
    scale = {k: float(np.minimum(v, clip[k]).mean()) for k, v in agg.items()}  # rare pen drops would otherwise dominate
    print('default clip', clip, 'scale (clipped mean)', scale, flush=True)
    for gnr in range(gens):
        cands = np.clip(mu + sd * rng.standard_normal((pop, len(names))), lo, hi)
        cands[0] = mu; cands[1] = default[0]  # current mean and the Isaac Gym defaults, on the same states
        agg = evaluate(cands, batches, dtr, full_rows, eps)
        per = np.zeros(pop)
        for key in agg:
            v = np.minimum(agg[key], clip[key]).reshape(2, batches, pop, -1).mean((1, 3))  # (2, pop): samples are (batch, candidate, episode)
            per += (v / scale[key]).sum(0)
        elite = np.argsort(per)[:max(4, pop // 8)]
        mu, sd = cands[elite].mean(0), np.maximum(cands[elite].std(0), (hi - lo) / 100)
        rec = {'gen': gnr, 'best_score': float(per[elite[0]]), 'default_score': float(per[1]), 'mean_score': float(per[0]), 'mean_elite': dict(zip(names, map(float, mu))),
               'best': dict(zip(names, map(float, cands[elite[0]])))}
        log.append(rec); print(json.dumps(rec), flush=True)
    # validation on the held-out record: run `check <val_next> <out> params=<prefix>_cem.json` (and without params) afterwards
    json.dump({'params': names, 'fitted': dict(zip(names, map(float, mu))), 'scale': scale, 'clip': clip, 'log': log}, open(prefix + '_cem.json', 'w'), indent=1)
    print('CEM_DONE', prefix + '_cem.json', flush=True)


MED1 = {'q_max_rad': 0.0038, 'pen_pos_cm': 0.046, 'pen_rot_rad': 0.026}  # default IG vs MuJoCo 1-step medians (check, pairT100)


def score1(err):
    return sum(np.minimum(err[k] / MED1[k], 10.0) for k in MED1)  # per sample, each term clipped at 10x the default median


def delta_fit(next_path, out, cands='32', iters='6', sd='0.03', bound='0.1'):
    """Per-sample optimal residual delta (16) on the PD target: IG(s, a + delta) ~ MuJoCo(s, a) after one control step."""
    C, I, sd0, B = int(cands), int(iters), float(sd), float(bound)
    d = load_next(next_path)
    eps, slots = episode_slots(d)
    S = len(eps)
    rows_by_ep = {}
    for e in eps:
        ii = np.nonzero(d['episode'] == e)[0]
        rows_by_ep[e] = ii[np.argsort(d['t'][ii])]
    sim = IGDyn(slots * C)
    rng = np.random.default_rng(0)
    N = len(d['episode'])
    dstar = np.zeros((N, 16), np.float32); s0 = np.full(N, np.nan, np.float32); s1 = np.full(N, np.nan, np.float32)
    T = max(len(v) for v in rows_by_ep.values())
    t0 = time.time()
    for b in range(T):
        valid = np.array([b < len(rows_by_ep[e]) for e in eps])
        rows = np.array([rows_by_ep[e][min(b, len(rows_by_ep[e]) - 1)] for e in eps])
        st = np.tile(d['state0'][rows], (C, 1)); tg = d['targets'][rows][:, :1]; mj = np.tile(d['mj_next1'][rows], (C, 1))
        mean = np.zeros((S, 16)); sdv = np.full((S, 16), sd0)
        best = np.full(S, np.inf); bestd = np.zeros((S, 16)); base = None
        for it in range(I):
            cand = np.clip(mean[None] + sdv[None] * rng.standard_normal((C, S, 16)), -B, B)
            cand[0] = mean; cand[1] = 0.0
            a1, _ = sim.run(st, np.tile(tg, (C, 1, 1)), delta=cand.reshape(C * S, 1, 16))
            sc = score1(errors(a1, mj)).reshape(C, S)
            if base is None:
                base = sc[1].copy()
            el = np.argsort(sc, 0)[:4]  # (4, S)
            elite = np.take_along_axis(cand, el[..., None], 0)
            mean, sdv = elite.mean(0), np.maximum(elite.std(0), 1e-3)
            j = sc.argmin(0); bs = sc[j, np.arange(S)]; better = bs < best
            best[better] = bs[better]; bestd[better] = cand[j, np.arange(S)][better]
        dstar[rows[valid]] = bestd[valid]; s0[rows[valid]] = base[valid]; s1[rows[valid]] = best[valid]
        if b % 20 == 0:
            m = ~np.isnan(s0)
            print(json.dumps({'batch': b, 'of': T, 'score_zero_delta': float(np.nanmean(s0)), 'score_best': float(np.nanmean(s1)),
                              'mean_abs_delta': float(np.abs(dstar[m]).mean()), 'wall_s': round(time.time() - t0, 1)}), flush=True)
    np.savez_compressed(out, next=next_path, delta_star=dstar, score_zero=s0, score_best=s1, bound=B)
    print('DELTA_FIT_DONE', json.dumps({'out': out, 'score_zero_delta': float(np.nanmean(s0)), 'score_best': float(np.nanmean(s1)),
                                        'mean_abs_delta': float(np.abs(dstar).mean())}), flush=True)


from dynalign_delta import DeltaNet, delta_features  # noqa: E402  (single definition, also used by the training env)


def delta_train(fit_paths, out, steps='6000', lr='1e-3'):
    """fit_paths: comma-separated delta_fit outputs (their next files give the inputs). Holds out 10% of episodes."""
    X, Tg, Y, E = [], [], [], []
    for k, fp in enumerate(fit_paths.split(',')):
        f = np.load(fp, allow_pickle=True); d = np.load(str(f['next']))
        m = ~np.isnan(f['score_zero'])
        X.append(d['state0'][m]); Tg.append(d['targets'][m][:, 0]); Y.append(f['delta_star'][m]); E.append(d['episode'][m] + 1000 * k)
    X, Tg, Y, E = (np.concatenate(v) for v in (X, Tg, Y, E))
    rng = np.random.default_rng(0); ue = np.unique(E); val_e = set(rng.choice(ue, max(1, len(ue) // 10), replace=False).tolist())
    va = np.array([e in val_e for e in E])
    dev = 'cuda'
    Xt, Tt, Yt = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in (X, Tg, Y))
    net = DeltaNet(bound=float(np.load(fit_paths.split(',')[0])['bound'])).to(dev)
    trm = torch.as_tensor(~va, device=dev)
    F = delta_features(Xt[trm], Tt[trm])
    net.mu.copy_(F.mean(0)); net.sd.copy_(F.std(0) + 1e-6)
    opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=1e-4)
    tr_idx = np.nonzero(~va)[0]; va_idx = np.nonzero(va)[0]
    hist = []
    for it in range(int(steps)):
        bi = torch.as_tensor(rng.choice(tr_idx, 1024), device=dev)
        loss = (net(Xt[bi], Tt[bi]) - Yt[bi]).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 500 == 0 or it == int(steps) - 1:
            with torch.no_grad():
                vi = torch.as_tensor(va_idx, device=dev)
                vl = float((net(Xt[vi], Tt[vi]) - Yt[vi]).abs().mean()); zl = float(Yt[vi].abs().mean())
            hist.append({'step': it, 'train_l1': float(loss), 'val_l1': vl, 'val_l1_zero_pred': zl}); print(json.dumps(hist[-1]), flush=True)
    torch.save({'state_dict': net.state_dict(), 'bound': net.bound, 'hist': hist, 'fits': fit_paths}, out)
    print('DELTA_TRAIN_DONE', out, flush=True)


def delta_check(next_path, net_path, out):
    """Held-out check: IG + delta net (closed loop at every control step) vs MuJoCo, against plain IG on the same states."""
    ck = torch.load(net_path, map_location='cuda')
    net = DeltaNet(bound=ck['bound']).cuda(); net.load_state_dict(ck['state_dict']); net.eval()
    d = load_next(next_path)
    eps, slots = episode_slots(d)
    rows_by_ep = {e: np.nonzero(d['episode'] == e)[0] for e in eps}
    reps = max(1, 1024 // len(eps))
    sim = IGDyn(slots * reps)
    T = max(len(v) for v in rows_by_ep.values())
    res = {'next': next_path, 'net': net_path}
    for name, fn in (('plain', None), ('delta_net', lambda st, tg: net(st, tg))):
        ig1, igK, idx = [], [], []
        for b in range(0, T, reps):
            rows = np.array([rows_by_ep[e][(b + r) % len(rows_by_ep[e])] for r in range(reps) for e in eps])
            a1, aK = sim.run(d['state0'][rows], d['targets'][rows], delta_fn=fn)
            ig1.append(a1); igK.append(aK); idx.append(rows)
        idx = np.concatenate(idx); ig1 = np.concatenate(ig1); igK = np.concatenate(igK)
        _, first = np.unique(idx, return_index=True); idx, ig1, igK = idx[first], ig1[first], igK[first]
        full = d['k_valid'][idx] == int(d['K'])
        e1 = errors(ig1, d['mj_next1'][idx]); eK = errors(igK[full], d['mj_nextK'][idx][full])
        res[name] = {'1step': summarize(e1), 'Kstep': summarize(eK), 'score1_mean': float(score1(e1).mean())}
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    mode = sys.argv[1]
    pos = [a for a in sys.argv[2:] if '=' not in a]; kw = dict(a.split('=', 1) for a in sys.argv[2:] if '=' in a)
    {'check': check, 'cem': cem, 'delta_fit': delta_fit, 'delta_train': delta_train, 'delta_check': delta_check}[mode](*pos, **kw)
