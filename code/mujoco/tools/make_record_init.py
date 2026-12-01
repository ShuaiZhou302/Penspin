"""Extract the step-0 initial states of Isaac Gym records into one small file (what mj_dagger.py reads per episode).

usage: make_record_init.py <out.npz> <record.npz> [record.npz ...]
"""
import sys
import numpy as np

out = {k: [] for k in ('init_q', 'init_qd', 'init_obj', 'init_target', 'obs0', 'priv0', 'pc0', 'init_pose', 'pc_local',
                       'scale', 'mass', 'restitution', 'pen_length', 'term_length', 'source')}
names = None
for path in sys.argv[2:]:
    r = np.load(path)
    names = [str(x) for x in r['dof_names']] if names is None else names
    assert names == [str(x) for x in r['dof_names']]
    scale = r['obj_scale'].astype(float); pc = r['obj_point_cloud_local']
    ratio = np.round((pc[..., 2].max(1) - pc[..., 2].min(1)) / scale, 2)  # as closed_loop_mj.py penlen=ig
    assert set(ratio.tolist()) <= {0.4, 0.44, 0.48, 0.52}
    lengths, in_obs = r['lengths'], r['in_obs']
    for e in range(len(lengths)):
        if lengths[e] < 1:
            continue
        out['init_q'].append(r['init_q'][e]); out['init_qd'].append(r['init_qd'][e]); out['init_obj'].append(r['init_obj'][e])
        out['init_target'].append(r['init_target'][e]); out['obs0'].append(in_obs[e, 0]); out['priv0'].append(r['in_priv'][e, 0])
        out['pc0'].append(r['in_pc'][e, 0]); out['pc_local'].append(pc[e])
        out['init_pose'].append(in_obs[e, 1, :16] if lengths[e] > 1 else r['init_q'][e])
        out['scale'].append(scale[e]); out['mass'].append(r['obj_mass'][e]); out['restitution'].append(r['obj_restitution'][e])
        out['pen_length'].append(ratio[e] * scale[e]); out['term_length'].append(0.52 * scale[-1])
        out['source'].append(f'{path.split("/")[-1]}:{e}')
np.savez(sys.argv[1], dof_names=np.array(names), **{k: np.asarray(v) for k, v in out.items()})
print(sys.argv[1], len(out['source']), 'episodes')
