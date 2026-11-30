"""Helpers for the convergence of the phase error over saved checkpoints and the drift diagnosis (Sec. 3.2, S8).

Run sets of the first analysis (full-data reconstructions):
  W  the 13 angular spreads of the same-input series, two seeds each (26 runs)
  R  the reference-condition realizations seed1-3, two seeds each (6 runs).
A checkpoint is evaluated exactly like the final object, with the complex object replaced by the saved state on
the same native pixels.  The mask (final normalised illumination >= 0.25), the resampling weights and the ground
truth are those of the final evaluation and are kept fixed for every iteration k.
"""
from pathlib import Path
import csv
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalchain as ec  # noqa: E402

OUT = ec.ANALYSIS / 'convergence-drift'
LABEL = 'exploratory (first-analysis data)'
WIDTH_IDS = ['d030', 'd045', 'd060', 'd075', 'd090', 'd105', 'd120', 'd135', 'd150', 'd165', 'd182', 'd200', 'd220']
PREREG_POINTS = (25, 50, 75, 100, 150, 200, 300, 400, 500)     # prespecified iterations k <= 500
CONV_THRESHOLD_RAD = 0.003                                     # converged if |RMSE(500) - RMSE(400)| <= 3 mrad
E_THRESHOLD_REL = 0.01                                         # relative change of the error metric E


def run_list():
    """The 32 full-data runs: dict(run_key, set, control_id, series, width_urad, full_dir, forward_dir, ...)."""
    runs = []
    for m in ec.load_controls():
        if m['control_id'] not in WIDTH_IDS:
            continue
        series = 'A' if m['variant'] == 'A_triplet' else 'pseedB'
        full = Path(m['full_path'])
        runs.append(dict(run_key=f"{m['control_id']}{'' if series == 'A' else '_pseedB'}", set='W', control_id=m['control_id'],
                         series=series, width_urad=float(m['angular_fwhm_urad']), full_dir=full.parent,
                         forward_dir=Path(m['forward_config_path']).parent, control=m))
    for run in ec.load_inventory():
        if not run['run_id'].startswith('cc_S2_offset_d120_mid/'):
            continue
        seed = run['run_id'].split('/')[-1]
        full = Path(run['full']['path'])
        runs.append(dict(run_key=f'S2_{seed}', set='R', control_id='cc_S2', series='A', width_urad=120.0, full_dir=full.parent,
                         forward_dir=Path(run['forward_config']).parent, inventory=run))
        b = run.get('B_full', {})
        if b.get('exists'):
            bfull = Path(b['path'])
            fwd_b = Path(str(Path(run['forward_config']).parent) + '_pseedB')
            runs.append(dict(run_key=f'S2_{seed}_pseedB', set='R', control_id='cc_S2', series='pseedB', width_urad=120.0,
                             full_dir=bfull.parent, forward_dir=fwd_b if fwd_b.exists() else Path(run['forward_config']).parent,
                             inventory=run, b_spec=b))
    return runs


def checkpoints(full_dir):
    """Sorted list of (iteration, state.npz path)."""
    out = []
    for d in sorted((Path(full_dir) / 'checkpoints').glob('iter_*')):
        p = d / 'state.npz'
        if p.exists():
            out.append((int(d.name.split('_')[1]), p))
    return out


class CheckpointEvaluator:
    """Fixed evaluation frame of one full-data run; call ``metrics(obj_native)`` per checkpoint."""

    def __init__(self, r):
        self.r = r
        h5 = Path(r['full_dir']) / 'reconstruction.h5'
        if r['set'] == 'W':
            m = r['control']
            x, z, obj, il, _ = ec.objload(h5)                      # um, own illumination crop
            with h5py.File(h5, 'r') as h:
                xx = h['object_x_m'][:] * 1e6; zz = h['object_z_m'][:] * 1e6
            ix = int(np.argmin(abs(xx - x[0]))); iz = int(np.argmin(abs(zz - z[0])))
            self.sl = (slice(iz, iz + len(z)), slice(ix, ix + len(x)))
            wx = ec.weights(x, ec.GRID146); wz = ec.weights(z, ec.GRID146)
            truth = ec.load_truth(m['gt_path'], x * 1e-6, z * 1e-6, m['forward_config_path'])
            needed = np.outer(np.any(abs(wz) > 0, axis=0), np.any(abs(wx) > 0, axis=0))
            if not truth['valid'][needed].all():
                raise ValueError('stored GT lacks antialias support')
            self.resamp = lambda a: wz @ a @ wx.T
            self.tu = self.resamp(np.exp(1j * np.nan_to_num(truth['phase'], nan=0)))
            self.final_obj = obj
        else:
            run = r['inventory']
            d = ec.load_triplet(run); x_m, z_m = d['x_m'], d['z_m']   # common field of the A triplet
            with h5py.File(h5, 'r') as h:
                xx = h['object_x_m'][:]; zz = h['object_z_m'][:]
                sx = ec.native_slice(xx, x_m[0], len(x_m)); sz = ec.native_slice(zz, z_m[0], len(z_m))
                assert np.allclose(xx[sx], x_m, atol=1e-12, rtol=0) and np.allclose(zz[sz], z_m, atol=1e-12, rtol=0)
                obj = h['object_real'][sz, sx].astype(float) + 1j * h['object_imag'][sz, sx].astype(float)
                il = h['illumination_map'][sz, sx].astype(float); il /= il.max()
            self.sl = (sz, sx)
            truth = ec.load_truth(run['truth_path'], x_m, z_m, run['forward_config'])
            self.resamp = ec.resampler(x_m * 1e6, z_m * 1e6)
            self.tu = self.resamp(np.exp(1j * truth['phase']))
            self.final_obj = obj
        self.mask = self.resamp(il) >= .25
        self.gp, _ = ec.phasefield(self.tu)

    def native(self, state_npz):
        with np.load(state_npz) as n:
            return n['object_real'][self.sl].astype(float) + 1j * n['object_imag'][self.sl].astype(float)

    def metrics(self, obj):
        u = self.resamp(obj / np.maximum(abs(obj), 1e-30))
        g, _ = ec.gt_metrics(u, self.tu, self.mask)
        ph, _ = ec.phasefield(u)
        disp = ec.aligned_display(ph, self.gp, self.mask)
        with np.errstate(invalid='ignore', divide='ignore'):
            r = float(np.corrcoef(disp[self.mask], self.gp[self.mask])[0, 1]) if disp[self.mask].std() > 0 else float('nan')
        return dict(rmse_circ_rad=g['rmse_circ_rad'], mae_circ_rad=g['mae_circ_rad'], phase_pearson_r=r,
                    metric_pixels=g['metric_pixels'])


# Drift diagnosis
def read_tsv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def true_drift(forward_dir):
    """d_k: frame mean over all sub-exposures of shift_x_nm, shift_z_nm (stability_timeline.tsv).

    Returns dict file_idx -> (dx_nm, dz_nm, n_subframes)."""
    acc = {}
    for row in read_tsv(Path(forward_dir) / 'stability_timeline.tsv'):
        k = int(row['file_idx'])
        acc.setdefault(k, []).append((float(row['shift_x_nm']), float(row['shift_z_nm'])))
    return {k: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs])), len(vs)) for k, vs in acc.items()}


def corrections_final(full_dir):
    """c_k: pos_corr_x_nm, pos_corr_z_nm of frame_corrections_final.tsv, keyed by file_idx."""
    return {int(r['file_idx']): (float(r['pos_corr_x_nm']), float(r['pos_corr_z_nm']))
            for r in read_tsv(Path(full_dir) / 'frame_corrections_final.tsv')}


def axis_stats(c, d):
    """Per-axis comparison of position corrections c with the true drift d (nm, same frame order).

    slope = least-squares slope of c on d (with intercept); residual e = d + c, mean removed.
    Sign convention: the effective position is nominal - d in the forward model and nominal + c in the
    reconstruction, so a complete correction is c = -d + const, i.e. r = -1, slope = -1, e = const."""
    c = np.asarray(c, float); d = np.asarray(d, float)
    dc = c - c.mean(); dd = d - d.mean(); e = d + c; e = e - e.mean()
    sdd = float(dd @ dd); scc = float(dc @ dc)
    r = float(dd @ dc / np.sqrt(sdd * scc)) if sdd > 0 and scc > 0 else float('nan')
    return dict(pearson_r=r, slope=float(dd @ dc / sdd) if sdd > 0 else float('nan'),
                residual_rms_nm=float(np.sqrt(np.mean(e * e))), drift_rms_nm=float(np.sqrt(np.mean(dd * dd))),
                corr_rms_nm=float(np.sqrt(np.mean(dc * dc))), corr_mean_nm=float(c.mean()), drift_mean_nm=float(d.mean()),
                n=int(len(c)))


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
