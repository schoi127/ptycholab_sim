#!/usr/bin/env python3
"""Statistics of the one-off reconstruction experiments P2 of the revision.

True positions (T1/T2), 2000-iteration continuation and kernel off, each compared with the standard first-analysis
reconstruction of the same forward data; the per-unit quantities come from rederive_confirm.evaluate_unit.

  convergence_class(rmse_by_k, e_by_k)   convergence class of one run and its two flags
  checkpoint_rmse(row, O, points)        RMSE(k) at the saved states (mask and truth from the final object)
  drift_diagnosis(row)                   r(c, d), least-squares slope, rms of e = d + c per axis
  drift_control(...)                     D(w), delta_D, S_std, S_T2, m, delta_S
  model_difference(...)                  arm minus M0 of the same data, graded by two threshold stages

Output: <out>/rederive_p2_stats.json.  Run: rederive_p2.py --out <folder> [--server-manifest <csv>]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rederive_members as rm                                              # noqa: E402
import rederive_confirm as rc                                              # noqa: E402

POINTS = (25, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000)   # iterations with a saved state
THRESHOLD = 0.003; E_REL = 0.01                                              # RMSE change (rad); relative change of E
STAGE1 = dict(rmse=0.005, RING_16=0.08); STAGE2 = dict(rmse=0.010, RING_16=0.16)   # RMSE in rad
PEARSON_FAIL = 0.5                         # phase correlation with the GT below this: not recovered


def convergence_class(rmse_by_k, e_by_k=None, threshold=THRESHOLD, e_rel=E_REL):
    """Convergence class relative to iteration 500.  ``rmse_by_k``: {evaluation point: RMSE}; K = 2000, else 1000.
    Returns dict(K, cls, early_semiconvergence, residual_keeps_changing); cls is None when K < 1000 (no extension)."""
    ks = sorted(k for k in rmse_by_k if k in POINTS)
    if 500 not in rmse_by_k:
        raise ValueError('the evaluation point 500 is needed')
    r500 = rmse_by_k[500]
    early = (r500 - min(rmse_by_k[k] for k in ks if k <= 500)) > threshold
    K = 2000 if 2000 in rmse_by_k else (1000 if 1000 in rmse_by_k else None)
    out = dict(K=K, cls=None, early_semiconvergence=bool(early), residual_keeps_changing=None)
    if K is None:
        return out
    after = [k for k in ks if 500 <= k <= K]
    if all(abs(rmse_by_k[k] - r500) <= threshold for k in after):
        cls = 'converged'
    elif r500 - rmse_by_k[K] > threshold:
        cls = 'decreasing after 500'
    elif rmse_by_k[K] - r500 > threshold:
        cls = 'increasing after 500'
    else:
        cls = 'non-monotonic'
    out['cls'] = cls
    if e_by_k and 500 in e_by_k and K in e_by_k:
        out['residual_keeps_changing'] = bool(abs(e_by_k[K] - e_by_k[500]) / e_by_k[500] > e_rel)
    return out


def _final_crop(path):
    import h5py
    with h5py.File(path, 'r') as h:
        x = h['object_crop_x_m'][:]; z = h['object_crop_z_m'][:]
        xx = h['object_x_m'][:]; zz = h['object_z_m'][:]
        ix = int(np.argmin(np.abs(xx - x[0]))); iz = int(np.argmin(np.abs(zz - z[0])))
        sl = (slice(iz, iz + len(z)), slice(ix, ix + len(x)))
        ill = h['illumination_map'][sl].astype(float); ill /= ill.max()
        err = h['error_curve'][:].astype(float)
    return x, z, sl, ill, err


def run_quantities(rmse_by_k, K=None):
    """Per-run quantities reported for the continuation runs, from the evaluation points in POINTS only:
      min_rmse_le_500 / argmin_le_500   the smallest RMSE(k), k <= 500 (ties: the smaller k)
      rmse_500_minus_400                RMSE(500) - RMSE(400) (None without a state at 400)
      max_abs_dev_after_500 / argmax_dev_after_500   max |RMSE(k) - RMSE(500)| over 500 <= k <= K (ties: the
                                        smaller k; None without K)
      rmse_500, rmse_K                  the two values themselves"""
    pts = {k: v for k, v in rmse_by_k.items() if k in POINTS}
    if 500 not in pts:
        raise ValueError('the evaluation point 500 is needed')
    r500 = pts[500]
    early = [k for k in sorted(pts) if k <= 500]
    k_min = min(early, key=lambda k: (pts[k], k))
    out = dict(rmse_500=r500, min_rmse_le_500=pts[k_min], argmin_le_500=k_min,
               rmse_500_minus_400=(r500 - pts[400]) if 400 in pts else None,
               rmse_K=None, max_abs_dev_after_500=None, argmax_dev_after_500=None)
    if K is not None:
        after = [k for k in sorted(pts) if 500 <= k <= K]
        k_dev = max(after, key=lambda k: (abs(pts[k] - r500), -k))
        out.update(rmse_K=pts[K], max_abs_dev_after_500=abs(pts[k_dev] - r500), argmax_dev_after_500=k_dev)
    return out


def checkpoint_rmse(row, O, points=POINTS):
    """{k: RMSE(k)} and {k: E(k)} of a width-series full reconstruction at its saved states.

    The region, the mask (final illumination >= 0.25 after resampling) and the truth are those of the final object of
    the same run; each state is resampled and compared exactly like the final object."""
    if row['loader'] != 'control116':
        raise rc.RederiveError('checkpoint evaluation is implemented for the width-series procedure only')
    x, z, sl, ill, err = _final_crop(row['path_full'])
    xu = x * 1e6; zu = z * 1e6
    with np.errstate(all='ignore'):
        wx = O.weights(xu, rc.GRID); wz = O.weights(zu, rc.GRID)
        truth = O.load_truth(row['truth_path'], xu * 1e-6, zu * 1e-6, row['forward_config'])
        tu = wz @ np.exp(1j * np.nan_to_num(truth['phase'], nan=0)) @ wx.T
        mask = (wz @ ill @ wx.T) >= 0.25
    rmse = {}; e = {}
    for k in points:
        p = os.path.join(row['ckpt_dir'], f'iter_{k:04d}', 'state.npz')
        if not os.path.isfile(p):
            continue
        with np.load(p) as n:
            obj = n['object_real'][sl].astype(float) + 1j * n['object_imag'][sl].astype(float)
            curve = np.asarray(n['error_curve'], float) if 'error_curve' in n.files else None
        with np.errstate(all='ignore'):
            u = wz @ (obj / np.maximum(np.abs(obj), 1e-30)) @ wx.T
        if not np.isfinite(u).all():
            raise rc.RederiveError('a saved state is not finite')
        rmse[k] = rc.circ_rmse(u, tu, mask)[0]
        # the saved state keeps the residual curve in double precision (the final file stores float32)
        if curve is not None and len(curve) >= k:
            e[k] = float(curve[k - 1])
        elif len(err) >= k:
            e[k] = float(err[k - 1])
    return rmse, e


def _tsv(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def drift_diagnosis(row):
    """Per axis: r(c, d), the least-squares slope of c on d and the rms of e = d + c after removing its mean (nm).
    d = true drift of a frame (mean over its sub-frames), c = final position correction of the frame."""
    d = {}
    for r in _tsv(row['stability_timeline']):
        d.setdefault(int(r['file_idx']), []).append((float(r['shift_x_nm']), float(r['shift_z_nm'])))
    out = {}
    cor = _tsv(row['frame_corrections_final'])
    idx = [int(r['file_idx']) for r in cor]
    for axis, col, j in (('x', 'pos_corr_x_nm', 0), ('z', 'pos_corr_z_nm', 1)):
        c = np.array([float(r[col]) for r in cor]); dd = np.array([np.mean([s[j] for s in d[i]]) for i in idx])
        e = dd + c
        out[axis] = dict(n=len(c), pearson_r=rc.pearson(c, dd),
                         slope=float(np.sum((dd - dd.mean()) * (c - c.mean())) / np.sum((dd - dd.mean()) ** 2)),
                         residual_rms_nm=float(np.sqrt(np.mean((e - e.mean()) ** 2))))
    return out


def phase_pearson(L):
    """Pearson correlation of the full phase with the GT phase over the mask."""
    p = rc.aligned(L['phase']['full'], L['gp'], L['mask'])
    return rc.pearson(p[L['mask']], L['gp'][L['mask']])


def drift_control(rmse_std, rmse_t2):
    """True-position control.  ``rmse_std`` / ``rmse_t2``: {(width, realization): RMSE}, realization 'A' or 'B'.
    Returns D(w) per realization, delta_D(w), S_std, S_T2, m per realization and delta_S."""
    out = {}
    widths = sorted({w for w, _ in rmse_t2})
    for w in widths:
        D = {}
        for real in ('A', 'B'):
            if (w, real) in rmse_std and (w, real) in rmse_t2:
                D[real] = rmse_std[(w, real)] - rmse_t2[(w, real)]
                out[f'D/{w:g}/{real}'] = D[real]
        if len(D) == 2:
            out[f'delta_D/{w:g}'] = abs(D['A'] - D['B'])
    S = {}
    for real in ('A', 'B'):
        if all((w, real) in d for w in (220.0, 60.0) for d in (rmse_std, rmse_t2)):
            s_std = rmse_std[(220.0, real)] - rmse_std[(60.0, real)]; s_t2 = rmse_t2[(220.0, real)] - rmse_t2[(60.0, real)]
            S[real] = s_t2
            out[f'S_std/{real}'] = s_std; out[f'S_T2/{real}'] = s_t2
            out[f'm/{real}'] = (1 - s_t2 / s_std) if s_std > 0 else None            # no m when S_std <= 0
    if len(S) == 2:
        out['delta_S'] = abs(S['A'] - S['B'])
    return out


def model_difference(arm, m0):
    """Arm minus M0 (same data, same engine) and the stage of each difference (0: inside stage 1, 1, 2)."""
    out = {}
    for name in ('rmse', 'RING_16'):
        if arm.get(name) is None or m0.get(name) is None:
            continue
        d = arm[name] - m0[name]
        out['d_' + name] = d
        out['stage_' + name] = 0 if abs(d) <= STAGE1[name] else (1 if abs(d) <= STAGE2[name] else 2)
    if arm.get('pearson') is not None:
        out['not_recovered'] = bool(arm['pearson'] < PEARSON_FAIL)
    return out


def _control_of(row, rows, rd13='a'):
    """The standard first-analysis reconstruction of the same forward data."""
    if rd13 != 'a':
        raise rc.RederiveError(f'rd13 ({rd13}) is not implemented; only (a), the first-analysis run of the same data')
    hit = [r for r in rows if r['engine_tag'] == 'C03' and r.get('forward_dir') == row.get('forward_dir')]
    return hit[0] if len(hit) == 1 else None


FILE_COLUMNS = ('path_full', 'path_even', 'path_odd', 'truth_path', 'frame_corrections_final', 'stability_timeline')


def run(rows, rd13, out_dir, O=None, log=print, groups=None):
    """Evaluate the accepted P2 arms of ``groups`` (None: every group) and their controls; write
    rederive_p2_stats.json."""
    O = O or rc.Originals(); rc.Originals.shared = O
    by_uid = {r['uid']: r for r in rows}; stats = {}; done = []
    arms = [r for r in rows if r['engine_tag'] == 'A100' and r['queue_class'] == 'p2' and r.get('accepted') is True
            and (groups is None or r.get('p2_group') in groups)]
    cache = {}

    def unit(r):
        if r['uid'] not in cache:
            e = rc.evaluate_unit(r, by_uid, O, keep_native=True)
            cache[r['uid']] = dict(rmse=e.get('rmse_circ_rad'), RING_16=e.get('RING_16'), RING_36=e.get('RING_36'),
                                   raw=e.get('raw'), ma3=e.get('ma3'), pearson=phase_pearson(e['_L']),
                                   C_GT_16=float(e['cgt'][16]) if 'cgt' in e else None, C_GT_36=float(e['cgt'][36]) if 'cgt' in e else None)
        return cache[r['uid']]
    std = {}; t2 = {}
    for r in arms:
        ctl = _control_of(r, rows, rd13); key = f"p2/{r['uid']}"
        stats[key + '/control_uid'] = ctl['uid'] if ctl else None
        a = unit(r); c = unit(ctl) if ctl else None
        for k in ('rmse', 'RING_16', 'RING_36', 'pearson', 'C_GT_16', 'C_GT_36'):
            stats[f'{key}/{k}'] = a[k]
            if c:
                stats[f'{key}/control_{k}'] = c[k]
        for cname in ('raw', 'ma3'):
            if a.get(cname):
                stats[f'{key}/{cname}_nm'] = a[cname]['nm']; stats[f'{key}/{cname}_status'] = a[cname]['status']
        w = rm.nominal_width(r.get('width_urad')); real = r.get('realization')
        name = r['unit_id']
        if name.startswith('P2a-T2') and c:
            t2[(w, real)] = a['rmse']; std[(w, real)] = c['rmse']
        if (name.startswith('P2c-') or name.startswith('P2d-T1') or name.startswith('P2d-N')) and c:
            for k, v in model_difference(a, c).items():
                stats[f'{key}/{k}'] = v
        if 'EXT2000' in name or r.get('n_iterations') == 2000:
            rmse, e = checkpoint_rmse(r, O)
            for k in sorted(rmse):
                stats[f'{key}/rmse_k{k}'] = rmse[k]
                if k in e:
                    stats[f'{key}/E_k{k}'] = e[k]
            if 500 in rmse:
                conv = convergence_class(rmse, e)
                for k, v in conv.items():
                    stats[f'{key}/conv_{k}'] = v
                for k, v in run_quantities(rmse, conv['K']).items():     # same names as in p2_convergence.csv
                    stats[f'{key}/conv_{k}'] = v
        if r.get('frame_corrections_final') and r.get('stability_timeline') and os.path.isfile(r['frame_corrections_final']):
            for axis, d in drift_diagnosis(r).items():
                for k, v in d.items():
                    stats[f'{key}/drift_{axis}_{k}'] = v
        done.append(r['uid'])
    for k, v in drift_control(std, t2).items():
        stats['p2/drift_control/' + k] = v
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    doc = dict(schema=1, common_path=rc.COMMON_PATH, readings={'p2_control_rule': rd13}, evaluated=sorted(done), stats=stats)
    tmp = out_dir / 'rederive_p2_stats.json.tmp'
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    os.replace(tmp, out_dir / 'rederive_p2_stats.json')
    log(f"P2 arms evaluated {len(done)}; rederive_p2_stats.json: {len(stats)} values, sha256 "
        f"{hashlib.sha256((out_dir / 'rederive_p2_stats.json').read_bytes()).hexdigest()}")
    return stats


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Statistics of the one-off reconstruction experiments (P2)')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--c04', default=rm.C04_DEFAULT); ap.add_argument('--c03', default=rm.C03_DEFAULT)
    ap.add_argument('--server-manifest', help='run list of the reconstruction server (default: newest returned list)')
    a = ap.parse_args(argv)
    rd = rc.READINGS
    res = rm.build(a.c04, a.c03, a.server_manifest, None, None, None, None, rd['loader_rule'], rd['pilot_pseedb_order'], rd['p4_truth_rule'])
    run(res['rows'], 'a', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
