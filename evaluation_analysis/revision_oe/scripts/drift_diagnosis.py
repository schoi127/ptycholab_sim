"""Drift diagnosis: do the refined positions c_k follow the simulated stage drift d_k?  (Sec. 3.2, Supplement 1, S8)

For every full-data reconstruction of the first analysis, compares the final position corrections with the
frame-mean drift of the forward simulation per axis (correlation, slope, residual rms), tests alternative axis
pairings and frame lags, and checks the inputs for consistency.  Writes CSV tables and a short JSON summary.
Run as:  python drift_diagnosis.py
"""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convdrift_lib as L  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    L.OUT.mkdir(parents=True, exist_ok=True)
    rows = []; tests = []; checks = []; frames = []
    for r in L.run_list():
        fd = Path(r['full_dir']); fw = Path(r['forward_dir'])
        drift = L.true_drift(fw); corr = L.corrections_final(fd)
        with h5py.File(fd / 'reconstruction.h5', 'r') as h:
            fidx = h['frame_indices'][:].astype(int)
            hx = h['position_corr_x_m'][:] * 1e9; hz = h['position_corr_z_m'][:] * 1e9
        summ = {int(q['file_idx']): (float(q['mean_shift_x_nm']), float(q['mean_shift_z_nm']))
                for q in L.read_tsv(fw / 'position_instability_summary.tsv')}
        idx = sorted(corr)
        cx = np.array([corr[i][0] for i in idx]); cz = np.array([corr[i][1] for i in idx])
        dx = np.array([drift[i][0] for i in idx]); dz = np.array([drift[i][1] for i in idx])
        checks.append(dict(run_key=r['run_key'], n_frames_reconstructed=len(idx), n_frames_forward=len(drift),
                           excluded_file_idx=' '.join(str(i) for i in sorted(set(drift) - set(idx))),
                           subframes_per_frame=' '.join(str(v) for v in sorted({v[2] for v in drift.values()})),
                           tsv_file_idx_equals_h5_frame_indices=bool(np.array_equal(np.array(idx), fidx)),
                           max_abs_tsv_minus_h5_corr_nm=float(max(abs(cx - hx).max(), abs(cz - hz).max())),
                           max_abs_timeline_mean_minus_summary_nm=float(max(max(abs(drift[i][0] - summ[i][0]), abs(drift[i][1] - summ[i][1])) for i in drift)),
                           stability_timeline_sha256=sha(fw / 'stability_timeline.tsv')[:16], forward_dir=str(fw), label=L.LABEL))
        base = dict(run_key=r['run_key'], set=r['set'], control_id=r['control_id'], series=r['series'], width_urad=r['width_urad'])
        ex = dx + cx; ez = dz + cz
        e2 = np.sqrt(np.mean((ex - ex.mean()) ** 2 + (ez - ez.mean()) ** 2)); d2 = np.sqrt(np.mean((dx - dx.mean()) ** 2 + (dz - dz.mean()) ** 2))
        for ax, c, d in (('x', cx, dx), ('z', cz, dz)):
            s = L.axis_stats(c, d)
            rows.append(dict(**base, axis=ax, **s, residual_over_drift_rms=s['residual_rms_nm'] / s['drift_rms_nm'],
                             residual_rms_2d_nm=float(e2), drift_rms_2d_nm=float(d2),
                             mean_abs_corr_2d_nm=float(np.mean(np.hypot(cx, cz))), label=L.LABEL))
        # Alternatives: axis pairing and frame lag (lag in file_idx order, frames present in both)
        for cname, c in (('x', cx), ('z', cz)):
            for dname, dfull in (('x', 0), ('z', 1)):
                for lag in (-2, -1, 0, 1, 2):
                    keep = [j for j, i in enumerate(idx) if (i + lag) in drift]
                    d = np.array([drift[idx[j] + lag][dfull] for j in keep])
                    s = L.axis_stats(c[keep], d)
                    tests.append(dict(**base, corr_axis=cname, drift_axis=dname, frame_lag=lag, pearson_r=s['pearson_r'], slope=s['slope'],
                                      residual_rms_plus_nm=s['residual_rms_nm'],
                                      residual_rms_minus_nm=L.axis_stats(-c[keep], d)['residual_rms_nm'], n=s['n'],
                                      adopted=bool(cname == dname and lag == 0), label=L.LABEL))
        if r['run_key'] == 'd030':
            for j, i in enumerate(idx):
                frames.append(dict(file_idx=i, d_x_nm=dx[j], d_z_nm=dz[j], c_x_nm=cx[j], c_z_nm=cz[j], e_x_nm=ex[j] - ex.mean(), e_z_nm=ez[j] - ez.mean()))
        print(f"{r['run_key']:18s} " + '  '.join(f"{q['axis']}: r={q['pearson_r']:+.3f} slope={q['slope']:+.3f} res={q['residual_rms_nm']:.1f} (drift {q['drift_rms_nm']:.1f}) nm" for q in rows[-2:]), flush=True)
    L.write_csv(L.OUT / 'drift_diagnosis.csv', rows)
    L.write_csv(L.OUT / 'drift_convention_tests.csv', tests)
    L.write_csv(L.OUT / 'drift_frames_d030.csv', frames)
    L.write_csv(L.OUT / 'drift_input_checks.csv', checks)
    t030 = [t for t in tests if t['run_key'] == 'd030']
    best = {a: max((t for t in t030 if t['corr_axis'] == a), key=lambda t: abs(t['pearson_r'])) for a in ('x', 'z')}
    json.dump(dict(label=L.LABEL, n_runs=len(checks),
                   distinct_timeline_hashes=sorted({c['stability_timeline_sha256'] for c in checks}),
                   d030_best_alternative={a: {k: best[a][k] for k in ('corr_axis', 'drift_axis', 'frame_lag', 'pearson_r', 'slope')} for a in best},
                   all_inputs_consistent=all(c['tsv_file_idx_equals_h5_frame_indices'] and c['max_abs_tsv_minus_h5_corr_nm'] < 1e-3
                                             and c['max_abs_timeline_mean_minus_summary_nm'] < 1e-3 for c in checks)),
              open(L.OUT / 'drift_run.json', 'w'), indent=1)
    print(json.dumps(json.load(open(L.OUT / 'drift_run.json')), indent=1))


if __name__ == '__main__':
    main()
