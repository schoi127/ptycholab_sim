"""Circular phase error RMSE(k) and reconstruction error E(k) over the saved checkpoints, k = 0-500 (Sec. 3.2, S8).

Reads the full-data reconstructions of the first analysis and their checkpoint states.  Writes RMSE per
checkpoint, E(k) for every run, a per-run convergence summary, a check of RMSE(500) against the final
evaluation, and the drift statistics of the position corrections stored at each checkpoint.
Run as:  python convergence_checkpoints.py
"""
import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import h5py  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convdrift_lib as L  # noqa: E402
ec = L.ec
warnings.filterwarnings('ignore', category=RuntimeWarning)   # spurious floating-point flags from the BLAS matmul

COMMON = (0, 25, 100, 200, 300, 400, 500)     # states present for every run (found on disk)


def recorded_rmse():
    rec = {}
    for r in csv.DictReader(open(ec.RECORDED['control_metrics'])):
        if r['control_id'] in L.WIDTH_IDS:
            rec[r['control_id'] + ('' if r['variant'] == 'A_triplet' else '_pseedB')] = (float(r['rmse_circ_rad']), 'controls_and_averages/tables/control_metrics.csv')
    for r in csv.DictReader(open(ec.RECORDED['all_final_metrics'])):
        if r.get('run_id', '').startswith('cc_S2_offset_d120_mid/') and r.get('rmse_circ_rad'):
            rec['S2_' + r['run_id'].split('/')[-1]] = (float(r['rmse_circ_rad']), 'tables/all_final_metrics.csv')
    for r in csv.DictReader(open(ec.RECORDED['fullonly_B_gt_metrics'])):
        if r['run_id'].startswith('cc_S2_offset_d120_mid/'):
            rec['S2_' + r['run_id'].split('/')[-1]] = (float(r['rmse_circ_rad']), 'tables/fullonly_B_gt_metrics.csv')
    return rec


def main():
    t0 = time.time(); L.OUT.mkdir(parents=True, exist_ok=True)
    rec = recorded_rmse()
    rows = []; erows = []; srows = []; sanity = []; prow = []
    for r in L.run_list():
        ev = L.CheckpointEvaluator(r)
        cks = L.checkpoints(r['full_dir'])
        its = [k for k, _ in cks]
        assert all(k in its for k in COMMON), (r['run_key'], its)
        with np.load(cks[-1][1]) as n:
            E = n['error_curve'].astype(float)
        with h5py.File(Path(r['full_dir']) / 'reconstruction.h5', 'r') as h:
            E_h5 = h['error_curve'][:].astype(float); fidx = h['frame_indices'][:].astype(int)
        assert len(E) == 500 and cks[-1][0] == 500
        drift = L.true_drift(r['forward_dir'])
        dx = np.array([drift[i][0] for i in fidx]); dz = np.array([drift[i][1] for i in fidx])
        base = dict(run_key=r['run_key'], set=r['set'], control_id=r['control_id'], series=r['series'], width_urad=r['width_urad'])
        rk = {}
        for k, p in cks:
            obj = ev.native(p); m = ev.metrics(obj); rk[k] = m['rmse_circ_rad']
            with np.load(p) as n:
                ek = n['error_curve']; assert len(ek) == k and np.array_equal(ek, E[:k])
                px = n['pos_dx_m'] * 1e9; pz = n['pos_dz_m'] * 1e9
            rows.append(dict(**base, iteration=k, in_common_set=k in COMMON, in_planned_points=k in L.PREREG_POINTS,
                             rmse_circ_rad=m['rmse_circ_rad'], mae_circ_rad=m['mae_circ_rad'], phase_pearson_r=m['phase_pearson_r'],
                             E=float(E[k - 1]) if k >= 1 else '', metric_pixels=m['metric_pixels'], state_file=str(p), label=L.LABEL))
            if k >= 25:
                for ax, c, d in (('x', px, dx), ('z', pz, dz)):
                    s = L.axis_stats(c, d)
                    prow.append(dict(**base, iteration=k, axis=ax, **s, label=L.LABEL))
            if k == 500:
                same = float(abs(obj - ev.final_obj).max())
        for k in range(1, 501):
            erows.append(dict(run_key=r['run_key'], iteration=k, E=float(E[k - 1])))
        # Prespecified convergence quantities that the saved checkpoints allow
        common = {k: rk[k] for k in COMMON if k >= 25}
        allk = {k: v for k, v in rk.items() if k >= 25}
        kmin_c = min(common, key=common.get); kmin_a = min(allk, key=allk.get)
        d45 = rk[500] - rk[400]
        s = dict(**base, n_states=len(cks), states=' '.join(str(k) for k in its),
                 rmse_25=rk[25], rmse_100=rk[100], rmse_200=rk[200], rmse_300=rk[300], rmse_400=rk[400], rmse_500=rk[500],
                 rmse_500_minus_400=d45, abs_change_400_500_le_0p003=abs(d45) <= L.CONV_THRESHOLD_RAD,
                 min_rmse_common=common[kmin_c], argmin_common=kmin_c, rmse_500_minus_min_common=rk[500] - common[kmin_c],
                 early_semiconvergence_flag_common=(rk[500] - common[kmin_c]) > L.CONV_THRESHOLD_RAD,
                 min_rmse_all_states=allk[kmin_a], argmin_all_states=kmin_a, rmse_500_minus_min_all_states=rk[500] - allk[kmin_a],
                 early_semiconvergence_flag_all_states=(rk[500] - allk[kmin_a]) > L.CONV_THRESHOLD_RAD,
                 E_25=E[24], E_100=E[99], E_200=E[199], E_300=E[299], E_400=E[399], E_500=E[499],
                 E_rel_change_400_500=(E[499] - E[399]) / E[399], E_abs_rel_change_400_500_gt_0p01=abs(E[499] - E[399]) / E[399] > L.E_THRESHOLD_REL,
                 E_mean_401_500=float(E[400:].mean()), E_mean_301_400=float(E[300:400].mean()),
                 E_rel_change_window_means=float(E[400:].mean() / E[300:400].mean() - 1),
                 E_std_401_500_rel=float(E[400:].std() / E[400:].mean()),
                 # E(k) has a 6-iteration sawtooth (map smoothing every six iterations), so the point values at
                 # k = 400 and 500 sit at different phases; compare phase-matched 96-iteration windows instead:
                 E_mean_405_500=float(E[404:500].mean()), E_mean_305_400=float(E[304:400].mean()),
                 E_rel_change_phase_matched=float(E[404:500].mean() / E[304:400].mean() - 1),
                 E_mean_105_200=float(E[104:200].mean()), E_sawtooth_ptp_rel=float(np.ptp([E[300:][(np.arange(301, 501) % 6) == q].mean() for q in range(6)]) / E[300:].mean()),
                 E_min=float(E.min()), E_argmin=int(E.argmin()) + 1, E_500_over_min=float(E[499] / E.min()), label=L.LABEL)
        srows.append(s)
        rv, src = rec[r['run_key']]
        sanity.append(dict(run_key=r['run_key'], rmse_500_checkpoint=rk[500], rmse_recorded=rv, diff=rk[500] - rv, recorded_table=src,
                           max_abs_object_diff_ckpt500_vs_final_h5=same, max_abs_E_diff_npz_vs_h5_float32=float(abs(E - E_h5).max()),
                           ok=bool(abs(rk[500] - rv) <= 1e-9 and same == 0.0)))
        print(f"{r['run_key']:18s} RMSE 25/100/200/300/400/500 = " + ' '.join(f'{rk[k]:.4f}' for k in COMMON[1:]) +
              f"  d(400->500)={d45:+.4f}  E500={E[499]:.4f}", flush=True)
    L.write_csv(L.OUT / 'checkpoint_rmse.csv', rows)
    L.write_csv(L.OUT / 'error_curve_E.csv', erows)
    L.write_csv(L.OUT / 'convergence_summary.csv', srows)
    L.write_csv(L.OUT / 'convergence_sanity.csv', sanity)
    L.write_csv(L.OUT / 'checkpoint_position_drift.csv', prow)
    ok = all(s['ok'] for s in sanity)
    json.dump(dict(label=L.LABEL, n_runs=len(srows), n_states=len(rows), common_states=COMMON, sanity_all_ok=ok,
                   max_abs_rmse_diff=max(abs(s['diff']) for s in sanity), seconds=time.time() - t0),
              open(L.OUT / 'convergence_run.json', 'w'), indent=1)
    print('sanity ok' if ok else 'SANITY FAILED', round(time.time() - t0, 1), 's')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
