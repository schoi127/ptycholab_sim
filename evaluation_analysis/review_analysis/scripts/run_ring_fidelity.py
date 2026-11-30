#!/usr/bin/env python3
"""Ring-resolved fidelity of the first-analysis triplets (Supplement 1, S7).

C_GT, C_res, the residual correlation C_res' after projecting out the ground truth, and the four-term
decomposition of the half-data FRC on all 65 rings, for the A-series triplets on the 146 x 146, 116 nm grid
without registration.  Writes per-ring curves, per-member and per-condition summaries as CSV.
Run as:  python run_ring_fidelity.py
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '2')
import csv, sys, warnings
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalchain as ec

warnings.filterwarnings('ignore', message='.*encountered in matmul')
OUT = ec.ANALYSIS / 'registration'
LABEL = 'exploratory (first-analysis data)'
CONDNO = dict(d182=3, d150=4, d150lo=5, d030=6, d045=7, d060=8, d075=9, d090=10, d105=11, d135=12, d165=13, d200=14, d220=15)
QUANT = ('half_FRC_raw', 'C_GT', 'C_res', 'C_res_prime', 'term_GG', 'term_GE2', 'term_E1G', 'term_E1E2')
# Values reported in Sec. 3.1 of the original submission (3-4 decimals), used as a consistency check
RECORDED_S2 = {1: dict(C_GT_36=-0.0733, C_res_36=0.4646, C_GT_16=0.607, C_res_16=0.710),
               2: dict(C_GT_36=-0.1281, C_res_36=0.3838, C_GT_16=0.707, C_res_16=0.766),
               3: dict(C_GT_36=-0.0627, C_res_36=0.6176, C_GT_16=0.665, C_res_16=0.728)}


def write(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def band(v, valid, idx):
    idx = np.array(idx); ok = valid[idx] & np.isfinite(v[idx])
    return (float(v[idx][ok].mean()) if ok.any() else None), int(ok.sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True); rt = ec.ring_table()
    inv = {r['run_id']: r for r in ec.load_inventory()}; items = []
    for arm, seeds, cond, no in (('cc_S2_offset_d120_mid', (1, 2, 3), 'reference', 1), ('cc_S3_offset_d182_lo', (1, 2, 3, 4, 5), 'broad_low', 2),
                                 ('b30_N1_cells_d120_mid', (1, 2), 'phantom_cellular_C146', 16), ('b30_N2_curves_d120_mid', (1, 2), 'phantom_curvilinear_C146', 17),
                                 ('b30_star_d120_mid', (1, 2, 3), 'B30_star_C146', 18)):
        for s in seeds:
            items.append((cond, no, f'{arm}/seed{s}', 'inv', inv[f'{arm}/seed{s}'], s))
    for m in ec.load_controls():
        if m['variant'] == 'A_triplet':
            cid = m['control_id']; cond, no = {'d120': ('reference', 1), 'd182lo': ('broad_low', 2)}.get(cid, (cid, CONDNO.get(cid)))
            items.append((cond, no, f'cal_paperfov/nohalo/{cid}', 'ctl', m, None))
    curves = []; summ = []; cache = {}
    for cond, no, mid, kind, obj, seed in items:
        if kind == 'inv':
            res = ec.evaluate_triplet_116(obj); a = res['arrays']; rmse = res['row']['rmse_circ_rad']
            files = [obj[r]['path'] for r in ('full', 'even', 'odd')]
        else:
            res = ec.evaluate_control(obj, cache); a = res['arrays']; rmse = res['row']['rmse_circ_rad']
            mm = ec.remap(obj); files = [mm[k] for k in ('full_path', 'half1_path', 'half2_path')]
        base = dict(condition=cond, condition_no=no, member=mid, grid='116 nm C146', registration='none', label=LABEL)
        try:
            sf = ec.spectral_fidelity(a['half1_phase'], a['half2_phase'], a['full_phase'], a['gt_phase'])
        except ValueError as err:
            summ.append(dict(base, rmse_circ_rad=rmse, status='not evaluable: ' + str(err), files=';'.join(files))); continue
        q = dict(half_FRC_raw=sf['half_FRC_raw'], C_GT=sf['C_GT'], C_res=sf['C_res'], C_res_prime=sf['C_res_prime'],
                 term_GG=sf['terms'][0], term_GE2=sf['terms'][1], term_E1G=sf['terms'][2], term_E1E2=sf['terms'][3])
        valid = np.asarray(sf['valid_raw'], bool); P = sf['P_GT']
        for j in range(65):
            curves.append(dict(base, bin_index=j, period_center_nm=rt[j]['period_center_nm'], period_long_nm=rt[j]['period_long_nm'],
                               period_short_nm=rt[j]['period_short_nm'], ring_count=rt[j]['ring_count'], valid=bool(valid[j]),
                               halfbit=float(sf['halfbit'][j]), **{k: float(v[j]) for k, v in q.items()}, P_GT=float(P[j]),
                               P_GT_over_P_GT16=float(P[j] / P[16])))
        ratio = P / P[16]; cand = [j for j in ec.BAND_F if ratio[j] >= .05]
        alt = min(cand, key=lambda j: (abs(j - 36), j)) if cand else None
        row = dict(base, rmse_circ_rad=rmse, status='ok', max_abs_error_rad=sf['max_abs_error_rad'], closure_max=sf['closure_max'],
                   projection_orthogonality_max=sf['projection_orthogonality_max'], P_GT36_over_P_GT16=float(ratio[36]),
                   P_GT_ratio_below_0p05=bool(ratio[36] < .05), substitute_ring_index=alt,
                   substitute_ring_period_nm=rt[alt]['period_center_nm'] if alt is not None else None,
                   halfbit_16=float(sf['halfbit'][16]), halfbit_36=float(sf['halfbit'][36]),
                   half_FRC_36_above_halfbit=bool(sf['half_FRC_raw'][36] > sf['halfbit'][36]))
        for k, v in q.items():
            row[k + '_16'] = float(v[16]); row[k + '_36'] = float(v[36])
            row[k + '_BAND_C'], row['BAND_C_n_rings'] = band(v, valid, ec.BAND_C)
            row[k + '_BAND_F'], row['BAND_F_n_rings'] = band(v, valid, ec.BAND_F)
            row[k + '_substitute'] = float(v[alt]) if alt is not None else None
        row['files'] = ';'.join(files); summ.append(row)
        if cond == 'reference' and kind == 'inv':
            ref = RECORDED_S2[seed]
            assert abs(row['C_GT_36'] - ref['C_GT_36']) < 5e-5 and abs(row['C_res_36'] - ref['C_res_36']) < 5e-5
            assert abs(row['C_GT_16'] - ref['C_GT_16']) < 5e-4 and abs(row['C_res_16'] - ref['C_res_16']) < 5e-4
            row['sanity_vs_submitted'] = 'matches Sec. 3.1 values (C_GT, C_res at 417.3 and 923.2 nm)'
        print(mid, row['status'], round(row['C_GT_36'], 4), round(row['C_res_36'], 4), round(row['C_res_prime_36'], 4), flush=True)
    write(OUT / 'ring_fidelity_curves.csv', curves); write(OUT / 'ring_fidelity_summary.csv', summ)

    # condition summaries: order-statistic median (two middle values for even n, not averaged), range, sign counts
    cs = []
    for cond in dict.fromkeys(r['condition'] for r in summ):
        rr = [r for r in summ if r['condition'] == cond and r['status'] == 'ok']
        if not rr:
            continue
        for k in QUANT:
            for loc in ('16', '36', 'BAND_C', 'BAND_F', 'substitute'):
                v = sorted(r[f'{k}_{loc}'] for r in rr if r.get(f'{k}_{loc}') is not None)
                if not v:
                    continue
                n = len(v)
                cs.append(dict(condition=cond, condition_no=rr[0]['condition_no'], quantity=k, location=loc, n=n,
                               median_low=v[(n - 1) // 2], median_high=v[n // 2], min=v[0], max=v[-1],
                               n_positive=sum(x > 0 for x in v), n_negative=sum(x < 0 for x in v), grid='116 nm C146',
                               registration='none', label=LABEL))
    write(OUT / 'ring_fidelity_condition_summary.csv', cs)
    print('written', len(curves), len(summ), len(cs))


if __name__ == '__main__':
    main()
