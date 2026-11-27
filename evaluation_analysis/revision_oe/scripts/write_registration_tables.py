#!/usr/bin/env python3
"""Collect the registration and ring-fidelity results into tables (Sec. 2.5, Supplement 1, S7).

Inputs: the JSON files of run_registration.py and run_registration_bands.py, and the CSV files of
run_ring_fidelity.py.  Outputs: CSV tables per member, mean image and condition, and a JSON file of named values.
"""
import csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalchain as ec
from evalchain import registry

SRC = ec.C04 / '60_eval' / 'registration'
OUT = ec.ANALYSIS / 'registration'
FRAG = OUT / 'registry_fragment.json'
HERE = Path(__file__).resolve().parent
CONDS = ('reference', 'broad_low', 'd030', 'N1', 'N2')          # CLI names of run_registration.py
# The phantom datasets are called N1 (cellular) and N2 (curvilinear) in the run names, as are the two null tests.
# To keep them apart, tables and value keys use the names below for the phantoms.
RENAME = dict(N1='phantom_cellular', N2='phantom_curvilinear')
STAR = ('reference', 'broad_low', 'd030')
LOCS = ('ring 16', 'ring 36', 'ring 37', 'BAND_C', 'BAND_F')    # ring 37 = substitute ring of the star
LABEL = 'exploratory (already-seen data)'
# Quantities that need the two half reconstructions exist for the A series only, so under the subset
# 'all full reconstructions' their n is the number of A-series pairs; this is stated in a CSV column and in the note.
HALF_Q = ('C_res', 'C_res_prime', 'half_FRC_raw')
HALF_NOTE = 'half-data quantity: defined for the A series only (halves available); n counts A-series pairs, not all full reconstructions'


def write(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def ostat(v):
    v = sorted(x for x in v if x is not None); n = len(v)
    return dict(n=n, median_low=v[(n - 1) // 2], median_high=v[n // 2], min=v[0], max=v[-1]) if n else dict(n=0)


def short(mid):
    return mid.replace('cc_S2_offset_d120_mid/', 'S2.').replace('cc_S3_offset_d182_lo/', 'S3.').replace('cal_paperfov/nohalo/', 'cal.') \
              .replace('b30_N1_cells_d120_mid/', 'cells.').replace('b30_N2_curves_d120_mid/', 'curves.').replace('mean image [', 'mean.').replace(']', '')


def main():
    data = {RENAME.get(c, c): json.loads((SRC / f'{c}.json').read_text()) for c in CONDS if (SRC / f'{c}.json').exists()}
    for c, d in data.items():
        d['condition'] = c
        for lst in ('members', 'groups', 'curves', 'regc', 'n2', 'n2_values', 'n1'):
            for r in d[lst]:
                r['condition'] = c
    members = [r for d in data.values() for r in d['members']]; groups = [r for d in data.values() for r in d['groups']]
    n2 = [r for d in data.values() for r in d['n2']]
    write(OUT / 'registration_members.csv', members); write(OUT / 'registration_mean_images.csv', groups)
    write(OUT / 'registration_curves.csv', [r for d in data.values() for r in d['curves']])
    write(OUT / 'registration_regc_gt_free.csv', [r for d in data.values() for r in d['regc']])
    write(OUT / 'n2_null_summary.csv', n2); write(OUT / 'n2_null_values.csv', [r for d in data.values() for r in d['n2_values']])
    write(OUT / 'n1_null.csv', [r for d in data.values() for r in d['n1']])

    # Condition summary
    cs = []
    for c, d in data.items():
        for sub, sel in (('all full reconstructions', lambda r: True), ('A series', lambda r: r['variant'] == 'A'), ('pseedB', lambda r: r['variant'] == 'B')):
            mm = [r for r in d['members'] if sel(r)]
            if not mm:
                continue
            ids = {r['member'] for r in mm}; base = dict(condition=c, condition_no=mm[0]['condition_no'], grid=mm[0]['grid'], subset=sub, label=LABEL)

            def add(q, vals, extra=None):
                cs.append(dict(base, quantity=q, **ostat(vals), **(extra or {})))
            for q in ('rmse_unregistered_rad', 'rmse_REGA_rad_lower_bound', 'rmse_REGB_rad', 'rmse_relative_change', 'mae_unregistered_rad', 'mae_REGA_rad',
                      'REGA_dx_nm', 'REGA_dz_nm', 'REGA_norm_nm', 'REGA_radial_nm', 'REGA_spoke_normal_nm', 'REGB_dx_nm', 'REGB_dz_nm', 'REGB_norm_nm',
                      'REGB_radial_nm', 'REGB_spoke_normal_nm',
                      'C_GT_ringC_unregistered', 'C_GT_ringC_REGA_upward_biased', 'C_GT_ringC_REGB', 'C_GT_ringF_unregistered',
                      'C_GT_ringF_REGA_upward_biased', 'C_GT_ringF_REGB', 'U_ringC_sup_upward_biased', 'U_ringF_sup_upward_biased', 'inf_ringF',
                      'C_res_ringC_unregistered', 'C_res_ringC_REGA', 'C_res_ringF_unregistered', 'C_res_ringF_REGA', 'C_res_ringF_REGB',
                      'C_res_prime_ringC_unregistered', 'C_res_prime_ringC_REGA', 'C_res_prime_ringF_unregistered', 'C_res_prime_ringF_REGA',
                      'C_res_prime_ringF_REGB', 'half_FRC_ringF_unregistered', 'half_FRC_ringF_REGA'):
                vals = [r.get(q) for r in mm]
                if any(v is not None for v in vals):
                    ex = None
                    if q.startswith('C_') or q.startswith('half'):
                        vv = [v for v in vals if v is not None]; ex = dict(n_positive=sum(v > 0 for v in vv), n_negative=sum(v < 0 for v in vv))
                    add(q, vals, ex)
            for ring in ('ringC', 'ringF'):
                nn = [r for r in d['n2'] if r['ring'] == ring and r['member'] in ids]
                add(f'null_U_{ring}_q95', [r['null_U_q95'] for r in nn]); add(f'null_abs_C_{ring}_unregistered_q95', [r['null_abs_pre_q95'] for r in nn])
                add(f'U_{ring}_percentile_in_null', [r['U_percentile_in_null'] for r in nn])
                cs.append(dict(base, quantity=f'count: real U_{ring} <= null 95% quantile', n=len(nn), count=sum(r['U_real_le_null_q95'] for r in nn)))
                cs.append(dict(base, quantity=f'count: |C_GT_{ring}| unregistered <= null 95% quantile of |C|', n=len(nn), count=sum(r['abs_pre_le_null_abs_q95'] for r in nn)))
            cs.append(dict(base, quantity='count: C_GT_ringF negative in all three states (unregistered, REG-A, REG-B)', n=len(mm),
                           count=sum(r['all_rings_C_GT_fine_negative_three_states'] for r in mm)))
            cs.append(dict(base, quantity='count: REG-A optimum on the search boundary', n=len(mm), count=sum(r['REGA_boundary_no_optimum_in_range'] for r in mm)))
            cs.append(dict(base, quantity='count: REG-B optimum on the search boundary', n=len(mm), count=sum(r['REGB_boundary_no_optimum_in_range'] for r in mm)))
    write(OUT / 'registration_condition_summary.csv', cs)

    # U and N2 null for every ring and for the band means (run_registration_bands.py)
    bands = [r for c in STAR if (SRC / f'{c}_bands.json').exists() for r in json.loads((SRC / f'{c}_bands.json').read_text())['rows']]
    write(OUT / 'registration_all_rings_U_null.csv', bands)
    bs = []
    for c in dict.fromkeys(r['condition'] for r in bands):
        for sub, sel in (('all full reconstructions', lambda r: True), ('A series', lambda r: r['variant'] == 'A'), ('pseedB', lambda r: r['variant'] == 'B')):
            for loc in LOCS:
                rr_ = [r for r in bands if r['condition'] == c and r['location'] == loc and sel(r)]
                if not rr_:
                    continue
                base = dict(condition=c, subset=sub, location=loc, label=LABEL)
                for q in ('C_GT_unregistered', 'U_sup_upward_biased', 'inf', 'null_U_q95', 'null_abs_unregistered_q95', 'U_percentile_in_null'):
                    v = [r[q] for r in rr_]; bs.append(dict(base, quantity=q, **ostat(v), n_positive=sum(x > 0 for x in v), n_negative=sum(x < 0 for x in v)))
                bs.append(dict(base, quantity='count: real U <= null 95% quantile', n=len(rr_), count=sum(r['U_real_le_null_q95'] for r in rr_)))
                bs.append(dict(base, quantity='count: |C_GT| unregistered <= null 95% quantile of |C|', n=len(rr_), count=sum(r['abs_unregistered_le_null_abs_q95'] for r in rr_)))
    write(OUT / 'registration_all_rings_summary.csv', bs)

    # Band means and substitute ring in the three registration states (from the 65-ring curves, star only)
    BANDS = dict(BAND_C=ec.BAND_C, BAND_F=ec.BAND_F); st_rows = []; bykey = {}
    for d in data.values():
        for r in d['curves']:
            if r['condition'] in STAR:
                bykey.setdefault((r['condition'], r['member'], r['variant'], r['state']), {})[r['bin_index']] = r
    for (c, mem, var, state), rings in bykey.items():
        for loc, idx in (('ring 16', (16,)), ('ring 36', (36,)), ('ring 37', (37,)), ('BAND_C', BANDS['BAND_C']), ('BAND_F', BANDS['BAND_F'])):
            row = dict(condition=c, member=mem, variant=var, state=state, location=loc, n_rings=len(idx), label=LABEL,
                       shift_dx_nm=rings[16]['shift_dx_nm'], shift_dz_nm=rings[16]['shift_dz_nm'])
            for q in ('C_GT', 'half_FRC_raw', 'C_res', 'C_res_prime'):
                v = [rings[j].get(q) for j in idx]
                row[q] = float(np.mean(v)) if all(x is not None for x in v) else None
            st_rows.append(row)
    write(OUT / 'registration_states_bands.csv', st_rows)
    ss = []
    for c in STAR:
        for sub, sel in (('all full reconstructions', lambda r: r['variant'] in 'AB'), ('A series', lambda r: r['variant'] == 'A'), ('pseedB', lambda r: r['variant'] == 'B')):
            for state in ('unregistered', 'REG-A', 'REG-B'):
                for loc in LOCS:
                    for q in ('C_GT', 'C_res', 'C_res_prime', 'half_FRC_raw'):
                        v = [r[q] for r in st_rows if r['condition'] == c and r['state'] == state and r['location'] == loc and sel(r) and r[q] is not None]
                        if v:
                            ss.append(dict(condition=c, subset=sub, state=state, location=loc, quantity=q, **ostat(v),
                                           n_positive=sum(x > 0 for x in v), n_negative=sum(x < 0 for x in v), label=LABEL,
                                           subset_note=HALF_NOTE if q in HALF_Q else ''))
    write(OUT / 'registration_states_bands_summary.csv', ss)

    # Named values
    ent = []; script = str(HERE / 'run_registration.py')

    def reg(key, value, unit, n, est, src, note=None, script_=script):
        if value is None:
            return
        ent.append(dict(key=key, value=value, unit=unit, n=n, data_class='exploratory', engine='A100-cupy', source_script=script_,
                        source_files=[str(OUT / src)], estimator_id=est, note=note))
    UNIT = lambda q: 'rad' if ('rmse' in q or 'mae' in q) and 'relative' not in q else 'nm' if q.endswith('_nm') else '1'
    for r in members + groups:
        k = f"registration.{r['condition']}.{short(r['member'])}"; src = 'registration_members.csv' if 'variant' in r else 'registration_mean_images.csv'
        nn = r.get('n_included', 1); ringnote = f"ringC index {r['ring_coarse_index']}, ringF index {r['ring_fine_index']} on {r['grid']}"
        for q in ('rmse_unregistered_rad', 'rmse_REGA_rad_lower_bound', 'rmse_REGB_rad', 'rmse_relative_change', 'mae_unregistered_rad', 'mae_REGA_rad',
                  'REGA_dx_nm', 'REGA_dz_nm', 'REGA_radial_nm', 'REGA_spoke_normal_nm', 'REGB_dx_nm', 'REGB_dz_nm', 'REGB_radial_nm', 'REGB_spoke_normal_nm',
                  'tol_dx_min', 'tol_dx_max', 'tol_dz_min', 'tol_dz_max',
                  'C_GT_ringC_unregistered', 'C_GT_ringC_REGA_upward_biased', 'C_GT_ringC_REGB', 'C_GT_ringF_unregistered', 'C_GT_ringF_REGA_upward_biased',
                  'C_GT_ringF_REGB', 'U_ringC_sup_upward_biased', 'U_ringF_sup_upward_biased', 'inf_ringF', 'C_res_ringC_unregistered', 'C_res_ringC_REGA',
                  'C_res_ringF_unregistered', 'C_res_ringF_REGA', 'C_res_prime_ringC_unregistered', 'C_res_prime_ringC_REGA',
                  'C_res_prime_ringF_unregistered', 'C_res_prime_ringF_REGA', 'half_FRC_ringF_unregistered', 'half_FRC_ringF_REGA'):
            unit = 'nm' if q.startswith('tol_') else UNIT(q)
            est = 'REG-A' if ('REGA' in q or q.startswith('tol_')) else 'REG-B' if 'REGB' in q else 'U' if (q.startswith('U_') or q.startswith('inf_')) else 'C_GT/C_res (4.5)' if q.startswith(('C_', 'half')) else 'GT-RMSE (4.4)'
            reg(f'{k}.{q}', r.get(q), unit, nn, est, src, ringnote)
    for r in n2:
        k = f"registration.{r['condition']}.{short(r['member'])}.N2.{r['ring']}"
        for q in ('null_U_q95', 'null_U_max', 'null_abs_pre_q95', 'U_percentile_in_null', 'abs_pre_percentile_in_null_abs'):
            reg(f'{k}.{q}', r[q], '%' if 'percentile' in q else '1', 24, 'N2', 'n2_null_summary.csv', f"ring index {r['ring_index']}; 24 fake GTs")
    for r in cs:
        k = f"registration.{r['condition']}.summary[{r['subset']}].{r['quantity']}"
        if 'count' in r:
            reg(k, r['count'], 'count', r['n'], 'REG summary', 'registration_condition_summary.csv')
        elif r.get('n'):
            for s in ('median_low', 'median_high', 'min', 'max'):
                reg(f'{k}.{s}', r[s], UNIT(r['quantity']) if 'percentile' not in r['quantity'] else '%', r['n'], 'REG summary', 'registration_condition_summary.csv',
                    'order-statistic median: median_low and median_high are the two middle values for even n (not averaged)'
                    + ('; ' + HALF_NOTE if r['quantity'].startswith(('C_res', 'half_FRC')) else ''))
    for d in data.values():
        for r in d['n1']:
            k = f"registration.null_N1.{r['direction']}.{r['true_shift_dx_nm']:g}"
            for q in ('error_dx_nm', 'error_dz_nm', 'rmse_after_REGA_rad', 'rmse_shifted_unregistered_rad', 'C_GT_16_shifted', 'C_GT_36_shifted', 'artificial_change_C16', 'artificial_change_C36'):
                reg(f'{k}.{q}', r[q], UNIT(q), None, 'N1', 'n1_null.csv')
    b_script = str(HERE / 'run_registration_bands.py')
    for r in bands:
        if r['location'] in LOCS:
            k = f"registration.{r['condition']}.{short(r['member'])}.allrings[{r['location']}]"
            for q in ('C_GT_unregistered', 'U_sup_upward_biased', 'inf', 'null_U_q95', 'null_U_max', 'null_abs_unregistered_q95', 'U_percentile_in_null'):
                reg(f'{k}.{q}', r[q], '%' if 'percentile' in q else '1', 24 if 'null' in q else 1, 'U / N2 (4.6), BAND and substitute ring (4.5)',
                    'registration_all_rings_U_null.csv', 'sup over the coarse search box; upward-biased upper bound', b_script)
    for r in bs:
        k = f"registration.{r['condition']}.allrings_summary[{r['subset']}][{r['location']}].{r['quantity']}"
        if 'count' in r:
            reg(k, r['count'], 'count', r['n'], 'U / N2 (4.6)', 'registration_all_rings_summary.csv', None, b_script)
        else:
            for s in ('median_low', 'median_high', 'min', 'max'):
                reg(f'{k}.{s}', r[s], '%' if 'percentile' in r['quantity'] else '1', r['n'], 'U / N2 (4.6)', 'registration_all_rings_summary.csv',
                    'order-statistic median (two middle values for even n)', b_script)
    for r in ss:
        k = f"registration.{r['condition']}.states_summary[{r['subset']}][{r['state']}][{r['location']}].{r['quantity']}"
        for s in ('median_low', 'median_high', 'min', 'max'):
            reg(f'{k}.{s}', r[s], '1', r['n'], 'C_GT/C_res/C_res-prime (4.5) after REG (4.6)', 'registration_states_bands_summary.csv',
                r['subset_note'] or 'REG-A state: C_GT is an upward-biased value (oracle registration)')
        for s in ('n_positive', 'n_negative'):
            reg(f'{k}.{s}', r[s], 'count', r['n'], 'C_GT/C_res/C_res-prime (4.5) after REG (4.6)', 'registration_states_bands_summary.csv',
                r['subset_note'] or None)
    rf_script = str(HERE / 'run_ring_fidelity.py')
    with open(OUT / 'ring_fidelity_summary.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['status'] != 'ok':
                continue
            k = f"ring_fidelity.{r['condition']}.{short(r['member'])}"
            for q in ('half_FRC_raw', 'C_GT', 'C_res', 'C_res_prime', 'term_GG', 'term_GE2', 'term_E1G', 'term_E1E2'):
                for loc in ('16', '36', 'BAND_C', 'BAND_F', 'substitute'):
                    v = r.get(f'{q}_{loc}')
                    if v not in (None, ''):
                        reg(f'{k}.{q}.{loc}', float(v), '1', 1, 'C_GT/C_res/C_res-prime (4.5)', 'ring_fidelity_summary.csv', 'unregistered, 116 nm C146', rf_script)
            reg(f'{k}.P_GT36_over_P_GT16', float(r['P_GT36_over_P_GT16']), '1', None, 'P_GT (4.5)', 'ring_fidelity_summary.csv', None, rf_script)
            if r['substitute_ring_index'] != '':
                reg(f'{k}.substitute_ring_index', int(r['substitute_ring_index']), 'index', None, 'P_GT (4.5)', 'ring_fidelity_summary.csv', None, rf_script)
    with open(OUT / 'ring_fidelity_condition_summary.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            k = f"ring_fidelity.{r['condition']}.summary.{r['quantity']}.{r['location']}"
            for s in ('median_low', 'median_high', 'min', 'max'):
                reg(f'{k}.{s}', float(r[s]), '1', int(r['n']), 'C_GT/C_res/C_res-prime (4.5)', 'ring_fidelity_condition_summary.csv',
                    'order-statistic median (two middle values for even n)', rf_script)
            for s in ('n_positive', 'n_negative'):
                reg(f'{k}.{s}', int(r[s]), 'count', int(r['n']), 'C_GT/C_res/C_res-prime (4.5)', 'ring_fidelity_condition_summary.csv', None, rf_script)
    if FRAG.exists():
        FRAG.unlink()                                  # regenerated as a whole; keys are stable
    registry.register_many(ent, path=FRAG)
    print('conditions', list(data), 'members', len(members), 'groups', len(groups), 'registry entries', len(ent))


if __name__ == '__main__':
    main()
