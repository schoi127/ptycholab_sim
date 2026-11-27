"""Rank correlations of the angular-spread series of the first analysis (exploratory; Sec. 3.4, Supplement S6).

Units: the 13 angular spreads at 522,408.6 photons per position (d030 ... d220), one A-series half-data pair
and one pseedB full-data reconstruction per spread.
  x  = Gaussian rms coherence length xi = 0.3748 lambda0 / FWHM; rho(spread, y) = -rho(xi, y).
  y  = raw crossing (S ranks below and L above every number, U excluded), 3-bin crossing alongside,
       RING-16 (raw FRC of ring index 16) and the full-data circular RMSE.
Spearman rho is the Pearson correlation of mid-ranks.  The stratified bootstrap (resampling within a spread)
is degenerate with one unit per spread, so it is given only where every spread has at least two units (pooled
full-data RMSE of A and pseedB), seeded with default_rng([20261111, 20, 7]) (condition 20, statistic 7 = RMSE).
A Monte-Carlo permutation p value of rho is added as a descriptive, not prespecified, quantity.
"""
from phantom_rank_common import *   # noqa: F401,F403
import datetime
import json
import time

import numpy as np

SCRIPT = str(Path(__file__).resolve())
WIDTH_IDS = ['d030', 'd045', 'd060', 'd075', 'd090', 'd105', 'd120', 'd135', 'd150', 'd165', 'd182', 'd200', 'd220']
MANUSCRIPT = 'submitted manuscript'
# Table 4 of the submitted manuscript: 3-bin crossing display, RMSE of realizations 1 and 2
TABLE4 = {'d030': ('<239.9', .2322, .2626), 'd045': ('U', .1956, .1916), 'd060': ('284.5', .2011, .2078), 'd075': ('291.7', .2292, .2312),
          'd090': ('425.9', .2366, .2367), 'd105': ('416.2', .2565, .2451), 'd120': ('273.1', .2630, .2634), 'd135': ('416.4', .2897, .2940),
          'd150': ('426.7', .3039, .3058), 'd165': ('409.4', .3153, .3177), 'd182': ('624.9', .3285, .3322), 'd200': ('418.7', .3367, .3377),
          'd220': ('421.9', .3363, .3400)}
N_BOOT = 10000; N_PERM = 200000


def perm_p(x, y, stat_no):
    """Two-sided Monte-Carlo permutation p of Spearman rho (descriptive, not prespecified)."""
    from scipy.stats import rankdata
    rx = rankdata(x); ry = rankdata(y); rx = (rx - rx.mean()) / rx.std(); ry = (ry - ry.mean()) / ry.std()
    obs = abs(float(np.mean(rx * ry)))
    rng = np.random.default_rng([20261111, 20, stat_no, 99])
    idx = rng.permuted(np.tile(np.arange(len(ry)), (N_PERM, 1)), axis=1)
    r = abs((rx[None, :] * ry[idx]).mean(axis=1))
    return float((np.sum(r >= obs - 1e-12) + 1) / (N_PERM + 1))


def strat_boot(strata, stat_no):
    """Resample units with replacement inside each spread; 10,000 replicates, percentile 95 % interval of rho."""
    rng = np.random.default_rng([20261111, 20, stat_no]); out = np.empty(N_BOOT)
    xs = np.concatenate([np.full(len(v), x) for x, v in strata]); sizes = [len(v) for _, v in strata]
    for b in range(N_BOOT):
        ys = np.concatenate([np.asarray(v)[rng.integers(0, n, n)] for (_, v), n in zip(strata, sizes)])
        out[b] = spearman(xs, ys)
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return float(lo), float(hi), int(np.isnan(out).sum())


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); checks = Checks()
    rec_c = {(r['control_id'], r['variant']): r for r in read_csv(ec.RECORDED['control_metrics'])}
    cache = {}; vals = {}; inputs = []
    for m in ec.load_controls():
        cid = m['control_id']
        if cid not in WIDTH_IDS:
            continue
        ev = ec.evaluate_control(m, cache); row = ev['row']; v = vals.setdefault(cid, dict(control_id=cid, angular_fwhm_urad=float(m['angular_fwhm_urad'])))
        rec = rec_c[(cid, m['variant'])]; src = ec.RECORDED['control_metrics']
        inputs += [m[k] for k in ('full_path', 'half1_path', 'half2_path', 'gt_path') if m.get(k)]
        if m['variant'] == 'A_triplet':
            fx = ec.fixed_ring_values(ev['f'])
            v.update(expected_photons=float(m['expected_open_count']), rmse_A_rad=row['rmse_circ_rad'], frc_eligible=row['frc_eligible'],
                     RING_16=fx['RING_16'], RING_16_halfbit=fx['RING_16_halfbit'], RING_36=fx['RING_36'], RING_36_halfbit=fx['RING_36_halfbit'],
                     BAND_C=fx['BAND_C'], BAND_F=fx['BAND_F'])
            for key in ('raw', 'ma3'):
                v.update(crossing_fields(ev['cuts'][key], row['frc_eligible'], key + '_'))
                v[key + '_display'] = display_crossing(v[key + '_nm'], v[key + '_rank_class'], v[key + '_bound_nm'], v[key + '_reentry'])
                checks.num(cid, f'A frc_{key}_nm', rec[f'frc_{key}_nm'], v[key + '_nm'], 0.02, src)
            checks.num(cid, 'A rmse_circ_rad', rec['rmse_circ_rad'], row['rmse_circ_rad'], 1e-9, src)
        else:
            v.update(rmse_B_rad=row['rmse_circ_rad'])
            checks.num(cid, 'pseedB rmse_circ_rad', rec['rmse_circ_rad'], row['rmse_circ_rad'], 1e-9, src)
    table = []
    for cid in WIDTH_IDS:
        v = vals[cid]; w = v['angular_fwhm_urad']
        v.update(xi_nm=xi_nm(w), lambda_over_dtheta_nm=LAMBDA0_NM / (w * 1e-6), rmse_abs_difference_rad=abs(v['rmse_A_rad'] - v['rmse_B_rad']),
                 n_pairs_A=1, n_full=2, label=LABEL, engine=ENGINE)
        table.append(v)
        t4 = TABLE4[cid]
        checks.num(cid, 'Table 4 RMSE realization 1 (4 decimals)', t4[1], round(v['rmse_A_rad'], 4), 1e-9, f'{MANUSCRIPT}:218-232')
        checks.num(cid, 'Table 4 RMSE realization 2 (4 decimals)', t4[2], round(v['rmse_B_rad'], 4), 1e-9, f'{MANUSCRIPT}:218-232')
        disp = {'numeric': f"{v['ma3_nm']:.1f}" if v['ma3_nm'] is not None else '', 'S': f"<{v['ma3_bound_nm']:.1f}" if v['ma3_bound_nm'] else '', 'U': 'U', 'L': 'L'}[v['ma3_rank_class']]
        checks.text(cid, 'Table 4 three-bin crossing (1 decimal, bound as <)', t4[0], disp, f'{MANUSCRIPT}:218-232')
    checks.num('d120', 'xi at 120 urad (prereg 5.4: 418.6 nm)', 418.6, round(vals['d120']['xi_nm'], 1), 1e-9, 'PREREGISTRATION.md 5.4')

    # 120 urad represented by every pair with that forward input: cc_S2 seed1-3 plus d120
    runs = {r['run_id']: r for r in ec.load_inventory()}; s2 = []
    for seed in (1, 2, 3):
        run = runs[f'cc_S2_offset_d120_mid/seed{seed}']; res = ec.evaluate_triplet_116(run); row = res['row']; d = res['d']
        fb = ec.evaluate_fullonly_116(run['B_full'], d['x_m'], d['z_m'], run['truth_path'], run['forward_config'])
        e = dict(control_id=f'cc_S2/seed{seed}', angular_fwhm_urad=120.0, xi_nm=xi_nm(120.0), rmse_A_rad=row['rmse_circ_rad'], rmse_B_rad=fb['row']['rmse_circ_rad'],
                 RING_16=ec.fixed_ring_values(res['f'])['RING_16'], label=LABEL, engine=ENGINE)
        for key in ('raw', 'ma3'):
            e.update(crossing_fields(res['cuts'][key], row['frc_eligible'], key + '_'))
            e[key + '_display'] = display_crossing(e[key + '_nm'], e[key + '_rank_class'], e[key + '_bound_nm'], e[key + '_reentry'])
        s2.append(e); inputs += [run[k]['path'] for k in ('full', 'even', 'odd')] + [run['B_full']['path']]

    # correlations
    out = []

    def corr(name, stat_no, est, units, ykey, subset_label, crossing=False, note='', boot=False, strata=None, variants=True):
        """``units``: list of dicts with xi_nm and the y fields."""
        def one(us, treat, extra=''):
            xs = [u['xi_nm'] for u in us]
            if crossing:
                cls = [u[ykey + '_rank_class'] for u in us]; n_u = cls.count('U'); n_s = cls.count('S'); n_l = cls.count('L')
                if treat == 'U excluded (prereg 4.2)':
                    keep = [i for i, c in enumerate(cls) if c != 'U']
                    ys = rank_with_classes([us[i][ykey + '_nm'] for i in keep], [cls[i] for i in keep]); xs2 = [xs[i] for i in keep]
                elif treat == 'bound treated as missing (mandatory sensitivity)':
                    keep = [i for i, c in enumerate(cls) if c not in ('U', 'S')]
                    ys = rank_with_classes([us[i][ykey + '_nm'] for i in keep], [cls[i] for i in keep]); xs2 = [xs[i] for i in keep]
                else:
                    as_cls = 'S' if 'shortest' in treat else 'L'
                    ys = rank_with_classes([u[ykey + '_nm'] for u in us], [as_cls if c == 'U' else c for c in cls]); xs2 = xs
            else:
                n_u = n_s = n_l = 0; ys = [u[ykey] for u in us]; xs2 = xs
            rho = spearman(xs2, ys)
            row = dict(statistic=name, estimator_id=est, subset=subset_label, treatment=treat, n_units=len(xs2), n_widths=len(set(xs2)), n_U=n_u, n_S=n_s, n_L=n_l,
                       spearman_rho_xi=rho, spearman_rho_width=-rho, permutation_p_two_sided_not_preregistered=perm_p(xs2, ys, stat_no) if len(xs2) >= 5 else None,
                       bootstrap_lo_xi=None, bootstrap_hi_xi=None, bootstrap_note='not defined: one unit per width, stratified resampling is degenerate (prereg 5.4)',
                       label=LABEL, engine=ENGINE, note=(note + ' ' + extra).strip())
            out.append(row); return row
        r0 = one(units, 'U excluded (prereg 4.2)' if crossing else 'all units')
        if boot and strata is not None:
            lo, hi, nn = strat_boot(strata, stat_no)
            r0.update(bootstrap_lo_xi=lo, bootstrap_hi_xi=hi, bootstrap_note=f'stratified within width, {N_BOOT} replicates, percentile 95 %, default_rng([20261111, 20, {stat_no}]); '
                      f'{min(len(v) for _, v in strata)}-{max(len(v) for _, v in strata)} units per width, so each width has few distinct resamples; nan replicates {nn}')
        if crossing and variants:
            one(units, 'bound treated as missing (mandatory sensitivity)')
            if any(u[ykey + '_rank_class'] == 'U' for u in units):
                one(units, 'U imputed as shortest (bound of the U treatment)'); one(units, 'U imputed as longest (bound of the U treatment)')
        return r0

    sub9 = [v for v in table if v['angular_fwhm_urad'] >= 90]
    POST = '90-220 urad, 9 widths: POST HOC range defined on the seen data (prereg 5.4), auxiliary only'
    ALL = 'all 13 widths (30-220 urad), one unit per width'
    for units, lab in ((table, ALL), (sub9, POST)):
        corr('FRC-A raw crossing vs xi', 5, 'FRC-A', units, 'raw', lab, crossing=True)
        corr('FRC-B three-bin crossing vs xi', 5, 'FRC-B', units, 'ma3', lab, crossing=True, note='shown alongside FRC-A (prereg 4.2); same statistic number as FRC-A for the permutation seed')
        corr('RING-16 vs xi', 6, 'RING-16', units, 'RING_16', lab)
        corr('full-data RMSE vs xi, A series', 7, 'GT-RMSE', units, 'rmse_A_rad', lab)
        corr('full-data RMSE vs xi, pseedB full', 7, 'GT-RMSE', units, 'rmse_B_rad', lab)
        pooled = [dict(xi_nm=v['xi_nm'], y=v[k]) for v in units for k in ('rmse_A_rad', 'rmse_B_rad')]
        corr('full-data RMSE vs xi, A and pseedB pooled (2 per width)', 7, 'GT-RMSE', pooled, 'y', lab.replace('one unit per width', 'two full-data reconstructions per width'),
             boot=True, strata=[(v['xi_nm'], [v['rmse_A_rad'], v['rmse_B_rad']]) for v in units])
    ext = table + s2
    V = 'all 13 widths, 120 urad represented by cc_S2 seed1-3 and d120 (prereg 2.1): 16 pairs'
    corr('FRC-A raw crossing vs xi', 5, 'FRC-A', ext, 'raw', V, crossing=True)
    corr('FRC-B three-bin crossing vs xi', 5, 'FRC-B', ext, 'ma3', V, crossing=True)
    corr('RING-16 vs xi', 6, 'RING-16', ext, 'RING_16', V)
    pooled = [dict(xi_nm=v['xi_nm'], y=v[k]) for v in ext for k in ('rmse_A_rad', 'rmse_B_rad')]
    strata = [(v['xi_nm'], [v['rmse_A_rad'], v['rmse_B_rad']]) for v in table if v['control_id'] != 'd120']
    strata.append((xi_nm(120.0), [v[k] for v in ext if v['angular_fwhm_urad'] == 120.0 for k in ('rmse_A_rad', 'rmse_B_rad')]))
    corr('full-data RMSE vs xi, A and pseedB pooled', 7, 'GT-RMSE', pooled, 'y', V.replace('16 pairs', '32 full-data reconstructions'), boot=True, strata=strata)

    # between-spread range versus within-spread scatter of the full-data RMSE (two realizations per spread)
    mid = [(v['rmse_A_rad'] + v['rmse_B_rad']) / 2 for v in table]; rng_w = [v['rmse_abs_difference_rad'] for v in table]
    disc = dict(quantity='full-data RMSE, A and pseedB (2 per width)', between_width_range_of_medians_rad=float(max(mid) - min(mid)),
                median_of_within_width_ranges_rad=float(np.median(rng_w)), ratio=float((max(mid) - min(mid)) / np.median(rng_w)),
                max_within_width_range_rad=float(max(rng_w)), width_of_max_range=table[int(np.argmax(rng_w))]['control_id'],
                max_within_width_range_excluding_30urad_rad=float(max(r for v, r in zip(table, rng_w) if v['control_id'] != 'd030')),
                min_median_rad=float(min(mid)), width_of_min_median=table[int(np.argmin(mid))]['control_id'],
                max_median_rad=float(max(mid)), width_of_max_median=table[int(np.argmax(mid))]['control_id'],
                note='median of two values taken as their midpoint for this range only; the crossing has one pair per width, so its within-width scatter is not defined here',
                label=LABEL)

    # consistency with values stated in the analysis plan and the submitted manuscript
    def rho_of(stat, subset, treat):
        return next(r for r in out if r['statistic'] == stat and r['subset'] == subset and r['treatment'] == treat)
    P = 'PREREGISTRATION.md 2.2 / 5.4 (preliminary scan: +0.59 for 13 widths, -0.23 for 90-220 urad; 2 decimals)'
    checks.num('series', 'Spearman(width, raw crossing), 13 widths', 0.59, round(rho_of('FRC-A raw crossing vs xi', ALL, 'U excluded (prereg 4.2)')['spearman_rho_width'], 2), 0.0051, P)
    checks.num('series', 'Spearman(width, raw crossing), 90-220 urad', -0.23, round(rho_of('FRC-A raw crossing vs xi', POST, 'U excluded (prereg 4.2)')['spearman_rho_width'], 2), 0.0051, P)
    checks.text('series', '30 urad raw crossing is a bound (prereg 5.4)', 'S', vals['d030']['raw_rank_class'], P)
    lo = [vals[c]['raw_nm'] for c in ('d045', 'd060', 'd075')]; hi = [v['raw_nm'] for v in sub9]
    checks.text('series', 'raw crossings at 45-75 urad within 244-292 nm (prereg 5.4)', 'True', str(all(x is not None and 243.5 <= x <= 292.5 for x in lo)), P)
    checks.text('series', 'raw crossings at >= 90 urad within 405-539 nm (prereg 5.4)', 'True', str(all(x is not None and 404.5 <= x <= 539.5 for x in hi)), P)
    M = f'{MANUSCRIPT}:214'
    checks.num('series', 'largest RMSE difference of the two realizations, widths other than 30 urad (manuscript: at most 0.012)', 0.012,
               round(disc['max_within_width_range_excluding_30urad_rad'], 3), 0.0011, M)
    checks.num('series', 'RMSE difference at 30 urad (manuscript 0.030 rad)', 0.030, round(vals['d030']['rmse_abs_difference_rad'], 3), 1e-9, M)

    # The representative unit set is the one in which 120 urad is represented by all its pairs.  The one-pair-per-spread
    # set reproduces the earlier preliminary value (+0.59) and is reported alongside.  The token 'main' in the registry
    # keys names the U treatment (U excluded), not the representative unit set.
    def role_a60(subset):
        if subset[:20] == V[:20]:
            return 'representative unit set (A-60; prereg 2.1 and 5.4: 120 urad represented by all its pairs)'
        if subset[:20] == POST[:20]:
            return 'auxiliary post hoc range (not representative)'
        return 'not representative (A-60): one unit per width, reproduction of the pilot value quoted in prereg 5.4; report alongside the representative set'
    for r in out:
        r['role_A60'] = role_a60(r['subset'])
    files = dict(values=write_csv(OUT / 'angular_series_values.csv', table + s2), corr=write_csv(OUT / 'angular_rank_correlations.csv', out),
                 disc=write_csv(OUT / 'angular_between_within.csv', [disc]), checks=write_csv(OUT / 'angular_sanity_checks.csv', checks.rows))

    entries = []

    def reg(key, value, unit, n, est, f, note=None):
        entries.append(dict(key=key, value=value, unit=unit, n=n, data_class='exploratory', engine=ENGINE, source_script=SCRIPT, source_files=[str(f)],
                            estimator_id=est, note=note))
    tag = {ALL: 'w13', POST: 'w9_posthoc_90_220', V: 'w13_s2merged'}
    for r in out:
        sub = next((t for k, t in tag.items() if r['subset'][:20] == k[:20]), None)
        stat = (r['statistic'].replace(' vs xi', '').replace(',', '').replace(' ', '_').replace('(', '').replace(')', '').replace('-', ''))
        tr = {'U excluded (prereg 4.2)': 'main', 'all units': 'main', 'bound treated as missing (mandatory sensitivity)': 'bound_missing',
              'U imputed as shortest (bound of the U treatment)': 'U_shortest', 'U imputed as longest (bound of the U treatment)': 'U_longest'}[r['treatment']]
        k = f'angular.rank.{sub}.{stat}.{tr}'
        reg(k + '.rho_xi', r['spearman_rho_xi'], '1', r['n_units'], r['estimator_id'], files['corr'],
            note=f"Spearman rho of xi and y; rho with the angular width is the negative. {r['subset']}; {r['treatment']}; U {r['n_U']}, S {r['n_S']}. Role: {r['role_A60']}. Not the confirmatory decision of prereg 5.4.")
        if r['bootstrap_lo_xi'] is not None:
            reg(k + '.rho_xi_boot95_lo', r['bootstrap_lo_xi'], '1', r['n_units'], r['estimator_id'], files['corr'], note=r['bootstrap_note'])
            reg(k + '.rho_xi_boot95_hi', r['bootstrap_hi_xi'], '1', r['n_units'], r['estimator_id'], files['corr'], note=r['bootstrap_note'])
        if r['permutation_p_two_sided_not_preregistered'] is not None:
            reg(k + '.perm_p_not_preregistered', r['permutation_p_two_sided_not_preregistered'], '1', r['n_units'], r['estimator_id'], files['corr'],
                note='Monte-Carlo permutation p (200,000 permutations), descriptive, outside the preregistration')
    for v in table:
        k = f"angular.{v['control_id']}"
        reg(k + '.xi_nm', v['xi_nm'], 'nm', None, 'XI (prereg 4.7)', files['values'])
        reg(k + '.A.frc_raw_nm', v['raw_nm'], 'nm', 1, 'FRC-A', files['values'], note=f"status {v['raw_status']}, class {v['raw_rank_class']}, bound {v['raw_bound_nm']}, display {v['raw_display']}")
        reg(k + '.A.frc_ma3_nm', v['ma3_nm'], 'nm', 1, 'FRC-B', files['values'], note=f"status {v['ma3_status']}, class {v['ma3_rank_class']}, bound {v['ma3_bound_nm']}, display {v['ma3_display']}")
        reg(k + '.A.RING_16', v['RING_16'], '1', 1, 'RING-16', files['values'])
        reg(k + '.A.rmse_full_rad', v['rmse_A_rad'], 'rad', 1, 'GT-RMSE', files['values'])
        reg(k + '.pseedB.rmse_full_rad', v['rmse_B_rad'], 'rad', 1, 'GT-RMSE', files['values'])
    for q in ('between_width_range_of_medians_rad', 'median_of_within_width_ranges_rad', 'ratio', 'max_within_width_range_rad', 'max_within_width_range_excluding_30urad_rad',
              'min_median_rad', 'max_median_rad'):
        reg('angular.rmse_AB.' + q, disc[q], '1' if q == 'ratio' else 'rad', 26, 'GT-RMSE', files['disc'], note=disc['note'])
    if FRAGMENT.exists():
        old = json.loads(FRAGMENT.read_text()); old['entries'] = {k: v for k, v in old['entries'].items() if not k.startswith('angular.')}
        FRAGMENT.write_text(json.dumps(old, ensure_ascii=False, indent=1) + '\n')
    ec.registry.register_many(entries, update=True, path=FRAGMENT)
    summary = dict(script=SCRIPT, label=LABEL, date=datetime.date.today().isoformat(), seconds=round(time.time() - t0, 1), n_checks=len(checks.rows),
                   n_failed=len(checks.failed), failed=checks.failed, input_files=sorted(set(inputs)), outputs={k: str(v) for k, v in files.items()},
                   output_sha16={k: sha16(v) for k, v in files.items()}, registry_entries=len(entries))
    (OUT / 'angular_run_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n')
    for r in out:
        print(f"{r['statistic'][:44]:44s} | {r['subset'][:28]:28s} | {r['treatment'][:22]:22s} n={r['n_units']:2d} rho_xi={r['spearman_rho_xi']:+.3f} p={r['permutation_p_two_sided_not_preregistered']} boot={r['bootstrap_lo_xi']},{r['bootstrap_hi_xi']}")
    print(disc)
    print('checks', len(checks.rows), 'failed', len(checks.failed), 'seconds', summary['seconds'])
    for r in checks.failed:
        print('FAILED', r)
    return 1 if checks.failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
