#!/usr/bin/env python3
"""Sensitivity of the half-data FRC crossing to smoothing, threshold rule and choice of realizations.

Sec. 3.1 and Supplement 1, Sec. S6.  Uses the 30 half-data pairs of the first analysis.  Estimators: FRC-A
(raw curve), FRC-B (3-bin moving average), FRC-D (5- and 7-bin), FRC-E (threshold and crossing-rule variants),
FRC-C (crossing of the mean curve) with its subset analysis FRC-S, the fixed rings and band means.
Outputs are CSV tables per pair and per condition, a check against the values of the original submission,
and a JSON file of named values.  Run as:  python run_frc_sensitivity.py
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '2')
import csv
import datetime
import hashlib
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalchain as ec                      # noqa: E402
import frc_sensitivity_stats as st          # noqa: E402
from frc_sensitivity_stats import Crossing  # noqa: E402

warnings.filterwarnings('ignore', category=RuntimeWarning)   # spurious floating-point flags from the BLAS matmul
OUT = ec.ANALYSIS / 'frc-sensitivity'
LABEL = 'exploratory (first-analysis data)'
SCRIPT = str(Path(__file__).resolve())
ENGINE = 'A100-cupy'
WINDOWS = (1, 3, 5, 7)
WKEY = {1: 'raw', 3: 'ma3', 5: 'ma5', 7: 'ma7'}
EST = {'raw': 'FRC-A', 'ma3': 'FRC-B', 'ma5': 'FRC-D(5-bin)', 'ma7': 'FRC-D(7-bin)'}

# Condition numbers of the 13 single-pair angular-spread controls that form a condition of their own
CTRL_COND = {'d182': 3, 'd150': 4, 'd150lo': 5, 'd030': 6, 'd045': 7, 'd060': 8, 'd075': 9, 'd090': 10, 'd105': 11,
             'd135': 12, 'd165': 13, 'd200': 14, 'd220': 15}


def fnum(x):
    return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else repr(float(x))


def write_csv(name, rows, cols=None):
    cols = cols or list(rows[0].keys())
    with open(OUT / name, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader()
        for r in rows:
            w.writerow({k: ('' if r.get(k) is None else r.get(k)) for k in cols})


# Load the 30 A-series pairs
def load_pairs():
    pairs = []
    runs = {r['run_id']: r for r in ec.load_inventory()}
    for arm, tag, cond, sample in (('cc_S2_offset_d120_mid', 'S2', 1, 'star'), ('cc_S3_offset_d182_lo', 'S3', 2, 'star'),
                                   ('b30_N1_cells_d120_mid', 'N1', 16, 'cellular phantom'),
                                   ('b30_N2_curves_d120_mid', 'N2', 17, 'curvilinear phantom'),
                                   ('b30_star_d120_mid', 'B30star', 18, 'extended-scan star (central C146)')):
        for rid in sorted(k for k in runs if k.startswith(arm + '/')):
            run = runs[rid]; res = ec.evaluate_triplet_116(run)
            seed = int(rid.rsplit('seed', 1)[1])
            pairs.append(dict(pair_id=f'{tag}_seed{seed}', run_id=rid, condition_no=cond, sample=sample, loader='evaluate_triplet_116',
                              angular_fwhm_urad=float(run['coherence_angular_fwhm_urad']),
                              expected_full_counts=float(run['expected_full_counts_per_position']), counts_seed=run['counts_seed'],
                              f=res['f'], eligible=bool(res['row']['frc_eligible']), arrays=res['arrays'],
                              rmse_circ_rad=res['row']['rmse_circ_rad'], recorded_row=res['row'],
                              files=[run[k]['path'] for k in ('even', 'odd')]))
    cache = {}
    for m in ec.load_controls():
        if m['variant'] != 'A_triplet':
            continue
        cid = m['control_id']; res = ec.evaluate_control(m, cache, windows=WINDOWS)
        cond = 1 if cid == 'd120' else 2 if cid == 'd182lo' else CTRL_COND[cid]
        pairs.append(dict(pair_id=f'ctrl_{cid}', run_id=m['run_id'], condition_no=cond, sample='star', loader='evaluate_control',
                          angular_fwhm_urad=float(m['angular_fwhm_urad']), expected_full_counts=float(m['expected_open_count']),
                          counts_seed=m['count_seed'], f=res['f'], eligible=bool(res['row']['frc_eligible']), arrays=res['arrays'],
                          rmse_circ_rad=res['row']['rmse_circ_rad'], recorded_row=res['row'],
                          files=[m['half1_path'], m['half2_path']]))
    return pairs


def analyse_pair(p):
    f = p['f']; freq = f['freq_cycles_per_um']; thr = st.thresholds(f)
    p['curves'] = {}; p['cross'] = {}
    for w in WINDOWS:
        y, v = ec.smooth(f['signed'], f['valid'], w); p['curves'][WKEY[w]] = (y, v)
        c = ec.cutoff_from_curve(freq, y, thr['half-bit'], v)
        p['cross'][WKEY[w]] = Crossing.from_cut(c, p['pair_id'], p['eligible'])
    p['fixed'] = ec.fixed_ring_values(f)
    p['variants'] = []
    for ck in ('raw', 'ma3'):
        y, v = p['curves'][ck]
        for tn, t in thr.items():
            for k in (1, 3):
                for which in ('first', 'last'):
                    c = st.crossing_variant(freq, y, t, v, k, which)
                    cr = Crossing(st.rank_class(c['status']) if p['eligible'] else 'U', c['full_period_nm'] if c['status'] == 'valid_cutoff' else None,
                                  c['bound_full_period_nm'], p['pair_id'], c['reentry'], c['status'])
                    if cr.cls != 'numeric':
                        cr.nm = None
                    p['variants'].append(dict(curve=ck, threshold=tn, consecutive=k, which=which, crossing=cr,
                                              n_accepted=c['n_accepted_downcrossings']))
    # The standard rule (half-bit, 3 consecutive rings, first crossing) must reproduce FRC-A / FRC-B
    for ck in ('raw', 'ma3'):
        v0 = next(x for x in p['variants'] if x['curve'] == ck and x['threshold'] == 'half-bit' and x['consecutive'] == 3 and x['which'] == 'first')
        assert v0['crossing'].cls == p['cross'][ck].cls and v0['crossing'].nm == p['cross'][ck].nm
    return p


# Conditions
def build_groups(P):
    by = {p['pair_id']: p for p in P}
    g = []

    def add(gid, no, title, kind, ids):
        g.append(dict(group_id=gid, condition_no=no, title=title, kind=kind, members=[by[i] for i in ids]))

    s2 = [f'S2_seed{i}' for i in (1, 2, 3)]; s3 = [f'S3_seed{i}' for i in (1, 2, 3, 4, 5)]
    add('C01_reference_pooled4', 1, 'reference star, 120 urad, 5.22e5 (cc_S2 seed1-3 + same-input pilot d120)', 'pooled', s2 + ['ctrl_d120'])
    add('C01a_reference_ccS2_3', 1, 'reference star: cc_S2 seed1-3 only (set of the submitted manuscript)', 'subset shown for continuity', s2)
    add('C02_widelow_pooled6', 2, 'broader-spread lower-count star, 181.818 urad, 1.67e5 (cc_S3 seed1-5 + same-input pilot d182lo)', 'pooled', s3 + ['ctrl_d182lo'])
    add('C02a_widelow_ccS3_5', 2, 'broader-spread lower-count: cc_S3 seed1-5 only (all-five set of the submitted supplement)', 'subset shown for continuity', s3)
    add('C02b_widelow_posthoc245', 2, 'broader-spread lower-count: post-hoc subset seed 2,4,5 (sensitivity example only)', 'post-hoc subset, sensitivity example only', [f'S3_seed{i}' for i in (2, 4, 5)])
    for cid, no in sorted(CTRL_COND.items(), key=lambda kv: kv[1]):
        p = by['ctrl_' + cid]
        add(f'C{no:02d}_{cid}', no, f'star, {p["angular_fwhm_urad"]:.3f} urad, {p["expected_full_counts"]:.3g} (single pair)', 'single pair', ['ctrl_' + cid])
    add('C16_cellular', 16, 'cellular phantom, 30 x 30 scan, 116 nm C146 grid', 'condition', ['N1_seed1', 'N1_seed2'])
    add('C17_curvilinear', 17, 'curvilinear phantom, 30 x 30 scan, 116 nm C146 grid', 'condition', ['N2_seed1', 'N2_seed2'])
    add('C18_extstar_central', 18, 'extended-scan star, central C146 region', 'condition', [f'B30star_seed{i}' for i in (1, 2, 3)])
    return g


def crossing_summary(values):
    """Order-statistic median, range, class counts, dip groups and order-statistic interval of a list of Crossing."""
    med = st.median_notation(values); medb = st.median_notation(values, bound_missing=True)
    osi = st.order_stat_interval(values)
    if not med['defined']:    # no interval for an undefined median (more than 1/4 undetermined)
        osi = dict(n=osi['n'], j=None, coverage=None, lo=None, hi=None, text='not reported (median undefined)')
    num = sorted(x.nm for x in values if x.cls == 'numeric')
    cnt = {k: sum(x.cls == k for x in values) for k in ('numeric', 'S', 'L', 'U')}
    return dict(n_pairs=len(values), n_numeric=cnt['numeric'], n_S_bound=cnt['S'], n_L_no_band=cnt['L'], n_U_undetermined=cnt['U'],
                n_for_median=med['n'], median_defined=med['defined'], median_text=med['text'],
                median_lo_nm=fnum(med['lo'].nm) if med['lo'] is not None and med['defined'] else '',
                median_hi_nm=fnum(med['hi'].nm) if med['hi'] is not None and med['defined'] else '',
                median_lo_class=med['lo'].cls if med['lo'] is not None else '', median_hi_class=med['hi'].cls if med['hi'] is not None else '',
                numeric_min_nm=fnum(num[0]) if num else '', numeric_max_nm=fnum(num[-1]) if num else '',
                individual_values=' | '.join(f'{x.label}:{x.text(1)}' for x in values),
                sorted_values=', '.join(x.text() for x in st.ordered(values)),
                dip_groups=st.dip_text(values), n_dip_groups=len(st.dip_groups(values)),
                n_reentry=sum(x.reentry for x in values if x.cls == 'numeric'),
                orderstat_j=osi['j'], orderstat_coverage=fnum(osi['coverage']), orderstat_interval=osi['text'],
                bound_missing_n=medb['n'], bound_missing_median_text=medb['text'], _med=med)


def order_median(vals):
    v = sorted(vals); n = len(v)
    return (v[n // 2], v[n // 2]) if n % 2 else (v[n // 2 - 1], v[n // 2])


def frc_c(members):
    recs = [ec.curve_record(p['f'], p['pair_id']) for p in members]
    s = ec.mean_curve_crossing(recs, list(range(1, len(recs) + 1)), dict(dataset='x', group='x'))
    out = {}
    for k in ('raw', 'ma3'):
        c = s['crossing_details'][k]
        out[k] = Crossing.from_cut(c, 'mean curve', all(p['eligible'] for p in members))
    return out


def frc_d_mean_image(members):
    keys = ('gt_phase', 'full_phase', 'mask', 'x_um', 'z_um', 'pixel_nm', 'illumination', 'half1_phase', 'half2_phase')
    g = ec.mean_image_group([{k: p['arrays'][k] for k in keys} for p in members], with_frc=True)
    out = {}
    for k in ('raw', 'ma3'):
        r = g['row']; pub = r[f'frc_{k}_status']
        cls = {'numerical_crossing': 'numeric', 'endpoint_bound': 'S', 'unresolved_crossing': 'U'}.get(pub)
        if cls is None:   # 'no_valid_crossing' covers several statuses; recompute the detailed one
            y, v = g['arrays'][f'frc_{k}'], g['arrays'][f'frc_{k}_valid']
            c = ec.cutoff_from_curve(g['arrays']['frc_frequency'], y, g['arrays']['threshold'], v); cls = st.rank_class(c['status'])
        out[k] = Crossing(cls, r[f'frc_{k}_nm'], r[f'frc_{k}_bound_nm'], 'mean half images', bool(r[f'frc_{k}_reentry']), pub)
    return out


# FRC-S: crossing as a function of the number of realizations
STABILITY_MIN_N = 6     # below this N the one-line FRC-S summary is "could not be assessed"


def stability_wording(N, k_sustained, full_numeric):
    """Prespecified wording of the FRC-S summary of FRC-C (raw); returns (branch, phrase).

    k_sustained is the smallest k for which the criterion holds at k and at every larger k (k = N always qualifies
    when the full-N value is numeric).  The phrase completes a sentence about "the crossing of the mean curve":
      N < 6                         -> "could not be assessed with [N] pairs"     (decided by N alone)
      full-N value is a status      -> "undefined"
      N >= 6 and k <= N - 2         -> "stabilizes for [k] or more pairs"
      N >= 6 and k = N - 1 or N     -> "does not stabilize within the [N] pairs available"
    """
    if N < STABILITY_MIN_N:
        return 'not_assessable_N_lt_6', f'could not be assessed with {N} pairs'
    if not full_numeric:
        return 'undefined_full_value_is_status', 'undefined'
    if k_sustained <= N - 2:
        return 'stabilizes', f'stabilizes for {k_sustained} or more pairs'
    return 'does_not_stabilize', f'does not stabilize within the {N} pairs available'


def _stability_selfcheck():
    assert stability_wording(4, 3, True) == ('not_assessable_N_lt_6', 'could not be assessed with 4 pairs')
    assert stability_wording(5, 1, True)[0] == 'not_assessable_N_lt_6' and stability_wording(5, 5, False)[0] == 'not_assessable_N_lt_6'
    assert stability_wording(6, 5, True) == ('does_not_stabilize', 'does not stabilize within the 6 pairs available')
    assert stability_wording(6, 6, True)[0] == 'does_not_stabilize'
    assert stability_wording(6, 4, True) == ('stabilizes', 'stabilizes for 4 or more pairs')
    assert stability_wording(10, 8, True)[0] == 'stabilizes' and stability_wording(10, 9, True)[0] == 'does_not_stabilize'
    assert stability_wording(30, 1, True) == ('stabilizes', 'stabilizes for 1 or more pairs')
    assert stability_wording(8, 3, False) == ('undefined_full_value_is_status', 'undefined')
    return True


def frc_s(group):
    M = group['members']; N = len(M); rows = []
    full_c = frc_c(M)['raw']; full_m = st.median_notation([p['cross']['raw'] for p in M])
    n_sub = sum(1 for k in range(1, N + 1) for _ in itertools.combinations(range(N), k))
    assert n_sub <= 5000      # all subsets are enumerated when there are at most 5000; no random draw
    for k in range(1, N + 1):
        for idx in itertools.combinations(range(N), k):
            sub = [M[i] for i in idx]; c = frc_c(sub)['raw']; m = st.median_notation([p['cross']['raw'] for p in sub])
            ok_c = st.within_20nm(c if c.cls != 'U' else None, c, full_c if full_c.cls != 'U' else None, full_c)
            if full_c.cls != 'numeric':      # full-N value is a status: count the subsets with the same status
                ok_c = (c.cls == full_c.cls)
            else:                            # full-N value numeric: a subset with a status is outside +-20 nm
                assert c.cls == 'numeric' or not ok_c
            ok_m = st.within_20nm(m['lo'] if m['defined'] else None, m['hi'], full_m['lo'] if full_m['defined'] else None, full_m['hi'])
            ok_cont = st.contained_20nm(m['lo'] if m['defined'] else None, m['hi'], full_m['lo'] if full_m['defined'] else None, full_m['hi'])
            mp = st.midpoint(m['lo'], m['hi']) if m['defined'] else None; fmp = st.midpoint(full_m['lo'], full_m['hi'])
            rows.append(dict(group_id=group['group_id'], N=N, k=k, members=' + '.join(p['pair_id'] for p in sub),
                             frc_c_raw_nm=fnum(c.nm), frc_c_raw_class=c.cls, frc_c_raw_status=c.status, frc_c_within20=ok_c,
                             frc_a_median_text=m['text'], frc_a_median_lo_nm=fnum(m['lo'].nm) if m['defined'] else '',
                             frc_a_median_hi_nm=fnum(m['hi'].nm) if m['defined'] else '', frc_a_median_within20=ok_m, frc_a_median_contained20=ok_cont,
                             frc_a_median_midpoint_within20=bool(mp is not None and fmp is not None and abs(mp - fmp) <= st.FRCS_TOL_NM),
                             data_class=LABEL, _c=c, _m=m))
    summ = []
    for stat, okk, getlo, gethi in (('FRC-C(raw)', 'frc_c_within20', lambda r: r['_c'].nm, lambda r: r['_c'].nm),
                                    ('FRC-A median', 'frc_a_median_within20', lambda r: r['_m']['lo'].nm if r['_m']['defined'] else None,
                                     lambda r: r['_m']['hi'].nm if r['_m']['defined'] else None),
                                    ('FRC-A median (containment reading, auxiliary)', 'frc_a_median_contained20', lambda r: r['_m']['lo'].nm if r['_m']['defined'] else None,
                                     lambda r: r['_m']['hi'].nm if r['_m']['defined'] else None),
                                    ('FRC-A median (midpoint reading, auxiliary)', 'frc_a_median_midpoint_within20',
                                     lambda r: st.midpoint(r['_m']['lo'], r['_m']['hi']) if r['_m']['defined'] else None,
                                     lambda r: st.midpoint(r['_m']['lo'], r['_m']['hi']) if r['_m']['defined'] else None)):
        fr = {}
        for k in range(1, N + 1):
            rk = [r for r in rows if r['k'] == k]; lo = [getlo(r) for r in rk if getlo(r) is not None]; hi = [gethi(r) for r in rk if gethi(r) is not None]
            fr[k] = sum(bool(r[okk]) for r in rk) / len(rk)
            summ.append(dict(group_id=group['group_id'], statistic=stat, N=N, k=k, n_subsets=len(rk), n_within20=sum(bool(r[okk]) for r in rk),
                             fraction_within20=fnum(fr[k]), n_non_numeric=len(rk) - len(lo), min_nm=fnum(min(lo)) if lo else '', max_nm=fnum(max(hi)) if hi else '',
                             full_N_value=(full_c.text(1) if stat.startswith('FRC-C') else full_m['text']), data_class=LABEL))
        k_any = next((k for k in range(1, N + 1) if fr[k] >= st.FRCS_FRACTION), None)            # literal: smallest k meeting 95 %
        k_sus = next((k for k in range(1, N + 1) if all(fr[j] >= st.FRCS_FRACTION for j in range(k, N + 1))), None)
        text = 'not stabilised within N' if (k_sus is None or k_sus == N) else f'k >= {k_sus}'
        if stat == 'FRC-C(raw)':             # the only FRC-S summary quoted in the text
            branch, phrase = stability_wording(N, k_sus, full_c.cls == 'numeric')
            citable = 'yes: use stability_wording (subject "the crossing of the mean curve"); do not quote stabilisation_conservative'
        else:                                # the FRC-A median gets per-k fractions only, no single-k summary
            branch, phrase = 'not_printed', 'no single-k summary; per-k fractions only, outside the analysis plan'
            citable = 'no: per-k fractions only, each reading marked "outside the analysis plan"'
        for r in summ:
            if r['group_id'] == group['group_id'] and r['statistic'] == stat:
                r.update(smallest_k_literal=k_any, smallest_k_sustained=k_sus, stabilisation_conservative=text,
                         summary_citable=citable, full_N_class=(full_c.cls if stat == 'FRC-C(raw)' else ''),
                         stability_branch=branch, stability_wording=phrase)
    return rows, summ


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert st.selfcheck() and _stability_selfcheck()
    P = [analyse_pair(p) for p in load_pairs()]
    assert len(P) == 30 and len({p['pair_id'] for p in P}) == 30
    G = build_groups(P)
    f0 = P[0]['f']; rt = ec.ring_table()
    for p in P:
        assert np.array_equal(p['f']['freq_cycles_per_um'], f0['freq_cycles_per_um']) and np.array_equal(p['f']['ring_count'], f0['ring_count'])
    thr0 = st.thresholds(f0)

    # Pair table
    rows = []
    for p in P:
        fx = p['fixed']
        r = dict(pair_id=p['pair_id'], run_id=p['run_id'], condition_no=p['condition_no'], sample=p['sample'], angular_fwhm_urad=p['angular_fwhm_urad'],
                 expected_full_counts=p['expected_full_counts'], counts_seed=p['counts_seed'], engine=ENGINE, loader=p['loader'], frc_eligible=p['eligible'],
                 data_class=LABEL)
        for k in ('raw', 'ma3', 'ma5', 'ma7'):
            c = p['cross'][k]
            r.update({f'{k}_nm': fnum(c.nm), f'{k}_status': c.status, f'{k}_class': c.cls, f'{k}_bound_nm': fnum(c.bound_nm) if c.cls == 'S' else '',
                      f'{k}_reentry': c.reentry if c.cls == 'numeric' else ''})
        r.update(RING_16=fnum(fx['RING_16']), RING_16_halfbit=fnum(fx['RING_16_halfbit']), RING_16_above_halfbit=fx['RING_16'] > fx['RING_16_halfbit'],
                 RING_36=fnum(fx['RING_36']), RING_36_halfbit=fnum(fx['RING_36_halfbit']), RING_36_above_halfbit=fx['RING_36'] > fx['RING_36_halfbit'],
                 RING_16_valid=fx['RING_16_valid'], RING_36_valid=fx['RING_36_valid'],
                 BAND_C=fnum(fx['BAND_C']), BAND_C_n_rings=fx['BAND_C_n_rings'], BAND_F=fnum(fx['BAND_F']), BAND_F_n_rings=fx['BAND_F_n_rings'],
                 rmse_circ_rad_full=fnum(p['rmse_circ_rad']))
        vv = [x['crossing'] for x in p['variants'] if x['curve'] == 'raw']; nn = [x.nm for x in vv if x.cls == 'numeric']
        r.update(frc_e_raw_n_numeric=len(nn), frc_e_raw_min_nm=fnum(min(nn)) if nn else '', frc_e_raw_max_nm=fnum(max(nn)) if nn else '',
                 frc_e_raw_n_bound=sum(x.cls == 'S' for x in vv), frc_e_raw_n_other=sum(x.cls in ('L', 'U') for x in vv))
        rows.append(r)
    write_csv('pair_estimators.csv', rows)

    # Per-pair half-bit criterion on the fine band, beside ring 36 and the substitute ring 37.
    #   (a) on the band holds only if  mean_{m=30..45} FRC(m) > mean_{m=30..45} T_halfbit(m)          [strict]
    #                             and  #{m in 30..45 : FRC(m) > T_halfbit(m)} / 16 > 1/2             [9 or more rings]
    #   (b) is the sign of the band mean of C_res'(m); at a single ring the sign of C_res'(m).
    # Comparisons use unrounded values.  C_res' is read from the table written by run_ring_fidelity.py.
    SUB_RING = 37                                   # substitute ring of the reference-star ground truth
    bf_idx = np.array(ec.BAND_F); rfc = {}
    rf_path = ec.ANALYSIS / 'registration' / 'ring_fidelity_curves.csv'
    if rf_path.exists():
        with open(rf_path, encoding='utf-8') as fh:
            for q in csv.DictReader(fh):
                if q['registration'] == 'none' and q['grid'] == '116 nm C146':
                    rfc.setdefault(q['member'], {})[int(q['bin_index'])] = q
    brows = []
    for p in P:
        f = p['f']; sgn = np.asarray(f['signed'], float); thr_p = np.asarray(f['halfbit_nominal'], float); vld = np.asarray(f['valid'], bool)
        assert vld[bf_idx].all() and len(bf_idx) == 16 and vld[ec.RING_36] and vld[SUB_RING]
        mean_frc = float(sgn[bf_idx].mean()); mean_thr = float(thr_p[bf_idx].mean()); n_above = int((sgn[bf_idx] > thr_p[bf_idx]).sum())
        assert abs(mean_frc - p['fixed']['BAND_F']) < 1e-12
        mean_ok = mean_frc > mean_thr; maj_ok = n_above / 16 > 0.5
        member = p['run_id'] if p['loader'] == 'evaluate_triplet_116' else 'cal_paperfov/nohalo/' + p['pair_id'][5:]
        rf = rfc.get(member); cp = None
        if rf is not None:
            cp = {m: float(rf[m]['C_res_prime']) for m in list(bf_idx) + [ec.RING_36, SUB_RING]}
            assert abs(float(rf[ec.RING_36]['half_FRC_raw']) - sgn[ec.RING_36]) < 1e-12       # same pair, same curve
        cpF = float(np.mean([cp[m] for m in bf_idx])) if cp else None
        p['crit'] = dict(mean_frc=mean_frc, mean_thr=mean_thr, mean_ok=bool(mean_ok), n_above=n_above, maj_ok=bool(maj_ok), met=bool(mean_ok and maj_ok),
                        r36=bool(sgn[ec.RING_36] > thr_p[ec.RING_36]), r37=bool(sgn[SUB_RING] > thr_p[SUB_RING]), frc37=float(sgn[SUB_RING]), thr37=float(thr_p[SUB_RING]),
                        cp36=cp[ec.RING_36] if cp else None, cp37=cp[SUB_RING] if cp else None, cpF=cpF)
        a = p['crit']
        brows.append(dict(pair_id=p['pair_id'], run_id=p['run_id'], condition_no=p['condition_no'], sample=p['sample'], engine=ENGINE, data_class=LABEL,
                          a_RING36_frc=fnum(float(sgn[ec.RING_36])), a_RING36_halfbit=fnum(float(thr_p[ec.RING_36])), a_RING36_met=a['r36'],
                          a_ring37_frc=fnum(a['frc37']), a_ring37_halfbit=fnum(a['thr37']), a_ring37_met=a['r37'],
                          a_BANDF_mean_frc=fnum(mean_frc), a_BANDF_mean_halfbit=fnum(mean_thr), a_BANDF_mean_above=a['mean_ok'],
                          a_BANDF_n_rings_above_own_halfbit=n_above, a_BANDF_fraction_rings_above=fnum(n_above / 16), a_BANDF_majority=a['maj_ok'],
                          a_BANDF_met=a['met'],
                          b_RING36_C_res_prime=fnum(a['cp36']), b_RING36_positive=('' if cp is None else a['cp36'] > 0),
                          b_ring37_C_res_prime=fnum(a['cp37']), b_ring37_positive=('' if cp is None else a['cp37'] > 0),
                          b_BANDF_mean_C_res_prime=fnum(cpF), b_BANDF_positive=('' if cp is None else cpF > 0),
                          ring37_applicability=('substitute ring of this GT' if p['condition_no'] <= 15 else 'not a substitute ring for this object (no substitution needed); shown for completeness'),
                          rule='BAND-F (a) = band mean FRC > mean half-bit threshold AND more than half of the 16 rings above their own threshold; (b) = sign of the band mean of C_res_prime',
                          note='exploratory application of the rule to first-analysis pairs; not the prespecified decision on the new realizations'))
    write_csv('pair_bandF_decision.csv', brows)

    # How often the smoothing width or the crossing rule changes the single-pair crossing
    def differs(a, b):
        return a.cls != b.cls or (a.cls == 'numeric' and abs(a.nm - b.nm) > 20.0)
    ov = []
    for scope, sel in (('all 30 A-series pairs', P), ('star, 20 x 20 scan (23 pairs: conditions 1-15)', [p for p in P if p['condition_no'] <= 15]),
                       ('angular-spread series, 13 widths at 5.22e5 (13 single pairs)', [p for p in P if p['pair_id'].startswith('ctrl_') and not p['pair_id'].endswith('lo')])):
        nums = [[p['cross'][k].nm for k in ('raw', 'ma3', 'ma5', 'ma7') if p['cross'][k].cls == 'numeric'] for p in sel]
        e = [[x['crossing'].nm for x in p['variants'] if x['curve'] == 'raw' and x['crossing'].cls == 'numeric'] for p in sel]
        ratios = [max(v) / min(v) for v in e if len(v) >= 2]
        ratios12 = [max(v) / min(v) for v in e if len(v) == 12]     # pairs with all 12 variants numeric
        ov.append(dict(scope=scope, n_pairs=len(sel),
                       n_raw_vs_3bin_differ=sum(differs(p['cross']['raw'], p['cross']['ma3']) for p in sel),
                       n_any_width_differs_from_raw=sum(any(differs(p['cross']['raw'], p['cross'][k]) for k in ('ma3', 'ma5', 'ma7')) for p in sel),
                       n_class_change_across_widths=sum(len({p['cross'][k].cls for k in ('raw', 'ma3', 'ma5', 'ma7')}) > 1 for p in sel),
                       n_raw_numeric=sum(p['cross']['raw'].cls == 'numeric' for p in sel), n_raw_bound=sum(p['cross']['raw'].cls == 'S' for p in sel),
                       n_raw_undetermined=sum(p['cross']['raw'].cls == 'U' for p in sel), n_raw_reentry=sum(p['cross']['raw'].cls == 'numeric' and p['cross']['raw'].reentry for p in sel),
                       max_ratio_across_widths=fnum(max(max(v) / min(v) for v in nums if len(v) >= 2)),
                       frc_e_raw_ratio_min=fnum(min(ratios)), frc_e_raw_ratio_median_lo=fnum(order_median(ratios)[0]), frc_e_raw_ratio_median_hi=fnum(order_median(ratios)[1]),
                       frc_e_raw_ratio_max=fnum(max(ratios)), n_pairs_frc_e_all12_numeric=sum(len(v) == 12 for v in e),
                       frc_e_raw_ratio_all12_min=fnum(min(ratios12)), frc_e_raw_ratio_all12_median_lo=fnum(order_median(ratios12)[0]),
                       frc_e_raw_ratio_all12_median_hi=fnum(order_median(ratios12)[1]), frc_e_raw_ratio_all12_max=fnum(max(ratios12)),
                       criterion='differ = different rank class, or numeric crossings more than 20 nm apart', data_class=LABEL))
    write_csv('sensitivity_overview.csv', ov)

    crows = []
    for p in P:
        for j in range(ec.NBINS):
            crows.append(dict(pair_id=p['pair_id'], bin_index=j, frequency_cycles_per_um=repr(float(f0['freq_cycles_per_um'][j])),
                              period_center_nm=repr(rt[j]['period_center_nm']), ring_count=rt[j]['ring_count'],
                              frc_raw=fnum(float(p['f']['signed'][j])), raw_valid=bool(p['curves']['raw'][1][j]),
                              frc_ma3=fnum(float(p['curves']['ma3'][0][j])), ma3_valid=bool(p['curves']['ma3'][1][j]),
                              halfbit=fnum(float(thr0['half-bit'][j])), onebit=fnum(float(thr0['one-bit'][j])), fixed_0143=0.143))
    write_csv('pair_curves.csv', crows)

    vrows = []
    for p in P:
        for x in p['variants']:
            c = x['crossing']
            vrows.append(dict(pair_id=p['pair_id'], condition_no=p['condition_no'], curve=x['curve'], threshold=x['threshold'], consecutive=x['consecutive'],
                              crossing=x['which'], full_period_nm=fnum(c.nm), status=c.status, rank_class=c.cls,
                              bound_nm=fnum(c.bound_nm) if c.cls == 'S' else '', n_accepted_downcrossings=x['n_accepted'],
                              is_registered_rule=(x['threshold'] == 'half-bit' and x['consecutive'] == 3 and x['which'] == 'first'), data_class=LABEL))
    write_csv('frc_e_variants.csv', vrows)

    # Condition tables
    cond_rows = []; ring_rows = []; mean_rows = []; summaries = {}
    for g in G:
        M = g['members']; base = dict(group_id=g['group_id'], condition_no=g['condition_no'], title=g['title'], kind=g['kind'],
                                      members=' + '.join(p['pair_id'] for p in M), data_class=LABEL, engine=ENGINE)
        summaries[g['group_id']] = {}
        for k in ('raw', 'ma3', 'ma5', 'ma7'):
            s = crossing_summary([p['cross'][k] for p in M]); summaries[g['group_id']][EST[k]] = s
            cond_rows.append(dict(**base, estimator=EST[k], curve=k, threshold='half-bit', consecutive=3, crossing='first', **s))
        for ck in ('raw', 'ma3'):
            for tn in ('half-bit', 'one-bit', '0.143'):
                for kk in (1, 3):
                    for which in ('first', 'last'):
                        if tn == 'half-bit' and kk == 3 and which == 'first':
                            continue
                        vals = [next(x['crossing'] for x in p['variants'] if (x['curve'], x['threshold'], x['consecutive'], x['which']) == (ck, tn, kk, which)) for p in M]
                        cond_rows.append(dict(**base, estimator='FRC-E', curve=ck, threshold=tn, consecutive=kk, crossing=which, **crossing_summary(vals)))
        for name in ('RING_16', 'RING_36', 'BAND_C', 'BAND_F'):
            v = [p['fixed'][name] for p in M]; lo, hi = order_median(v); r = dict(**base, quantity=name.replace('_', '-'), n_pairs=len(v))
            r.update(median_lo=fnum(lo), median_hi=fnum(hi), min=fnum(min(v)), max=fnum(max(v)), mean=fnum(float(np.mean(v))),
                     n_positive=sum(x > 0 for x in v), individual_values=' | '.join(f'{p["pair_id"]}:{x:.4f}' for p, x in zip(M, v)),
                     bootstrap_interval='not reported (fewer than 8 pairs)')
            if name.startswith('RING'):
                t = M[0]['fixed'][name + '_halfbit']; r.update(halfbit_threshold=fnum(t), n_above_halfbit=sum(x > t for x in v))
            ring_rows.append(r); summaries[g['group_id']][name] = r
        if len(M) >= 2:
            c = frc_c(M); d = frc_d_mean_image(M)
            for est, dd in (('FRC-C (mean curve)', c), ('FRC-D (FRC of mean half images)', d)):
                for k in ('raw', 'ma3'):
                    x = dd[k]
                    mean_rows.append(dict(**base, n_pairs=len(M), estimator=est, curve=k, full_period_nm=fnum(x.nm), status=x.status, rank_class=x.cls,
                                          bound_nm=fnum(x.bound_nm) if x.cls == 'S' else '', reentry=x.reentry if x.cls == 'numeric' else '', text=x.text(1)))
                    summaries[g['group_id']][f'{est.split(" ")[0]}:{k}'] = x
    write_csv('condition_crossings.csv', [{k: v for k, v in r.items() if not k.startswith('_')} for r in cond_rows])
    write_csv('condition_fixed_rings.csv', ring_rows, cols=list(ring_rows[0].keys()))
    write_csv('condition_mean_curve.csv', mean_rows)

    # FRC-S for the two pooled conditions
    srows = []; ssum = []
    for g in G:
        if g['group_id'] in ('C01_reference_pooled4', 'C02_widelow_pooled6'):
            a, b = frc_s(g); srows += a; ssum += b
    write_csv('frc_s_subsets.csv', [{k: v for k, v in r.items() if not k.startswith('_')} for r in srows])
    write_csv('frc_s_summary.csv', ssum)

    # Checks against the values of the original submission
    checks = []

    def chk(what, source, recorded, mine, tol, unit='nm'):
        if isinstance(recorded, str) or isinstance(mine, str) or recorded is None or mine is None:
            ok = (recorded in (None, '') and mine in (None, '')) or str(recorded) == str(mine); diff = ''
        else:
            diff = float(mine) - float(recorded); ok = abs(diff) <= tol
        checks.append(dict(check=what, recorded_source=source, recorded=recorded, this_analysis=mine, difference=diff if diff == '' else repr(diff),
                           tolerance=tol, unit=unit, result='pass' if ok else 'FAIL'))

    def num(s):
        return None if s in ('', None) else float(s)

    by = {p['pair_id']: p for p in P}
    rec_all = {r['run_id']: r for r in csv.DictReader(open(ec.RECORDED['all_final_metrics'])) if r.get('roi_id', 'matched116_C146') == 'matched116_C146'}
    src = 'tables/all_final_metrics.csv'
    for p in P:
        if p['loader'] != 'evaluate_triplet_116':
            continue
        r = rec_all[p['run_id']]
        for k in ('raw', 'ma3', 'ma5', 'ma7'):
            chk(f'{p["pair_id"]} frc_{k}_nm', src, num(r[f'frc_{k}_nm']), p['cross'][k].nm, 0.02)
            chk(f'{p["pair_id"]} frc_{k}_legacy_status', src, r[f'frc_{k}_legacy_status'], p['cross'][k].status, 0, 'status')
        chk(f'{p["pair_id"]} RING-16 = half_frc_930', src, num(r['half_frc_930']), p['fixed']['RING_16'], 1e-9, '1')
    rec_ctl = {r['control_id']: r for r in csv.DictReader(open(ec.RECORDED['control_metrics'])) if r['variant'] == 'A_triplet'}
    src = 'controls_and_averages/tables/control_metrics.csv'
    for p in P:
        if p['loader'] != 'evaluate_control':
            continue
        r = rec_ctl[p['pair_id'][5:]]
        for k in ('raw', 'ma3'):
            chk(f'{p["pair_id"]} frc_{k}_nm', src, num(r[f'frc_{k}_nm']), p['cross'][k].nm, 0.02)
            chk(f'{p["pair_id"]} frc_{k}_status', src, r[f'frc_{k}_status'], ec.public_status(p['cross'][k].status), 0, 'status')
    r930 = rec_all.get('cal_paperfov/nohalo/d120')
    if r930:
        chk('ctrl_d120 RING-16 = half_frc_930 (triplet-loader row of the same pair)', 'tables/all_final_metrics.csv', num(r930['half_frc_930']), by['ctrl_d120']['fixed']['RING_16'], 1e-9, '1')
    rec5 = [r for r in csv.DictReader(open(ec.RECORDED['native_grid_frc_metrics'])) if r['region_id'] == 'global' and r['row_kind'] == 'seed_curve_mean']
    src = 'native_grid_metrics/tables/frc_metrics.csv'
    for ds, grp, gid in (('S2', 'all_A', 'C01a_reference_ccS2_3'), ('S3', 'all_A', 'C02a_widelow_ccS3_5'), ('S3', 'selected_A', 'C02b_widelow_posthoc245')):
        r = next(x for x in rec5 if x['dataset'] == ds and x['group'] == grp)
        for k in ('raw', 'ma3'):
            chk(f'{gid} FRC-C {k} mean-curve crossing', src, num(r[f'frc_{k}_nm']), summaries[gid][f'FRC-C:{k}'].nm, 0.02)
    recm = list(csv.DictReader(open(ec.RECORDED['mean_metrics']))); src = 'controls_and_averages/tables/mean_metrics.csv'
    for ds, grp, gid in (('S2', 'all_A', 'C01a_reference_ccS2_3'), ('S3', 'all_A', 'C02a_widelow_ccS3_5'), ('S3', 'selected_A', 'C02b_widelow_posthoc245')):
        r = next(x for x in recm if x['dataset'] == ds and x['group'] == grp and x['region_id'] == '')
        for k in ('raw', 'ma3'):
            x = summaries[gid][f'FRC-D:{k}']
            chk(f'{gid} FRC-D mean-half-image {k} crossing', src, num(r[f'frc_{k}_nm']), x.nm, 0.02)
            chk(f'{gid} FRC-D mean-half-image {k} status', src, r[f'frc_{k}_status'], x.status, 0, 'status')
    # Values quoted in the original manuscript and in the reviewer comments (rounded as printed)
    ms = 'submitted manuscript'
    a3 = [by[f'S2_seed{i}']['cross']['ma3'].nm for i in (1, 2, 3)]
    chk('reference 3-bin crossings, min ("noise realizations 335.0-524.5 nm")', ms + ', abstract', 335.0, min(a3), 0.05)
    chk('reference 3-bin crossings, max', ms + ', abstract', 524.5, max(a3), 0.05)
    chk('reference mean 3-bin curve crossing', ms + ', abstract and Sec. 3.1', 419.2, summaries['C01a_reference_ccS2_3']['FRC-C:ma3'].nm, 0.05)
    chk('reference mean raw curve crossing', ms + ', Sec. 4.3', 423.4, summaries['C01a_reference_ccS2_3']['FRC-C:raw'].nm, 0.05)
    chk('120 urad series member, 3-bin crossing', ms + ', Sec. 3.2', 273.1, by['ctrl_d120']['cross']['ma3'].nm, 0.05)
    chk('181.818 urad series member, 3-bin crossing', ms + ', Sec. 3.2', 624.9, by['ctrl_d182']['cross']['ma3'].nm, 0.05)
    s9 = sorted(by['ctrl_' + c]['cross']['ma3'].nm for c in ('d090', 'd105', 'd135', 'd150', 'd165', 'd200', 'd220'))
    chk('seven of nine 3-bin crossings 90-220 urad, min', ms + ', Sec. 3.2', 409.4, s9[0], 0.05)
    chk('seven of nine 3-bin crossings 90-220 urad, max', ms + ', Sec. 3.2', 426.7, s9[-1], 0.05)
    chk('post-hoc subset mean 3-bin curve crossing', ms + ', Sec. 3.1; Reviewer 1 comment 4', 1340.2, summaries['C02b_widelow_posthoc245']['FRC-C:ma3'].nm, 0.05)
    rv = 'Reviewer 1 comment 4 (values of the submitted supplement)'
    chk('all-five mean 3-bin curve crossing', rv, 700.4, summaries['C02a_widelow_ccS3_5']['FRC-C:ma3'].nm, 0.05)
    chk('post-hoc subset mean raw curve crossing', rv, 668.2, summaries['C02b_widelow_posthoc245']['FRC-C:raw'].nm, 0.05)
    chk('all-five mean raw curve crossing', rv, 674.0, summaries['C02a_widelow_ccS3_5']['FRC-C:raw'].nm, 0.05)
    pr = 'analysis plan (values of the first analysis)'
    r5 = [by[f'S3_seed{i}']['cross']['raw'].nm for i in range(1, 6)]; m5 = [by[f'S3_seed{i}']['cross']['ma3'].nm for i in range(1, 6)]
    chk('broader-spread lower-count raw crossings, min', pr, 662, min(r5), 0.5); chk('broader-spread lower-count raw crossings, max', pr, 1358, max(r5), 0.5)
    chk('broader-spread lower-count 3-bin crossings, min', pr, 663, min(m5), 0.5); chk('broader-spread lower-count 3-bin crossings, max', pr, 1371, max(m5), 0.5)
    chk('120 urad series member, raw crossing', pr, 538.8, by['ctrl_d120']['cross']['raw'].nm, 0.05)
    for row in rt:
        if row['bin_index'] in (16, 36):
            chk(f'ring {row["bin_index"]} centre period', 'analysis plan (fixed rings)', {16: 923.2, 36: 417.3}[row['bin_index']], row['period_center_nm'], 0.05)
    write_csv('sanity_checks.csv', checks)
    n_fail = sum(c['result'] != 'pass' for c in checks)

    # Named values
    frag = OUT / 'registry_fragment.json'
    reg = ec.registry.empty_registry()
    reg['description'] = ('Fragment for results_registry.json: FRC sensitivity to smoothing, threshold and crossing rule, and '
                          'stability with the number of pairs. Written with evalchain.registry.register().')
    T = lambda n: str(OUT / n)

    def R(key, value, unit, n, est, src, note=None):
        ec.registry.register('frc_sens.expl.' + key, value, unit, n, 'exploratory', ENGINE, SCRIPT, [T(s) for s in ([src] if isinstance(src, str) else src)],
                             estimator_id=est, note=note, path=frag, _reg=reg)

    for p in P:
        for k in ('raw', 'ma3', 'ma5', 'ma7'):
            c = p['cross'][k]; e = EST[k].split('(')[0]
            R(f'pair.{p["pair_id"]}.{k}.crossing_nm', c.nm, 'nm', 1, e, 'pair_estimators.csv', note=f'status {c.status}; class {c.cls}' + ('; re-entry after crossing' if c.reentry and c.cls == 'numeric' else '') + (f'; bound {c.bound_nm:.1f} nm' if c.cls == 'S' else ''))
        for name in ('RING_16', 'RING_36', 'BAND_C', 'BAND_F'):
            R(f'pair.{p["pair_id"]}.{name}', p['fixed'][name], '1', 1, name.replace('_', '-'), 'pair_estimators.csv')
        nn = [x['crossing'].nm for x in p['variants'] if x['curve'] == 'raw' and x['crossing'].cls == 'numeric']
        R(f'pair.{p["pair_id"]}.FRC-E.raw.min_nm', min(nn) if nn else None, 'nm', 1, 'FRC-E', 'frc_e_variants.csv', note=f'{len(nn)} of 12 raw-curve variants give a numeric crossing')
        R(f'pair.{p["pair_id"]}.FRC-E.raw.max_nm', max(nn) if nn else None, 'nm', 1, 'FRC-E', 'frc_e_variants.csv')
        a = p['crit']; crit_note = ('criterion (a) on BAND-F (index 30-45); exploratory application to a first-analysis pair, '
                              'not the prespecified decision; comparisons strict and on unrounded values')
        R(f'pair.{p["pair_id"]}.BAND_F.crit_mean_halfbit', a['mean_thr'], '1', 1, 'BAND-F', 'pair_bandF_decision.csv', note=crit_note + '; arithmetic mean of the half-bit thresholds of the 16 rings')
        R(f'pair.{p["pair_id"]}.BAND_F.crit_mean_above_mean_halfbit', a['mean_ok'], 'bool', 1, 'BAND-F', 'pair_bandF_decision.csv', note=crit_note + f'; band mean FRC {a["mean_frc"]:.6f} against {a["mean_thr"]:.6f}')
        R(f'pair.{p["pair_id"]}.BAND_F.crit_n_rings_above_own_halfbit', a['n_above'], 'count', 1, 'BAND-F', 'pair_bandF_decision.csv', note=crit_note + '; of 16 rings; the majority clause needs 9 or more')
        R(f'pair.{p["pair_id"]}.BAND_F.crit_criterion_a_met', a['met'], 'bool', 1, 'BAND-F', 'pair_bandF_decision.csv', note=crit_note + '; true only if the mean clause and the majority clause both hold')
        R(f'pair.{p["pair_id"]}.ring37.frc_raw', a['frc37'], '1', 1, 'RING-36', 'pair_bandF_decision.csv',
          note='raw half-data FRC at ring index 37 (centre 406.2 nm), the substitute ring of the reference-star GT; for objects without substitution shown for completeness')
        R(f'pair.{p["pair_id"]}.ring37.above_halfbit', a['r37'], 'bool', 1, 'RING-36', 'pair_bandF_decision.csv', note=f'half-bit threshold of ring 37 = {a["thr37"]:.6f}')
    R('ring.ring37.halfbit', float(thr0['half-bit'][37]), '1', None, 'RING-36', 'pair_curves.csv', note='substitute ring of the reference-star GT')
    R('ring.BAND_F.mean_halfbit', float(np.mean(thr0['half-bit'][30:46])), '1', None, 'BAND-F', 'pair_bandF_decision.csv', note='arithmetic mean of the half-bit thresholds of ring indices 30-45')
    for o, tag in zip(ov, ('all30', 'star20x20_23', 'series13')):
        for q in ('n_raw_vs_3bin_differ', 'n_any_width_differs_from_raw', 'n_class_change_across_widths', 'n_raw_numeric', 'n_raw_bound', 'n_raw_undetermined', 'n_raw_reentry', 'n_pairs_frc_e_all12_numeric'):
            R(f'overview.{tag}.{q}', o[q], 'count', o['n_pairs'], 'FRC-A/FRC-B/FRC-D/FRC-E', 'sensitivity_overview.csv', note=o['criterion'])
        for q in ('max_ratio_across_widths', 'frc_e_raw_ratio_min', 'frc_e_raw_ratio_median_lo', 'frc_e_raw_ratio_median_hi', 'frc_e_raw_ratio_max'):
            R(f'overview.{tag}.{q}', num(o[q]), '1', o['n_pairs'], 'FRC-E' if 'frc_e' in q else 'FRC-D', 'sensitivity_overview.csv',
              note=('max/min over the numeric variants of each pair; the number of numeric variants differs between pairs '
                    f'(all 12 numeric in {o["n_pairs_frc_e_all12_numeric"]} of {o["n_pairs"]}); see the *_all12_* keys') if 'frc_e' in q else None)
        for q in ('frc_e_raw_ratio_all12_min', 'frc_e_raw_ratio_all12_median_lo', 'frc_e_raw_ratio_all12_median_hi', 'frc_e_raw_ratio_all12_max'):
            R(f'overview.{tag}.{q}', num(o[q]), '1', o['n_pairs_frc_e_all12_numeric'], 'FRC-E', 'sensitivity_overview.csv',
              note='restricted to pairs in which all 12 raw-curve variants give a numeric crossing')
    R('ring.RING_16.halfbit', float(thr0['half-bit'][16]), '1', None, 'RING-16', 'pair_curves.csv')
    R('ring.RING_36.halfbit', float(thr0['half-bit'][36]), '1', None, 'RING-36', 'pair_curves.csv')
    for g in G:
        gid = g['group_id']; n = len(g['members']); S = summaries[gid]
        for est in ('FRC-A', 'FRC-B', 'FRC-D(5-bin)', 'FRC-D(7-bin)'):
            s = S[est]; e = est.split('(')[0]; kk = f'cond.{gid}.{est.replace("(", "_").replace(")", "")}'
            R(kk + '.median_text', s['median_text'], 'nm', s['n_for_median'], e, 'condition_crossings.csv', note='order-statistic median; † marks re-entry')
            R(kk + '.median_lo_nm', num(s['median_lo_nm']), 'nm', s['n_for_median'], e, 'condition_crossings.csv')
            R(kk + '.median_hi_nm', num(s['median_hi_nm']), 'nm', s['n_for_median'], e, 'condition_crossings.csv')
            R(kk + '.min_nm', num(s['numeric_min_nm']), 'nm', s['n_numeric'], e, 'condition_crossings.csv')
            R(kk + '.max_nm', num(s['numeric_max_nm']), 'nm', s['n_numeric'], e, 'condition_crossings.csv')
            R(kk + '.dip_groups', s['dip_groups'], 'nm (pairs)', n, e, 'condition_crossings.csv')
            R(kk + '.class_counts', f'numeric {s["n_numeric"]}, bound {s["n_S_bound"]}, no band {s["n_L_no_band"]}, undetermined {s["n_U_undetermined"]}', 'count', n, e, 'condition_crossings.csv')
            R(kk + '.bound_missing_median_text', s['bound_missing_median_text'], 'nm', s['bound_missing_n'], e, 'condition_crossings.csv', note='mandatory sensitivity: bound treated as missing')
            if s['orderstat_j']:
                R(kk + '.orderstat_interval', s['orderstat_interval'], 'nm', s['n_for_median'], e, 'condition_crossings.csv', note=f'j = {s["orderstat_j"]}, coverage {float(s["orderstat_coverage"]):.4f}')
        for name in ('RING_16', 'RING_36', 'BAND_C', 'BAND_F'):
            r = S[name]; kk = f'cond.{gid}.{name}'; e = name.replace('_', '-')
            for q in ('median_lo', 'median_hi', 'min', 'max', 'mean'):
                R(f'{kk}.{q}', num(r[q]), '1', n, e, 'condition_fixed_rings.csv')
            if name.startswith('RING'):
                R(f'{kk}.n_above_halfbit', r['n_above_halfbit'], 'count', n, e, 'condition_fixed_rings.csv')
        A = [p['crit'] for p in g['members']]; crit_cond_note = ('exploratory count over first-analysis pairs, not the prespecified decision '
                                                      '(its 90 % / 70 % limits apply only to the new realizations and merged sets with at least 6 pairs)')
        R(f'cond.{gid}.BAND_F.crit_n_pairs_criterion_a_met', sum(x['met'] for x in A), 'count', n, 'BAND-F', 'pair_bandF_decision.csv', note=crit_cond_note)
        R(f'cond.{gid}.BAND_F.crit_n_pairs_mean_above', sum(x['mean_ok'] for x in A), 'count', n, 'BAND-F', 'pair_bandF_decision.csv', note=crit_cond_note + '; mean clause only')
        R(f'cond.{gid}.BAND_F.crit_n_pairs_majority', sum(x['maj_ok'] for x in A), 'count', n, 'BAND-F', 'pair_bandF_decision.csv', note=crit_cond_note + '; majority clause only')
        R(f'cond.{gid}.ring37.n_above_halfbit', sum(x['r37'] for x in A), 'count', n, 'RING-36', 'pair_bandF_decision.csv',
          note='ring index 37; substitute ring only for conditions with the reference-star GT')
        nb = [x for x in A if x['cpF'] is not None]
        if nb:
            b56 = ('criterion (b): sign of the band mean of C_res_prime; C_res_prime copied from registration/ring_fidelity_curves.csv (registered there as ring_fidelity.*.C_res_prime.*); '
                   'exploratory count, not the prespecified decision; n = pairs with a ring-fidelity row')
            R(f'cond.{gid}.BAND_F.crit_n_pairs_C_res_prime_mean_positive', sum(x['cpF'] > 0 for x in nb), 'count', len(nb), 'BAND-F', ['pair_bandF_decision.csv'], note=b56)
            R(f'cond.{gid}.RING_36.crit_n_pairs_C_res_prime_positive', sum(x['cp36'] > 0 for x in nb), 'count', len(nb), 'RING-36', ['pair_bandF_decision.csv'], note=b56)
            R(f'cond.{gid}.ring37.crit_n_pairs_C_res_prime_positive', sum(x['cp37'] > 0 for x in nb), 'count', len(nb), 'RING-36', ['pair_bandF_decision.csv'], note=b56)
        for kq in ('FRC-C:raw', 'FRC-C:ma3', 'FRC-D:raw', 'FRC-D:ma3'):
            if kq in S:
                x = S[kq]; R(f'cond.{gid}.{kq.replace(":", ".")}.crossing_nm', x.nm, 'nm', n, kq.split(':')[0], 'condition_mean_curve.csv',
                             note=f'status {x.status}; class {x.cls}' + ('; mean half images' if kq.startswith('FRC-D') else '; mean curve'))
    for r in ssum:
        kk = f'frcs.{r["group_id"]}.{ {"FRC-C(raw)": "FRC-C_raw", "FRC-A median": "FRC-A_median", "FRC-A median (containment reading, auxiliary)": "FRC-A_median_containment"}.get(r["statistic"], "FRC-A_median_midpoint") }'
        R(f'{kk}.k{r["k"]}.fraction_within20', num(r['fraction_within20']), '1', r['N'], 'FRC-S', 'frc_s_summary.csv', note=f'{r["n_within20"]} of {r["n_subsets"]} subsets')
        R(f'{kk}.k{r["k"]}.min_nm', num(r['min_nm']), 'nm', r['N'], 'FRC-S', 'frc_s_summary.csv')
        R(f'{kk}.k{r["k"]}.max_nm', num(r['max_nm']), 'nm', r['N'], 'FRC-S', 'frc_s_summary.csv')
        # A one-line summary is stored for FRC-C (raw) only; for the FRC-A median it would follow from the parity of k
        # against N rather than from the data, so only the per-k fractions are kept.
        if r['k'] == 1 and r['statistic'] == 'FRC-C(raw)':
            stab_note = ('FRC-S summary of FRC-C (raw); predicate of a sentence whose subject is "the crossing of the mean curve"; '
                    f'N = {r["N"]}, smallest k at which the criterion holds for k and every larger k\' = {r["smallest_k_sustained"]}, literal smallest k = '
                    f'{r["smallest_k_literal"]}, branch {r["stability_branch"]} (N < 6 -> could not be assessed; N >= 6 and k <= N - 2 -> stabilizes; '
                    'N >= 6 and k = N - 1 or N -> does not stabilize; full-N value a status -> undefined)')
            R(f'{kk}.stabilisation', r['stability_wording'], 'text', r['N'], 'FRC-S', 'frc_s_summary.csv',
              note=stab_note + '; the one-line summary quoted in the text')
            R(f'{kk}.stability_branch', r['stability_branch'], 'text', r['N'], 'FRC-S', 'frc_s_summary.csv', note=stab_note)
            R(f'{kk}.smallest_k_sustained', r['smallest_k_sustained'], 'k', r['N'], 'FRC-S', 'frc_s_summary.csv',
              note='smallest k for which at least 95 % of the subsets are within +-20 nm of the full-N value at k and at every larger k\'; '
                   'k = N always qualifies; to be read only through the stability_branch value')
            R(f'{kk}.smallest_k_literal', r['smallest_k_literal'], 'k', r['N'], 'FRC-S', 'frc_s_summary.csv',
              note='literal reading of the rule (smallest k meeting the 95 % criterion), tabulated beside the sustained value')
    ec.registry._write(reg, frag)

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    summary = dict(generated=datetime.datetime.now().isoformat(timespec='seconds'), data_class=LABEL, analysis_items='FRC sensitivity and FRC-S stability',
                   n_pairs=len(P), n_groups=len(G), n_sanity_checks=len(checks), n_sanity_fail=n_fail, n_registry_entries=len(reg['entries']),
                   python=sys.version.split()[0], numpy=np.__version__, evalchain=ec.__version__,
                   threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
                   scripts={Path(s).name: sha(s) for s in (SCRIPT, HERE / 'frc_sensitivity_stats.py')},
                   inputs=[dict(pair_id=p['pair_id'], files=p['files'], size=[os.path.getsize(x) for x in p['files']]) for p in P],
                   outputs={n.name: sha(n) for n in sorted(OUT.glob('*.csv'))})
    (OUT / 'run_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n')
    print(f'pairs {len(P)}, groups {len(G)}, sanity {len(checks) - n_fail}/{len(checks)} pass, registry entries {len(reg["entries"])}')
    for c in checks:
        if c['result'] != 'pass':
            print('FAIL', c)
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
