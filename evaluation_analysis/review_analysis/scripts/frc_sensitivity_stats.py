"""Order statistics of FRC crossings used by run_frc_sensitivity.py (Sec. 3.1, Supplement 1, Sec. S6).

Crossings that are not a number are ranked: S (bound, shorter than any number) < numeric < L (no supported
band); U (undetermined) is removed.  The median of an even number of values is reported as the two middle
values 'a-b', never averaged; its distribution-free interval needs N >= 6.  Where the analysis plan leaves a
choice open, the conservative reading is taken and stated in the docstring.
"""
from dataclasses import dataclass
from math import comb
from typing import Optional

import numpy as np

import evalchain as ec

DIP_GAP_NM = 20.0          # crossings closer than this form one dip group
FRCS_TOL_NM = 20.0         # FRC-S: a subset agrees if within +-20 nm of the full-N value
FRCS_FRACTION = 0.95       # FRC-S: fraction of subsets that must agree
FIXED_0143 = 0.143         # fixed threshold of FRC-E


def onebit(n):
    """One-bit threshold of van Heel & Schatz (2005) for ring count n.

    T(n) = (SNR + 2*sqrt(SNR)/sqrt(n) + 1/sqrt(n)) / (SNR + 1 + 2*sqrt(SNR)/sqrt(n)), SNR = 0.5.
    The half-bit threshold is the same expression with SNR = (sqrt(2)-1)/2; checked in selfcheck().
    """
    return snr_threshold(n, 0.5)


def snr_threshold(n, snr):
    n = np.asarray(n, float); c = 2 * np.sqrt(snr)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = (snr + (1 + c) / np.sqrt(n)) / (1 + snr + c / np.sqrt(n))
    return np.where(n > 0, out, np.nan)


def thresholds(f):
    """The three FRC-E thresholds on the rings of a calculate_frc result."""
    cnt = np.asarray(f['ring_count'], float)
    return {'half-bit': np.asarray(f['halfbit_nominal'], float), 'one-bit': onebit(cnt),
            '0.143': np.full(len(cnt), FIXED_0143)}


def crossing_variant(freq, y, thr, valid, consecutive=3, which='first'):
    """FRC-E variant of the crossing rule.

    ``which='first'`` is exactly cutoff_from_curve(..., consecutive=consecutive).  ``which='last'`` is the last
    downward crossing that passes the same acceptance rule (sustained for ``consecutive`` rings and connected to
    the first supported segment).  If no crossing is accepted the status of cutoff_from_curve is kept.
    """
    c = ec.cutoff_from_curve(freq, y, thr, valid, consecutive=consecutive)
    acc = [x for x in c['downcrossing_candidates'] if x['sustained'] and x['connected_to_first_supported_segment']]
    out = dict(status=c['status'], full_period_nm=c['full_period_nm'], bound_full_period_nm=c['bound_full_period_nm'],
               n_accepted_downcrossings=len(acc), reentry=bool(c['sustained_reentry_after_cutoff']))
    if which == 'last' and acc:
        out['full_period_nm'] = acc[-1]['full_period_nm']
        # The re-entry mark refers to the crossing that is reported, not to the first one
        out['reentry'] = any(u['sustained'] and u['first_new_side_bin'] > acc[-1]['first_new_side_bin']
                             for u in c['upcrossing_candidates'])
    elif which not in ('first', 'last'):
        raise ValueError(which)
    return out


def rank_class(status):
    return ec.RANK_CLASS[status]


@dataclass
class Crossing:
    """One crossing: class 'numeric' (value in nm), 'S' (bound, shorter than any number),
    'L' (no supported band, longer than any number) or 'U' (undetermined)."""
    cls: str
    nm: Optional[float] = None
    bound_nm: Optional[float] = None
    label: str = ''
    reentry: bool = False
    status: str = ''

    @classmethod
    def from_cut(cls, c, label='', eligible=True):
        if not eligible:
            return cls('U', None, None, label, False, 'not_frc_eligible')
        k = rank_class(c['status'])
        return cls(k, c['full_period_nm'] if k == 'numeric' else None, c.get('bound_full_period_nm'), label,
                   bool(c.get('sustained_reentry_after_cutoff', c.get('reentry', False))), c['status'])

    def key(self):
        return {'S': (0, 0.0), 'numeric': (1, self.nm), 'L': (2, 0.0)}[self.cls]

    def text(self, digits=0):
        if self.cls == 'numeric':
            return f'{self.nm:.{digits}f}' + ('†' if self.reentry else '')
        if self.cls == 'S':
            return f'<{self.bound_nm:.{digits}f}' if self.bound_nm is not None else '<end'
        return {'L': 'no supported band', 'U': 'undetermined'}[self.cls]


def ordered(values, bound_missing=False):
    """Rank order S (tied) < numeric ascending < L (tied), U removed.
    ``bound_missing=True`` is the sensitivity analysis in which a bound is treated as missing."""
    v = [x for x in values if x.cls != 'U' and not (bound_missing and x.cls == 'S')]
    return sorted(v, key=lambda x: x.key())


def median_notation(values, bound_missing=False):
    """Order-statistic median.  Odd N: the middle value.  Even N: the two middle values 'a-b', not averaged.

    Returns dict(n, n_U, n_before, defined, lo, hi, text).  ``defined`` is False when more than a
    quarter of the pairs before removing U are U, or when nothing is left.
    """
    n_before = len(values); n_u = sum(x.cls == 'U' for x in values)
    v = ordered(values, bound_missing); n = len(v)
    out = dict(n=n, n_U=n_u, n_before=n_before, defined=bool(n > 0 and n_u <= n_before / 4), lo=None, hi=None, text='undefined')
    if n == 0:
        return out
    lo, hi = (v[n // 2], v[n // 2]) if n % 2 else (v[n // 2 - 1], v[n // 2])
    out.update(lo=lo, hi=hi)
    if out['defined']:
        out['text'] = lo.text() if (lo.key() == hi.key() or lo.text() == hi.text()) else f'{lo.text()}–{hi.text()}'
    else:
        out['text'] = 'undefined (U > 1/4 of pairs)' if n_u > n_before / 4 else 'undefined'
    return out


def order_stat_j(n):
    """Largest j for which [x_(j), x_(n-j+1)] covers the median with 1 - 2 P(Bin(n, 1/2) <= j-1) >= 0.95.

    Returns (j, coverage), or (None, None) if n < 6.
    """
    if n < 6:
        return None, None
    best = None
    for j in range(1, n // 2 + 1):
        cov = 1 - 2 * sum(comb(n, i) for i in range(j)) / 2 ** n
        if cov >= 0.95:
            best = (j, cov)
    return best if best else (None, None)


def order_stat_interval(values, bound_missing=False):
    v = ordered(values, bound_missing); n = len(v); j, cov = order_stat_j(n)
    if j is None:
        return dict(n=n, j=None, coverage=None, lo=None, hi=None, text='not reported (N < 6)')
    lo, hi = v[j - 1], v[n - j]
    return dict(n=n, j=j, coverage=cov, lo=lo, hi=hi, text=f'[{lo.text()}, {hi.text()}]')


def dip_groups(values):
    """Single-linkage clusters of the numeric crossings: neighbours <= 20 nm apart share a group."""
    v = sorted([x for x in values if x.cls == 'numeric'], key=lambda x: x.nm)
    groups = []
    for x in v:
        if groups and x.nm - groups[-1][-1].nm <= DIP_GAP_NM:
            groups[-1].append(x)
        else:
            groups.append([x])
    return groups


def dip_text(values):
    parts = []
    for g in dip_groups(values):
        rng = f'{g[0].nm:.0f}' if len(g) == 1 else f'{g[0].nm:.0f}–{g[-1].nm:.0f}'
        parts.append(f'{rng} nm ({len(g)})')
    for k, name in (('S', 'bound'), ('L', 'no supported band'), ('U', 'undetermined')):
        m = sum(x.cls == k for x in values)
        if m:
            parts.append(f'{name} ({m})')
    return '; '.join(parts)


def within_20nm(sub_lo, sub_hi, full_lo, full_hi, tol=FRCS_TOL_NM):
    """FRC-S criterion "statistic within +-20 nm of the full-N value".

    For a single numeric value against a single numeric value this is |sub - full| <= tol.
    Conservative reading for the 'a-b' median of an even N, which is not averaged:
    the statistic is the ordered pair (lo, hi) and both ends must be within tol of the corresponding
    ends of the full-N value, |sub_lo - full_lo| <= tol and |sub_hi - full_hi| <= tol.  This implies
    both weaker readings (containment in the widened interval, and midpoints within tol).
    A non-numeric value (S or L) agrees only with the same class; an undefined value never agrees.
    """
    if sub_lo is None or full_lo is None:
        return False
    cls = {sub_lo.cls, sub_hi.cls, full_lo.cls, full_hi.cls}
    if cls == {'numeric'}:
        return bool(abs(sub_lo.nm - full_lo.nm) <= tol and abs(sub_hi.nm - full_hi.nm) <= tol)
    return bool(sub_lo.key() == full_lo.key() and sub_hi.key() == full_hi.key() and len(cls) == 1)


def contained_20nm(sub_lo, sub_hi, full_lo, full_hi, tol=FRCS_TOL_NM):
    """Auxiliary, weaker reading: [sub_lo, sub_hi] lies inside [full_lo - tol, full_hi + tol]."""
    if sub_lo is None or full_lo is None:
        return False
    if {sub_lo.cls, sub_hi.cls, full_lo.cls, full_hi.cls} == {'numeric'}:
        return bool(sub_lo.nm >= full_lo.nm - tol and sub_hi.nm <= full_hi.nm + tol)
    return within_20nm(sub_lo, sub_hi, full_lo, full_hi, tol)


def midpoint(lo, hi):
    if lo is None or lo.cls != 'numeric' or hi.cls != 'numeric':
        return None
    return 0.5 * (lo.nm + hi.nm)


def selfcheck():
    """Unit checks of the pieces above (run at the start of run_frc_sensitivity.py)."""
    n = np.array([8., 32., 100., 1000., 4000.])
    assert np.allclose(snr_threshold(n, (np.sqrt(2) - 1) / 2), ec.halfbit(n), rtol=0, atol=1e-15)
    assert np.allclose(onebit(n), (0.5 + 2.4142135623730951 / np.sqrt(n)) / (1.5 + 1.4142135623730951 / np.sqrt(n)), atol=1e-15)
    assert [order_stat_j(k)[0] for k in (5, 6, 7, 8, 9, 10, 11, 12)] == [None, 1, 1, 1, 2, 2, 2, 3]
    assert abs(order_stat_j(6)[1] - (1 - 2 / 64)) < 1e-15
    N = lambda x: Crossing('numeric', float(x))
    S = Crossing('S', None, 236.16); L = Crossing('L'); U = Crossing('U')
    m = median_notation([N(524), N(432), N(310)]); assert m['text'] == '432' and m['n'] == 3
    m = median_notation([N(524), N(432), N(310), N(539)]); assert m['text'] == '432–524'
    m = median_notation([S, S, N(600)]); assert m['text'] == '<236'
    m = median_notation([S, U, S]); assert not m['defined']                      # 1/3 > 1/4
    m = median_notation([N(1), N(2), N(3), N(4), U]); assert m['defined'] and m['n'] == 4 and m['text'] == '2–3'
    m = median_notation([L, N(700), N(650)]); assert m['text'] == '700'
    m = median_notation([S, S, N(600)], bound_missing=True); assert m['text'] == '600' and m['n'] == 1
    assert dip_text([N(310), N(432), N(524), N(539)]) == '310 nm (1); 432 nm (1); 524–539 nm (2)'
    assert dip_text([N(400), N(420), N(440), N(461)]) == '400–440 nm (3); 461 nm (1)'       # single linkage chains
    assert contained_20nm(N(440), N(440), N(432), N(524)) and not within_20nm(N(440), N(440), N(432), N(524))
    assert within_20nm(N(412), N(544), N(432), N(524)) and not within_20nm(N(411), N(524), N(432), N(524))
    assert within_20nm(N(688), N(688), N(688), N(701)) and not contained_20nm(N(310), N(432), N(432), N(524))
    assert within_20nm(S, S, S, S) and not within_20nm(S, S, N(1), N(1)) and not within_20nm(None, None, N(1), N(1))
    # crossing variants on a synthetic curve: above, dip of 1 ring, above, dip of 3 rings, above, final fall
    f = np.linspace(0.1, 4.0, 40); t = np.full(40, 0.5); v = np.ones(40, bool); y = np.full(40, 0.9)
    y[10] = 0.1; y[20:23] = 0.1; y[34:] = 0.1
    c31 = crossing_variant(f, y, t, v, 3, 'first'); c3l = crossing_variant(f, y, t, v, 3, 'last')
    c11 = crossing_variant(f, y, t, v, 1, 'first'); c1l = crossing_variant(f, y, t, v, 1, 'last')
    x = lambda j: 1000 / (f[j - 1] + (f[j] - f[j - 1]) * 0.5)
    assert abs(c11['full_period_nm'] - x(10)) < 1e-9 and abs(c31['full_period_nm'] - x(20)) < 1e-9
    assert abs(c3l['full_period_nm'] - x(34)) < 1e-9 and abs(c1l['full_period_nm'] - x(34)) < 1e-9
    assert c31['n_accepted_downcrossings'] == 2 and c11['n_accepted_downcrossings'] == 3
    ref = ec.cutoff_from_curve(f, y, t, v); assert ref['full_period_nm'] == c31['full_period_nm']
    assert c31['reentry'] and c11['reentry'] and not c3l['reentry'] and not c1l['reentry']
    y2 = np.full(40, 0.9); b = crossing_variant(f, y2, t, v, 3, 'last'); assert b['status'] == 'bound' and b['full_period_nm'] is None
    return True
