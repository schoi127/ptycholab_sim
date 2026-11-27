#!/usr/bin/env python3
"""Decision statistics of the revision's confirmatory evaluation, computed from the reconstructions.

Per unit: half-data FRC crossing (raw and 3-ring moving average) with rank class S/L/U, fixed-ring FRC values,
circular phase RMSE/MAE, C_GT and C_res'.  Per condition: order-statistic medians and intervals, bootstrap
intervals.  Across conditions: the stratified rank permutation test of the photon-count effect, Spearman rho over
the 13 angular widths with stratified bootstrap, and the 417 nm fine-band agreement counts with registration.
Reading, resampling to the 146 x 146, 116 nm grid and phase extraction use the October analysis (COMMON_PATH).
Output: <out>/rederive_stats.json (keys in STAT_KEYS) and the units tables of rederive_members.
Run: rederive_confirm.py --out <folder> [--server-manifest <csv>] [--no-registration] [--no-bootstrap]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rederive_members as rm                                              # noqa: E402

PAPER = Path(rm.PAPER)
GRID = (np.arange(146) - 72.5) * 0.116                                     # um, common 116 nm evaluation grid
N, PX, NB = 146, 116.0, 65
SEED = 20261111
N_BOOT = 10000
BAND_C = tuple(range(12, 21)); BAND_F = tuple(range(30, 46))               # bands around rings 16 and 36
LAMBDA0_NM = 0.1340370                                                     # nm, X-ray wavelength
COMMON_PATH = ['study_io.load_triplet', 'gt_support.load_truth', 'evaluate_final.weights', 'evaluate_final.phasefield',
               'mask: resampled normalised illumination >= 0.25']
CLASS_OF = {'valid_cutoff': 'numeric', 'bound': 'S', 'all_below': 'L', 'no_sustained_signal': 'L',
            # S: shorter, L: longer, U: undetermined
            'no_sustained_crossing': 'U', 'insufficient_support': 'U', 'not_frc_eligible': 'U'}
# status of a pair below 90 % illumination coverage (as in the first analysis)
NOT_ELIGIBLE = 'not_frc_eligible'
# Rank of an imputed U in the photon-count test:
#   'class'   : the imputed U takes the rank class S (shortest) or L (longest), tied with the S / L already there
#   'outside' : the imputed U lies beyond every S (shortest) or every L (longest)
U_RANKS = ('class', 'outside')
# Which reconstructions blank C_res' when their phase error reaches pi:
#   'any_role'    : full, even or odd
#   'halves_only' : even or odd only (C_res' depends on the two halves and the GT only)
WRAP_SCOPES = ('any_role', 'halves_only')
# Which pairs count toward the 8 pairs a bootstrap interval needs:
#   'without_U' : the pairs of the set whose FRC-A crossing is not U
#   'all_pairs' : every pair of the set
BOOT_COUNTS = ('without_U', 'all_pairs')
# Prespecified analysis choices: the letter chosen for each (see READINGS) and its meaning in this code.
#   NW-02  rank of an imputed U in the photon-count test (U_RANKS)
#   NW-03  U values leave the width bootstrap of the rank correlation before the draw
#   NW-06  fixed-ring values of a pair below 90 % illumination coverage are left out
#   NW-07  reconstructions whose phase error reaching pi blanks C_res' (WRAP_SCOPES)
#   NW-08  pairs counted toward the 8 pairs of a bootstrap interval (BOOT_COUNTS)
#   NW-12  substitute ring of the reference star condition: ring 37 for the condition, or each pair's own
NW_NAMES = {'NW-02': {'a': 'class', 'b': 'outside'},
            'NW-03': {'a': 'before_draw'},
            'NW-06': {'a': 'exclude'},
            'NW-07': {'a': 'any_role', 'b': 'halves_only'},
            'NW-08': {'a': 'without_U', 'b': 'all_pairs'},
            'NW-12': {'a': 'a14', 'b': 'per_pair'}}
NW_KEYS = {'NW-02': 'u_rank', 'NW-03': 'u_removal', 'NW-06': 'ring_ineligible', 'NW-07': 'wrap_scope', 'NW-08': 'boot_count',
           'NW-12': 'alt_c01'}
NW06_NOT_ASKED = 'removed'                 # non-eligible pairs left out of the set: the coverage rule does not arise
STAT_KEYS = """unit/<uid>/<name>            raw_nm raw_status raw_class raw_bound_nm ma3_* RING_16 RING_36 RING_36_halfbit BAND_C BAND_F
                             frc_eligible coverage rmse_circ_rad mae_circ_rad C_GT_16 C_GT_36 C_res_prime_36 wrap_flag ...
cond/<layer>/c<NN>/<name>    FRC_A.* FRC_B.* (n_pairs n_U n_for_median median_defined median_lo median_hi median_lo_class
                             median_hi_class orderstat_j orderstat_coverage orderstat_lo orderstat_hi numeric_min numeric_max
                             n_dip_groups), RING_16.* RING_36.* (n mean boot_lo boot_hi median_lo median_hi min max),
                             meancurve_raw.* meancurve_ma3.* (status nm class boot_lo boot_hi boot_lo_class boot_hi_class
                             n_U_replicates), RMSE.* (n median_lo median_hi median min max)
count/<layer>/w150|w182/...  n_hi n_lo n_hi_all n_lo_all enumeration, FRC_A.p_primary_fav FRC_A.p_primary_unfav
                             RING_16.p_primary FRC_A.p_reverse_fav FRC_A.p_reverse_unfav RING_16.p_reverse, U statistics,
                             FRC_B medians per level, Z and Z_data_class
fine/<layer>/c01|c19/<place>/...  place = ring36 | bandF | alt<m>: a_num a_den b_num b_den (all pairs) and *_nonU;
                             fine/<layer>/c01|c19/reg/C_GT36_REGA_median (numpy.median) with C_GT36_REGA_median_lo,
                             C_GT36_REGA_median_hi (the two middle order statistics), n, rmse_relative_change_median
unit/<uid>/REGA_<name>       dx dz rmse0 rmse C_GT36 boundary (REG-A of the replacement condition, conditions 1 and 19)
rank/<layer>/<metric>/...    metric = FRC_A | RING_16 | RMSE: rho rho_defined lo hi n_units n_min n_max n_w<width>
                             n_undefined_replicates
A wrap-flagged full (wrap_full; R-1 not approved, AM01 318) has its C_GT_16, C_GT_36, C_GT_<alt> and C_GT_BAND_F empty."""


class RederiveError(RuntimeError):
    pass


# Functions of the October analysis (evaluation_analysis/)
class Originals:
    """study_io.load_triplet, gt_support.load_truth, evaluate_final.weights and .phasefield."""

    def __init__(self):
        for p in (PAPER / '_workspace/analysis_final_reference_20260929/scripts', PAPER / 'local_frc_study/20260923-064349/scripts'):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        import study_io, gt_support, evaluate_final                        # noqa: E401
        self.load_triplet = study_io.load_triplet
        self.load_truth = gt_support.load_truth
        self.weights = evaluate_final.weights
        self.phasefield = evaluate_final.phasefield
        self.files = {m.__name__: m.__file__ for m in (study_io, gt_support, evaluate_final)}


# Readers of single reconstruction files (width-series units and full-only units)
def read_crop(path):
    """Complex object and normalised illumination of one reconstruction on its stored illumination crop (axes in m)."""
    import h5py
    with h5py.File(path, 'r') as h:
        x = h['object_crop_x_m'][:]; z = h['object_crop_z_m'][:]
        xx = h['object_x_m'][:]; zz = h['object_z_m'][:]
        ix = int(np.argmin(np.abs(xx - x[0]))); iz = int(np.argmin(np.abs(zz - z[0])))
        sl = (slice(iz, iz + len(z)), slice(ix, ix + len(x)))
        if 'object_crop_real' in h:
            obj = h['object_crop_real'][:].astype(float) + 1j * h['object_crop_imag'][:].astype(float)
        else:
            obj = h['object_real'][sl].astype(float) + 1j * h['object_imag'][sl].astype(float)
        ill = h['illumination_map'][sl].astype(float); ill /= ill.max()
        engine = h.attrs.get('cupy_version')
    engine = engine.decode() if isinstance(engine, bytes) else (None if engine is None else str(engine))
    return dict(x=x, z=z, obj=obj, ill=ill, engine_attr=engine)


def crop_axes(path):
    import h5py
    with h5py.File(path, 'r') as h:
        return h['object_crop_x_m'][:], h['object_crop_z_m'][:]


def common_axes(paths):
    """Intersection of the illumination crops of several reconstructions (the region load_triplet uses)."""
    axes = [crop_axes(p) for p in paths]
    x, z = axes[0]
    lo = max(a[0][0] for a in axes); hi = min(a[0][-1] for a in axes)
    zl = max(a[1][0] for a in axes); zh = min(a[1][-1] for a in axes)
    return x[(x >= lo - 1e-12) & (x <= hi + 1e-12)], z[(z >= zl - 1e-12) & (z <= zh + 1e-12)]


def read_on_axes(path, x_m, z_m):
    """Object and normalised illumination of one reconstruction on given native axes."""
    import h5py
    with h5py.File(path, 'r') as h:
        xx = h['object_x_m'][:]; zz = h['object_z_m'][:]
        ix = int(np.argmin(np.abs(xx - x_m[0]))); iz = int(np.argmin(np.abs(zz - z_m[0])))
        if abs(xx[ix] - x_m[0]) > 1e-12 or abs(zz[iz] - z_m[0]) > 1e-12:
            raise RederiveError('native grid origin mismatch')
        sl = (slice(iz, iz + len(z_m)), slice(ix, ix + len(x_m)))
        if not (np.allclose(xx[sl[1]], x_m, atol=1e-12, rtol=0) and np.allclose(zz[sl[0]], z_m, atol=1e-12, rtol=0)):
            raise RederiveError('native axes differ')
        obj = h['object_real'][sl].astype(float) + 1j * h['object_imag'][sl].astype(float)
        ill = h['illumination_map'][sl].astype(float); ill /= ill.max()
    return obj, ill


# Ring geometry, FRC, crossing
class Rings:
    """65 linear rings up to 0.99 Nyquist on the 146 x 146, 116 nm grid; separable Hann window."""

    def __init__(self):
        q = np.fft.fftfreq(N, PX * 1e-3); rr = np.hypot(q[:, None], q[None, :]).ravel()
        self.edges = np.linspace(0, 0.99 / (2 * PX * 1e-3), NB + 1)
        self.sel = [np.flatnonzero((rr >= self.edges[j]) & (rr < self.edges[j + 1])) for j in range(NB)]
        self.cnt = np.array([len(s) for s in self.sel])
        self.freq = (self.edges[1:] + self.edges[:-1]) / 2
        self.period_nm = 1000.0 / self.freq
        s = (math.sqrt(2) - 1) / 2; c = 2 * math.sqrt(s); n = np.maximum(self.cnt, 1).astype(float)
        self.thr = (s + (1 + c) / np.sqrt(n)) / (1 + s + c / np.sqrt(n))                    # half-bit threshold
        self.hann = np.outer(np.hanning(N), np.hanning(N))

    def spec(self, a):
        a = np.asarray(a, float)
        if a.shape != (N, N) or not np.isfinite(a).all():
            raise RederiveError('phase image is not a finite 146 x 146 array')
        return np.fft.fft2((a - a.mean()) * self.hann).ravel()

    def corr(self, Fa, Fb):
        """Signed ring correlation Re<A,B>/sqrt(<A,A><B,B>) per ring and the validity of each ring."""
        out = np.full(NB, np.nan); den = np.zeros(NB)
        for j, i in enumerate(self.sel):
            a = Fa[i]; b = Fb[i]
            den[j] = math.sqrt(float((np.abs(a) ** 2).sum()) * float((np.abs(b) ** 2).sum()))
            if den[j] > 0:
                out[j] = float((a * np.conj(b)).real.sum()) / den[j]
        valid = (self.cnt >= 32) & np.isfinite(out) & (den > 0)
        valid[:2] = False
        return out, valid

    def power(self, F):
        return np.array([float((np.abs(F[i]) ** 2).sum()) for i in self.sel])

    def res_prime(self, A, B, G, m):
        """C_res' at ring m: correlation of the two halves after projecting the GT component out of each."""
        i = self.sel[m]; a = A[i]; b = B[i]; g = G[i]
        gg = float((np.abs(g) ** 2).sum())
        ap = a - (np.sum(a * np.conj(g)) / gg) * g; bp = b - (np.sum(b * np.conj(g)) / gg) * g
        den = math.sqrt(float((np.abs(ap) ** 2).sum()) * float((np.abs(bp) ** 2).sum()))
        return float(np.sum(ap * np.conj(bp)).real) / den if den > 0 else float('nan')


_RINGS = None


def rings():
    global _RINGS
    if _RINGS is None:
        _RINGS = Rings()
    return _RINGS


def smooth(y, valid, width):
    """Centred moving average over ``width`` rings; a ring is valid only when every contributing ring is valid."""
    y = np.asarray(y, float); v = np.asarray(valid, bool) & np.isfinite(y)
    if width == 1:
        return y.copy(), v.copy()
    h = width // 2; z = np.full(len(y), np.nan); ok = np.zeros(len(y), bool)
    for j in range(h, len(y) - h):
        if v[j - h:j + h + 1].all():
            z[j] = y[j - h:j + h + 1].mean(); ok[j] = True
    return z, ok


def crossing(freq, y, thr, valid, k=3):
    """After the first k consecutive valid rings above the threshold, the first down-crossing followed by k valid
    rings below, interpolated linearly in frequency; returns dict(status, nm, cls, bound_nm), nm = period."""
    y = np.asarray(y, float); valid = np.asarray(valid, bool) & np.isfinite(y) & np.isfinite(thr) & (freq > 0)
    d = np.where(valid, y - thr, np.nan); n = len(y); ids = np.flatnonzero(valid)

    def out(status, nm=None, bound=None):
        return dict(status=status, nm=nm, cls=CLASS_OF[status], bound_nm=bound)
    if len(ids) == 0:
        return out('insufficient_support')
    if not (d[ids] > 0).any():
        return out('all_below')
    start = next((j for j in range(n - k + 1) if valid[j:j + k].all() and (d[j:j + k] > 0).all()), None)
    if start is None:
        return out('no_sustained_signal')
    for j in range(start + k, n - k + 1):
        if valid[start:j + k].all() and d[j - 1] >= 0 and d[j] < 0 and (d[j:j + k] < 0).all():
            fc = freq[j - 1] + (freq[j] - freq[j - 1]) * d[j - 1] / (d[j - 1] - d[j])
            return out('valid_cutoff', float(1000.0 / fc))
    last = int(ids[-1])
    if last >= start + k - 1 and valid[start:last + 1].all() and (d[last - k + 1:last + 1] > 0).all():
        return out('bound', None, float(1000.0 / freq[last]))
    return out('no_sustained_crossing')


def rank_key(c):
    """Rank key of a crossing: S below and L above every period; None for U."""
    return {'S': -math.inf, 'L': math.inf, 'U': None}.get(c['cls'], c['nm'])


def circ_rmse(unit, tunit, mask):
    """Circular phase RMSE and MAE (rad) after one global phase constant; no shift, rotation, gain or ramp."""
    rel = unit * np.conj(tunit); rel = rel / np.maximum(np.abs(rel), 1e-30)
    alpha = np.angle(np.mean(rel[mask])); e = np.angle(rel * np.exp(-1j * alpha))[mask]
    return float(np.sqrt(np.mean(e * e))), float(np.mean(np.abs(e)))


def aligned(p, gt, mask):
    """Phase with one constant matched to the GT (circular mean over the mask, then the nearest 2 pi)."""
    a = float(np.angle(np.mean(np.exp(1j * (p[mask] - gt[mask])))))
    d = p - a
    return d - 2 * np.pi * np.round((np.mean(d[mask]) - np.mean(gt[mask])) / (2 * np.pi))


# One unit
def load_unit(row, by_uid, O):
    """Resampled unit phasors, GT, phase images and mask of one unit, by the procedure of its lineage.

    The matrix products raise spurious floating-point flags in some BLAS builds (the October analysis notes the
    same); the flags are silenced and every resampled array is checked for finiteness instead."""
    with np.errstate(all='ignore'):
        return _load_unit(row, by_uid, O)


def _load_unit(row, by_uid, O):
    roles = [r for r in rm.ROLES if row.get('path_' + r)]
    nat = {}
    if row['loader'] == 'triplet116':
        if len(roles) == 3:
            run = {r: dict(path=row['path_' + r], read_kind='h5_final', read_path=row['path_' + r]) for r in roles}
            run['common_iteration'] = row.get('n_iterations')
            d = O.load_triplet(run)
            x_m, z_m = d['x_m'], d['z_m']; objs = d['objects']; ill = d['illumination']
        else:
            # full only (first-analysis pseedB): region of the A triplet
            src = by_uid.get(row.get('_axes_from') or '')
            if roles != ['full'] or src is None:
                raise RederiveError('triplet procedure needs three roles, or a full with the A triplet that gives the region')
            x_m, z_m = common_axes([src['path_' + r] for r in rm.ROLES])
            o, ill = read_on_axes(row['path_full'], x_m, z_m); objs = dict(full=o)
        truth = O.load_truth(row['truth_path'], x_m, z_m, row['forward_config'])
        if not truth['valid'].all():
            raise RederiveError('saved truth does not cover the common field')
        wx = O.weights(x_m * 1e6, GRID); wz = O.weights(z_m * 1e6, GRID)
        units = {r: wz @ (o / np.maximum(np.abs(o), 1e-30)) @ wx.T for r, o in objs.items()}
        tu = wz @ np.exp(1j * truth['phase']) @ wx.T; ill116 = wz @ ill @ wx.T
        nat = dict(full=objs['full'] / np.maximum(np.abs(objs['full']), 1e-30), wx=wx, wz=wz,
                   px_nm=float(np.median(np.diff(x_m))) * 1e9) if 'full' in objs else {}
    elif row['loader'] == 'control116':
        units = {}; tu = ill116 = None
        for r in roles:
            c = read_crop(row['path_' + r]); xu = c['x'] * 1e6; zu = c['z'] * 1e6
            wx = O.weights(xu, GRID); wz = O.weights(zu, GRID)
            u = c['obj'] / np.maximum(np.abs(c['obj']), 1e-30); units[r] = wz @ u @ wx.T
            if r == 'full':
                ill116 = wz @ c['ill'] @ wx.T
                truth = O.load_truth(row['truth_path'], xu * 1e-6, zu * 1e-6, row['forward_config'])
                need = np.outer(np.any(np.abs(wz) > 0, axis=0), np.any(np.abs(wx) > 0, axis=0))
                if not truth['valid'][need].all():
                    raise RederiveError('stored GT lacks antialias support')
                tu = wz @ np.exp(1j * np.nan_to_num(truth['phase'], nan=0)) @ wx.T
                nat = dict(full=u, wx=wx, wz=wz, px_nm=float(np.median(np.diff(xu))) * 1000)
        if tu is None:
            raise RederiveError('width-series procedure needs the full reconstruction (mask and GT)')
    else:
        raise RederiveError('unit without a loader')
    for name, arr in [('truth', tu), ('illumination', ill116)] + [(r, u) for r, u in units.items()]:
        if not np.isfinite(arr).all():
            raise RederiveError(f'resampled {name} is not finite')
    mask = ill116 >= 0.25
    gp = O.phasefield(tu)[0]
    phase = {r: O.phasefield(u)[0] for r, u in units.items()}
    return dict(units=units, tu=tu, gp=gp, mask=mask, phase=phase, nat=nat)


def evaluate_unit(row, by_uid, O, keep_native=False, wrap_scope='halves_only'):
    """Every per-unit quantity: crossings, fixed rings, bands, RMSE/MAE, C_GT, C_res', wrap flags."""
    if wrap_scope not in WRAP_SCOPES:
        raise RederiveError(f'wrap_scope {wrap_scope!r} is not one of {WRAP_SCOPES}')
    L = load_unit(row, by_uid, O); R = rings()
    mask, gp, ph = L['mask'], L['gp'], L['phase']
    cov = float(mask.mean()); elig = cov >= 0.90                                        # FRC needs 90 % coverage
    out = dict(uid=row['uid'], coverage=cov, frc_eligible=elig, roles=sorted(ph))
    G = R.spec(gp); P = R.power(G); out['P_GT'] = P
    ratio = P[36] / P[16]
    alt = None
    if ratio < 0.05:                                                                    # too little GT power at 417 nm
        cand = [m for m in BAND_F if P[m] / P[16] >= 0.05]
        alt = min(cand, key=lambda m: (abs(m - 36), m)) if cand else None
    out.update(P_ratio_36_16=float(ratio), alt_ring=alt)
    own_full = row.get('src_full') == 'own' and 'full' in ph
    if 'full' in ph:
        pf = aligned(ph['full'], gp, mask)
        err = float(np.max(np.abs(pf - gp)))
        if own_full:
            rmse, mae = circ_rmse(L['units']['full'], L['tu'], mask)
            cgt, cv = R.corr(R.spec(ph['full']), G)
            out.update(rmse_circ_rad=rmse, mae_circ_rad=mae, cgt=cgt, cgt_valid=cv, wrap_full=bool(err >= np.pi))
    if 'even' in ph and 'odd' in ph:
        A = R.spec(ph['even']); B = R.spec(ph['odd'])
        y, v = R.corr(A, B)
        out.update(curve=y, valid=v)
        for key, w in (('raw', 1), ('ma3', 3)):
            ys, vs = smooth(y, v, w)
            c = crossing(R.freq, ys, R.thr, vs) if elig else dict(status=NOT_ELIGIBLE, nm=None, cls='U', bound_nm=None)
            out[key] = c; out[key + '_curve'] = ys; out[key + '_valid'] = vs
        if elig:
            for m in (16, 36):
                out[f'RING_{m}'] = float(y[m]) if v[m] else None
            out['RING_36_halfbit'] = float(R.thr[36]); out['RING_16_halfbit'] = float(R.thr[16])
            for name, band in (('BAND_C', BAND_C), ('BAND_F', BAND_F)):
                ok = [m for m in band if v[m]]
                out[name] = float(np.mean(y[ok])) if ok else None
            okf = [m for m in BAND_F if v[m]]
            out['bandF_mean_thr'] = float(np.mean(R.thr[okf])) if okf else None
            out['bandF_n_above'] = int(sum(1 for m in BAND_F if v[m] and y[m] > R.thr[m]))
            out['ring_values'] = {m: (float(y[m]) if v[m] else None) for m in BAND_F}
        e_err = max(float(np.max(np.abs(aligned(ph[r], gp, mask) - gp))) for r in ('even', 'odd'))
        out['wrap_pair'] = bool(e_err >= np.pi)                                         # |error| must stay below pi
        # When the error reaches pi, C_res' is blank and the pair stays in the fine-band denominators;
        # wrap_scope decides whether the full alone can blank it.
        out['wrap_any'] = bool(out['wrap_pair'] or ('full' in ph and err >= np.pi))
        if not (out['wrap_any'] if wrap_scope == 'any_role' else out['wrap_pair']):
            out['C_res_prime'] = {m: R.res_prime(A, B, G, m) for m in set(BAND_F) | {16, 36}}
    if keep_native:
        out['_L'] = L
    return out


# Order statistics, dip groups, bootstrap
def binom_cdf_half(n, k):
    return sum(math.comb(n, i) for i in range(0, k + 1)) / 2.0 ** n


def orderstat_j(n):
    """Order-statistic interval of the median: the largest j with 1 - 2 P(Bin(n, 1/2) <= j - 1) >= 0.95.

    Returns (j, coverage); (None, None) when n < 6."""
    if n < 6:
        return None, None
    best = None
    for j in range(1, n // 2 + 1):
        cov = 1 - 2 * binom_cdf_half(n, j - 1)
        if cov >= 0.95:
            best = (j, cov)
    return best if best else (None, None)


def _key_out(k):
    return ('S', None) if k == -math.inf else ('L', None) if k == math.inf else ('numeric', float(k))


def crossing_summary(cs):
    """Median, range, dip groups and order-statistic interval of the crossings of one condition.

    The median is defined when at most a quarter of the pairs are U."""
    keys = [rank_key(c) for c in cs]; n = len(cs); n_u = sum(k is None for k in keys)
    ks = sorted(k for k in keys if k is not None); m = len(ks)
    out = dict(n_pairs=n, n_U=n_u, n_S=sum(k == -math.inf for k in ks), n_L=sum(k == math.inf for k in ks),
               n_numeric=sum(math.isfinite(k) for k in ks), n_for_median=m, median_defined=bool(m > 0 and 4 * n_u <= n))
    num = [k for k in ks if math.isfinite(k)]
    out.update(numeric_min=num[0] if num else None, numeric_max=num[-1] if num else None)
    groups = 0
    for i, v in enumerate(num):                                   # single linkage, gap <= 20 nm
        if i == 0 or v - num[i - 1] > 20.0:
            groups += 1
    out['n_dip_groups'] = groups
    if m:                                                         # the two middle order statistics, written also when
        lo, hi = (ks[m // 2], ks[m // 2]) if m % 2 else (ks[m // 2 - 1], ks[m // 2])        # the median is not defined
        out['median_lo_class'], out['median_lo'] = _key_out(lo); out['median_hi_class'], out['median_hi'] = _key_out(hi)
    if out['median_defined']:
        j, cov = orderstat_j(m)
        out.update(orderstat_j=j, orderstat_coverage=cov)
        if j:
            out['orderstat_lo_class'], out['orderstat_lo'] = _key_out(ks[j - 1])
            out['orderstat_hi_class'], out['orderstat_hi'] = _key_out(ks[m - j])
    return out


def value_summary(vals):
    v = sorted(float(x) for x in vals if x is not None); m = len(v)
    if not m:
        return dict(n=0)
    lo, hi = (v[m // 2], v[m // 2]) if m % 2 else (v[m // 2 - 1], v[m // 2])
    return dict(n=m, mean=float(np.mean(v)), median_lo=lo, median_hi=hi, median=float(np.median(v)), min=v[0], max=v[-1])


def boot_mean(vals, cond, stat_no):
    """Percentile bootstrap interval (2.5, 97.5 %) of the mean, one call rng.integers(0, N, size=(10000, N)); N >= 8."""
    v = np.array([float(x) for x in vals], float); n = len(v)
    if n < 8:
        return None
    idx = np.random.default_rng([SEED, int(cond), int(stat_no)]).integers(0, n, size=(N_BOOT, n))
    lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def mean_curve(curves, valids):
    """Point-wise mean FRC over the pairs, on the rings valid in every pair."""
    valid = np.logical_and.reduce(valids); yy = np.array(curves); mu = np.full(yy.shape[1], np.nan)
    mu[valid] = yy[:, valid].mean(axis=0)
    return mu, valid


def sy7_ends(b_prime):
    """Positions (counted from 1) of the interval ends among B' sorted replicates:
    the ceil(0.025 B')-th and the floor(0.975 B') + 1-th value (symmetric, no interpolation)."""
    return math.ceil(0.025 * b_prime), math.floor(0.975 * b_prime) + 1


def mean_curve_crossing(curves, valids, eligible):
    """Crossing of the point-wise mean curve of all pairs of a set; U when any pair is below 90 % illumination
    coverage, as in the first analysis."""
    R = rings(); mu, valid = mean_curve(curves, valids)
    if not all(eligible):
        return dict(status=NOT_ELIGIBLE, nm=None, cls='U', bound_nm=None)
    return crossing(R.freq, mu, R.thr, valid)


def boot_mean_curve(curves, valids, cond, stat_no, sy7='a', rd21='a', eligible=None):
    """Bootstrap interval of the mean-curve crossing: rank keys sorted, ends by sy7_ends.  U replicates are counted
    and left out; above a quarter of U replicates there is no interval.  Drawing a non-eligible pair gives U."""
    n = len(curves)
    if n < 8:
        return None
    if sy7 != 'a' or rd21 != 'a':
        raise RederiveError('only SY-7 (a) and RD-21 (a) are implemented in the re-derivation')
    R = rings(); yy = np.array(curves); vv = np.array(valids)
    el = np.ones(n, bool) if eligible is None else np.asarray(eligible, bool)
    idx = np.random.default_rng([SEED, int(cond), int(stat_no)]).integers(0, n, size=(N_BOOT, n))
    keys = []; n_u = 0
    for b in range(N_BOOT):
        sel = idx[b]
        if not el[sel].all():
            n_u += 1
            continue
        valid = vv[sel].all(axis=0); mu = np.full(NB, np.nan)
        mu[valid] = yy[sel][:, valid].mean(axis=0)
        k = rank_key(crossing(R.freq, mu, R.thr, valid))
        if k is None:
            n_u += 1
        else:
            keys.append(k)
    if 4 * n_u > N_BOOT:
        return dict(n_U_replicates=n_u, interval=None)
    keys.sort(); i_lo, i_hi = sy7_ends(len(keys))
    return dict(n_U_replicates=n_u, interval=(keys[i_lo - 1], keys[i_hi - 1]))


# Stratified rank permutation test and Spearman rank correlation
def midranks2(values):
    """Twice the mid-ranks (integers), ties allowed; -inf and +inf are ordinary values."""
    order = sorted(range(len(values)), key=lambda i: values[i]); r2 = [0] * len(values); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r2[order[k]] = (i + 1) + (j + 1)                      # 2 * average of ranks i+1 .. j+1
        i = j + 1
    return r2


def _subset_sum_counts(r2, k):
    """Number of subsets of size k for each sum of doubled ranks (exact, by dynamic programming)."""
    dist = [dict() for _ in range(k + 1)]; dist[0][0] = 1
    for r in r2:
        for size in range(min(k, len(r2)) - 1, -1, -1):
            for s, c in dist[size].items():
                dist[size + 1][s + r] = dist[size + 1].get(s + r, 0) + c
    return dist[k]


ENUM_LIMIT = 10 ** 7                       # above this the analysis plan samples 200,000 relabellings


def stratified_rank_test(strata):
    """strata: list of (a_values, b_values).  Statistic: sum over strata of the Mann-Whitney U of group a (mid-ranks).
    Null: every relabelling inside each stratum.  Returns dict(U, n_a, n_b, enumeration, p_ge, p_le); a stratum with
    one group only does not contribute.  Only the complete enumeration is implemented (up to ENUM_LIMIT)."""
    n_enum = 1
    for a, b in strata:
        if a and b:
            n_enum *= math.comb(len(a) + len(b), len(a))
    if n_enum > ENUM_LIMIT:
        raise RederiveError('more than 10^7 relabellings: PR 219 samples 200,000 of them, which the re-derivation does not implement')
    total = {0: 1}; u2_obs = 0; n_a = n_b = 0; count = 1
    for a, b in strata:
        if not a or not b:
            continue
        r2 = midranks2(list(a) + list(b)); k = len(a)
        base = k * (k + 1)                                        # 2 * k(k+1)/2
        u2_obs += sum(r2[:k]) - base
        d = _subset_sum_counts(r2, k); new = {}
        for s0, c0 in total.items():
            for s1, c1 in d.items():
                new[s0 + s1 - base] = new.get(s0 + s1 - base, 0) + c0 * c1
        total = new; n_a += k; n_b += len(b); count *= math.comb(len(a) + len(b), k)
    if n_a == 0:
        return dict(U=None, n_a=0, n_b=0, enumeration=0, p_ge=None, p_le=None)
    tot = sum(total.values())
    assert tot == count
    return dict(U=u2_obs / 2.0, n_a=n_a, n_b=n_b, enumeration=count,
                p_ge=sum(c for s, c in total.items() if s >= u2_obs) / tot, p_le=sum(c for s, c in total.items() if s <= u2_obs) / tot)


def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); a = a - a.mean(); b = b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum()) / den if den > 0 else float('nan')


def spearman(x, y):
    rx = np.array(midranks2(list(x)), float) / 2; ry = np.array(midranks2(list(y)), float) / 2
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float('nan')
    return pearson(rx, ry)


def strat_boot(strata, stat_no):
    """Stratified bootstrap of Spearman rho: per replicate, per width ascending, rng.integers(0, n, n).

    Returns (lo, hi, number of replicates with undefined rho)."""
    rng = np.random.default_rng([SEED, 20, int(stat_no)]); out = np.empty(N_BOOT)
    xs = np.concatenate([np.full(len(v), x) for x, v in strata]); vals = [np.asarray(v, float) for _, v in strata]
    for b in range(N_BOOT):
        ys = np.concatenate([v[rng.integers(0, len(v), len(v))] for v in vals])
        out[b] = spearman(xs, ys)
    n_nan = int(np.isnan(out).sum())
    lo, hi = np.nanpercentile(out, [2.5, 97.5]) if n_nan < N_BOOT else (float('nan'), float('nan'))
    return float(lo), float(hi), n_nan


def xi_nm(fwhm_urad):
    """Transverse coherence length (nm) for an angular FWHM (urad): lambda / (2 pi sigma)."""
    sigma = float(fwhm_urad) * 1e-6 / (2 * math.sqrt(2 * math.log(2)))
    return LAMBDA0_NM / (2 * math.pi * sigma)


# Registration (REG-A) for the replacement condition of the fine-band analysis
def reg_a(L):
    """RMSE-minimising rigid shift of the full reconstruction: 73 x 73 coarse grid (11.6 nm), then integer offsets
    -11..+11 nm around the coarse optimum; ties go to the smaller shift.
    Returns dict(dx, dz, rmse0, rmse, C_GT36, boundary); shifts in nm."""
    from scipy.ndimage import fourier_shift
    nat = L['nat']; F = np.fft.fft2(nat['full']); wx, wz, px = nat['wx'], nat['wz'], nat['px_nm']
    tu, mask, gp = L['tu'], L['mask'], L['gp']; R = rings(); G = R.spec(gp)

    def at(dx, dz):
        with np.errstate(all='ignore'):
            return wz @ np.fft.ifft2(fourier_shift(F, (dz / px, dx / px))) @ wx.T
    coarse = np.linspace(-417.6, 417.6, 73); best = None
    for dz in coarse:
        for dx in coarse:
            key = (circ_rmse(at(dx, dz), tu, mask)[0], math.hypot(dx, dz))
            if best is None or key < best[0]:
                best = (key, dx, dz)
    cx, cz = best[1], best[2]; boundary = bool(abs(abs(cx) - 417.6) < 1e-9 or abs(abs(cz) - 417.6) < 1e-9)
    fine = None
    for oz in range(-11, 12):
        for ox in range(-11, 12):
            dx, dz = cx + ox, cz + oz
            key = (circ_rmse(at(dx, dz), tu, mask)[0], math.hypot(dx, dz))
            if fine is None or key < fine[0]:
                fine = (key, dx, dz)
    U = at(fine[1], fine[2])
    from_phase = Originals.shared.phasefield(U)[0]
    cgt, _ = R.corr(R.spec(from_phase), G)
    return dict(dx=float(fine[1]), dz=float(fine[2]), rmse0=circ_rmse(L['units']['full'], tu, mask)[0], rmse=float(fine[0][0]),
                C_GT36=float(cgt[36]), boundary=boundary)


# Statistics per condition and the three decision analyses
def _put(stats, key, d, prefix=''):
    for k, v in d.items():
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        stats[f'{key}/{prefix}{k}'] = v


def _pairs(members, ev, rd24='a'):
    """Evaluated pairs of a set in fixed order; a non-eligible pair is kept as U (rd24 'a') or left out ('b')."""
    out = [ev[r['uid']] for r in members if r['uid'] in ev and 'raw' in ev[r['uid']]]
    return out if rd24 == 'a' else [e for e in out if e['frc_eligible']]


def condition_stats(stats, rows, ev, cond, layers, rd, do_boot=True):
    for layer in layers:
        key = f'cond/{layer}/c{cond:02d}'
        pairs = _pairs(rm.layer_sets(rows, cond, 'frc')[layer], ev, rd['RD-24'])
        fulls = [ev[r['uid']] for r in rm.layer_sets(rows, cond, 'gt')[layer] if r['uid'] in ev and 'rmse_circ_rad' in ev[r['uid']]] \
            if layer != 'mac' else []
        stats[key + '/n_pairs_members'] = len(rm.layer_sets(rows, cond, 'frc')[layer])
        stats[key + '/n_fulls_members'] = len(rm.layer_sets(rows, cond, 'gt')[layer])
        for est, k in (('FRC_A', 'raw'), ('FRC_B', 'ma3')):
            _put(stats, key, crossing_summary([p[k] for p in pairs]), est + '.')
        # bootstrap intervals for the confirmatory and merged sets only
        do_b = do_boot and layer in ('conf', 'merged')
        if do_b:                                              # 8 or more pairs; boot_count says which pairs count
            rule = rd.get('boot_count')
            if rule not in BOOT_COUNTS:
                raise RederiveError('the count of PR 211 (reading NW-08, boot_count) is not given')
            n_gate = sum(p['raw']['cls'] != 'U' for p in pairs) if rule == 'without_U' else len(pairs)
            stats[key + '/boot_pairs_counted'] = n_gate; stats[key + '/boot_count_rule'] = rule
            do_b = n_gate >= 8
        for m, stat_no in ((16, 1), (36, 2)):
            vals = [p.get(f'RING_{m}') for p in pairs if p.get(f'RING_{m}') is not None]
            s = value_summary(vals)
            b = boot_mean(vals, cond, stat_no) if do_b else None
            s.update(boot_lo=b[0] if b else None, boot_hi=b[1] if b else None)
            _put(stats, key, s, f'RING_{m}.')
        elig = [bool(p['frc_eligible']) for p in pairs]
        for cname, stat_no in (('raw', 3), ('ma3', 4)):
            if not pairs:
                continue
            cv = [p[cname + '_curve'] for p in pairs]; vv = [p[cname + '_valid'] for p in pairs]
            c = mean_curve_crossing(cv, vv, elig)
            d = dict(n=len(pairs), n_not_eligible=sum(not e for e in elig), status=c['status'], nm=c['nm'], bound_nm=c['bound_nm'])
            d['class'] = c['cls']
            if do_b:
                b = boot_mean_curve(cv, vv, cond, stat_no, rd['SY-7'], rd['RD-21'], eligible=elig)
                if b:
                    d['n_U_replicates'] = b['n_U_replicates']
                    if b['interval']:
                        (d['boot_lo_class'], d['boot_lo']), (d['boot_hi_class'], d['boot_hi']) = _key_out(b['interval'][0]), _key_out(b['interval'][1])
            _put(stats, key, d, f'meancurve_{cname}.')
        if fulls:
            _put(stats, key, value_summary([f['rmse_circ_rad'] for f in fulls]), 'RMSE.')


def _impute(keys, end, u_rank='class'):
    """Rank keys of one group for the test, U imputed at one end.  Keys become (tier, nm): S (-1), numeric (0),
    L (+1); an imputed U is tier -1 / +1 with u_rank 'class' (tied with S / L) and -2 / +2 with 'outside'."""
    if u_rank not in U_RANKS:
        raise RederiveError(f'u_rank {u_rank!r} is not one of {U_RANKS}')
    far = 1 if u_rank == 'class' else 2

    def tier(k):
        if k is None:
            return (-far, 0.0) if end == 'short' else (far, 0.0)
        if k == -math.inf:
            return (-1, 0.0)
        if k == math.inf:
            return (1, 0.0)
        return (0, float(k))
    return [tier(k) for k in keys]


def count_effect(stats, rows, ev, layers, rd):
    """Photon-count effect: at 150 urad condition 4 (standard count) against 5 (low); at 181.818 urad 3 against 2.

    Two imputations of U (favourable and unfavourable) bracket each p value."""
    ur = rd.get('u_rank')
    if ur not in U_RANKS:
        raise RederiveError('the rank of an imputed U (reading NW-02, u_rank) is not given')
    for tag, hi_c, lo_c in (('w150', 4, 5), ('w182', 3, 2)):
        for layer in layers:
            key = f'count/{layer}/{tag}'
            hi = _pairs(rm.layer_sets(rows, hi_c, 'frc')[layer], ev, rd['RD-24']); lo = _pairs(rm.layer_sets(rows, lo_c, 'frc')[layer], ev, rd['RD-24'])
            kh = [rank_key(p['raw']) for p in hi]; kl = [rank_key(p['raw']) for p in lo]
            stats[key + '/n_hi_all'] = len(hi); stats[key + '/n_lo_all'] = len(lo)
            # n_hi, n_lo: pairs whose crossing is not U
            stats[key + '/n_hi'] = sum(k is not None for k in kh); stats[key + '/n_lo'] = sum(k is not None for k in kl)
            stats[key + '/n_U_hi'] = sum(k is None for k in kh); stats[key + '/n_U_lo'] = sum(k is None for k in kl)
            if rd['RD-30'] == 'a':      # favourable to "high counts are shorter": high U shortest, low U longest
                fav = (_impute(kh, 'short', ur), _impute(kl, 'long', ur)); unf = (_impute(kh, 'long', ur), _impute(kl, 'short', ur))
            else:                       # both groups at the same end
                fav = (_impute(kh, 'short', ur), _impute(kl, 'short', ur)); unf = (_impute(kh, 'long', ur), _impute(kl, 'long', ur))
            t_f = stratified_rank_test([fav]); t_u = stratified_rank_test([unf])
            # FRC-A: the claim is "shorter at high counts" = small U of the high group
            stats[key + '/FRC_A.U_fav'] = t_f['U']; stats[key + '/FRC_A.U_unfav'] = t_u['U']
            stats[key + '/FRC_A.p_primary_fav'] = t_f['p_le']; stats[key + '/FRC_A.p_primary_unfav'] = t_u['p_le']
            if rd['SY-6'] == 'a':       # the two imputations are redefined for the reverse claim: they swap ends
                stats[key + '/FRC_A.p_reverse_fav'] = t_u['p_ge']; stats[key + '/FRC_A.p_reverse_unfav'] = t_f['p_ge']
            else:
                raise RederiveError('only SY-6 rule (a) is implemented in the re-derivation')
            stats[key + '/enumeration'] = t_f['enumeration']
            vh = [p['RING_16'] for p in hi if p.get('RING_16') is not None]; vl = [p['RING_16'] for p in lo if p.get('RING_16') is not None]
            t = stratified_rank_test([(vh, vl)])
            stats[key + '/RING_16.n_hi'] = len(vh); stats[key + '/RING_16.n_lo'] = len(vl); stats[key + '/RING_16.U'] = t['U']
            stats[key + '/RING_16.p_primary'] = t['p_ge']; stats[key + '/RING_16.p_reverse'] = t['p_le']
            for name, ps in (('hi', hi), ('lo', lo)):
                _put(stats, key, {k: v for k, v in crossing_summary([p['ma3'] for p in ps]).items() if k.startswith('median')}, f'FRC_B.{name}.')
            # Z: relative difference of the median RMSE, low minus high, relative to high; both levels confirmatory,
            # else both merged
            if layer == 'conf':
                def med(cond, lay):
                    v = [ev[r['uid']]['rmse_circ_rad'] for r in rm.layer_sets(rows, cond, 'gt')[lay] if r['uid'] in ev and 'rmse_circ_rad' in ev[r['uid']]]
                    return (float(np.median(v)) if v else None), len(v)
                (mh, nh), (ml, nl) = med(hi_c, 'conf'), med(lo_c, 'conf'); cls = 'confirmatory'
                if rd['RD-05'] == 'a' and (nh == 0 or nl == 0):
                    (mh, nh), (ml, nl) = med(hi_c, 'merged'), med(lo_c, 'merged'); cls = 'merged'
                elif rd['RD-05'] == 'b':
                    cls = 'confirmatory' if (nh and nl) else 'mixed'
                    if nh == 0:
                        mh, nh = med(hi_c, 'merged')
                    if nl == 0:
                        ml, nl = med(lo_c, 'merged')
                stats[key + '/Z'] = (ml - mh) / mh if (mh and ml is not None) else None
                stats[key + '/Z_data_class'] = cls; stats[key + '/Z_n_hi'] = nh; stats[key + '/Z_n_lo'] = nl


ALT_RING_C01 = 37                          # substitute ring of the reference star condition, from its GT power spectrum
ALT_RULES = ('a14', 'per_pair')            # condition 1: ring 37 for the condition, or each pair's own from its P_GT


def _alt_of(p, cond, alt_rule):
    """Substitute ring of one pair.  Condition 19 (P5): from each realization's own GT.
    Condition 1: ring 37 with 'a14', the pair's own P_GT with 'per_pair'."""
    if cond == 1 and alt_rule == 'a14':
        return ALT_RING_C01
    return p.get('alt_ring')


def fine_band(stats, rows, ev, cond, layers, rd24='a', alt_rule='a14'):
    """Fine-band agreement counts at the 417 nm ring (index 36), over BAND_F and at the substitute ring:
    (a) FRC above the half-bit threshold, (b) C_res' > 0.  Numerators and denominators, all pairs and non-U pairs."""
    if alt_rule not in ALT_RULES:
        raise RederiveError(f'alt_rule {alt_rule!r} is not one of {ALT_RULES}')
    for layer in layers:
        pairs = _pairs(rm.layer_sets(rows, cond, 'frc')[layer], ev, rd24); key = f'fine/{layer}/c{cond:02d}'
        stats[key + '/n_pairs'] = len(pairs); stats[key + '/n_pairs_nonU'] = sum(p['raw']['cls'] != 'U' for p in pairs)
        alts = sorted({_alt_of(p, cond, alt_rule) for p in pairs if _alt_of(p, cond, alt_rule) is not None})
        stats[key + '/alt_rings'] = ','.join(str(a) for a in alts)
        stats[key + '/alt_rule'] = alt_rule if cond == 1 else 'per_realization'
        if cond == 1:          # pairs whose own P_GT would give another substitute ring (a count only)
            stats[key + '/n_pairs_own_alt_differs'] = sum(p.get('alt_ring') != ALT_RING_C01 for p in pairs)
        places = [('ring36', None), ('bandF', None)] + [(f'alt{a}', a) for a in alts]
        for place, a in places:
            for suffix, sel in (('', pairs), ('_nonU', [p for p in pairs if p['raw']['cls'] != 'U'])):
                an = bn = 0; den = 0
                for p in sel:
                    if a is not None and _alt_of(p, cond, alt_rule) != a:
                        continue                                   # P5: every realization has its own substitute ring
                    den += 1
                    if not p['frc_eligible']:
                        continue
                    # None when a phase error reaches pi: kept in the denominator
                    cp = p.get('C_res_prime')
                    if place == 'bandF':
                        ok_a = (p['BAND_F'] is not None and p['bandF_mean_thr'] is not None and p['BAND_F'] > p['bandF_mean_thr']
                                and p['bandF_n_above'] >= 9)
                        ok_b = cp is not None and float(np.mean([cp[m] for m in BAND_F])) > 0
                    else:
                        m = 36 if a is None else a
                        val = p['ring_values'].get(m); ok_a = val is not None and val > float(rings().thr[m])
                        ok_b = cp is not None and cp[m] > 0
                    an += bool(ok_a); bn += bool(ok_b)
                stats[f'{key}/{place}/a_num{suffix}'] = an; stats[f'{key}/{place}/b_num{suffix}'] = bn
                stats[f'{key}/{place}/a_den{suffix}'] = den; stats[f'{key}/{place}/b_den{suffix}'] = den


def rank_correlation(stats, rows, ev, layers, rd):
    """Spearman rho over the 13 angular widths: x = coherence length xi, y = FRC-A rank key (U removed), RING_16
    or full-data RMSE; stratified bootstrap interval."""
    for layer in layers:
        for metric, stat_no, kind in (('FRC_A', 5, 'frc'), ('RING_16', 6, 'frc'), ('RMSE', 7, 'gt')):
            key = f'rank/{layer}/{metric}'; strata = []; n_w = {}
            for w, members in rm.width_members(rows, layer, kind).items():
                vals = []
                for r in members:
                    e = ev.get(r['uid'])
                    if e is None:
                        continue
                    if metric == 'FRC_A':
                        v = rank_key(e['raw']) if 'raw' in e else None
                    elif metric == 'RING_16':
                        v = e.get('RING_16')
                    else:
                        v = e.get('rmse_circ_rad')
                    if v is not None:
                        vals.append(v)
                n_w[w] = len(vals); stats[f'{key}/n_w{w:g}'] = len(vals)
                if vals:
                    strata.append((xi_nm(w), vals))
            n = sum(n_w.values()); stats[key + '/n_units'] = n
            stats[key + '/n_min'] = min(n_w.values()); stats[key + '/n_max'] = max(n_w.values())
            # rho_defined is written whenever two or more values exist; rho is empty when not finite (a single width,
            # or ties everywhere).  The interval needs some width with two or more units.
            if n < 2:
                stats[key + '/rho_defined'] = False
                continue
            xs = np.concatenate([np.full(len(v), x) for x, v in strata]); ys = [y for _, v in strata for y in v]
            rho = spearman(xs, ys)
            stats[key + '/rho_defined'] = bool(math.isfinite(rho))
            stats[key + '/rho'] = rho if math.isfinite(rho) else None
            # one unit at every width: the stratified bootstrap cannot vary
            if any(len(v) >= 2 for _, v in strata):
                ranks = np.array(midranks2(ys), float) / 2; k = 0; rs = []
                for x, v in strata:                               # mid-ranks over all values, resampled within widths
                    rs.append((x, ranks[k:k + len(v)])); k += len(v)
                lo, hi, n_nan = strat_boot(rs, stat_no)
                stats[key + '/n_undefined_replicates'] = n_nan
                if rd['SY-10'] == 'a' and 4 * n_nan > N_BOOT:
                    lo = hi = None
                elif rd['SY-10'] == 'b' and n_nan:
                    lo = hi = None
                stats[key + '/lo'] = lo; stats[key + '/hi'] = hi


def registration_median(stats, rows, by_uid, ev, O, cond, layers, sy8, log):
    """Fine-band replacement condition: median of C_GT at ring 36 after REG-A over the full reconstructions of the
    condition (sy8 'a': every full, 'b': confirmatory fulls)."""
    if sy8 == 'c':
        raise RederiveError('SY-8 (c) (REG-B as well) is not implemented in the re-derivation')
    sets = rm.layer_sets(rows, cond, 'gt'); want = sets['merged'] if sy8 == 'a' else sets['conf']
    res = {}
    for r in want:
        if r['uid'] not in ev:
            continue
        t0 = time.time(); e = evaluate_unit(r, by_uid, O, keep_native=True)
        res[r['uid']] = reg_a(e['_L']); log(f"registration {r['uid']} {time.time() - t0:.1f} s")
        for k in ('dx', 'dz', 'rmse0', 'rmse', 'C_GT36', 'boundary'):
            stats[f"unit/{r['uid']}/REGA_{k}"] = res[r['uid']][k]
    for layer in layers:
        members = [r for r in (sets[layer] if layer in sets else []) if r['uid'] in res]
        if sy8 == 'a' and layer == 'conf':
            # the decision uses every full of the condition
            members = [r for r in sets['merged'] if r['uid'] in res]
        vals = [res[r['uid']]['C_GT36'] for r in members]
        key = f'fine/{layer}/c{cond:02d}/reg'
        stats[key + '/n'] = len(vals)
        stats[key + '/C_GT36_REGA_median'] = float(np.median(vals)) if vals else None     # ordinary median
        # the two middle order statistics (equal for odd n)
        s = sorted(vals)
        stats[key + '/C_GT36_REGA_median_lo'] = float(s[(len(s) - 1) // 2]) if s else None
        stats[key + '/C_GT36_REGA_median_hi'] = float(s[len(s) // 2]) if s else None
        rel = [(res[r['uid']]['rmse0'] - res[r['uid']]['rmse']) / res[r['uid']]['rmse0'] for r in members]
        stats[key + '/rmse_relative_change_median'] = float(np.median(rel)) if rel else None


def unit_stats(stats, ev):
    for uid, e in ev.items():
        key = f'unit/{uid}'
        for k in ('coverage', 'frc_eligible', 'rmse_circ_rad', 'mae_circ_rad', 'RING_16', 'RING_36', 'RING_36_halfbit', 'RING_16_halfbit',
                  'BAND_C', 'BAND_F', 'bandF_mean_thr', 'bandF_n_above', 'wrap_pair', 'wrap_full', 'wrap_any', 'alt_ring', 'P_ratio_36_16'):
            if k in e:
                stats[f'{key}/{k}'] = e[k]
        for c in ('raw', 'ma3'):
            if c in e:
                stats[f'{key}/{c}_nm'] = e[c]['nm']; stats[f'{key}/{c}_status'] = e[c]['status']
                stats[f'{key}/{c}_class'] = e[c]['cls']; stats[f'{key}/{c}_bound_nm'] = e[c]['bound_nm']
        if 'cgt' in e:
            # A full whose own phase error reaches pi has every C_GT blank (16, 36, substitute ring, BAND_F);
            # the keys are still written, empty.
            blank = bool(e.get('wrap_full'))
            for m in (16, 36) + ((e['alt_ring'],) if e.get('alt_ring') else ()):
                stats[f'{key}/C_GT_{m}'] = None if blank else float(e['cgt'][m])
            stats[f'{key}/C_GT_BAND_F'] = None if blank else float(np.mean([e['cgt'][m] for m in BAND_F if e['cgt_valid'][m]]))
        if e.get('C_res_prime'):
            for m in (16, 36) + ((e['alt_ring'],) if e.get('alt_ring') else ()):
                stats[f'{key}/C_res_prime_{m}'] = e['C_res_prime'][m]
            stats[f'{key}/C_res_prime_BAND_F'] = float(np.mean([e['C_res_prime'][m] for m in BAND_F]))


# Driver
# Analysis choices fixed before the new realizations were read.  Letters as in the analysis plan; the named keys
# repeat them under the names this code uses.  Besides the NW choices above:
#   RD-01 a  loader by lineage (width series: own procedure; triplet arms, phantoms, P5: triplets); the full of a
#            pseedB half pair is the first-analysis pseedB full of the same forward data
#   RD-05 a  Z uses merged data for both count levels when one level has no confirmatory full
#   RD-21 a  U replicates of the mean-curve bootstrap are left out and counted; above a quarter, no interval
#   RD-23 a  pilot pseedB placed after the pseedB series in the fixed order
#   RD-24 a  a pair below 90 % illumination coverage counts as U
#   RD-30 a  U imputed per group: favourable case high-count U shortest and low-count U longest, and the reverse
#   RD-33 b  truth of P4 rounds 4 and 5: the round-1 truth file with the same checksum
#   SY-6 a   for the reverse claim the two imputations swap ends; it holds only if both give p <= 0.05
#   SY-7 a   bootstrap interval ends by sy7_ends
#   SY-8 a   registration median over every full of the condition
#   SY-10 a  undefined rho replicates are left out and counted; above a quarter, no interval
READINGS = {'NW-02': 'a', 'NW-03': 'a', 'NW-06': 'a', 'NW-07': 'a', 'NW-08': 'a', 'NW-12': 'a', 'RD-01': 'a', 'RD-05': 'a',
            'RD-21': 'a', 'RD-23': 'a', 'RD-24': 'a', 'RD-30': 'a', 'RD-33': 'b', 'SY-10': 'a', 'SY-6': 'a', 'SY-7': 'a',
            'SY-8': 'a', 'alt_c01': 'a14', 'boot_count': 'without_U', 'ring_ineligible': 'exclude', 'u_rank': 'class',
            'u_removal': 'before_draw', 'wrap_scope': 'any_role'}


def run(rows, rd, mode, out_dir, layers=('merged', 'expl', 'conf'), registration=True, boot=True, log=print,
        conditions=None, meta=None):
    """Evaluate every accepted member, compute all statistics and write rederive_stats.json.

    ``rd``: the analysis choices (READINGS).  Returns (stats, per-unit evaluations)."""
    alt_rule, wrap_scope = rd.get('alt_c01'), rd.get('wrap_scope')
    if alt_rule not in ALT_RULES or wrap_scope not in WRAP_SCOPES:
        raise RederiveError('readings NW-12 (alt_c01) and NW-07 (wrap_scope) are not given; they come from reading_values')
    O = Originals(); Originals.shared = O
    by_uid = {r['uid']: r for r in rows}; ev = {}; skipped = []
    want = [r for r in rows if r.get('accepted') is True and r.get('loader')
            and (r.get('in_stats_frc') or r.get('in_stats_gt') or (r.get('status_role') == 'mac_layer' and r.get('queue_class') == 'stat'))]
    t0 = time.time()
    for r in want:
        if r.get('data_class_gt') == 'none' and not (r.get('path_even') and r.get('path_odd')):
            continue
        ev[r['uid']] = evaluate_unit(r, by_uid, O, wrap_scope=wrap_scope)
    log(f'units evaluated {len(ev)}, not opened in mode {mode} {len(skipped)}, {time.time() - t0:.0f} s')
    stats = {}
    unit_stats(stats, ev)
    conds = conditions or sorted({r['condition_no'] for r in rows if r.get('condition_no')})
    for c in conds:
        condition_stats(stats, rows, ev, c, layers, rd, do_boot=boot)
    slayers = [x for x in layers if x != 'mac']
    count_effect(stats, rows, ev, slayers, rd)
    for c in (1, 19):
        if c in conds:
            fine_band(stats, rows, ev, c, slayers, rd['RD-24'], alt_rule)
    rank_correlation(stats, rows, ev, slayers, rd)
    if registration:
        for c in (1, 19):
            if c in conds:
                registration_median(stats, rows, by_uid, ev, O, c, slayers, rd['SY-8'], log)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    doc = dict(schema=1, mode=mode, common_path=COMMON_PATH, original_files=O.files, readings=rd, u_rank=rd.get('u_rank'), alt_rule_c01=alt_rule, wrap_scope=wrap_scope,
               evaluated=sorted(ev),
               not_opened=sorted(skipped), layers=list(layers), registration=bool(registration), keys=STAT_KEYS,
               meta=meta or {}, stats=stats)
    tmp = out_dir / 'rederive_stats.json.tmp'
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False, sort_keys=True, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    os.replace(tmp, out_dir / 'rederive_stats.json')
    h = hashlib.sha256((out_dir / 'rederive_stats.json').read_bytes()).hexdigest()
    log(f'rederive_stats.json: {len(stats)} values, sha256 {h}')
    return stats, ev


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Decision statistics of the revision evaluation from the reconstructions')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--c04', default=rm.C04_DEFAULT); ap.add_argument('--c03', default=rm.C03_DEFAULT)
    ap.add_argument('--server-manifest', help='run list of the reconstruction server (default: newest returned list)')
    ap.add_argument('--no-registration', action='store_true'); ap.add_argument('--no-bootstrap', action='store_true')
    a = ap.parse_args(argv)
    rd = dict(READINGS)
    res = rm.build(a.c04, a.c03, a.server_manifest, None, None, None, None, rd['RD-01'], rd['RD-23'], rd['RD-33'])
    rows = res['rows']
    rm.write_outputs(res, a.out)
    run(rows, rd, 'stat', a.out, registration=not a.no_registration, boot=not a.no_bootstrap,
        meta=dict(inputs=res['inputs'], problems=res['problems']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
