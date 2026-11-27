"""Evaluation procedures of the October analysis, rewritten as callable functions.

In the October scripts these steps sit inside main() or at module level; here they are
functions built on the copied primitives (_v_*.py), so that the revision scripts apply exactly
the same chain to new reconstructions.  Each docstring names the October script it follows
(evaluate_final.py, evaluate_fullonly_and_checks.py, evaluate_controls.py, evaluate_native_gt.py,
verify_s2_spectral_fidelity.py, evaluate_averages.py, evaluate_revision.py, evaluate_revision5.py).
"""
from pathlib import Path
import hashlib

import h5py
import numpy as np

from . import _v_evaluate_final as e
from . import _v_evaluate_averages as avg
from . import _v_evaluate_revision5 as r5
from . import _v_evaluate_revision as rev
from ._v_evaluate_archive import objload
from ._v_evaluate_fullonly import read_object
from ._v_frc_core import calculate_frc, cutoff_from_curve, halfbit, _geometry
from ._v_study_io import load_triplet, phase_input, fixed_rois, crop, native_slice
from ._v_gt_support import load_truth
from .paths import remap

# Fixed geometry and ring indices
GRID146 = (np.arange(146) - 72.5) * .116          # um, common 146 x 146 grid of evaluate_final.py
PIXEL_NM = 116.0
NBINS = 65
RING_16 = 16                                       # 923.2 nm ring (896.0-952.0 nm)
RING_36 = 36                                       # 417.3 nm ring (411.7-423.1 nm)
BAND_C = tuple(range(12, 21))                      # coarse band, ring index 12-20
BAND_F = tuple(range(30, 46))                      # fine band, ring index 30-45
STATUS_PUBLIC = {'valid_cutoff': 'numerical_crossing', 'bound': 'endpoint_bound',
                 'no_sustained_crossing': 'unresolved_crossing'}
# Rank class of curves without a numerical crossing: S = shorter than any numerical crossing,
# L = longer than any, U = undetermined (analysis plan).
RANK_CLASS = {'valid_cutoff': 'numeric', 'bound': 'S', 'all_below': 'L', 'no_sustained_signal': 'L',
              'no_sustained_crossing': 'U', 'insufficient_support': 'U'}


def ring_table(n=146, pixel_nm=PIXEL_NM, nbins=NBINS, nyquist_fraction=.99, min_ring_pixels=32, ignore_first_bins=2):
    """Ring geometry of ``calculate_frc`` (frc_core._geometry) as one row per ring."""
    g = _geometry(int(n), float(pixel_nm), int(nbins), float(nyquist_fraction))
    edges, freq, cnt = g['edges'], g['freq'], g['count']
    thr = halfbit(cnt)
    rows = []
    for j in range(nbins):
        rows.append(dict(bin_index=j, f_low_cycles_per_um=float(edges[j]), f_high_cycles_per_um=float(edges[j + 1]),
                         f_center_cycles_per_um=float(freq[j]), period_center_nm=float(1000 / freq[j]),
                         period_long_nm=float(1000 / edges[j]) if edges[j] > 0 else float('inf'),
                         period_short_nm=float(1000 / edges[j + 1]), ring_count=int(cnt[j]),
                         halfbit_nominal=float(thr[j]) if cnt[j] > 0 else float('nan'),
                         geometrically_valid=bool(cnt[j] >= min_ring_pixels and j >= ignore_first_bins)))
    return rows


def fixed_ring_values(f):
    """Fixed-ring values RING-16, RING-36 and band means BAND-C, BAND-F of a ``calculate_frc`` result.

    Raw signed FRC without smoothing.  A band value is the mean over the valid rings of its
    index range; the number of contributing rings is returned with it.
    """
    s = np.asarray(f['signed'], float); v = np.asarray(f['valid'], bool); t = np.asarray(f['halfbit_nominal'], float)
    out = dict(RING_16=float(s[RING_16]), RING_16_valid=bool(v[RING_16]), RING_16_halfbit=float(t[RING_16]),
               RING_36=float(s[RING_36]), RING_36_valid=bool(v[RING_36]), RING_36_halfbit=float(t[RING_36]))
    for name, idx in (('BAND_C', BAND_C), ('BAND_F', BAND_F)):
        idx = np.array(idx); ok = v[idx]
        out[name] = float(s[idx][ok].mean()) if ok.any() else None
        out[name + '_n_rings'] = int(ok.sum())
    return out


def ring_index_for_period(f, period_nm):
    """Index of the ring containing a period (nm), as for the 930 nm ring in evaluate_final.py."""
    return int(np.searchsorted(f['ring_edges_cycles_per_um'], 1000 / float(period_nm)) - 1)


# Run specification for reconstructions outside the first-analysis run inventory
def run_spec(recon_root, forward_root, roles=('full', 'even', 'odd'), run_id=None):
    """Minimal ``run`` dict accepted by ``load_triplet`` for one realization of the new campaign.

    Expects recon_root/<role>/reconstruction.h5 and forward_root/{truth_object_maps.h5, used_config.yaml};
    the final HDF5 state is read.  A realization with its own rng_seed takes its GT from its own
    forward folder.
    """
    recon_root = Path(recon_root); forward_root = Path(forward_root)
    run = dict(run_id=run_id or str(recon_root), truth_path=str(forward_root / 'truth_object_maps.h5'),
               forward_config=str(forward_root / 'used_config.yaml'), common_iteration=None)
    for role in roles:
        p = recon_root / role / 'reconstruction.h5'
        run[role] = dict(path=str(p), read_path=str(p), read_kind='h5_final')
    with h5py.File(run[roles[0]]['path'], 'r') as h:
        if 'n_iterations' in h.attrs:
            run['common_iteration'] = int(h.attrs['n_iterations'])
    return run


def engine_of(reconstruction_h5):
    """Engine label of a reconstruction file, read from its HDF5 attributes."""
    with h5py.File(reconstruction_h5, 'r') as h:
        cv = h.attrs.get('cupy_version', ''); gn = h.attrs.get('gpu_name', '')
    cv = cv.decode() if isinstance(cv, bytes) else str(cv); gn = gn.decode() if isinstance(gn, bytes) else str(gn)
    return dict(engine='MAC-shim' if cv.startswith('numpy-shim') else 'A100-cupy', cupy_version=cv, gpu_name=gn)


# Star / phantom evaluation on the 146 x 146, 116 nm grid
def resampler(x_um, z_um, grid_x=GRID146, grid_z=None, non_blas=False):
    """Kaiser(8.6)-windowed sinc resampling operator a -> wz @ a @ wx.T (evaluate_final.weights).

    ``non_blas=True`` uses the explicit einsum of verify_s2_spectral_fidelity.py, which agrees
    up to floating-point summation order.
    """
    wx = e.weights(x_um, grid_x); wz = e.weights(z_um, grid_x if grid_z is None else grid_z)
    if non_blas:
        return lambda a: np.einsum('ij,kj->ik', np.einsum('ij,jk->ik', wz, a, optimize=False), wx, optimize=False)
    return lambda a: wz @ a @ wx.T


def evaluate_triplet_116(run, shift=None, non_blas=False):
    """Full/even/odd evaluation of one realization on the common 146 x 146, 116 nm grid.

    Same steps as main() of evaluate_final.py: GT on the native common field, unit phasors
    resampled to 116 nm, phase by phasefield(), mask = normalised illumination >= 0.25, GT metrics
    of the full reconstruction, half-data FRC of even/odd with raw, 3-, 5- and 7-bin crossings.
    FRC columns are left empty when the illumination coverage is below 90 %.
    ``shift`` (Fourier registration) is not part of this chain and must be None.
    """
    if shift is not None:
        raise NotImplementedError('registration (prereg 4.6) is not part of the common chain')
    d = load_triplet(run); x = d['x_m'] * 1e6; z = d['z_m'] * 1e6
    truth = load_truth(run['truth_path'], d['x_m'], d['z_m'], run['forward_config'])
    if not truth['valid'].all():
        raise ValueError('Saved truth fails to cover original common field; no extrapolation allowed')
    native_unit = {role: obj / np.maximum(abs(obj), 1e-30) for role, obj in d['objects'].items()}
    resamp = resampler(x, z, non_blas=non_blas)
    units = {role: resamp(u) for role, u in native_unit.items()}
    tu = resamp(np.exp(1j * truth['phase'])); gp, gmeta = e.phasefield(tu)
    illumination = resamp(d['illumination']); mask = illumination >= .25
    occ = np.clip(resamp(truth['occupancy']), 0, 1)
    phase = {}; pmeta = {}
    for role, u in units.items():
        phase[role], pmeta[role] = e.phasefield(u)
    fidelity, error = e.gt_metrics(units['full'], tu, mask)
    f = calculate_frc(phase['even'], phase['odd'], 116.0); cuts, farrays = e.all_crossings(f)
    eligible = float(mask.mean()) >= .90
    row = dict(run_id=run.get('run_id'), roi_id='matched116_C146', pixel_nm=116.0, native_pixel_nm=d['pixel_nm'],
               roi_side_um=16.936, illumination25_coverage=float(mask.mean()), frc_eligible=eligible, **fidelity)
    display = {role: e.aligned_display(phase[role], gp, mask) for role in phase}
    row['phase_pearson_r'] = float(np.corrcoef(display['full'][mask], gp[mask])[0, 1])
    row['gt_phase_std_rad'] = float(gp[mask].std())
    row['recon_phase_std_rad'] = float(phase['full'][mask].std())
    for key, c in cuts.items():
        row['frc_' + key + '_nm'] = c['full_period_nm'] if eligible else None
        row['frc_' + key + '_status'] = c['public_status'] if eligible else 'no_valid_crossing'
        row['frc_' + key + '_legacy_status'] = c['status']
        row['frc_' + key + '_bound_nm'] = c['bound_full_period_nm'] if eligible else None
        row['frc_' + key + '_reentry'] = c['sustained_reentry_after_cutoff']
    gf = calculate_frc(phase['full'], gp, 116.0)
    j930 = ring_index_for_period(f, 930)
    row['half_frc_930'] = float(f['signed'][j930]); row['gt_spectral_correlation_930'] = float(gf['signed'][j930])
    arrays = dict(gt_phase=gp, full_phase=display['full'], half1_phase=display['even'], half2_phase=display['odd'],
                  error=error, mask=mask, illumination=illumination, occupancy=occ, x_um=GRID146, z_um=GRID146,
                  pixel_nm=np.array(116.0), frc_frequency=f['freq_cycles_per_um'], threshold=f['halfbit_nominal'],
                  gt_spectral_correlation=gf['signed'], **farrays)
    return dict(row=row, arrays=arrays, f=f, gf=gf, cuts=cuts, d=d, truth=truth, units=units, truth_unit=tu,
                phase_unaligned=phase, phase_meta=pmeta, gt_meta=gmeta)


def evaluate_fullonly_116(spec, x_m, z_m, truth_path, forward_config):
    """GT metrics of a full-only reconstruction (pseedB) on the 146-pixel grid.

    As in evaluate_fullonly_and_checks.py: ``x_m, z_m`` are the native common-field axes of the
    paired A triplet, and the GT comes from the forward folder of that triplet.
    """
    truth = load_truth(truth_path, x_m, z_m, forward_config)
    obj, ill = read_object(spec, x_m, z_m)
    sample = resampler(x_m * 1e6, z_m * 1e6)
    u = sample(obj / np.maximum(abs(obj), 1e-30)); tu = sample(np.exp(1j * truth['phase'])); mi = sample(ill); mask = mi >= .25
    g, error = e.gt_metrics(u, tu, mask); ph, pmeta = e.phasefield(u); gp, _ = e.phasefield(tu)
    display = e.aligned_display(ph, gp, mask)
    row = dict(pixel_nm=116., roi_side_um=16.936, **g, phase_pearson_r=float(np.corrcoef(display[mask], gp[mask])[0, 1]))
    arrays = dict(gt_phase=gp, full_phase=display, error=error, mask=mask, illumination=mi, x_um=GRID146, z_um=GRID146,
                  pixel_nm=np.array(116.))
    return dict(row=row, arrays=arrays, unit=u, truth_unit=tu)


# Angular-spread / photon-count controls (evaluate_controls.py)
def load_control_116(m, with_halves=True, truth_cache=None):
    """Arrays and GT metrics of one control, following evaluate_controls.load_one().

    Unlike the star procedure, each role is read with ``objload`` (its own illumination crop,
    not the triplet intersection) and resampled with weights from its own axes; the GT is cached
    per (gt_path, axes), and ``recon_phase_std_rad`` is taken from the GT-aligned display.
    ``m`` is an entry of recommended_controls.json.
    """
    m = remap(m); truth_cache = {} if truth_cache is None else truth_cache
    units = {}; phas = {}; info = {}; illum = None; truthunit = None
    for role in ('full', 'half1', 'half2'):
        path = m.get(role + '_path')
        if not path or (role != 'full' and not with_halves):
            continue
        x, z, obj, il, attrs = objload(Path(path)); wx = e.weights(x, GRID146); wz = e.weights(z, GRID146)
        u = obj / np.maximum(abs(obj), 1e-30); uu = wz @ u @ wx.T; units[role] = uu
        phas[role], info[role] = e.phasefield(uu)
        if role == 'full':
            illum = wz @ il @ wx.T
            key = (m['gt_path'], hashlib.sha256(x.tobytes() + z.tobytes()).hexdigest())
            if key not in truth_cache:
                truth = load_truth(m['gt_path'], x * 1e-6, z * 1e-6, m['forward_config_path'])
                needed = np.outer(np.any(abs(wz) > 0, axis=0), np.any(abs(wx) > 0, axis=0))
                if not truth['valid'][needed].all():
                    raise ValueError('stored GT lacks antialias support')
                truth_cache[key] = wz @ np.exp(1j * np.nan_to_num(truth['phase'], nan=0)) @ wx.T
            truthunit = truth_cache[key]
    mask = illum >= .25
    gp, _ = e.phasefield(truthunit); gtm, error = e.gt_metrics(units['full'], truthunit, mask)
    display = {r: e.aligned_display(p, gp, mask) for r, p in phas.items()}
    gtm['phase_pearson_r'] = float(np.corrcoef(display['full'][mask], gp[mask])[0, 1])
    gtm['gt_phase_std_rad'] = float(gp[mask].std()); gtm['recon_phase_std_rad'] = float(display['full'][mask].std())
    arr = dict(full_phase=display['full'], gt_phase=gp, error=error, mask=mask, x_um=GRID146, z_um=GRID146, pixel_nm=116.,
               illumination=illum)
    if 'half1' in display:
        arr.update(half1_phase=display['half1'], half2_phase=display['half2'])
    return arr, gtm, phas, units, truthunit


def evaluate_control(m, truth_cache=None, windows=(1, 3)):
    """Evaluation of one control as in evaluate_controls.evaluate().

    ``windows`` defaults to raw and 3-bin as in October; (1, 3, 5, 7) adds the wider estimators.
    """
    with_halves = bool(m.get('half1_path')) and bool(m.get('half2_path'))
    a, g, phas, units, tu = load_control_116(m, with_halves, truth_cache)
    row = dict(control_id=m.get('control_id'), variant=m.get('variant'), run_id=m.get('run_id'),
               angular_fwhm_urad=m.get('angular_fwhm_urad'), expected_photon_count=m.get('expected_open_count'),
               count_seed=m.get('count_seed'), sampling='matched116_C146', pixel_nm=116., roi_side_um=16.936,
               frc_eligible=float(a['mask'].mean()) >= .90, illumination25_coverage=float(a['mask'].mean()), **g)
    f = None; cuts = {}
    if 'half1' in phas:
        f = calculate_frc(phas['half1'], phas['half2'], 116.)
        for width in windows:
            key = 'raw' if width == 1 else f'ma{width}'
            yy, v = e.smooth(f['signed'], f['valid'], width)
            c = cutoff_from_curve(f['freq_cycles_per_um'], yy, f['halfbit_nominal'], v)
            row['frc_' + key + '_nm'] = c['full_period_nm'] if row['frc_eligible'] else None
            row['frc_' + key + '_status'] = e.public_status(c['status']) if row['frc_eligible'] else 'no_valid_crossing'
            row['frc_' + key + '_legacy_status'] = c['status']
            row['frc_' + key + '_bound_nm'] = c['bound_full_period_nm'] if row['frc_eligible'] else None
            row['frc_' + key + '_reentry'] = c['sustained_reentry_after_cutoff']
            cuts[key] = dict(c, curve=yy, valid=v)
    else:
        for key in ('raw', 'ma3'):
            row.update({f'frc_{key}_nm': None, f'frc_{key}_status': 'not_evaluable_from_existing_results',
                        f'frc_{key}_bound_nm': None})
    return dict(row=row, arrays=a, f=f, cuts=cuts, phase_unaligned=phas, units=units, truth_unit=tu)


# Native-grid C297 GT metrics (evaluate_native_gt.py)
def native_c297_individual(full_path, gt_path, forward_config, n=297):
    """GT metrics of one reconstruction on 297 native pixels, as in evaluate_native_gt.py.

    The square is centred on the specimen-grid pixel nearest (0, 0); mask = relative illumination
    >= 0.25 and valid GT (coverage >= 90 %).  The phase is unwrapped and self-centred
    (unwrap_self), the GT phase comes from phasefield(exp(i*phase)).
    """
    half = (n - 1) // 2
    with h5py.File(full_path, 'r') as h:
        xx = h['object_x_m'][:]; zz = h['object_z_m'][:]; cx = int(np.argmin(abs(xx))); cz = int(np.argmin(abs(zz)))
        sx = slice(cx - half, cx + half + 1); sz = slice(cz - half, cz + half + 1)
        x = xx[sx]; z = zz[sz]; assert len(x) == len(z) == n
        obj = h['object_real'][sz, sx].astype(float) + 1j * h['object_imag'][sz, sx].astype(float)
        il = h['illumination_map'][:]; illum = il[sz, sx].astype(float) / float(il.max())
    truth = load_truth(gt_path, x, z, forward_config); assert truth['valid'].all()
    mask = (illum >= .25) & truth['valid']; assert mask.mean() >= .9
    p0 = phase_input(obj, mask)[0]; p, um = avg.unwrap_self(p0, mask); assert um['exp_i_unwrap_equivalence_max'] < 1e-12
    gp = e.phasefield(np.exp(1j * truth['phase']))[0]
    a = dict(full_phase=p, gt_phase=gp, mask=mask, illumination=illum, x_um=x * 1e6, z_um=z * 1e6,
             pixel_nm=np.array(float(np.median(np.diff(x))) * 1e9))
    return native_c297_metrics(a), a, truth


def native_c297_metrics(a):
    g, error, display = avg.phase_metrics(a['full_phase'], a['gt_phase'], a['mask'])
    n = a['full_phase'].shape[0]
    row = dict(pixel_nm=float(a['pixel_nm']), actual_n=n, roi_side_um=n * float(a['pixel_nm']) / 1000,
               illumination25_coverage=float(a['mask'].mean()), sampling=f'native_C{n}', **g)
    row['_error'] = error; row['_display'] = display
    return row


def native_c297_mean(items):
    """Mean image of independently unwrapped, self-centred native phases (evaluate_native_gt.py)."""
    a0 = items[0]; mask = np.logical_and.reduce([i['mask'] for i in items])
    for i in items[1:]:
        for key in ('x_um', 'z_um', 'gt_phase'):
            assert float(np.max(abs(np.asarray(a0[key]) - np.asarray(i[key])))) < 1e-9
    a = {k: a0[k] for k in ('gt_phase', 'x_um', 'z_um', 'pixel_nm')}
    a.update(mask=mask, illumination=np.mean([i['illumination'] for i in items], axis=0),
             full_phase=np.mean([i['full_phase'] for i in items], axis=0))
    return native_c297_metrics(a), a


# Ring-wise fidelity: C_GT, C_res, four-term decomposition, C_res', P_GT (Sec. 2.5)
def spectral_fidelity(phase_even, phase_odd, phase_full, gt, pixel_nm=PIXEL_NM):
    """Ring-wise correlations of GT-aligned phases, extending verify_s2_spectral_fidelity.py.

    Inputs must already be aligned to the GT by one constant (aligned_display); an error map
    reaching |pi| raises.  Returned arrays have one entry per ring (65):
      half_FRC_raw, half_FRC_ma3, valid_ma3, valid_raw, halfbit, frequency,
      C_GT    = calculate_frc(full, gt)['signed']
      C_res   = calculate_frc(even - gt, odd - gt)['signed']
      terms   = [|G|^2, G E2*, E1 G*, E1 E2*] ring sums / sqrt(sum|A|^2 sum|B|^2); they add up to the FRC
      C_res_prime = residual correlation after projecting out the GT on each ring (new in the revision)
      P_GT    = ring sum of |G|^2 (Hann-windowed, mean-removed GT)
    The projection uses the Hermitian ring inner product <X,Y>_m = sum_ring X conj(Y), so that
    A' = A - (<A,G>/<G,G>) G is orthogonal to G on every ring.
    """
    pe = np.asarray(phase_even, float); po = np.asarray(phase_odd, float); pf = np.asarray(phase_full, float)
    gt = np.asarray(gt, float)
    errs = dict(full=pf - gt, even=pe - gt, odd=po - gt)
    if not all(np.max(abs(v)) < np.pi for v in errs.values()):
        raise ValueError('Unwrapped residual not equal circular residual.')
    f = calculate_frc(pe, po, pixel_nm); gf = calculate_frc(pf, gt, pixel_nm); ef = calculate_frc(errs['even'], errs['odd'], pixel_nm)
    y, valid = e.smooth(f['signed'], f['valid'], 3)
    n = pe.shape[0]; nb = len(f['signed'])
    geom = _geometry(n, float(pixel_nm), nb, .99); w = np.outer(np.hanning(n), np.hanning(n)); ri = geom['ri']

    def fft(a):
        return np.fft.fft2((a - a.mean()) * w).ravel()[geom['keep']]

    def rings(a):
        return np.bincount(ri, weights=a.real, minlength=nb)

    def cring(a):
        return np.bincount(ri, weights=a.real, minlength=nb) + 1j * np.bincount(ri, weights=a.imag, minlength=nb)

    A = fft(pe); B = fft(po); G = fft(gt); E1 = A - G; E2 = B - G
    with np.errstate(invalid='ignore', divide='ignore'):
        D = np.sqrt(rings(abs(A) ** 2) * rings(abs(B) ** 2))
        terms = [rings(abs(G) ** 2) / D, rings(G * np.conj(E2)) / D, rings(E1 * np.conj(G)) / D, rings(E1 * np.conj(E2)) / D]
        closure = float(np.nanmax(abs(sum(terms) - f['signed'])))
        assert closure < 1e-12, closure
        GG = rings(abs(G) ** 2)
        ca = cring(A * np.conj(G)) / GG; cb = cring(B * np.conj(G)) / GG
        ca_s = np.where(np.isfinite(ca), ca, 0); cb_s = np.where(np.isfinite(cb), cb, 0)
        Ap = A - ca_s[ri] * G; Bp = B - cb_s[ri] * G
        cres_p = rings(Ap * np.conj(Bp)) / np.sqrt(rings(abs(Ap) ** 2) * rings(abs(Bp) ** 2))
        cres_p = np.where(GG > 0, cres_p, np.nan)
        orth = float(np.nanmax(abs(cring(Ap * np.conj(G))) / np.maximum(np.sqrt(rings(abs(Ap) ** 2) * GG), 1e-300)))
    return dict(frequency=f['freq_cycles_per_um'], halfbit=f['halfbit_nominal'], ring_count=f['ring_count'],
                half_FRC_raw=f['signed'], half_FRC_ma3=y, valid_ma3=valid, valid_raw=f['valid'],
                C_GT=gf['signed'], C_GT_valid=gf['valid'], C_res=ef['signed'], terms=terms,
                C_res_prime=cres_p, P_GT=GG, closure_max=closure, projection_orthogonality_max=orth,
                max_abs_error_rad=max(float(np.max(abs(v))) for v in errs.values()), f=f, gf=gf, ef=ef)


# Averaging: mean curve (FRC-C) and mean images
def curve_record(f, source=''):
    """Pack a ``calculate_frc`` result into the record expected by ``aggregate`` (raw and single 3-bin)."""
    raw = np.asarray(f['signed'], float)
    raw_c, rv = e.smooth(raw, f['valid'], 1); ma, mv = e.smooth(raw, f['valid'], 3)
    return dict(raw=raw_c, ma3=ma, f=np.asarray(f['freq_cycles_per_um'], float), t=np.asarray(f['halfbit_nominal'], float),
                raw_valid=rv, ma3_valid=mv, source=source)


def mean_curve_crossing(records, seeds=None, ids=None):
    """FRC-C: crossing of the pointwise mean of per-pair curves, raw and 3-bin.

    Wraps evaluate_revision5.aggregate(): the mean is taken on the rings valid in every curve and
    crossed with the unchanged half-bit threshold.  The module-level lists filled by aggregate()
    are cleared afterwards.  Returns the summary of aggregate() plus the mean and sample-SD curves.
    """
    seeds = list(range(1, len(records) + 1)) if seeds is None else list(seeds)
    ids = dict(ids or {})
    try:
        summary = r5.aggregate(ids, seeds, records)
        mean_rows = [m for m in r5.MEAN]
    finally:
        for acc in (r5.ROWS, r5.IND, r5.MEAN, r5.DETAIL, r5.GROUPS, r5.PROVENANCE, r5.CHECKS):
            acc.clear()
    out = dict(summary)
    nan = float('nan')
    out['mean_raw'] = np.array([nan if m['mean_raw'] is None else m['mean_raw'] for m in mean_rows])
    out['mean_ma3'] = np.array([nan if m['mean_ma3'] is None else m['mean_ma3'] for m in mean_rows])
    out['sample_sd_ma3'] = np.array([nan if m['sample_sd'] is None else m['sample_sd'] for m in mean_rows])
    return out


def mean_image_group(members, with_frc=None):
    """Mean image of a group and its GT metrics, as in evaluate_averages.py.

    ``members``: list of dicts with gt_phase, full_phase, mask, x_um, z_um, pixel_nm, illumination and,
    for FRC, half1_phase and half2_phase (GT-aligned displays, as stored in the *.npz arrays).
    Each phase is re-unwrapped and self-centred with ``unwrap_self`` on its own mask, images are
    averaged pixelwise, the group mask is the intersection, and ``phase_metrics`` is evaluated
    on the mean.  With halves: FRC between the mean half1 and mean half2 images (FRC-D).
    Returns dict(row, individual, arrays).
    """
    if with_frc is None:
        with_frc = all('half1_phase' in m and 'half2_phase' in m for m in members)
    roles = ['full_phase'] + (['half1_phase', 'half2_phase'] if with_frc else [])
    fields = []
    for m in members:
        mk = np.asarray(m['mask'], bool)
        fields.append({role: avg.unwrap_self(m[role], mk)[0] for role in roles})
    first = members[0]; gt = first['gt_phase']; pixel = float(first['pixel_nm'])
    mask = np.logical_and.reduce([np.asarray(m['mask'], bool) for m in members]); assert mask.any()
    for m in members[1:]:
        assert np.array_equal(first['x_um'], m['x_um']) and np.array_equal(first['z_um'], m['z_um'])
        assert np.allclose(gt, m['gt_phase'], atol=1e-10, rtol=0), 'Different GT fields cannot form one ensemble'
    mean = {role: np.mean(np.stack([v[role] for v in fields]), axis=0) for role in roles}
    g, error, display = avg.phase_metrics(mean['full_phase'], gt, mask)
    row = dict(n_included=len(members), pixel_nm=pixel, gt_mask_fraction=float(mask.mean()), **g)
    individual = []
    for v in fields:
        gi, _, _ = avg.phase_metrics(v['full_phase'], gt, mask); ii = dict(gi)
        if with_frc:
            fi, ci, _ = avg.frc_from_halves(v['half1_phase'], v['half2_phase'], pixel)
            for key, c in ci.items():
                ii.update({f'frc_{key}_nm': c['full_period_nm'], f'frc_{key}_status': c['public_status'],
                           f'frc_{key}_bound_nm': c['bound_full_period_nm'], f'frc_{key}_reentry': c['sustained_reentry_after_cutoff']})
        individual.append(ii)
    arrays = dict(gt_phase=gt, full_phase=display, full_phase_unaligned=mean['full_phase'], error=error, mask=mask)
    if with_frc:
        f, c, fa = avg.frc_from_halves(mean['half1_phase'], mean['half2_phase'], pixel)
        for key, cc in c.items():
            row.update({f'frc_{key}_nm': cc['full_period_nm'], f'frc_{key}_status': cc['public_status'],
                        f'frc_{key}_bound_nm': cc['bound_full_period_nm'], f'frc_{key}_reentry': cc['sustained_reentry_after_cutoff']})
        arrays.update(half1_phase=mean['half1_phase'], half2_phase=mean['half2_phase'], **fa)
    return dict(row=row, individual=individual, arrays=arrays)


def b30_region_members(run, variant='A_triplet'):
    """116 nm, 103 x 103 regional arrays R0-R7 (displayed M0-M7) of the extended-scan star.

    Uses evaluate_revision.load_extended() and region_arrays() with the geometry of
    study_io.fixed_rois(); ``variant`` is 'A_triplet' or 'B_fullonly' (pseedB full).
    Returns {region_id: arrays}; used to regenerate the inputs of mean_metrics.csv.
    """
    old = load_triplet(run)
    rois = [r for r in fixed_rois(run, old) if r['roi_id'].startswith('R') and r['size_px'] == 210]
    if len(rois) != 8 or not all(r['inside_common_grid'] for r in rois):
        raise ValueError('Original R0-R7 native210 squares not available without clipping')
    extended = rev.load_extended(run, rois, variant)
    return {roi['roi_id'].split('_')[0]: rev.region_arrays(extended, roi, 'matched116_R103') for roi in rois}
