# Copied from evaluation_analysis/local_frc_study/20260923-064349/scripts/gt_support.py
"""Physical-GT support for the local-FRC study; never used to align FRC inputs.

All file access is read-only. No forward/reconstruction modules are imported.
Equations reproduce core/batey_lmj_ptycho_forward_benchmark_v6_sweep.py,
material_delta_beta() and transmission_from_thickness() (lines 1052 onward).
Au + saved nonuniform membrane thickness are included at the central energy.
This monochromatic GT is a physical reference, not a fitted broadband phase.

Public API
----------
load_truth(truthpath, x_m, z_m, config_path=None) -> dict of grid arrays and meta
fidelity(obj, truth, mask) -> JSON-safe scalar diagnostics on an arbitrary ROI
arc_metrics(phase, gt, x_m, z_m, center_xy_um=(0,0), n72=72, ...) -> list of rows

The fidelity function removes one constant phase only inside its own metrics.
It never modifies the object argument. No sign selection, conjugation, shift,
ramp, gain fit, or local deformation is applied. Arc tests are auxiliary GT
fidelity diagnostics; they are not FRC cutoffs or a universal resolution test.
"""
from pathlib import Path
import hashlib
import math

import h5py
import numpy as np
from scipy.ndimage import map_coordinates
import yaml

VERSION = 'physical-GT-support/1.0'
HC_EV_M = 1.239841984e-6


def _axis(axis, name):
    axis = np.asarray(axis, dtype=np.float64)
    if axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all():
        raise ValueError(f'{name} must be a finite 1D coordinate axis with >=2 entries')
    dif = np.diff(axis)
    if not (np.all(dif > 0) or np.all(dif < 0)):
        raise ValueError(f'{name} must be strictly monotonic')
    step = float(np.median(dif))
    if not np.allclose(dif, step, rtol=2e-4, atol=abs(step)*1e-6):
        raise ValueError(f'{name} must be uniformly sampled')
    return axis, step


def _material(cfg, energy):
    scale = float(cfg.get('ref_energy_eV', 9250.0)) / energy
    return (float(cfg['delta_ref'])*scale**float(cfg.get('delta_power', 2.0)),
            float(cfg['beta_ref'])*scale**float(cfg.get('beta_power', 2.5)))


def _json_value(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, bytes):
        return v.decode('utf-8', errors='replace')
    return v


def load_truth(truthpath, x_m, z_m, config_path=None):
    """Sample saved thickness maps bilinearly onto the requested native grid.

    Outside the SAVED truth-map extent, all physical arrays are NaN and valid
    is False. There is no silent nearest-edge extrapolation. Input coordinates
    and object arrays are not translated, fitted, detrended or sign-flipped.
    Shapes are (len(z_m), len(x_m)); physical phase is -k(delta_Au*t_Au +
    delta_mem*t_mem), amplitude is exp[-k(beta_Au*t_Au + beta_mem*t_mem)].
    """
    path = Path(truthpath)
    cp = Path(config_path) if config_path is not None else path.parent/'used_config.yaml'
    cfg = yaml.safe_load(cp.read_text())
    x, _ = _axis(x_m, 'target x_m'); z, _ = _axis(z_m, 'target z_m')
    with h5py.File(path, 'r') as h:
        tx, dx = _axis(h['x_m'][:], 'truth x_m')
        tz, dz = _axis(h['z_m'][:], 'truth z_m')
        attrs = {k: _json_value(v) for k, v in h.attrs.items()}
        energy = float(h.attrs['energy_center_eV'])
        # Forward saves Au material coefficients at the actual central energy.
        if 'au_delta_at_center' in h.attrs and 'au_beta_at_center' in h.attrs:
            da, ba = float(h.attrs['au_delta_at_center']), float(h.attrs['au_beta_at_center'])
            au_coeff_source = 'truth HDF5 central-energy attributes'
        else:
            da, ba = _material(cfg['sample']['gold'], energy)
            au_coeff_source = 'used_config.yaml gold material law'
        dm, bm = _material(cfg['sample']['membrane'], energy)
        ix = (x-tx[0])/dx; iz = (z-tz[0])/dz
        # Tiny float roundoff at the boundary is tolerated; real outside pixels
        # remain invalid rather than receiving clamped edge truth.
        tol = 1e-6
        vx = (ix >= -tol) & (ix <= len(tx)-1+tol)
        vz = (iz >= -tol) & (iz <= len(tz)-1+tol)
        valid = vz[:, None] & vx[None, :]
        zz, xx = np.meshgrid(np.clip(iz, 0, len(tz)-1), np.clip(ix, 0, len(tx)-1), indexing='ij')
        maps = []
        for name in ('gold_thickness_m', 'membrane_thickness_m', 'soft_mask'):
            ds = h[name]
            if ds.shape != (len(tz), len(tx)):
                raise ValueError(f'Unexpected {name} shape {ds.shape}')
            arr = map_coordinates(np.asarray(ds, dtype=np.float64), [zz, xx], order=1,
                                  mode='nearest', prefilter=False)
            arr[~valid] = np.nan
            maps.append(arr)
    gold, membrane, occ = maps
    k = 2*np.pi*energy/HC_EV_M
    phase = -k*(da*gold+dm*membrane)
    amp = np.exp(-k*(ba*gold+bm*membrane))
    meta = dict(version=VERSION, truth_path=str(path.resolve()), config_path=str(cp.resolve()),
                config_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
                energy_eV=energy, wavelength_m=HC_EV_M/energy,
                au_delta=da, au_beta=ba, membrane_delta=dm, membrane_beta=bm,
                au_coeff_source=au_coeff_source,
                membrane_coeff_source='used_config.yaml membrane material law including power defaults',
                interpolation='bilinear thickness and occupancy, physical equations afterward',
                outside_truth='NaN; valid=False; no edge extrapolation',
                truth_shape=[len(tz), len(tx)], target_shape=list(phase.shape),
                valid_fraction=float(valid.mean()), phase_units='rad',
                star_center_xy_um=attrs.get('star.center_um'),
                star_n_pairs=attrs.get('star.n_spokes'),
                has_siemens_star=attrs.get('star.has_siemens_star'),
                pattern=attrs.get('pattern', cfg.get('sample', {}).get('pattern')),
                note='central-energy physical GT including saved nonuniform membrane; not broadband-fitted effective phase')
    return dict(phase=phase, amp=amp, occupancy=occ, valid=valid, meta=meta)


def _corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a = a-a.mean(); b = b-b.mean()
    den = float(np.sqrt(np.sum(a*a)*np.sum(b*b)))
    return float(np.sum(a*b)/den) if den > 0 else None


def _pooled_phase_mean(v):
    """Circular center followed by locally unwrapped deviations, not 2D unwrap."""
    mean_unit = np.mean(np.exp(1j*v))
    center = float(np.angle(mean_unit))
    mean = center+float(np.mean(np.angle(np.exp(1j*(v-center)))))
    return mean, float(abs(mean_unit))


def fidelity(obj, truth, mask):
    """GT phase accuracy within an arbitrary ROI; no arrays are modified.

    Pooled contrast uses every ROI pixel with occupancy >0.8 versus <0.05.
    This is NOT a nearby edge-pair measurement and is not equivalent to ref 2's
    local paired ROIs. Spatial pixel counts are not independent noise repeats.
    The circular-mean offset is not asserted to globally minimize wrapped RMS.
    """
    o = np.asarray(obj)
    gp = np.asarray(truth['phase'], float)
    occ = np.asarray(truth['occupancy'], float)
    requested = np.asarray(mask, bool)
    if o.shape != gp.shape or occ.shape != gp.shape or requested.shape != gp.shape:
        raise ValueError('obj, truth arrays, and mask must have the same shape')
    valid = requested & np.isfinite(o) & (abs(o) > 0) & np.isfinite(gp) & np.isfinite(occ)
    if 'valid' in truth:
        valid &= np.asarray(truth['valid'], bool)
    n = int(valid.sum())
    out = dict(status='ok' if n >= 8 else 'insufficient_support', n_pixels=n,
               requested_pixels=int(requested.sum()),
               phase_preprocessing='one constant circular-mean phase only; no conjugation/shift/ramp/gain fit',
               contrast_definition='pooled ROI occupancy>0.8 Au minus occupancy<0.05 membrane; not nearby paired edge ROIs',
               uncertainty_note='pixel counts are spatial samples, not independent noise repeats or a confidence interval')
    if n < 8:
        out.update(global_phase_offset_rad=None, circular_phase_rmse_rad=None,
                   signed_phase_correlation=None, pooled_Au_minus_membrane_phase_rad=None,
                   pooled_GT_Au_minus_membrane_phase_rad=None)
        return out
    unit = o[valid]/abs(o[valid])
    offset = float(np.angle(np.mean(unit*np.exp(-1j*gp[valid]))))
    rp = np.angle(o*np.exp(-1j*offset))
    error = np.angle(o[valid]*np.exp(-1j*(offset+gp[valid])))
    out.update(global_phase_offset_rad=offset,
               circular_phase_rmse_rad=float(np.sqrt(np.mean(error**2))),
               signed_phase_correlation=_corr(rp[valid], np.angle(np.exp(1j*gp[valid]))),
               correlation_definition='Pearson on principal phase branches after one constant offset',
               circular_mean_resultant=float(abs(np.mean(unit*np.exp(-1j*gp[valid])))))
    au = valid & (occ > .8); mem = valid & (occ < .05)
    out.update(pooled_Au_pixels=int(au.sum()), pooled_membrane_pixels=int(mem.sum()))
    if au.sum() >= 8 and mem.sum() >= 8:
        pa, ra = _pooled_phase_mean(rp[au]); pm, rm = _pooled_phase_mean(rp[mem])
        measured = float(np.angle(np.exp(1j*(pa-pm))))
        expected = float(gp[au].mean()-gp[mem].mean())
        out.update(pooled_contrast_status='ok', pooled_Au_minus_membrane_phase_rad=measured,
                   pooled_GT_Au_minus_membrane_phase_rad=expected,
                   pooled_phase_contrast_error_rad=float(np.angle(np.exp(1j*(measured-expected)))),
                   pooled_Au_resultant=ra, pooled_membrane_resultant=rm)
    else:
        out.update(pooled_contrast_status='insufficient_material_pixels',
                   pooled_Au_minus_membrane_phase_rad=None,
                   pooled_GT_Au_minus_membrane_phase_rad=None,
                   pooled_phase_contrast_error_rad=None,
                   pooled_Au_resultant=None, pooled_membrane_resultant=None)
    return out


def arc_metrics(phase, gt, x_m, z_m, center_xy_um=(0., 0.), n72=72,
                mask=None, full_period_nm=930., n_theta=7200, n_sectors=8):
    """Exact full-period star arc; whole arc plus all fixed angular sectors.

    Accepts gt as a phase ndarray or a load_truth dict. The input phase should
    be np.angle(original_complex_object); constants cancel when demeaning each
    arc. There is NO spatial unwrapping or per-sector sign/position fitting.
    Nearest-native-pixel sampling intentionally matches the previous audit.
    Angular samples may repeat pixels; n_samples is not an independent count.

    center_xy_um=(x,z) is the true star center in the scan frame, not the scan
    center unless those coincide. n72 is the number of Au/space pairs (72 for
    the audited stars). T1>=0.5 AND |harmonic offset|<=45 degrees is recorded as
    a project fidelity flag, never as an FRC-resolution decision.
    """
    rec = np.asarray(phase, float)
    if isinstance(gt, dict):
        gp = np.asarray(gt['phase'], float)
        truth_valid = np.asarray(gt.get('valid', np.isfinite(gp)), bool)
    else:
        gp = np.asarray(gt, float); truth_valid = np.isfinite(gp)
    x, dx = _axis(x_m, 'x_m'); z, dz = _axis(z_m, 'z_m')
    if rec.shape != gp.shape or rec.shape != (len(z), len(x)):
        raise ValueError('phase/GT shapes must equal (len(z_m),len(x_m))')
    if int(n72) != n72 or n72 <= 0 or n_sectors <= 0 or n_theta < 32:
        raise ValueError('Positive integer n72/n_sectors and n_theta>=32 required')
    allowed = np.ones(rec.shape, bool) if mask is None else np.asarray(mask, bool)
    if allowed.shape != rec.shape:
        raise ValueError('mask shape must match phase')
    allowed = allowed & truth_valid & np.isfinite(rec) & np.isfinite(gp)
    radius_um = float(full_period_nm)*.001*int(n72)/(2*np.pi)
    th = np.linspace(0, 2*np.pi, int(n_theta), endpoint=False)
    cx, cz = np.asarray(center_xy_um, float)*1e-6
    xs = cx+radius_um*1e-6*np.cos(th); zs = cz+radius_um*1e-6*np.sin(th)
    ix = np.rint((xs-x[0])/dx).astype(int); iz = np.rint((zs-z[0])/dz).astype(int)
    inside = (ix >= 0) & (ix < len(x)) & (iz >= 0) & (iz < len(z))
    ok = inside.copy(); j = np.flatnonzero(inside); ok[j] &= allowed[iz[j], ix[j]]
    values = []
    sectors = [('whole_arc', 0., 360.)]+[(s, 360*s/n_sectors, 360*(s+1)/n_sectors) for s in range(n_sectors)]
    for sector, lo, hi in sectors:
        angular = (th >= np.deg2rad(lo)) & (th < np.deg2rad(hi))
        sel = angular & ok; ids = np.flatnonzero(sel); n = len(ids)
        n_nominal = int(angular.sum()); coverage = float(n/max(n_nominal, 1))
        adequate = coverage >= .5 and n >= (1000 if sector == 'whole_arc' else 200)
        n_unique = int(len(np.unique(iz[ids]*len(x)+ix[ids]))) if n else 0
        row = dict(sector=sector, theta_lo_deg=float(lo), theta_hi_deg=float(hi),
                   radius_um=radius_um, full_period_nm=float(full_period_nm),
                   half_pitch_nm=float(full_period_nm)/2, n_pairs=int(n72),
                   center_x_um=float(center_xy_um[0]), center_z_um=float(center_xy_um[1]),
                   n_samples=n, n_unique_native_pixels=n_unique, coverage=coverage,
                   adequate=bool(adequate), status='ok' if n >= 200 else 'insufficient_samples',
                   T1=None, contrast_ratio=None, harmonic_offset_deg=None,
                   harmonic_position_offset_nm=None, c_GT_real=None, c_GT_imag=None,
                   c_rec_real=None, c_rec_imag=None, project_fidelity_pass=False,
                   interpretation='auxiliary GT-fidelity criterion; not FRC or resolution cutoff',
                   preprocessing='nearest-native-grid arc; per-arc mean subtraction only; no sign, shift or amplitude fitting')
        if n >= 200:
            g, v = gp[iz[ids], ix[ids]], rec[iz[ids], ix[ids]]
            basis = np.exp(-1j*int(n72)*th[ids])
            cg, cr = 2*np.mean((g-g.mean())*basis), 2*np.mean((v-v.mean())*basis)
            row.update(c_GT_real=float(cg.real), c_GT_imag=float(cg.imag),
                       c_rec_real=float(cr.real), c_rec_imag=float(cr.imag))
            if abs(cg) > 1e-9:
                q = cr/cg; off = float(np.angle(q, deg=True))
                row.update(T1=float(q.real), contrast_ratio=float(abs(q)),
                           harmonic_offset_deg=off,
                           harmonic_position_offset_nm=off/360*float(full_period_nm),
                           project_fidelity_pass=bool(adequate and q.real >= .5 and abs(off) <= 45))
            else:
                row['status'] = 'negligible_GT_fundamental'
        values.append(row)
    return values
