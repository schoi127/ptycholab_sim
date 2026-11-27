#!/usr/bin/env python
"""Transverse coherence length, effective mode number and pinhole-diameter tables (Sec. 2.2, Supplement S2.5).

Inputs: forward configurations and simulation summaries of the 13 angular-spread conditions (c03),
truth_probe_debug.h5 of the reference condition, the probe routine of the forward simulator and the
Mercer mode counts of c02 (mode_count_crosscheck.json).  No reconstruction is used.  Outputs: CSV tables,
a check table against previously reported values and the regenerated probes in coherence/.

Definitions:
  sigma_theta = FWHM / (2 sqrt(2 ln 2));  xi = lambda0 / (2 pi sigma_theta)   (primary, |mu| = exp(-dr^2 / 2 xi^2))
  lambda0 / FWHM and the FWHM of |mu|, 2 sqrt(2 ln 2) xi, alongside;  lambda0 = 0.1340370 nm (9.25 keV)
  D_eff = 2 sqrt(A_eff / pi),  A_eff = (int I)^2 / int I^2;  central-section FWHM and per-axis D4sigma alongside
  M_eff = 1 / zeta,  zeta = iint I(r1) I(r2) |mu(r1 - r2)|^2 dr1 dr2 / (int I)^2
  pinhole diameters 5.0, 3.5, 2.5 um: probes from precompute_base_probes_by_energy() with pinhole.diameter_um changed
The probe overlap ratio is given in several forms (linear, disc area, intensity autocorrelation).

Run:  python -B coherence_table.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
os.environ.setdefault('MPLBACKEND', 'Agg')
import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

sys.dont_write_bytecode = True
from coherence_common import (ec, OUT, ARRAYS, FWD, FWD_CORE, C02_MODES, LABEL, sha256, write_csv,
                              Fragment)

SCRIPT = Path(__file__).resolve()
LAMBDA0_NM = 0.1340370                                   # 9.25 keV, fixed by the analysis plan
F2S = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
WIDTHS = ['d030', 'd045', 'd060', 'd075', 'd090', 'd105', 'd120', 'd135', 'd150', 'd165', 'd182', 'd200', 'd220']
PINHOLES_UM = [5.0, 3.5, 2.5]
REF_FWD = FWD / 'cc_S2_offset_d120_mid/seed1'
# values from an earlier calculation and from the submitted supplement, used as consistency checks
EVID_MEFF = dict(zip(WIDTHS, [3.4, 6.4, 10.5, 15.7, 21.9, 29.2, 37.5, 46.9, 57.4, 68.9, 83.1, 99.9, 120.2]))
EVID_PROBE = dict(fwhm_um=3.42, D_eff_um=4.89, d4s_x_um=6.96, d4s_z_um=6.91, ee50_um=3.21, ee865_um=4.60, ee90_um=4.91)
SUBMITTED_SI_D4SIGMA_UM = 9.81                           # submitted Supplement 1, S2.1


def load_core():
    spec = importlib.util.spec_from_file_location('fwd_core_readonly', FWD_CORE)
    mod = importlib.util.module_from_spec(spec); sys.modules['fwd_core_readonly'] = mod
    spec.loader.exec_module(mod)
    return mod


def coherence_row(fwhm_urad):
    fw = fwhm_urad * 1e-6; st = fw * F2S; xi = LAMBDA0_NM / (2 * math.pi * st)
    return dict(angular_fwhm_urad=fwhm_urad, sigma_theta_urad=st * 1e6, xi_rms_nm=xi,
                lambda_over_dtheta_nm=LAMBDA0_NM / fw, mu_fwhm_nm=2 * math.sqrt(2 * math.log(2)) * xi,
                mu_1e_halfwidth_nm=math.sqrt(2) * xi, ratio_lambda_over_dtheta_to_xi=(LAMBDA0_NM / fw) / xi)


def halfmax_width(profile, dx):
    """Outermost half-maximum crossings of a 1D profile (relative to its own maximum), linear interpolation."""
    p = np.asarray(profile, float); h = p.max() / 2; idx = np.flatnonzero(p >= h); i0, i1 = idx[0], idx[-1]
    left = i0 - (p[i0] - h) / (p[i0] - p[i0 - 1]); right = i1 + (p[i1] - h) / (p[i1] - p[i1 + 1])
    return float((right - left) * dx)


def halfmax_pixels(profile, dx):
    """(distance between the outermost samples at or above half maximum, total length at or above half maximum)."""
    p = np.asarray(profile, float); idx = np.flatnonzero(p >= p.max() / 2)
    return float((idx[-1] - idx[0]) * dx), float(len(idx) * dx)


def encircled_diameter(I, x, z, frac):
    xx, zz = np.meshgrid(x, z, indexing='xy'); tot = I.sum()
    cx = (I * xx).sum() / tot; cz = (I * zz).sum() / tot
    r = np.hypot(xx - cx, zz - cz).ravel(); o = np.argsort(r); c = np.cumsum(I.ravel()[o]) / tot
    return float(2 * np.interp(frac, c, r[o]))


def probe_metrics(I, x, z):
    I = np.asarray(I, np.float64); dx = float(np.median(np.diff(x))); tot = I.sum()
    xx, zz = np.meshgrid(x, z, indexing='xy')
    mx = (I * xx).sum() / tot; mz = (I * zz).sum() / tot
    sx = math.sqrt((I * (xx - mx) ** 2).sum() / tot); sz = math.sqrt((I * (zz - mz) ** 2).sum() / tot)
    a_eff = tot ** 2 / (I ** 2).sum() * dx * dx
    iz0 = int(np.argmin(abs(z))); ix0 = int(np.argmin(abs(x)))
    # definition of second_moment_diameter_um() in the simulator
    code_d4 = 4 * math.sqrt((I * xx * xx).sum() / tot + (I * zz * zz).sum() / tot)
    return dict(pixel_nm=dx * 1e9, D_eff_um=2 * math.sqrt(a_eff / math.pi) * 1e6, A_eff_um2=a_eff * 1e12,
                fwhm_x_um=halfmax_width(I[iz0, :], dx) * 1e6, fwhm_z_um=halfmax_width(I[:, ix0], dx) * 1e6,
                fwhm_x_pixel_span_um=halfmax_pixels(I[iz0, :], dx)[0] * 1e6, width_above_half_x_um=halfmax_pixels(I[iz0, :], dx)[1] * 1e6,
                central_peak_over_section_median_above_half=float(I[iz0, :].max() / np.median(I[iz0, :][I[iz0, :] >= I[iz0, :].max() / 2])),
                d4sigma_x_um=4 * sx * 1e6, d4sigma_z_um=4 * sz * 1e6,
                d4sigma_code_radial_um=code_d4 * 1e6, ratio_code_to_axis_mean=code_d4 / (2 * (sx + sz)),
                ee50_um=encircled_diameter(I, x, z, .5) * 1e6, ee865_um=encircled_diameter(I, x, z, .865) * 1e6,
                ee90_um=encircled_diameter(I, x, z, .9) * 1e6,
                centroid_x_nm=mx * 1e9, centroid_z_nm=mz * 1e9)


class ModeCounter:
    """zeta = sum I (I conv |mu|^2) / (sum I)^2 with |mu|^2 = exp(-dr^2 / xi^2); zero-padded FFT, no wrap-around."""

    def __init__(self, I, dx):
        self.I = np.asarray(I, np.float64); self.dx = dx; n = self.I.shape[0]; self.n = n; self.m = 2 * n
        self.FI = np.fft.rfft2(self.I, s=(self.m, self.m)); self.tot = self.I.sum()
        k = np.fft.fftfreq(self.m) * self.m; self.r2 = (k[:, None] ** 2 + k[None, :] ** 2) * dx * dx

    def m_eff(self, xi_m):
        g = np.exp(-self.r2 / xi_m ** 2)
        conv = np.fft.irfft2(self.FI * np.fft.rfft2(g), s=(self.m, self.m))[:self.n, :self.n]
        zeta = float((self.I * conv).sum() / self.tot ** 2)
        return 1 / zeta, zeta

    def intensity_overlap(self, step_m):
        """int I(r) I(r - s e_x) / int I^2 for a shift along x (sub-pixel through the Fourier shift theorem)."""
        fx = np.fft.rfftfreq(self.m, d=self.dx)
        sh = np.fft.irfft2(self.FI * np.exp(-2j * np.pi * fx[None, :] * step_m), s=(self.m, self.m))[:self.n, :self.n]
        return float((self.I * sh).sum() / (self.I ** 2).sum())


def disc_overlap(step, diameter):
    """Area overlap fraction of two equal discs whose centres are ``step`` apart."""
    u = step / diameter
    return 0.0 if u >= 1 else float(2 / math.pi * (math.acos(u) - u * math.sqrt(1 - u * u)))


def main():
    OUT.mkdir(parents=True, exist_ok=True); ARRAYS.mkdir(parents=True, exist_ok=True)
    frag = Fragment(SCRIPT); checks = []

    def check(name, value, reference, tol, unit, source):
        ok = bool(abs(value - reference) <= tol)
        checks.append(dict(check=name, computed=value, reference=reference, abs_diff=abs(value - reference),
                           tolerance=tol, unit=unit, passed=ok, reference_source=source))
        return ok

    # 1. coherence length for the 13 angular spreads
    T_COH = OUT / 'coherence_length_table.csv'
    coh = []; inputs = []
    for tag in WIDTHS:
        d = FWD / 'cal_paperfov/nohalo' / tag
        cfg = yaml.safe_load((d / 'used_config.yaml').read_text()); summ = json.loads((d / 'simulation_summary.json').read_text())
        fw = float(cfg['partial_coherence']['angular_fwhm_urad']); row = dict(condition=tag, **coherence_row(fw))
        pc = summ['partial_coherence']; st = pc['transverse_coherence_length_at_sample_nm']
        row.update(stored_gaussian_rms_nm=st['gaussian_rms'], stored_lambda_over_dtheta_nm=st['lambda_over_dtheta'],
                   stored_first_zero_1p22_nm=st['first_zero_1p22'], stored_mode=pc.get('mode'),
                   detector_blur_sigma_phys_px=pc['detector_blur_sigma_phys_px'],
                   pinhole_diameter_um=float(cfg['pinhole']['diameter_um']), scan_step_um=float(cfg['scan']['step_um']))
        # the stored values use the simulator's wavelength (hc = 1239.8419843 eV nm), here lambda0 = 0.1340370 nm
        check(f'xi_rms_nm[{tag}] vs simulation_summary.json', row['xi_rms_nm'], st['gaussian_rms'], 1e-3, 'nm', str(d / 'simulation_summary.json'))
        check(f'lambda_over_dtheta_nm[{tag}] vs simulation_summary.json', row['lambda_over_dtheta_nm'], st['lambda_over_dtheta'], 1e-3, 'nm', str(d / 'simulation_summary.json'))
        coh.append(row); inputs += [d / 'used_config.yaml', d / 'simulation_summary.json']
    for arm in ('cc_S2_offset_d120_mid/seed1', 'cc_S3_offset_d182_lo/seed1'):
        summ = json.loads((FWD / arm / 'simulation_summary.json').read_text())['partial_coherence']
        r = coherence_row(float(summ['angular_fwhm_urad']))
        check(f'xi_rms_nm[{arm}] vs simulation_summary.json', r['xi_rms_nm'], summ['transverse_coherence_length_at_sample_nm']['gaussian_rms'], 1e-3, 'nm', str(FWD / arm / 'simulation_summary.json'))
    check('xi(120 urad) vs prereg 5.4 value 418.6 nm', coh[6]['xi_rms_nm'], 418.6, 0.05, 'nm', 'PREREGISTRATION.md 5.4')
    check('xi/(lambda/dtheta) vs prereg 4.7 factor 0.3748', 1 / coh[6]['ratio_lambda_over_dtheta_to_xi'], 0.3748, 5e-5, '1', 'PREREGISTRATION.md 4.7')

    # 2. probes: stored truth probe and regenerated probes for three pinhole diameters
    fwd = load_core()
    cfg0 = yaml.safe_load((REF_FWD / 'used_config.yaml').read_text())
    det = fwd.build_detector_grid(cfg0['detector']); e0 = float(cfg0['energy']['center_eV'])
    sg = fwd.build_sample_grid(cfg0, det, e0); energies, _, _ = fwd.build_realistic_energy_axis(cfg0)
    # as in simulate(): spectrum sample closest to the central energy
    e_probe = float(energies[int(np.argmin(abs(energies - e0)))])
    with h5py.File(REF_FWD / 'truth_probe_debug.h5', 'r') as h:
        I_stored = h['probe_intensity'][:].astype(np.float64); x = h['x_m'][:]; z = h['z_m'][:]
        p_stored = h['probe_real'][:].astype(np.float64) + 1j * h['probe_imag'][:].astype(np.float64)
    dx = float(np.median(np.diff(x))); step_m = float(cfg0['scan']['step_um']) * 1e-6
    probes = {}
    for D in PINHOLES_UM:
        c = copy.deepcopy(cfg0); c['pinhole']['diameter_um'] = float(D)
        probes[D] = fwd.precompute_base_probes_by_energy(c, sg, np.array([e_probe]), np.complex128)[0]
    repro = float(np.max(abs(probes[5.0] - p_stored)) / np.max(abs(p_stored)))
    check('regenerated 5.0 um probe vs truth_probe_debug.h5 (max |diff| / max |probe|)', repro, 0.0, 1e-6, '1', str(REF_FWD / 'truth_probe_debug.h5'))
    # identical truth probe in the other conditions (pinhole and optics do not change with the angular spread)
    for tag in ('cal_paperfov/nohalo/d030', 'cal_paperfov/nohalo/d220', 'cc_S3_offset_d182_lo/seed1', 'b30_N1_cells_d120_mid/seed1'):
        with h5py.File(FWD / tag / 'truth_probe_debug.h5', 'r') as h:
            dmax = float(np.max(abs(h['probe_intensity'][:].astype(np.float64) - I_stored)))
        check(f'truth probe intensity identical in {tag}', dmax, 0.0, 0.0, 'arb.', str(FWD / tag / 'truth_probe_debug.h5'))
    np.savez_compressed(ARRAYS / 'probes_pinhole_diameter.npz', x_m=x, z_m=z, energy_eV=e_probe,
                        **{f'probe_D{D:.1f}um'.replace('.', 'p'): probes[D].astype(np.complex64) for D in PINHOLES_UM})

    T_PROBE = OUT / 'probe_size_table.csv'; T_PIN = OUT / 'pinhole_estimate_table.csv'; T_MEFF = OUT / 'mode_number_table.csv'
    prow = []; counters = {}
    items = [('stored truth_probe_debug.h5', 5.0, I_stored)] + [(f'regenerated D={D} um', D, abs(probes[D]) ** 2) for D in PINHOLES_UM]
    p5 = float((abs(probes[5.0]) ** 2).sum())
    for name, D, I in items:
        m = probe_metrics(I, x, z); mc = ModeCounter(I, dx); counters[name] = mc
        lam = fwd.wavelength_m(e_probe); zp = float(cfg0['geometry']['pinhole_to_sample_m'])
        r = dict(probe=name, pinhole_diameter_um=D, probe_energy_eV=e_probe, **m,
                 fresnel_number=(D * 1e-6 / 2) ** 2 / (lam * zp),
                 relative_flux_D2=(D / 5.0) ** 2, relative_probe_power_model=float(I.sum() / p5),
                 scan_step_um=step_m * 1e6,
                 overlap_linear_Deff=1 - step_m * 1e6 / m['D_eff_um'], overlap_linear_nominal_D=1 - step_m * 1e6 / D,
                 overlap_disc_area_Deff=disc_overlap(step_m * 1e6, m['D_eff_um']),
                 overlap_disc_area_nominal_D=disc_overlap(step_m * 1e6, D),
                 overlap_intensity_autocorr=mc.intensity_overlap(step_m))
        prow.append(r)
    write_csv(T_PROBE, prow)
    s = prow[0]
    for k, ref, tol in (('fwhm_x_pixel_span_um', EVID_PROBE['fwhm_um'], .005), ('D_eff_um', EVID_PROBE['D_eff_um'], .01),
                        ('d4sigma_x_um', EVID_PROBE['d4s_x_um'], .01), ('d4sigma_z_um', EVID_PROBE['d4s_z_um'], .01),
                        ('ee50_um', EVID_PROBE['ee50_um'], .02), ('ee865_um', EVID_PROBE['ee865_um'], .02), ('ee90_um', EVID_PROBE['ee90_um'], .02)):
        check(f'stored probe {k} vs plan evidence (R1-C1)', s[k], ref, tol, 'um', '00_plan_investigation_evidence.json R1-C1')
    check('core-definition D4sigma 4 sqrt(<x^2>+<z^2>) vs submitted SI S2.1 (9.81 um)', s['d4sigma_code_radial_um'], SUBMITTED_SI_D4SIGMA_UM, .005, 'um', 'supplement.md S2.1')

    # 3. effective mode number for 13 angular spreads x 4 probes
    mercer = {round(r['dtheta_urad'], 0): r for r in json.loads(C02_MODES.read_text())['rows']}
    mrows = []
    for c in coh:
        for name, D, _ in items:
            meff, zeta = counters[name].m_eff(c['xi_rms_nm'] * 1e-9); pr = next(p for p in prow if p['probe'] == name)
            mrows.append(dict(condition=c['condition'], angular_fwhm_urad=c['angular_fwhm_urad'], xi_rms_nm=c['xi_rms_nm'],
                              probe=name, pinhole_diameter_um=D, D_eff_um=pr['D_eff_um'], M_eff=meff, zeta=zeta,
                              D_eff_over_xi=pr['D_eff_um'] * 1e3 / c['xi_rms_nm'], nominal_D_over_xi=D * 1e3 / c['xi_rms_nm'],
                              fwhm_x_over_xi=pr['fwhm_x_um'] * 1e3 / c['xi_rms_nm']))
    write_csv(T_MEFF, mrows)
    by = {(r['condition'], r['probe']): r for r in mrows}
    for c in coh:
        r = by[(c['condition'], 'stored truth_probe_debug.h5')]; m = mercer.get(round(c['angular_fwhm_urad'], 0))
        c.update(D_eff_um=r['D_eff_um'], M_eff=r['M_eff'], D_eff_over_xi=r['D_eff_over_xi'], nominal_D_over_xi=r['nominal_D_over_xi'],
                 fwhm_x_over_xi=r['fwhm_x_over_xi'],
                 mercer_modes_90pct=m['numerical_M_for_0.90'] if m else None, mercer_modes_95pct=m['numerical_M_for_0.95'] if m else None,
                 mercer_note='different definition: number of Mercer modes needed for 90 % / 95 % of the weight (c02 mode_count_crosscheck.json)')
        check(f'M_eff[{c["condition"]}] vs plan evidence (R1-C1)', r['M_eff'], EVID_MEFF[c['condition']], 0.06, '1', '00_plan_investigation_evidence.json R1-C1')
    for fw, m90, m95 in ((30, 6, 8), (120, 60, 78), (182, 130, 171)):
        m = mercer[fw]
        check(f'Mercer 90 % modes at {fw} urad vs prereg 4.7', m['numerical_M_for_0.90'], m90, 0, 'count', 'PREREGISTRATION.md 4.7')
        check(f'Mercer 95 % modes at {fw} urad vs prereg 4.7', m['numerical_M_for_0.95'], m95, 0, 'count', 'PREREGISTRATION.md 4.7')
    write_csv(T_COH, coh)

    # 4. pinhole-diameter table (regenerated probes; M_eff for all 13 spreads)
    pin = []
    for D in PINHOLES_UM:
        name = f'regenerated D={D} um'; pr = next(p for p in prow if p['probe'] == name)
        row = dict(pinhole_diameter_um=D, D_eff_um=pr['D_eff_um'], fwhm_x_um=pr['fwhm_x_um'], fwhm_z_um=pr['fwhm_z_um'],
                   d4sigma_x_um=pr['d4sigma_x_um'], d4sigma_z_um=pr['d4sigma_z_um'], fresnel_number=pr['fresnel_number'],
                   relative_flux_D2=pr['relative_flux_D2'], relative_probe_power_model=pr['relative_probe_power_model'],
                   scan_step_um=pr['scan_step_um'], overlap_linear_Deff=pr['overlap_linear_Deff'],
                   overlap_linear_nominal_D=pr['overlap_linear_nominal_D'], overlap_disc_area_Deff=pr['overlap_disc_area_Deff'],
                   overlap_disc_area_nominal_D=pr['overlap_disc_area_nominal_D'], overlap_intensity_autocorr=pr['overlap_intensity_autocorr'])
        for tag in WIDTHS:
            row[f'M_eff_{tag}'] = by[(tag, name)]['M_eff']
        pin.append(row)
    write_csv(T_PIN, pin)
    write_csv(OUT / 'coherence_checks.csv', checks)

    # 5. reported values
    src = [str(T_COH)]
    for c in coh:
        t = c['condition']
        frag.add(f'coherence.{t}.xi_rms_nm', c['xi_rms_nm'], 'nm', src, estimator_id='coherence', note='xi = lambda0/(2 pi sigma_theta), lambda0 = 0.1340370 nm; model quantity, no reconstruction data')
        frag.add(f'coherence.{t}.lambda_over_dtheta_nm', c['lambda_over_dtheta_nm'], 'nm', src, estimator_id='coherence')
        frag.add(f'coherence.{t}.mu_fwhm_nm', c['mu_fwhm_nm'], 'nm', src, estimator_id='coherence')
        frag.add(f'coherence.{t}.angular_fwhm_urad', c['angular_fwhm_urad'], 'urad', src)
        frag.add(f'coherence.{t}.M_eff', c['M_eff'], '1', [str(T_COH), str(T_MEFF)], estimator_id='coherence', note='stored truth probe (5.0 um pinhole, 9249.71 eV sample of the spectrum)')
        frag.add(f'coherence.{t}.D_eff_over_xi', c['D_eff_over_xi'], '1', src)
        frag.add(f'coherence.{t}.nominal_D_over_xi', c['nominal_D_over_xi'], '1', src)
        if c['mercer_modes_90pct'] is not None:
            frag.add(f'coherence.{t}.mercer_modes_90pct', c['mercer_modes_90pct'], 'count', [str(T_COH), str(C02_MODES)], note='different definition (Mercer modes for 90 % weight), copied from c02')
            frag.add(f'coherence.{t}.mercer_modes_95pct', c['mercer_modes_95pct'], 'count', [str(T_COH), str(C02_MODES)], note='different definition (Mercer modes for 95 % weight), copied from c02')
    for k in ('D_eff_um', 'A_eff_um2', 'fwhm_x_um', 'fwhm_z_um', 'fwhm_x_pixel_span_um', 'width_above_half_x_um', 'd4sigma_x_um', 'd4sigma_z_um', 'd4sigma_code_radial_um',
              'ratio_code_to_axis_mean', 'ee50_um', 'ee865_um', 'ee90_um', 'fresnel_number', 'overlap_linear_Deff',
              'overlap_linear_nominal_D', 'overlap_disc_area_Deff', 'overlap_intensity_autocorr'):
        frag.add(f'probe.truth_5um.{k}', s[k], 'um2' if k.endswith('um2') else ('um' if k.endswith('_um') else '1'), [str(T_PROBE)],
                 estimator_id='coherence', note='truth_probe_debug.h5 of cc_S2_offset_d120_mid/seed1 (identical in the other conditions)')
    for r in pin:
        d = f"{r['pinhole_diameter_um']:.1f}".replace('.', 'p')
        for k in ('D_eff_um', 'fwhm_x_um', 'fwhm_z_um', 'd4sigma_x_um', 'd4sigma_z_um', 'fresnel_number', 'relative_flux_D2',
                  'relative_probe_power_model', 'overlap_linear_Deff', 'overlap_linear_nominal_D', 'overlap_disc_area_Deff',
                  'overlap_intensity_autocorr'):
            frag.add(f'pinhole.D{d}um.{k}', r[k], 'um' if k.endswith('_um') else '1', [str(T_PIN)], estimator_id='coherence',
                     note='estimate from a regenerated probe; no forward data set and no reconstruction')
        for tag in WIDTHS:
            frag.add(f'pinhole.D{d}um.M_eff.{tag}', r[f'M_eff_{tag}'], '1', [str(T_PIN), str(T_MEFF)], estimator_id='coherence')
    n = frag.write()

    summary = dict(script=str(SCRIPT), label=LABEL, lambda0_nm=LAMBDA0_NM, probe_energy_eV=e_probe,
                   forward_core=str(FWD_CORE), forward_core_sha256=sha256(FWD_CORE),
                   n_checks=len(checks), n_failed=sum(not c['passed'] for c in checks),
                   failed=[c for c in checks if not c['passed']], registry_entries=n,
                   inputs=sorted({str(p) for p in inputs} | {str(REF_FWD / 'truth_probe_debug.h5'), str(REF_FWD / 'used_config.yaml'), str(C02_MODES)}),
                   outputs=[str(T_COH), str(T_PROBE), str(T_MEFF), str(T_PIN), str(OUT / 'coherence_checks.csv'), str(ARRAYS / 'probes_pinhole_diameter.npz')])
    (OUT / 'coherence_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({k: summary[k] for k in ('n_checks', 'n_failed', 'failed', 'registry_entries')}, indent=1))
    for c in coh:
        print(f"{c['condition']} FWHM {c['angular_fwhm_urad']:.3f} xi {c['xi_rms_nm']:.1f} l/dth {c['lambda_over_dtheta_nm']:.1f} muFWHM {c['mu_fwhm_nm']:.1f} M_eff {c['M_eff']:.2f} Deff/xi {c['D_eff_over_xi']:.2f} mercer {c['mercer_modes_90pct']}/{c['mercer_modes_95pct']}")
    for r in prow:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in pin:
        print(r['pinhole_diameter_um'], [round(r[f'M_eff_{t}'], 2) for t in WIDTHS])
    return 1 if summary['n_failed'] else 0


if __name__ == '__main__':
    sys.exit(main())
