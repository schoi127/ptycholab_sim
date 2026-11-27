#!/usr/bin/env python
"""Quantities fixed by the ground truth alone (Sec. 2.5, Supplement S7).

  A. P_GT(m), the ring sum of the Hann-windowed GT power spectrum on the 146 x 146, 116 nm grid, and the
     substitute-ring rule: if P_GT(36)/P_GT(16) < 0.05, the nearest ring of index 30-45 with
     P_GT(m)/P_GT(16) >= 0.05 replaces ring 36 (lower index on a tie).
  B. Gibbs ripple of the resampled GT: overshoot within 3 pixels of a spoke edge relative to the flat level
     7 or more pixels from any edge, for the 116 nm GT, the unfiltered GT sampled at the same nodes, and an
     ideal roughness-free step passed through the same weights() filter.
  B2. Phase modulation of the thickness roughness: GT phase minus the phase of the same occupancy with nominal
     layer thicknesses, with the regions of B, for the reference star, the extended-scan star and both phantoms.
  C. Phantom region masks on the native grid: edge core = |grad GT phase| > 0.05 rad/pixel (central
     differences), dilated twice with the 4-connected element (4 and 6 times as sensitivity); the remaining
     pixels are structure interior (occupancy > 0.5) or background.

The GT is built with evalchain; reconstruction files are opened only for the field axes and the illumination
mask.  Outputs are CSV tables and arrays in coherence/.  Run:  python -B gt_only_quantities.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import json
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage as ndi

sys.dont_write_bytecode = True
from coherence_common import ec, OUT, ARRAYS, LABEL, write_csv, Fragment

warnings.filterwarnings('ignore', category=RuntimeWarning)       # spurious floating-point flags of some BLAS builds
SCRIPT = Path(__file__).resolve()
RATIO_MIN = 0.05                                                  # substitute-ring threshold on P_GT(m)/P_GT(16)
GRAD_THR = 0.05                                                   # rad / pixel, edge-core threshold
NEAR_PX, FAR_PX = 3, 7                                            # near-edge and flat-level distances, pixels
OBJECTS = [  # (key, description, run ids whose GT is compared; the first one is used)
    ('ref_star', 'reference star, 20 x 20 scan (cc_S2_offset_d120_mid)', ['cc_S2_offset_d120_mid/seed1', 'cc_S2_offset_d120_mid/seed2', 'cc_S2_offset_d120_mid/seed3',
                                                                           'cc_S3_offset_d182_lo/seed1', 'cc_S3_offset_d182_lo/seed5', 'cal_paperfov/nohalo/d120']),
    ('ext_star', 'extended-scan star, 30 x 30 scan, central C146 (b30_star_d120_mid)', ['b30_star_d120_mid/seed1', 'b30_star_d120_mid/seed2', 'b30_star_d120_mid/seed3']),
    ('cellular', 'cellular phantom, central C146 (b30_N1_cells_d120_mid)', ['b30_N1_cells_d120_mid/seed1', 'b30_N1_cells_d120_mid/seed2']),
    ('curvilinear', 'curvilinear phantom, central C146 (b30_N2_curves_d120_mid)', ['b30_N2_curves_d120_mid/seed1', 'b30_N2_curves_d120_mid/seed2']),
]
# earlier quick estimates, used as consistency checks
EVID = dict(gap_extreme=0.482, gold_extreme=-0.483, flat=0.415, overshoot=0.07,
            curvilinear_edge_area=0.32, curvilinear_background_area=0.66, cellular_edge_area=0.47)


def p_gt(gt, pixel_nm=116.0, nbins=65):
    """Ring sums of |FFT((gt - mean) * Hann)|^2, the same components as evalchain.spectral_fidelity()."""
    n = gt.shape[0]; geom = ec._geometry(n, float(pixel_nm), nbins, .99); w = np.outer(np.hanning(n), np.hanning(n))
    G = np.fft.fft2((gt - gt.mean()) * w).ravel()[geom['keep']]
    return np.bincount(geom['ri'], weights=abs(G) ** 2, minlength=nbins)[:nbins]


def substitute_ring(P):
    r = P / P[ec.RING_16]; ratio36 = float(r[ec.RING_36]); needed = ratio36 < RATIO_MIN
    cands = [m for m in ec.BAND_F if r[m] >= RATIO_MIN]
    sub = min(cands, key=lambda m: (abs(m - ec.RING_36), m)) if (needed and cands) else None
    return dict(ratio_36_over_16=ratio36, substitute_needed=bool(needed), substitute_ring=sub,
                n_bandF_rings_at_or_above_0p05=len(cands), bandF_rings_at_or_above_0p05=' '.join(map(str, cands)),
                max_ratio_in_bandF=float(r[list(ec.BAND_F)].max()), argmax_ratio_in_bandF=int(list(ec.BAND_F)[int(np.argmax(r[list(ec.BAND_F)]))]))


def edge_distance(occ):
    """Pixels whose class (occupancy > 0.5) differs from a 4-neighbour are edge pixels; Euclidean distance to them."""
    g = occ > .5; e = np.zeros_like(g)
    d0 = g[1:, :] != g[:-1, :]; d1 = g[:, 1:] != g[:, :-1]
    e[1:, :] |= d0; e[:-1, :] |= d0; e[:, 1:] |= d1; e[:, :-1] |= d1
    return g, e, ndi.distance_transform_edt(~e)


def overshoot(phase, gold, dist, field):
    """(max |phase| within NEAR_PX of an edge) - |flat level at >= FAR_PX|, separately for gap and gold."""
    out = {}
    for side, cls in (('gap', ~gold), ('gold', gold)):
        near = cls & (dist <= NEAR_PX) & field; far = cls & (dist >= FAR_PX) & field
        lvl_med = float(np.median(phase[far])); lvl_mean = float(phase[far].mean())
        v = np.where(near, phase, 0); k = int(np.argmax(abs(v))); iz, ix = np.unravel_index(k, phase.shape)
        out[side] = dict(flat_level_median_rad=lvl_med, flat_level_mean_rad=lvl_mean, flat_std_rad=float(phase[far].std()),
                         n_flat_pixels=int(far.sum()), n_near_pixels=int(near.sum()),
                         near_extreme_rad=float(phase[iz, ix]), near_extreme_iz=int(iz), near_extreme_ix=int(ix),
                         near_extreme_edge_distance_px=float(dist[iz, ix]),
                         overshoot_rad=float(abs(phase[iz, ix]) - abs(lvl_med)),
                         overshoot_vs_mean_level_rad=float(abs(phase[iz, ix]) - abs(lvl_mean)),
                         # robust companion: 99th percentile of the excursion beyond the flat level among near pixels
                         overshoot_p99_rad=float(np.percentile(abs(phase[near]), 99) - abs(lvl_med)))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True); ARRAYS.mkdir(parents=True, exist_ok=True)
    frag = Fragment(SCRIPT); runs = {r['run_id']: r for r in ec.load_inventory()}
    rt = ec.ring_table(); inputs = []; summary = dict(script=str(SCRIPT), label=LABEL)

    # A. P_GT(m) and the substitute ring
    T_P = OUT / 'P_GT_rings.csv'; T_S = OUT / 'substitute_ring_decision.csv'
    prow = []; srow = []; keep = {}; gt_identity = []
    for key, desc, ids in OBJECTS:
        res0 = None; gps = []
        for rid in ids:
            res = ec.evaluate_triplet_116(runs[rid]); gps.append(res['arrays']['gt_phase'])
            inputs += [runs[rid]['truth_path'], runs[rid]['forward_config']]
            if res0 is None:
                res0 = res
            else:
                gt_identity.append(dict(object=key, run_a=ids[0], run_b=rid, max_abs_gt_difference_rad=float(np.max(abs(gps[-1] - gps[0])))))
        gp = gps[0]; P = p_gt(gp); keep[key] = dict(res=res0, P=P, run=ids[0])
        if key == 'ref_star':       # must agree with P_GT of evalchain.spectral_fidelity()
            a = res0['arrays']; sp = ec.spectral_fidelity(a['half1_phase'], a['half2_phase'], a['full_phase'], a['gt_phase'])
            lib = float(np.max(abs(sp['P_GT'] - P) / P.max())); assert lib < 1e-12, lib
            summary['P_GT_vs_library_max_rel_diff'] = lib
        tot = P[2:].sum(); dec = substitute_ring(P)
        for m in range(65):
            prow.append(dict(object=key, run_id=ids[0], bin_index=m, period_center_nm=rt[m]['period_center_nm'],
                             period_long_nm=rt[m]['period_long_nm'], period_short_nm=rt[m]['period_short_nm'],
                             ring_count=rt[m]['ring_count'], geometrically_valid=rt[m]['geometrically_valid'],
                             P_GT=float(P[m]), P_GT_over_P_GT16=float(P[m] / P[ec.RING_16]),
                             P_GT_per_fourier_pixel=float(P[m] / max(rt[m]['ring_count'], 1)),
                             P_GT_fraction_of_rings_2_to_64=float(P[m] / tot),
                             in_BAND_C=m in ec.BAND_C, in_BAND_F=m in ec.BAND_F))
        bc = float(P[list(ec.BAND_C)].mean()); bf = float(P[list(ec.BAND_F)].mean())
        srow.append(dict(object=key, description=desc, run_id=ids[0], gt_phase_std_rad=float(gp.std()),
                         P_GT_16=float(P[ec.RING_16]), P_GT_36=float(P[ec.RING_36]), **dec,
                         substitute_period_center_nm=rt[dec['substitute_ring']]['period_center_nm'] if dec['substitute_ring'] is not None else None,
                         substitute_period_long_nm=rt[dec['substitute_ring']]['period_long_nm'] if dec['substitute_ring'] is not None else None,
                         substitute_period_short_nm=rt[dec['substitute_ring']]['period_short_nm'] if dec['substitute_ring'] is not None else None,
                         substitute_ratio=float(P[dec['substitute_ring']] / P[ec.RING_16]) if dec['substitute_ring'] is not None else None,
                         BAND_C_mean_P_GT=bc, BAND_F_mean_P_GT=bf, BAND_F_over_BAND_C=bf / bc,
                         rank_of_ring36_in_bandF_descending=int(1 + sum(P[m] > P[ec.RING_36] for m in ec.BAND_F)),
                         rule='prereg 4.5: if P_GT(36)/P_GT(16) < 0.05, repeat on BAND-F mean and on the nearest ring of index 30-45 with ratio >= 0.05 (lower index on a tie)'))
        src = [str(T_S), str(T_P)]
        frag.add(f'P_GT.{key}.ratio_36_over_16', dec['ratio_36_over_16'], '1', src, estimator_id='ring_correlations.P_GT', note=desc)
        frag.add(f'P_GT.{key}.substitute_needed', dec['substitute_needed'], 'bool', src, estimator_id='ring_correlations.P_GT')
        frag.add(f'P_GT.{key}.substitute_ring', dec['substitute_ring'], 'ring index', src, estimator_id='ring_correlations.P_GT',
                 note='null = not needed, or no ring of index 30-45 reaches 0.05')
        if dec['substitute_ring'] is not None:
            frag.add(f'P_GT.{key}.substitute_period_center_nm', rt[dec['substitute_ring']]['period_center_nm'], 'nm', src, estimator_id='ring_correlations.P_GT')
            frag.add(f'P_GT.{key}.substitute_ratio', float(P[dec['substitute_ring']] / P[ec.RING_16]), '1', src, estimator_id='ring_correlations.P_GT')
        frag.add(f'P_GT.{key}.BAND_F_over_BAND_C', bf / bc, '1', src, estimator_id='ring_correlations.P_GT')
        frag.add(f'P_GT.{key}.max_ratio_in_bandF', dec['max_ratio_in_bandF'], '1', src, estimator_id='ring_correlations.P_GT')
        frag.add(f'P_GT.{key}.n_bandF_rings_at_or_above_0p05', dec['n_bandF_rings_at_or_above_0p05'], 'count', src, estimator_id='ring_correlations.P_GT')
        # every ring of P_GT_rings.csv is recorded, e.g. the share of GT power in ring 16 of the extended-scan star
        for m in range(65):
            rn = (f'{desc}; ring index {m} (0-based), centre period {rt[m]["period_center_nm"]:.1f} nm, edges '
                  f'{rt[m]["period_long_nm"]:.1f}-{rt[m]["period_short_nm"]:.1f} nm, {rt[m]["ring_count"]} Fourier pixels, '
                  f'geometrically valid: {rt[m]["geometrically_valid"]}')
            frag.add(f'P_GT.{key}.ring{m:02d}.P_GT', float(P[m]), 'rad^2 (ring sum of |FFT|^2, Hann window)', [str(T_P)],
                     estimator_id='ring_correlations.P_GT', note=rn)
            frag.add(f'P_GT.{key}.ring{m:02d}.ratio_to_ring16', float(P[m] / P[ec.RING_16]), '1', [str(T_P)],
                     estimator_id='ring_correlations.P_GT', note=rn)
            frag.add(f'P_GT.{key}.ring{m:02d}.fraction_of_rings_2_to_64', float(P[m] / tot), '1', [str(T_P)],
                     estimator_id='ring_correlations.P_GT', note=rn + '; denominator = sum of P_GT over ring indices 2-64')
    write_csv(T_P, prow); write_csv(T_S, srow); write_csv(OUT / 'gt_identity_checks.csv', gt_identity)

    # B. ripple of the resampled GT (reference star)
    T_R = OUT / 'gt_ripple.csv'
    res = keep['ref_star']['res']; a = res['arrays']; d = res['d']; truth = res['truth']; run = runs[keep['ref_star']['run']]
    gp = a['gt_phase']; field = np.ones_like(gp, bool)
    x = d['x_m'] * 1e6; z = d['z_m'] * 1e6; resamp = ec.resampler(x, z)
    gold, edge, dist = edge_distance(a['occupancy'])
    # (1) unfiltered GT sampled bilinearly at the nodes of the 116 nm grid ("native GT at the same positions")
    t116 = ec.load_truth(run['truth_path'], ec.GRID146 * 1e-6, ec.GRID146 * 1e-6, run['forward_config'])
    assert t116['valid'].all()
    native_at_nodes = ec.phasefield(np.exp(1j * t116['phase']))[0]
    gold_nat, _, dist_nat = edge_distance(t116['occupancy'])
    # (2) ideal roughness-free phases on the native field, then the same filter
    meta = truth['meta']; k = 2 * np.pi / meta['wavelength_m']
    import yaml
    cfg = yaml.safe_load(Path(run['forward_config']).read_text())
    t_au = float(cfg['sample']['gold']['thickness_nm']) * 1e-9; t_mem = float(cfg['sample']['membrane']['thickness_nm']) * 1e-9
    occ_native = truth['occupancy']

    def ideal(occupancy):
        ph = -k * (meta['au_delta'] * t_au * occupancy + meta['membrane_delta'] * t_mem)
        return ec.phasefield(resamp(np.exp(1j * ph)))[0], ph
    step116, step_native = ideal((occ_native > .5).astype(float))       # binary step, no edge blur, no roughness
    soft116, _ = ideal(occ_native)                                      # 12 nm edge blur kept, no roughness
    variants = [('GT on the 116 nm grid (filtered; as displayed and as used in all 116 nm metrics)', gp, gold, dist),
                ('unfiltered GT sampled at the 116 nm nodes (bilinear, no anti-alias filter)', native_at_nodes, gold_nat, dist_nat),
                ('ideal binary step (nominal 500 nm Au, 200 nm membrane, no roughness, no edge blur), same filter', step116, gold, dist),
                ('ideal step with the 12 nm edge blur (soft occupancy, no roughness), same filter', soft116, gold, dist)]
    rrow = []; ov = {}
    for name, ph, g_, d_ in variants:
        o = overshoot(ph, g_, d_, field); ov[name] = o
        for side in ('gap', 'gold'):
            r = dict(variant=name, side=side, **o[side])
            iz, ix = o[side]['near_extreme_iz'], o[side]['near_extreme_ix']
            r.update(x_um=float(ec.GRID146[ix]), z_um=float(ec.GRID146[iz]),
                     filtered_gt_at_this_pixel_rad=float(gp[iz, ix]), unfiltered_gt_at_this_pixel_rad=float(native_at_nodes[iz, ix]))
            rrow.append(r)
    write_csv(T_R, rrow)
    # ripple away from the edges and decay with distance: filtered minus unfiltered GT at the same nodes
    diff = gp - native_at_nodes; drow = []
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 7), (7, 10), (10, 15), (15, 100)):
        m = (dist >= lo) & (dist < hi)
        if m.sum():
            drow.append(dict(edge_distance_px_from=lo, edge_distance_px_to=hi, n_pixels=int(m.sum()),
                             rms_filtered_minus_unfiltered_rad=float(np.sqrt(np.mean(diff[m] ** 2))),
                             max_abs_filtered_minus_unfiltered_rad=float(np.max(abs(diff[m])))))
    write_csv(OUT / 'gt_ripple_vs_edge_distance.csv', drow)
    flat = dist >= FAR_PX
    # roughness of the unfiltered GT inside the flat parts (slow thickness variation), per side
    rough = {s: float(native_at_nodes[flat & c].std()) for s, c in (('gap', ~gold_nat), ('gold', gold_nat))}
    main_v = variants[0][0]
    ripple = dict(overshoot_gap_rad=ov[main_v]['gap']['overshoot_rad'], overshoot_gold_rad=ov[main_v]['gold']['overshoot_rad'],
                  overshoot_max_rad=max(ov[main_v]['gap']['overshoot_rad'], ov[main_v]['gold']['overshoot_rad']),
                  near_extreme_gap_rad=ov[main_v]['gap']['near_extreme_rad'], near_extreme_gold_rad=ov[main_v]['gold']['near_extreme_rad'],
                  flat_level_gap_rad=ov[main_v]['gap']['flat_level_median_rad'], flat_level_gold_rad=ov[main_v]['gold']['flat_level_median_rad'],
                  step_gold_to_gap_rad=ov[main_v]['gap']['flat_level_median_rad'] - ov[main_v]['gold']['flat_level_median_rad'],
                  unfiltered_overshoot_gap_rad=ov[variants[1][0]]['gap']['overshoot_rad'], unfiltered_overshoot_gold_rad=ov[variants[1][0]]['gold']['overshoot_rad'],
                  ideal_step_overshoot_gap_rad=ov[variants[2][0]]['gap']['overshoot_rad'], ideal_step_overshoot_gold_rad=ov[variants[2][0]]['gold']['overshoot_rad'],
                  ideal_softstep_overshoot_gap_rad=ov[variants[3][0]]['gap']['overshoot_rad'], ideal_softstep_overshoot_gold_rad=ov[variants[3][0]]['gold']['overshoot_rad'],
                  flat_rms_filtered_minus_unfiltered_rad=float(np.sqrt(np.mean(diff[flat] ** 2))),
                  near_rms_filtered_minus_unfiltered_rad=float(np.sqrt(np.mean(diff[dist <= NEAR_PX] ** 2))),
                  unfiltered_flat_std_gap_rad=rough['gap'], unfiltered_flat_std_gold_rad=rough['gold'],
                  fraction_of_field_with_flat_pixels=float(flat.mean()), fraction_of_field_within_3px=float((dist <= NEAR_PX).mean()),
                  nominal_gold_phase_rad=float(-k * meta['au_delta'] * t_au), nominal_membrane_phase_rad=float(-k * meta['membrane_delta'] * t_mem))
    ripple['overshoot_fraction_of_step'] = ripple['overshoot_max_rad'] / ripple['step_gold_to_gap_rad']
    for kk, v in ripple.items():
        frag.add(f'gt_ripple.ref_star.{kk}', v, '1' if 'fraction' in kk else 'rad', [str(T_R), str(OUT / 'gt_ripple_vs_edge_distance.csv')],
                 estimator_id='phantom.gt_ripple', note='116 nm grid, reference star; edge = 0.5 contour of the resampled occupancy; flat level = median at >= 7 px')
    summary['ripple'] = ripple
    summary['ripple_sanity_vs_plan_evidence'] = dict(evidence=dict(gap_extreme=EVID['gap_extreme'], gold_extreme=EVID['gold_extreme'], flat=EVID['flat'], overshoot=EVID['overshoot']),
                                                     note='plan evidence used the centre row of Figure_03 ref_gt_phase; here the whole field')
    np.savez_compressed(ARRAYS / 'gt_ripple_ref_star.npz', gt_116_filtered=gp, gt_unfiltered_at_nodes=native_at_nodes, ideal_step_116=step116,
                        ideal_softstep_116=soft116, occupancy_116=a['occupancy'], edge_pixels=edge, edge_distance_px=dist, x_um=ec.GRID146, z_um=ec.GRID146)

    # B2. phase modulation of the thickness roughness, from the GT maps and forward configuration only.
    # The forward model sets
    #   t_Au = t0_Au * occupancy * (1 + f_Au * field_Au),   t_mem = t0_mem * (1 + f_mem * field_mem)
    # (build_object_grid of the simulator; f = sample.<layer>.thickness_rms_fraction, fields of zero mean and unit
    # standard deviation over the whole object grid).  The roughness phase is therefore
    #   dphi = phase(GT) - phase(same occupancy, nominal thicknesses).
    # It is evaluated with the regions of the GT ripple above (116 nm grid of 146 x 146 nodes; gold = occupancy > 0.5;
    # edge = 0.5 contour; Euclidean pixel distance; near <= 3 px; flat >= 7 px), in two variants:
    #   filt116  : dphi on the native common field passed through the same weights() resampling filter (linear in
    #              dphi), i.e. the roughness content of the 116 nm GT that is displayed and used in all 116 nm metrics;
    #   nodes116 : unfiltered dphi sampled bilinearly at the 116 nm nodes (no anti-alias filter).
    # rms is taken about zero (deviation from the roughness-free phase); std is taken about the mean of the region.
    T_Q = OUT / 'roughness_phase_rms.csv'; qrow = []; rough_summary = {}; nominal = None

    def qstats(v):
        v = np.asarray(v, float)
        if v.size == 0:
            return None
        return dict(rms_rad=float(np.sqrt(np.mean(v ** 2))), std_rad=float(v.std()), mean_rad=float(v.mean()), max_abs_rad=float(np.max(abs(v))))

    for key, desc, ids in OBJECTS:
        res_o = keep[key]['res']; run_o = runs[keep[key]['run']]; d_o = res_o['d']; truth_o = res_o['truth']; a_o = res_o['arrays']
        meta_o = truth_o['meta']; k_o = 2 * np.pi / meta_o['wavelength_m']
        cfg_o = yaml.safe_load(Path(run_o['forward_config']).read_text()); sg = cfg_o['sample']['gold']; sm = cfg_o['sample']['membrane']
        t0_au = float(sg['thickness_nm']) * 1e-9; t0_mem = float(sm['thickness_nm']) * 1e-9
        f_au = float(sg['thickness_rms_fraction']); f_mem = float(sm['thickness_rms_fraction'])
        nom = dict(gold_thickness_rms_fraction=f_au, membrane_thickness_rms_fraction=f_mem,
                   gold_corr_len_um=float(sg['corr_len_um']), membrane_corr_len_um=float(sm['corr_len_um']),
                   gold_phase_rms_nominal_rad=float(f_au * k_o * meta_o['au_delta'] * t0_au),
                   membrane_phase_rms_nominal_rad=float(f_mem * k_o * meta_o['membrane_delta'] * t0_mem))
        if nominal is None:
            nominal = nom
        assert nom == nominal, (key, nom, nominal)          # the four objects share the roughness model inputs

        def nominal_phase(occupancy):
            return -k_o * (meta_o['au_delta'] * t0_au * occupancy + meta_o['membrane_delta'] * t0_mem)
        resamp_o = ec.resampler(d_o['x_m'] * 1e6, d_o['z_m'] * 1e6)
        dphi_native = truth_o['phase'] - nominal_phase(truth_o['occupancy'])
        filt = resamp_o(dphi_native)
        t116_o = ec.load_truth(run_o['truth_path'], ec.GRID146 * 1e-6, ec.GRID146 * 1e-6, run_o['forward_config']); assert t116_o['valid'].all()
        nodes = t116_o['phase'] - nominal_phase(t116_o['occupancy'])
        # cross-check of the linear route: 116 nm GT minus the roughness-free phase taken through the phasor route
        soft_o = ec.phasefield(resamp_o(np.exp(1j * nominal_phase(truth_o['occupancy']))))[0]
        phasor_std = float((a_o['gt_phase'] - soft_o).std()); assert abs(phasor_std - float(filt.std())) < 2e-4, (key, phasor_std, float(filt.std()))
        # realized fractional thickness roughness of saved maps (whole saved crop; unit std holds over the whole grid)
        with h5py.File(run_o['truth_path'], 'r') as h:
            gt_m = np.asarray(h['gold_thickness_m'], float); mt_m = np.asarray(h['membrane_thickness_m'], float); sm_m = np.asarray(h['soft_mask'], float)
        full_gold = sm_m > 0.999
        frac_au = float((gt_m[full_gold] / (t0_au * sm_m[full_gold]) - 1).std()); frac_mem = float((mt_m / t0_mem - 1).std())
        rough_summary[key] = dict(run_id=keep[key]['run'], saved_map_gold_thickness_fraction_std=frac_au, saved_map_membrane_thickness_fraction_std=frac_mem,
                                  phasor_route_field_std_rad=phasor_std, n_native_pixels=int(dphi_native.size))
        srcq = [str(T_Q)]
        frag.add(f'roughness.{key}.saved_map.gold_thickness_fraction_std', frac_au, '1', srcq,
                 note=f'{desc}; std of t_Au/(t0 * occupancy) - 1 over the pixels of the saved truth map with occupancy > 0.999; config value {f_au}')
        frag.add(f'roughness.{key}.saved_map.membrane_thickness_fraction_std', frac_mem, '1', srcq,
                 note=f'{desc}; std of t_mem/t0 - 1 over the saved truth map; config value {f_mem}')
        for vname, arr, occ_v in (('filt116', filt, a_o['occupancy']), ('nodes116', nodes, t116_o['occupancy'])):
            gold_v, _, dist_v = edge_distance(occ_v)
            regions = (('field', np.ones_like(gold_v, bool)), ('gold', gold_v), ('gap', ~gold_v),
                       ('gold_flat', gold_v & (dist_v >= FAR_PX)), ('gap_flat', ~gold_v & (dist_v >= FAR_PX)),
                       ('gold_near', gold_v & (dist_v <= NEAR_PX)), ('gap_near', ~gold_v & (dist_v <= NEAR_PX)))
            for rname, m_ in regions:
                s = qstats(arr[m_]); npx = int(m_.sum())
                qrow.append(dict(object=key, run_id=keep[key]['run'], variant=vname, region=rname, n_pixels=npx, area_fraction=float(m_.mean()),
                                 **(s or dict(rms_rad=None, std_rad=None, mean_rad=None, max_abs_rad=None)),
                                 definition=('roughness phase = GT phase - phase of the same occupancy with nominal thicknesses; '
                                             + ('same weights() filter as the 116 nm GT' if vname == 'filt116' else 'unfiltered, bilinear at the 116 nm nodes')
                                             + '; regions as in gt_ripple.csv (gold = occupancy > 0.5, edge = 0.5 contour, near <= 3 px, flat >= 7 px)')))
                if s is None:
                    continue
                for q, v in s.items():
                    frag.add(f'roughness.{key}.{vname}.{rname}.{q}', v, 'rad', srcq,
                             note=f'{desc}; model quantity (GT maps and forward config only); {npx} pixels of the 146 x 146, 116 nm grid; '
                                  + ('roughness phase passed through the resampling filter of the 116 nm GT; ' if vname == 'filt116' else 'unfiltered roughness phase at the 116 nm nodes; ')
                                  + 'regions as for gt_ripple (gold = occupancy > 0.5; near <= 3 px and flat >= 7 px from the 0.5 contour); '
                                  + ('rms about zero, i.e. about the roughness-free phase' if q == 'rms_rad' else 'std about the mean of the region' if q == 'std_rad' else q)
                                  + '; current roughness map of this object (conditional on its rng_seed)')
        rough_summary[key].update({f'{r["variant"]}.{r["region"]}': dict(n=r['n_pixels'], rms=r['rms_rad'], std=r['std_rad']) for r in qrow if r['object'] == key})
    for q, v in nominal.items():
        frag.add(f'roughness.model.{q}', v, 'rad' if q.endswith('_rad') else 'um' if q.endswith('_um') else '1', [str(T_Q)],
                 note='model input (forward config sample.gold / sample.membrane, identical for the four objects)' if not q.endswith('_rad') else
                      'nominal value = thickness_rms_fraction x |nominal phase of the full layer| (500 nm Au, 200 nm SiNx at 9.25 keV); '
                      'the realized value in an evaluation field differs because the unit-std normalization is over the whole object grid')
    write_csv(T_Q, qrow)
    summary['roughness_model'] = nominal; summary['roughness'] = rough_summary

    # C. region masks on the native grid
    T_M = OUT / 'phantom_region_masks.csv'; mrow = []; mask_summary = {}
    st = ndi.generate_binary_structure(2, 1)
    for key, _, ids in OBJECTS[1:] + OBJECTS[:1]:
        rid = ids[0]; run = runs[rid]
        row0, a, truth = ec.native_c297_individual(run['full']['path'], run['truth_path'], run['forward_config'])
        n = a['gt_phase'].shape[0]
        # The primary masks are computed on the whole field and then cropped to the 297 x 297 evaluation window,
        # so that they are a property of the GT and not of the window position.  The GT is sampled on the window
        # plus MARGIN native pixels on every side: with the 4-connected (or 3 x 3) element an n-fold dilation
        # reaches at most n pixels and the central difference one more, so for n <= 6 any margin >= 7 gives
        # exactly the whole-field masks.  Dilation inside the window (edge core cropped first) is kept as a
        # sensitivity variant.
        MARGIN = 12
        with h5py.File(run['full']['path'], 'r') as h:
            xx = h['object_x_m'][:]; zz = h['object_z_m'][:]
        cx = int(np.argmin(abs(xx))); cz = int(np.argmin(abs(zz))); half = (n - 1) // 2; M1 = MARGIN + 1
        xe = xx[cx - half - M1:cx + half + M1 + 1]; ze = zz[cz - half - M1:cz + half + M1 + 1]
        assert len(xe) == len(ze) == n + 2 * M1
        assert np.allclose(xe[M1:-M1] * 1e6, a['x_um'], atol=1e-9) and np.allclose(ze[M1:-M1] * 1e6, a['z_um'], atol=1e-9)
        te = ec.load_truth(run['truth_path'], xe, ze, run['forward_config']); assert te['valid'].all()
        ph = te['phase']
        # window + MARGIN
        gz = (ph[2:, 1:-1] - ph[:-2, 1:-1]) / 2; gx = (ph[1:-1, 2:] - ph[1:-1, :-2]) / 2; grad_e = np.hypot(gx, gz)
        win = (slice(MARGIN, -MARGIN), slice(MARGIN, -MARGIN)); grad = grad_e[win]
        # the chain's GT phase gives the same interior gradient
        chk = np.hypot(*np.gradient(a['gt_phase']))[1:-1, 1:-1]
        assert float(np.max(abs(chk - grad[1:-1, 1:-1]))) < 1e-9
        assert float(np.max(abs(te['occupancy'][M1:-M1, M1:-M1] - truth['occupancy']))) < 1e-12
        core_e = grad_e > GRAD_THR; core = core_e[win]; occ = truth['occupancy'] > .5; ev = a['mask']
        store = dict(edge_core=core, occupancy_gt_0p5=occ, evaluation_mask=ev, x_um=a['x_um'], z_um=a['z_um'], grad_rad_per_px=grad.astype(np.float32))

        def rows3(edge_, role, it):
            interior = ~edge_ & occ; background = ~edge_ & ~occ
            assert (edge_.astype(int) + interior + background == 1).all()
            for name, m in (('edge', edge_), ('interior', interior), ('background', background)):
                mrow.append(dict(object=key, run_id=rid, grid='native C297', pixel_nm=float(a['pixel_nm']), n_side=n, dilation_iterations=it,
                                 prereg_role=role, region=name, n_pixels=int(m.sum()),
                                 area_fraction=float(m.mean()), n_pixels_in_evaluation_mask=int((m & ev).sum()),
                                 area_fraction_in_evaluation_mask=float((m & ev).sum() / ev.sum()),
                                 edge_core_fraction=float(core.mean()), occupancy_gt_0p5_fraction=float(occ.mean()),
                                 evaluation_mask_coverage=float(ev.mean()), pixels_differing_from_primary=None))
            return (('edge', edge_), ('interior', interior), ('background', background))
        for it in (2, 4, 6):
            # whole field, then cropped (primary)
            edge_ = ndi.binary_dilation(core_e, structure=st, iterations=it)[win]
            reg3 = rows3(edge_, 'primary' if it == 2 else 'sensitivity', it)
            store[f'edge_dil{it}'] = edge_; store[f'interior_dil{it}'] = reg3[1][1]; store[f'background_dil{it}'] = reg3[2][1]
            for name, m in reg3:
                if key != 'ref_star':
                    frag.add(f'region_mask.{key}.dil{it}.{name}.area_fraction', float(m.mean()), '1', [str(T_M)], estimator_id='phantom.error_region_decomposition',
                             note=f'native C297, {"primary" if it == 2 else "sensitivity"}; gradient and dilation on the whole field, then cropped to the '
                                  'evaluation window (amendment A-18); GT-only (no reconstruction error is used)')
        for it in (2, 4, 6):
            # dilation inside the window (sensitivity)
            edge_w = ndi.binary_dilation(core, structure=st, iterations=it)
            reg3 = rows3(edge_w, 'sensitivity (A-18): dilation inside the 297 x 297 window (primary of this table before A-18)', it)
            store[f'edge_windowdil_dil{it}'] = edge_w
            mrow[-1]['pixels_differing_from_primary'] = mrow[-2]['pixels_differing_from_primary'] = mrow[-3]['pixels_differing_from_primary'] = \
                int((edge_w != store[f'edge_dil{it}']).sum())
            for name, m in reg3:
                if key != 'ref_star':
                    frag.add(f'region_mask.{key}.windowdil_dil{it}.{name}.area_fraction', float(m.mean()), '1', [str(T_M)],
                             estimator_id='phantom.error_region_decomposition',
                             note='native C297, sensitivity variant (amendment A-18): edge core cropped to the window, dilation inside the window; '
                                  'this was the primary of this table before A-18; GT-only')
        # Not prespecified: the 3 x 3 (8-connected) element, 2 iterations; only this element reproduces the region areas
        # of the earlier quick estimate.
        # whole field, then cropped
        edge8 = ndi.binary_dilation(core_e, structure=np.ones((3, 3), bool), iterations=2)[win]
        store['edge_box3x3_dil2_not_preregistered'] = edge8
        for name, m in rows3(edge8, 'not preregistered: 3x3 element (reproduces the plan evidence)', 2):
            if key != 'ref_star':
                frag.add(f'region_mask.{key}.box3x3_dil2.{name}.area_fraction', float(m.mean()), '1', [str(T_M)],
                         note='NOT preregistered (3 x 3 element); shown only because it reproduces the areas of the plan evidence; '
                              'whole field then cropped (amendment A-18)')
        # cross-check with the independent whole-field masks of phantom_frc_regions.py, if present
        pr = OUT.parent / 'phantom-rank' / 'phantom_region_masks.csv'
        if pr.exists() and key in ('cellular', 'curvilinear'):
            import csv as _csv
            with open(pr, encoding='utf-8') as f:
                for q in _csv.DictReader(f):
                    if q['object'] == key and q['definition'].endswith('(whole-field gradient, cropped)'):
                        it = int(q['dilation_iterations'])
                        for name in ('edge', 'interior', 'background'):
                            mine = [r['area_fraction'] for r in mrow if r['object'] == key and r['dilation_iterations'] == it and r['region'] == name
                                    and r['prereg_role'] in ('primary', 'sensitivity')][0]
                            assert abs(mine - float(q[name + '_area_fraction'])) < 1e-12, (key, it, name, mine, q[name + '_area_fraction'])
            summary.setdefault('region_mask_crosscheck_phantom_rank', {})[key] = 'whole-field masks agree with phantom-rank/phantom_region_masks.csv to 1e-12 (dilations 2, 4, 6)'
        np.savez_compressed(ARRAYS / f'region_masks_{key}_native_C297.npz', **store)
        mask_summary[key] = {r['region']: r['area_fraction'] for r in mrow if r['object'] == key and r['prereg_role'] == 'primary'}
        mask_summary[key].update({'box3x3_' + r['region']: r['area_fraction'] for r in mrow if r['object'] == key and r['prereg_role'].startswith('not')})
        mask_summary[key]['edge_core'] = float(core.mean())
        mask_summary[key]['evaluation_mask_coverage'] = float(ev.mean()); mask_summary[key]['gt_identical_across_seeds'] = None
        for other in ids[1:]:                                           # the masks do not depend on the realization
            r2 = runs[other]; _, a2, _ = ec.native_c297_individual(r2['full']['path'], r2['truth_path'], r2['forward_config'])
            mask_summary[key]['gt_identical_across_seeds'] = bool(np.max(abs(a2['gt_phase'] - a['gt_phase'])) < 1e-12)
    write_csv(T_M, mrow)
    summary['region_masks'] = mask_summary
    summary['region_mask_sanity_vs_plan_evidence'] = dict(evidence={k: v for k, v in EVID.items() if 'area' in k},
                                                          note='plan evidence: quick calculation on the Figure_06 arrays with a +/-2 pixel widening')
    summary['substitute_ring'] = {r['object']: {k: r[k] for k in ('ratio_36_over_16', 'substitute_needed', 'substitute_ring', 'substitute_period_center_nm',
                                                                  'substitute_ratio', 'n_bandF_rings_at_or_above_0p05', 'max_ratio_in_bandF', 'argmax_ratio_in_bandF',
                                                                  'BAND_F_over_BAND_C', 'rank_of_ring36_in_bandF_descending')} for r in srow}
    summary['gt_identity'] = gt_identity
    summary['registry_entries'] = frag.write()
    summary['inputs'] = sorted(set(map(str, inputs)))
    summary['outputs'] = [str(T_P), str(T_S), str(T_R), str(T_Q), str(OUT / 'gt_ripple_vs_edge_distance.csv'), str(T_M), str(OUT / 'gt_identity_checks.csv'), str(ARRAYS)]
    (OUT / 'gt_only_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float) + '\n')
    print(json.dumps({k: summary[k] for k in ('substitute_ring', 'ripple', 'roughness_model', 'roughness', 'region_masks', 'gt_identity', 'registry_entries')}, indent=1, default=float))
    for r in rrow:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ('variant',)}, r['variant'][:40])
    for r in drow:
        print(r)
    return 0


if __name__ == '__main__':
    sys.exit(main())
