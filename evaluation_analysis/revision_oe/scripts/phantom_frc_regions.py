"""Half-data FRC of the two phantoms and the extended-scan star, and the error by region (Sec. 3.4).

Part A: FRC-A (raw) and FRC-B (3-bin) crossings of the 7 first-analysis pairs on the central 146 x 146, 116 nm
grid; the native grid, a 210-pixel region and the star regions M0-M7 are sensitivity analyses.
Part B: for the four full reconstructions of each phantom, the squared phase error is split into edge zone
(GT phase gradient > 0.05 rad/pixel, dilated twice with the 4-connected element), interior and background,
before and after registration (REG-A).  Outputs are CSV tables and a JSON file of named values.
Run as:  python phantom_frc_regions.py [--reuse-registration]
"""
from phantom_rank_common import *   # noqa: F401,F403  (sets thread limits before numpy)
import datetime
import json
import time

import numpy as np
from scipy.ndimage import binary_dilation, generate_binary_structure

from evalchain import _v_evaluate_revision as rev

SCRIPT = str(Path(__file__).resolve())
OBJECTS = [('cellular', 'N1', 'b30_N1_cells_d120_mid', (1, 2), 16),
           ('curvilinear', 'N2', 'b30_N2_curves_d120_mid', (1, 2), 17),
           ('extended_star', 'B30_star', 'b30_star_d120_mid', (1, 2, 3), 18)]
REC = ec.RECORDED
SENS = ec.paths.FINAL / 'tables/sensitivity.csv'
REGION_METRICS = ec.paths.FINAL / 'revision/tables/region_metrics.csv'
COARSE_STEP_NM = 11.6; COARSE_HALF = 36          # +-417.6 nm, 73 x 73 coarse grid
FINE_HALF_NM = 11                                 # integer-nm offsets -11..+11 around the coarse optimum
GRAD_THRESHOLD = 0.05; DILATIONS = (2, 4, 6)
COH_MASKS = ec.ANALYSIS / 'coherence/phantom_region_masks.csv'    # same masks, computed independently


# Part A: FRC
def frc_rows(checks):
    runs = {r['run_id']: r for r in ec.load_inventory()}
    rec_all = {r['run_id']: r for r in read_csv(REC['all_final_metrics'])}
    rec_sens = {(r['run_id'], r['variant']): r for r in read_csv(SENS) if r['kind'] == 'sampling_roi'}
    rec_reg = {(r['run_id'], r['region_id']): r for r in read_csv(REGION_METRICS)
               if r['variant'] == 'A_triplet' and r['sampling'] == 'matched116_R103'}
    rows = []; curves = []; inputs = []
    for obj, ds, arm, seeds, cond in OBJECTS:
        for seed in seeds:
            rid = f'{arm}/seed{seed}'; run = runs[rid]
            res = ec.evaluate_triplet_116(run); row = res['row']; d = res['d']; truth = res['truth']
            inputs += [run[k]['path'] for k in ('full', 'even', 'odd')] + [run['truth_path']]
            ident = dict(object=obj, dataset=ds, condition_number=cond, seed=seed, run_id=rid, label=LABEL, engine=ENGINE)
            fx = ec.fixed_ring_values(res['f'])
            base = dict(**ident, region='C146', grid='matched116_C146', role='main (prereg 4.12)', pixel_nm=116.0, n_px=146,
                        illumination25_coverage=row['illumination25_coverage'], frc_eligible=row['frc_eligible'],
                        rmse_full_rad=row['rmse_circ_rad'], mae_full_rad=row['mae_circ_rad'])
            for key in ('raw', 'ma3', 'ma5', 'ma7'):
                base.update(crossing_fields(res['cuts'][key], row['frc_eligible'], key + '_'))
            base.update(RING_16=fx['RING_16'], RING_16_halfbit=fx['RING_16_halfbit'], RING_36=fx['RING_36'], RING_36_halfbit=fx['RING_36_halfbit'],
                        BAND_C=fx['BAND_C'], BAND_F=fx['BAND_F'], C_GT_16=float(res['gf']['signed'][ec.RING_16]),
                        C_GT_36=float(res['gf']['signed'][ec.RING_36]))
            rows.append(base)
            # Check against the table of the original submission
            rec = rec_all[rid]; src = REC['all_final_metrics']
            checks.num(rid, 'C146 rmse_circ_rad', rec['rmse_circ_rad'], row['rmse_circ_rad'], 1e-9, src)
            for key in ('raw', 'ma3', 'ma5', 'ma7'):
                checks.num(rid, f'C146 frc_{key}_nm', rec[f'frc_{key}_nm'], base[key + '_nm'], 0.02, src)
                checks.text(rid, f'C146 frc_{key}_legacy_status', rec[f'frc_{key}_legacy_status'], base[key + '_status'], src)
            checks.num(rid, 'C146 half_frc_930 (RING-16)', rec['half_frc_930'], fx['RING_16'], 1e-9, src)
            f = res['f']; a = res['arrays']
            for j in range(len(f['signed'])):
                curves.append(dict(**ident, grid='matched116_C146', bin_index=j, frequency_cycles_per_um=float(f['freq_cycles_per_um'][j]),
                                   period_nm=float(1000 / f['freq_cycles_per_um'][j]), frc_raw=float(a['frc_raw'][j]), raw_valid=bool(a['frc_raw_valid'][j]),
                                   frc_ma3=float(a['frc_ma3'][j]) if np.isfinite(a['frc_ma3'][j]) else None, ma3_valid=bool(a['frc_ma3_valid'][j]),
                                   halfbit=float(f['halfbit_nominal'][j]), C_GT=float(res['gf']['signed'][j])))

            # Sensitivity: native grid, centred 297 x 297 window
            mask_n = d['illumination'] >= .25
            native_phase = {role: ec.phase_input(o, mask_n)[0] for role, o in d['objects'].items()}
            native_unit = {role: o / np.maximum(abs(o), 1e-30) for role, o in d['objects'].items()}
            x = d['x_m'] * 1e6; z = d['z_m'] * 1e6
            ix = int(np.argmin(abs(x))); iz = int(np.argmin(abs(z))); sl = (slice(iz - 148, iz + 149), slice(ix - 148, ix + 149))
            ff = ec.calculate_frc(native_phase['even'][sl], native_phase['odd'][sl], d['pixel_nm']); fc, _ = ec.all_crossings(ff)
            g, _ = ec.gt_metrics(native_unit['full'][sl], np.exp(1j * truth['phase'][sl]), mask_n[sl])
            cov = float(mask_n[sl].mean())
            r297 = dict(**ident, region='C297', grid='native_C297', role='sensitivity', pixel_nm=d['pixel_nm'], n_px=297,
                        illumination25_coverage=cov, frc_eligible=cov >= .9, rmse_full_rad=g['rmse_circ_rad'], mae_full_rad=g['mae_circ_rad'])
            for key in ('raw', 'ma3', 'ma5', 'ma7'):
                r297.update(crossing_fields(fc[key], cov >= .9, key + '_'))
            rows.append(r297)
            rs = rec_sens[(rid, 'native_C297')]
            checks.num(rid, 'native C297 frc_ma5_nm', rs['frc_ma5_nm'], r297['ma5_nm'], 0.02, SENS)
            checks.num(rid, 'native C297 rmse_circ_rad', rs['rmse_circ_rad'], g['rmse_circ_rad'], 1e-9, SENS)
            for j in range(len(ff['signed'])):
                y3, v3 = ec.smooth(ff['signed'], ff['valid'], 3)
                curves.append(dict(**ident, grid='native_C297', bin_index=j, frequency_cycles_per_um=float(ff['freq_cycles_per_um'][j]),
                                   period_nm=float(1000 / ff['freq_cycles_per_um'][j]), frc_raw=float(ff['signed'][j]), raw_valid=bool(ff['valid'][j]),
                                   frc_ma3=float(y3[j]) if np.isfinite(y3[j]) else None, ma3_valid=bool(v3[j]), halfbit=float(ff['halfbit_nominal'][j]), C_GT=None))
            rois = ec.fixed_rois(run, d)
            roi = next(r for r in rois if r['roi_id'] == 'C_210')
            if roi['inside_common_grid']:
                ff = ec.calculate_frc(ec.crop(native_phase['even'], roi), ec.crop(native_phase['odd'], roi), d['pixel_nm']); fc, _ = ec.all_crossings(ff)
                g, _ = ec.gt_metrics(ec.crop(native_unit['full'], roi), ec.crop(np.exp(1j * truth['phase']), roi), ec.crop(d['illumination'], roi) >= .25)
                r210 = dict(**ident, region='C210', grid='native_C210', role='sensitivity', pixel_nm=d['pixel_nm'], n_px=210,
                            illumination25_coverage=roi['coverage25'], frc_eligible=bool(roi['eligible']), rmse_full_rad=g['rmse_circ_rad'], mae_full_rad=g['mae_circ_rad'])
                for key in ('raw', 'ma3', 'ma5', 'ma7'):
                    r210.update(crossing_fields(fc[key], bool(roi['eligible']), key + '_'))
                rows.append(r210)
                rs = rec_sens[(rid, 'native_C210')]
                checks.num(rid, 'native C210 frc_ma5_nm', rs['frc_ma5_nm'], r210['ma5_nm'], 0.02, SENS)
            # Sensitivity: the star regions M0-M7 (103 x 103, 116 nm) of the original analysis
            if obj == 'extended_star':
                for reg_id, arr in ec.b30_region_members(run, 'A_triplet').items():
                    g, _, f2, cuts, _ = rev.evaluate_arrays(arr); cov = float(arr['mask'].mean())
                    rr = dict(**ident, region='M' + reg_id[1:], grid='matched116_R103', role='sensitivity', pixel_nm=116.0, n_px=103,
                              illumination25_coverage=cov, frc_eligible=cov >= .9, rmse_full_rad=g['rmse_circ_rad'], mae_full_rad=g['mae_circ_rad'])
                    for key in ('raw', 'ma3'):
                        rr.update(crossing_fields(cuts[key], cov >= .9, key + '_'))
                    rows.append(rr)
                    rc = rec_reg[(rid, reg_id)]
                    checks.num(rid, f'{reg_id} rmse_circ_rad', rc['rmse_circ_rad'], g['rmse_circ_rad'], 1e-9, REGION_METRICS)
                    for key in ('raw', 'ma3'):
                        checks.num(rid, f'{reg_id} frc_{key}_nm', rc[f'frc_{key}_nm'], rr[key + '_nm'], 0.02, REGION_METRICS)
            print('FRC', rid, base['raw_nm'], base['raw_status'], base['ma3_nm'], base['ma3_status'], flush=True)
    for r in rows:
        for key in ('raw', 'ma3', 'ma5', 'ma7'):
            if key + '_status' in r:
                r[key + '_display'] = display_crossing(r[key + '_nm'], r[key + '_rank_class'], r[key + '_bound_nm'], r[key + '_reentry'])
    return rows, curves, inputs


# Part B: region decomposition and REG-A
def shift_matrix(n, delta_px, rows):
    """Rows ``rows`` of the n x n Fourier-shift operator: (S u)(x) = u(x - delta) for a periodic band-limited u."""
    k = np.fft.fftfreq(n); ph = np.exp(-2j * np.pi * k * delta_px)
    return np.fft.ifft(ph[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0)[rows]


def circ_error(s, t_conj, mask):
    """Circular error map with one re-estimated global constant: identical to gt_metrics()."""
    rel = s * t_conj; rel = rel / np.maximum(abs(rel), 1e-30)
    alpha = float(np.angle(np.mean(rel[mask])))
    return np.angle(rel * np.exp(-1j * alpha))


def rmse_of(e, mask):
    v = e[mask]; return float(np.sqrt(np.mean(v * v)))


def reg_a(u, t, sl, mask, pixel_nm):
    """REG-A: shift of the reconstruction (GT fixed) minimising the circular RMSE on the fixed region.

    ``u``: unit phasor on the whole native common field; ``t``: GT phasor on the same field; ``sl``: evaluation
    slices.  Returns the shift (dx, dz) in nm by which the reconstruction is moved, the error map after the shift
    and diagnostics.  Search: +-417.6 nm in 11.6 nm steps, then +-11 nm in 1 nm steps; ties go to the smaller shift.
    """
    nz, nx = u.shape; tc = np.conj(t[sl]); m = mask[sl]

    def scan(offs_z, offs_x):
        sx = [shift_matrix(nx, o / pixel_nm, sl[1]) for o in offs_x]
        out = np.zeros((len(offs_z), len(offs_x)))
        for i, oz in enumerate(offs_z):
            tz = shift_matrix(nz, oz / pixel_nm, sl[0]) @ u
            for j in range(len(offs_x)):
                out[i, j] = rmse_of(circ_error(tz @ sx[j].T, tc, m), m)
        return out

    def best(grid, offs_z, offs_x):
        zz, xx = np.meshgrid(offs_z, offs_x, indexing='ij'); mag = np.hypot(zz, xx)
        cand = np.flatnonzero(grid.ravel() <= grid.min() + 1e-13)
        k = cand[np.argmin(mag.ravel()[cand])]
        return np.unravel_index(k, grid.shape)

    offs = np.arange(-COARSE_HALF, COARSE_HALF + 1) * COARSE_STEP_NM
    coarse = scan(offs, offs); i, j = best(coarse, offs, offs)
    on_boundary = bool(i in (0, len(offs) - 1) or j in (0, len(offs) - 1))
    fz = offs[i] + np.arange(-FINE_HALF_NM, FINE_HALF_NM + 1); fxs = offs[j] + np.arange(-FINE_HALF_NM, FINE_HALF_NM + 1)
    fine = scan(fz, fxs); a, b = best(fine, fz, fxs)
    dz, dx = float(fz[a]), float(fxs[b]); rmin = float(fine[a, b])
    # Set of shifts whose RMSE is within 0.001 rad of the minimum (coarse grid and fine box together)
    zc, xc = np.meshgrid(offs, offs, indexing='ij'); zf, xf = np.meshgrid(fz, fxs, indexing='ij')
    zz = np.r_[zc.ravel(), zf.ravel()]; xx = np.r_[xc.ravel(), xf.ravel()]; rr = np.r_[coarse.ravel(), fine.ravel()]
    near = rr <= rmin + 1e-3
    s = shift_matrix(nz, dz / pixel_nm, sl[0]) @ u @ shift_matrix(nx, dx / pixel_nm, sl[1]).T
    e = circ_error(s, tc, m)
    return dict(dx_nm=dx, dz_nm=dz, magnitude_nm=float(np.hypot(dx, dz)), rmse_after=rmse_of(e, m), mae_after=float(np.mean(abs(e[m]))),
                rmse_zero_shift=float(coarse[COARSE_HALF, COARSE_HALF]), coarse_dx_nm=float(offs[j]), coarse_dz_nm=float(offs[i]),
                coarse_rmse=float(coarse[i, j]), optimum_on_search_boundary=on_boundary,
                tol_dx_min_nm=float(xx[near].min()), tol_dx_max_nm=float(xx[near].max()), tol_dz_min_nm=float(zz[near].min()),
                tol_dz_max_nm=float(zz[near].max()), error=e)


def region_masks(truth, sl):
    """Edge, interior and background masks.  Gradient and dilation are computed on the whole common field and then
    cropped, so every pixel of the window has a true central difference and a complete dilation neighbourhood."""
    gz, gx = np.gradient(truth['phase'])            # central differences in the interior, rad/pixel
    core = np.hypot(gx, gz) > GRAD_THRESHOLD
    st = generate_binary_structure(2, 1); occ = truth['occupancy'] > .5
    out = {}
    for n in DILATIONS:
        edge = binary_dilation(core, structure=st, iterations=n)
        out[n] = dict(edge=edge[sl], interior=(~edge & occ)[sl], background=(~edge & ~occ)[sl])
    # Variant: everything computed inside the 297 x 297 crop only
    gz, gx = np.gradient(truth['phase'][sl]); core_c = np.hypot(gx, gz) > GRAD_THRESHOLD
    edge_c = binary_dilation(core_c, structure=st, iterations=2)
    # Variant outside the analysis plan: 3 x 3 (8-connected) element, 2 iterations.  An earlier preliminary scan
    # (edge zone 32 % / 47 % of the field) is reproduced by this element, not by the prespecified 4-connected one.
    edge8 = binary_dilation(core, structure=np.ones((3, 3), bool), iterations=2)
    v8 = dict(edge=edge8[sl], interior=(~edge8 & occ)[sl], background=(~edge8 & ~occ)[sl])
    # Variant of the boundary handling used by the independent mask computation: gradient on the whole field, edge
    # core cropped to the 297 x 297 window, dilation inside the window, so core pixels just outside do not contribute.
    item7 = {}
    for n in DILATIONS:
        e7 = binary_dilation(core[sl], structure=st, iterations=n)
        item7[n] = dict(edge=e7, interior=~e7 & occ[sl], background=~e7 & ~occ[sl])
    return out, dict(edge=edge_c, interior=~edge_c & occ[sl], background=~edge_c & ~occ[sl]), core[sl], v8, item7


def decompose(e, mask, regions):
    tot = float(np.sum(e[mask] ** 2)); npx = int(mask.sum()); rows = []
    for name in ('edge', 'interior', 'background'):
        r = regions[name] & mask; n = int(r.sum()); sq = float(np.sum(e[r] ** 2))
        af = n / npx; sf = sq / tot
        rows.append(dict(region=name, area_fraction=af, squared_error_fraction=sf, concentration_ratio=(sf / af if af > 0 else None),
                         region_rmse_rad=(float(np.sqrt(sq / n)) if n else None), region_pixels=n))
    return rows


def decomposition(checks, reuse=False):
    runs = {r['run_id']: r for r in ec.load_inventory()}
    rec_native = read_csv(REC['native_gt_metrics'])
    rec_masks = read_csv(COH_MASKS) if COH_MASKS.exists() else []
    reg_rows = []; dec_rows = []; null_rows = []; mask_rows = []; inputs = []
    old_reg = {}
    if reuse:
        # --reuse-registration: the REG-A scans (about 20 min) are not repeated; the optimum of an earlier full run
        # is re-applied and its RMSE must agree to 1e-12 rad.
        old_reg = {(r['object'], r['image']): r for r in read_csv(OUT / 'phantom_registration_regA.csv')}
        null_rows = read_csv(OUT / 'phantom_registration_N1_null.csv')
    for obj, ds, arm, seeds, cond in OBJECTS[:2]:
        members = {}; ref = None
        for seed in seeds:
            run = runs[f'{arm}/seed{seed}']; d = ec.load_triplet(run)
            if ref is None:
                ref = d; x = d['x_m']; z = d['z_m']
                truth = ec.load_truth(run['truth_path'], x, z, run['forward_config']); assert truth['valid'].all()
                ix = int(np.argmin(abs(x))); iz = int(np.argmin(abs(z))); sl = (slice(iz - 148, iz + 149), slice(ix - 148, ix + 149))
                mask = (d['illumination'] >= .25) & truth['valid']; assert mask[sl].all()
            else:
                assert np.array_equal(d['x_m'], x) and np.array_equal(d['z_m'], z), 'common fields of the seeds differ'
                t2 = ec.load_truth(run['truth_path'], x, z, run['forward_config'])
                assert np.array_equal(t2['phase'], truth['phase']), 'GT differs between seeds'
            members[('A', seed)] = d['objects']['full'] / np.maximum(abs(d['objects']['full']), 1e-30)
            ob, _ = ec.read_object(run['B_full'], x, z)
            members[('B', seed)] = ob / np.maximum(abs(ob), 1e-30)
            inputs += [run['full']['path'], run['B_full']['path'], run['truth_path']]
        px = ref['pixel_nm']; t = np.exp(1j * truth['phase'])
        regions, regions_crop, core, regions8, regions7 = region_masks(truth, sl)
        for n in DILATIONS:
            mask_rows.append(dict(object=obj, definition=f'dilation {n} (whole-field gradient, cropped)', gradient_threshold_rad_per_px=GRAD_THRESHOLD,
                                  dilation_iterations=n, edge_core_fraction=float(core.mean()),
                                  **{k + '_area_fraction': float(v.mean()) for k, v in regions[n].items()}, label=LABEL))
        mask_rows.append(dict(object=obj, definition='NOT preregistered: 3 x 3 element, 2 iterations (reproduces the plan evidence)',
                              gradient_threshold_rad_per_px=GRAD_THRESHOLD, dilation_iterations=2, edge_core_fraction=float(core.mean()),
                              **{k + '_area_fraction': float(v.mean()) for k, v in regions8.items()}, label=LABEL))
        for n in DILATIONS:
            mask_rows.append(dict(object=obj, definition=f'dilation {n} (whole-field gradient, dilation inside the 297 x 297 window; reading of prereg 8.1 item 7)',
                                  gradient_threshold_rad_per_px=GRAD_THRESHOLD, dilation_iterations=n, edge_core_fraction=float(core.mean()),
                                  **{k + '_area_fraction': float(v.mean()) for k, v in regions7[n].items()},
                                  pixels_differing_from_main=int((regions7[n]['edge'] != regions[n]['edge']).sum()), label=LABEL))
        for q in rec_masks:
            # The independent table labels the whole-field masks 'primary'/'sensitivity' and the
            # window-dilation masks with a longer 'sensitivity (...)' role.
            if q['object'] == obj and q['prereg_role'] in ('primary', 'sensitivity'):
                checks.num(f'{obj} region mask', f"{q['region']} area fraction, dilation {q['dilation_iterations']}, whole-field definition (A-18; independent computation of prereg 8.1 item 7)",
                           q['area_fraction'], float(regions[int(q['dilation_iterations'])][q['region']].mean()), 1e-12, COH_MASKS)
            elif q['object'] == obj and q['prereg_role'].startswith('sensitivity (A-18)'):
                checks.num(f'{obj} region mask', f"{q['region']} area fraction, dilation {q['dilation_iterations']}, window-dilation reading (independent computation of prereg 8.1 item 7)",
                           q['area_fraction'], float(regions7[int(q['dilation_iterations'])][q['region']].mean()), 1e-12, COH_MASKS)
        mask_rows.append(dict(object=obj, definition='dilation 2 (gradient and dilation inside the 297 x 297 crop only)',
                              gradient_threshold_rad_per_px=GRAD_THRESHOLD, dilation_iterations=2, edge_core_fraction=None,
                              **{k + '_area_fraction': float(v.mean()) for k, v in regions_crop.items()},
                              pixels_differing_from_main=int((regions_crop['edge'] != regions[2]['edge']).sum()), label=LABEL))

        # Mean images: phasor of the pixelwise mean phase relative to the first member, on the whole common field
        def mean_phasor(keys):
            u1 = members[keys[0]]; acc = np.zeros(u1.shape)
            for k in keys[1:]:
                rel = members[k] * np.conj(u1); beta = np.angle(np.mean(rel[mask])); acc += np.angle(rel * np.exp(-1j * beta))
            return u1 * np.exp(1j * acc / len(keys))
        images = [(f'{a} seed{s}', a, 'individual', 1, members[(a, s)]) for a in ('A', 'B') for s in seeds]
        images += [(f'mean of {a} (n=2)', a, 'all_' + a, 2, mean_phasor([(a, s) for s in seeds])) for a in ('A', 'B')]

        # Null test N1 of the registration: recover a known shift of the ground truth
        for a_nm, direction in ([] if reuse else [(v, 'x') for v in (14.25, 57.0, 116.0)] + [(v, 'diagonal') for v in (28.5, 104.0)]):
            sx_true, sz_true = (a_nm, 0.0) if direction == 'x' else (a_nm, a_nm)
            k = np.fft.fftfreq(t.shape[1]); kz = np.fft.fftfreq(t.shape[0])
            fake = np.fft.ifft2(np.fft.fft2(t) * np.exp(-2j * np.pi * (kz[:, None] * sz_true / px + k[None, :] * sx_true / px)))
            r = reg_a(fake, t, sl, mask, px)
            null_rows.append(dict(object=obj, test='N1', direction=direction, imposed_dx_nm=sx_true, imposed_dz_nm=sz_true,
                                  recovered_dx_nm=r['dx_nm'], recovered_dz_nm=r['dz_nm'], error_dx_nm=r['dx_nm'] + sx_true, error_dz_nm=r['dz_nm'] + sz_true,
                                  rmse_before_rad=r['rmse_zero_shift'], rmse_after_rad=r['rmse_after'], label=LABEL,
                                  note='diagonal = the same shift on both axes; search resolution 1 nm'))
            print('N1', obj, direction, a_nm, r['dx_nm'], r['dz_nm'], r['rmse_after'], flush=True)

        for name, armk, group, nmem, u in images:
            e0 = circ_error(u[sl], np.conj(t[sl]), mask[sl]); rm0 = rmse_of(e0, mask[sl]); mae0 = float(np.mean(abs(e0[mask[sl]])))
            if group == 'individual':
                seed = int(name[-1])
                rec = next(r for r in rec_native if r['dataset'] == ds and r['arm'] == armk and r['group'] == 'individual' and int(r['seed']) == seed)
            else:
                rec = next(r for r in rec_native if r['dataset'] == ds and r['arm'] == armk and r['group'] == group)
            tol = 1e-9 if group == 'individual' else 1e-6
            checks.num(f'{obj} {name}', 'native C297 rmse_circ_rad (zero shift)', rec['rmse_circ_rad'], rm0, tol, REC['native_gt_metrics'])
            checks.num(f'{obj} {name}', 'native C297 mae_circ_rad (zero shift)', rec['mae_circ_rad'], mae0, tol, REC['native_gt_metrics'])
            ident = dict(object=obj, dataset=ds, image=name, arm=armk, n_realizations=nmem, grid='native_C297', label=LABEL, engine=ENGINE)
            if reuse:
                o = old_reg[(obj, name)]; dz = float(o['applied_dz_nm']); dx = float(o['applied_dx_nm'])
                s_ = shift_matrix(u.shape[0], dz / px, sl[0]) @ u @ shift_matrix(u.shape[1], dx / px, sl[1]).T
                e_ = circ_error(s_, np.conj(t[sl]), mask[sl])
                r = dict(error=e_, rmse_after=rmse_of(e_, mask[sl]), dx_nm=dx, dz_nm=dz)
                assert abs(r['rmse_after'] - float(o['rmse_after_rad'])) < 1e-12 and abs(rm0 - float(o['rmse_before_rad'])) < 1e-12, (obj, name)
                def conv(k, v):
                    if v in ('True', 'False'):
                        return v == 'True'
                    if k == 'n_realizations':
                        return int(v)
                    try:
                        return float(v)
                    except ValueError:
                        return v
                reg_rows.append({k: conv(k, v) for k, v in o.items()})
            else:
                r = reg_a(u, t, sl, mask, px)
                assert abs(r['rmse_zero_shift'] - rm0) < 1e-12
            if not reuse:
              reg_rows.append(dict(**ident, estimator='REG-A', applied_dx_nm=r['dx_nm'], applied_dz_nm=r['dz_nm'], shift_magnitude_nm=r['magnitude_nm'],
                                 shift_magnitude_native_px=r['magnitude_nm'] / px, rmse_before_rad=rm0, rmse_after_rad=r['rmse_after'],
                                 rmse_change_rad=r['rmse_after'] - rm0, mae_before_rad=mae0, mae_after_rad=r['mae_after'],
                                 coarse_dx_nm=r['coarse_dx_nm'], coarse_dz_nm=r['coarse_dz_nm'], optimum_on_search_boundary=r['optimum_on_search_boundary'],
                                 within_0p001rad_dx_min_nm=r['tol_dx_min_nm'], within_0p001rad_dx_max_nm=r['tol_dx_max_nm'],
                                 within_0p001rad_dz_min_nm=r['tol_dz_min_nm'], within_0p001rad_dz_max_nm=r['tol_dz_max_nm'],
                                 sign_convention='vector by which the reconstruction is moved (GT fixed); the unshifted reconstruction is displaced from GT by the opposite vector',
                                 note='REG-A is an oracle: the RMSE after registration is a lower bound (prereg 4.6)'))
            for state, e, rm in (('unregistered', e0, rm0), ('REG-A', r['error'], r['rmse_after'])):
                for n in DILATIONS:
                    for q in decompose(e, mask[sl], regions[n]):
                        dec_rows.append(dict(**ident, registration=state, definition='main' if n == 2 else 'sensitivity', dilation_iterations=n,
                                             total_rmse_rad=rm, **q))
                    for q in decompose(e, mask[sl], regions7[n]):
                        dec_rows.append(dict(**ident, registration=state, definition='window-dilation reading (item 7 mask)', dilation_iterations=n,
                                             total_rmse_rad=rm, **q))
                for q in decompose(e, mask[sl], regions8):
                    dec_rows.append(dict(**ident, registration=state, definition='not preregistered (3x3 element)', dilation_iterations=2, total_rmse_rad=rm, **q))
                if state == 'unregistered':
                    for q in decompose(e, mask[sl], regions_crop):
                        dec_rows.append(dict(**ident, registration=state, definition='sensitivity (crop-only mask)', dilation_iterations=2, total_rmse_rad=rm, **q))
            print('REG', obj, name, r['dx_nm'], r['dz_nm'], rm0, r['rmse_after'], flush=True)
    return reg_rows, dec_rows, null_rows, mask_rows, inputs


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); checks = Checks()
    ec.selfcheck()
    rows, curves, in1 = frc_rows(checks)
    reuse = '--reuse-registration' in sys.argv
    reg_rows, dec_rows, null_rows, mask_rows, in2 = decomposition(checks, reuse)

    # Loose comparison with the values of an earlier preliminary scan (2 decimals)
    def dec(obj, image, region, key):
        return next(r[key] for r in dec_rows if r['object'] == obj and r['image'] == image and r['registration'] == 'unregistered'
                    and r['definition'] == 'not preregistered (3x3 element)' and r['region'] == region)
    EV = 'oe_paper_rev/_workspace/00_plan_investigation_evidence.json (R2-29, preliminary scan on Figure_06 arrays, 2 decimals)'
    for obj, region, key, val in [('curvilinear', 'edge', 'area_fraction', .32), ('curvilinear', 'edge', 'squared_error_fraction', .55),
                                  ('curvilinear', 'edge', 'region_rmse_rad', .371), ('curvilinear', 'background', 'area_fraction', .66),
                                  ('curvilinear', 'background', 'squared_error_fraction', .44), ('curvilinear', 'background', 'region_rmse_rad', .233),
                                  ('cellular', 'edge', 'area_fraction', .47), ('cellular', 'edge', 'squared_error_fraction', .57)]:
        checks.num(f'{obj} mean of A (n=2)', f'{region} {key}, 3x3-element variant', val, dec(obj, 'mean of A (n=2)', region, key), 0.006, EV)

    F = OUT
    files = dict(frc=write_csv(F / 'phantom_frc_pairs.csv', rows), curves=write_csv(F / 'phantom_frc_curves.csv', curves),
                 reg=write_csv(F / 'phantom_registration_regA.csv', reg_rows), dec=write_csv(F / 'phantom_error_regions.csv', dec_rows),
                 null=write_csv(F / 'phantom_registration_N1_null.csv', null_rows), masks=write_csv(F / 'phantom_region_masks.csv', mask_rows),
                 checks=write_csv(F / 'phantom_sanity_checks.csv', checks.rows))

    # Named values
    entries = []

    def reg(key, value, unit, n, est, files_, note=None):
        entries.append(dict(key=key, value=value, unit=unit, n=n, data_class='exploratory', engine=ENGINE, source_script=SCRIPT,
                            source_files=[str(f) for f in files_], estimator_id=est, note=note))
    for r in rows:
        if r['region'] not in ('C146', 'C297'):
            continue
        k = f"phantom.{r['object']}.seed{r['seed']}.{r['region']}"
        for key, est in (('raw', 'FRC-A'), ('ma3', 'FRC-B')):
            reg(f'{k}.frc_{key}_nm', r[key + '_nm'], 'nm', 1, est, [files['frc']],
                note=f"status {r[key + '_status']}, rank class {r[key + '_rank_class']}, bound {r[key + '_bound_nm']}, re-entry {r[key + '_reentry']}; display {r[key + '_display']}")
            reg(f'{k}.frc_{key}_status', r[key + '_status'], 'status', 1, est, [files['frc']])
        reg(f'{k}.rmse_full_rad', r['rmse_full_rad'], 'rad', 1, 'GT-RMSE', [files['frc']])
        if r['region'] == 'C146':
            for q, est in (('RING_16', 'RING-16'), ('RING_36', 'RING-36'), ('BAND_C', 'BAND-C'), ('BAND_F', 'BAND-F')):
                reg(f'{k}.{q}', r[q], '1', 1, est, [files['frc']])
    for r in reg_rows:
        k = f"phantom.{r['object']}.{r['image'].replace(' ', '_').replace('(', '').replace(')', '').replace('=', '')}.regA"
        for q, unit in (('applied_dx_nm', 'nm'), ('applied_dz_nm', 'nm'), ('shift_magnitude_nm', 'nm'), ('rmse_before_rad', 'rad'),
                        ('rmse_after_rad', 'rad'), ('mae_before_rad', 'rad'), ('mae_after_rad', 'rad')):
            reg(f'{k}.{q}', r[q], unit, r['n_realizations'], 'REG-A', [files['reg']], note='oracle registration; RMSE after is a lower bound')
    for r in dec_rows:
        if r['definition'] not in ('main', 'sensitivity', 'window-dilation reading (item 7 mask)'):
            continue
        k = (f"phantom.{r['object']}.{r['image'].replace(' ', '_').replace('(', '').replace(')', '').replace('=', '')}."
             f"{'regions' if r['definition'] in ('main', 'sensitivity') else 'regions_windowdil'}.{'regA' if r['registration'] == 'REG-A' else 'unreg'}.dil{r['dilation_iterations']}.{r['region']}")
        for q, unit in (('area_fraction', '1'), ('squared_error_fraction', '1'), ('concentration_ratio', '1'), ('region_rmse_rad', 'rad')):
            reg(f'{k}.{q}', r[q], unit, r['n_realizations'], 'REGION-DECOMP (prereg 4.12)', [files['dec']])
    if FRAGMENT.exists():
        old = json.loads(FRAGMENT.read_text())
        keep = {k: v for k, v in old['entries'].items() if not k.startswith('phantom.')}
        old['entries'] = keep; FRAGMENT.write_text(json.dumps(old, ensure_ascii=False, indent=1) + '\n')
    ec.registry.register_many(entries, update=True, path=FRAGMENT)

    summary = dict(script=SCRIPT, label=LABEL, date=datetime.date.today().isoformat(), seconds=round(time.time() - t0, 1),
                   n_checks=len(checks.rows), n_failed=len(checks.failed), failed=checks.failed,
                   input_files=sorted(set(in1 + in2)), outputs={k: str(v) for k, v in files.items()},
                   output_sha16={k: sha16(v) for k, v in files.items()}, registry_entries=len(entries), registration_reused_from_earlier_run=reuse)
    (F / 'phantom_run_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n')
    print('checks', len(checks.rows), 'failed', len(checks.failed), 'seconds', summary['seconds'])
    for r in checks.failed:
        print('FAILED', r)
    return 1 if checks.failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
