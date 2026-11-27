#!/usr/bin/env python3
"""Sub-pixel rigid registration of first-analysis reconstructions to the ground truth (Sec. 2.5, Supplement 1, S7).

For one condition, searches the shift that minimizes the circular RMSE (REG-A) or maximizes the phase
correlation (REG-B), reports RMSE and C_GT before and after, and runs the null tests N1 (known shift of the
ground truth) and N2 (unrelated ground truths).  Reads the reconstructions of the first analysis; writes
<condition>.json and <condition>_maps.npz.  Run as:  python run_registration.py <condition>
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import json, sys, time, warnings
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalchain as ec
import reg_lib as rl
from evalchain import _v_evaluate_final as e
from evalchain import _v_evaluate_averages as avg
from evalchain._v_frc_core import calculate_frc

warnings.filterwarnings('ignore', message='.*encountered in matmul')
OUT = ec.C04 / '60_eval' / 'registration'
STAR = (18.17, 24.16)
CONDITIONS = {   # name: (condition number, evaluation grid); N1/N2 here are the two phantoms
    'reference': (1, '116'), 'broad_low': (2, '116'), 'd030': (6, '116'), 'N1': (16, 'native'), 'N2': (17, 'native')}


def build_members(cond):
    inv = {r['run_id']: r for r in ec.load_inventory()}
    ctl = {(m['control_id'], m['variant']): m for m in ec.load_controls()}
    mem = []

    def add_inv(arm, seeds):
        for s in seeds:
            run = inv[f'{arm}/seed{s}']
            lib = ec.evaluate_triplet_116(run)
            mem.append(dict(mid=f'{arm}/seed{s}', variant='A', series='cc', M=rl.member_inventory(run, 'A'),
                            lib_rmse=lib['row']['rmse_circ_rad'], lib_c16=lib['row']['gt_spectral_correlation_930']))
            libB = ec.evaluate_fullonly_116(run['B_full'], lib['d']['x_m'], lib['d']['z_m'], run['truth_path'], run['forward_config'])
            mem.append(dict(mid=f'{arm}/seed{s}_pseedB', variant='B', series='cc', M=rl.member_inventory(run, 'B'),
                            lib_rmse=libB['row']['rmse_circ_rad'], lib_c16=None))

    def add_ctl(cid):
        for var, tag in (('A_triplet', 'A'), ('B_fullonly', 'B')):
            m = ctl[(cid, var)]; lib = ec.evaluate_control(m)
            mem.append(dict(mid=f'cal_paperfov/nohalo/{cid}' + ('' if tag == 'A' else '_pseedB'), variant=tag, series='pilot',
                            M=rl.member_control(m, tag), lib_rmse=lib['row']['rmse_circ_rad'], lib_c16=None))

    def add_native(arm):
        for s in (1, 2):
            run = inv[f'{arm}/seed{s}']
            for tag, spec in (('A', run['full']), ('B', run['B_full'])):
                lib = ec.native_c297_individual(spec['path'], run['truth_path'], run['forward_config'])[0]
                M = rl.member_native297(spec['path'], run['truth_path'], run['forward_config'])
                if tag == 'A':
                    for role in ('even', 'odd'):
                        Mh = rl.member_native297(run[role]['path'], run['truth_path'], run['forward_config'])
                        M['shifters'][role] = Mh['shifters']['full']; M['files'][role] = run[role]['path']
                mem.append(dict(mid=f'{arm}/seed{s}' + ('' if tag == 'A' else '_pseedB'), variant=tag, series='cc', M=M,
                                lib_rmse=lib['rmse_circ_rad'], lib_c16=None))

    if cond == 'reference':
        add_inv('cc_S2_offset_d120_mid', (1, 2, 3)); add_ctl('d120')
    elif cond == 'broad_low':
        add_inv('cc_S3_offset_d182_lo', (1, 2, 3, 4, 5)); add_ctl('d182lo')
    elif cond == 'd030':
        add_ctl('d030')
    elif cond == 'N1':
        add_native('b30_N1_cells_d120_mid')
    elif cond == 'N2':
        add_native('b30_N2_curves_d120_mid')
    # Fixed order: A realizations, same-input control, second-seed runs (control second seed last)
    order = lambda m: (0 if (m['variant'] == 'A' and m['series'] == 'cc') else 1 if m['variant'] == 'A' else 2 if m['series'] == 'cc' else 3)
    return sorted(mem, key=lambda m: (order(m), m['mid']))


class Ctx:
    """Per-member evaluation context on its evaluation grid."""

    def __init__(self, m, grid):
        M = m['M']; self.m = m; self.M = M; self.grid = grid
        self.mask = M['mask']; self.tu = M['tu']; self.tuc = np.conj(M['tu']); self.gp = M['gp']
        n = self.gp.shape[0]; self.px = 116.0 if grid == '116' else M['px']; self.n = n
        self.rc = 16 if grid == '116' else rl.ring_for_period(n, self.px, 923.2)
        self.rf = 36 if grid == '116' else rl.ring_for_period(n, self.px, 417.3)
        self.R = rl.Rings(n, self.px, (self.rc, self.rf))
        self.fakes = rl.n2_fakes(self.gp)
        self.G = [self.R.ring_spec(self.gp)] + [self.R.ring_spec(a) for _, a in self.fakes]      # [25][2]
        self.pb = rl.PearsonB(self.gp, self.R.w)

    def phase_fast(self, U):
        return rl.fast_phasefield(U) if self.grid == '116' else rl.fast_unwrap_self(np.angle(U), self.mask)

    def phase_exact(self, U):
        return e.phasefield(U)[0] if self.grid == '116' else avg.unwrap_self(np.angle(U), self.mask)[0]

    def ringcorr(self, p):
        F = self.R.ring_spec(p)
        return [[rl.Rings.corr(F[k], g[k]) for g in self.G] for k in (0, 1)]                     # [2][25]

    def point(self, dx, dz, with_halves=True):
        """Exact evaluation at one shift (applied to full and, for A members, to both halves)."""
        sh = self.M['shifters']; U = sh['full'].at(dx, dz); g, _ = e.gt_metrics(U, self.tu, self.mask)
        p = self.phase_exact(U); disp = e.aligned_display(p, self.gp, self.mask); gf = calculate_frc(disp, self.gp, self.px)
        out = dict(rmse=g['rmse_circ_rad'], mae=g['mae_circ_rad'], C_GT=gf['signed'], C_GT_valid=gf['valid'],
                   pearson_B=self.pb(p), fast_rmse=rl.fast_circ(U, self.tuc, self.mask)[0])
        if with_halves and 'even' in sh:
            pe = e.aligned_display(self.phase_exact(sh['even'].at(dx, dz)), self.gp, self.mask)
            po = e.aligned_display(self.phase_exact(sh['odd'].at(dx, dz)), self.gp, self.mask)
            try:
                sf = ec.spectral_fidelity(pe, po, disp, self.gp, pixel_nm=self.px)
                out.update(half_FRC=sf['half_FRC_raw'], half_valid=sf['valid_raw'], halfbit=sf['halfbit'], C_res=sf['C_res'],
                           C_res_prime=sf['C_res_prime'], terms=np.array(sf['terms']), P_GT=sf['P_GT'], sf_error=None,
                           max_abs_error_rad=sf['max_abs_error_rad'])
            except ValueError as err:
                out.update(sf_error=str(err))
        return out


def two_stage(shifter, score, maximize, coarse=None):
    """Coarse 11.6 nm grid search, then a 1 nm grid around the coarse optimum.  ``score(U)`` -> float."""
    dxg, dzg = np.meshgrid(rl.COARSE, rl.COARSE)                                    # [iz, ix]
    if coarse is None:
        coarse = np.empty((73, 73))
        for ix, iz, U in shifter.sweep(rl.COARSE, rl.COARSE):
            coarse[iz, ix] = score(U)
    k = rl.pick(coarse.ravel(), dxg, dzg, maximize); cx = float(dxg.ravel()[k]); cz = float(dzg.ravel()[k])
    fx = rl.fine_axes(cx); fz = rl.fine_axes(cz); fxg, fzg = np.meshgrid(fx, fz); fine = np.empty(fxg.shape)
    for ix, iz, U in shifter.sweep(fx, fz):
        fine[iz, ix] = score(U)
    k2 = rl.pick(fine.ravel(), fxg, fzg, maximize)
    return dict(dx=float(fxg.ravel()[k2]), dz=float(fzg.ravel()[k2]), value=float(fine.ravel()[k2]), coarse_dx=cx, coarse_dz=cz,
                coarse_value=float(coarse.ravel()[k]), boundary=rl.on_boundary(cx, cz), coarse=coarse, fine=fine, fx=fx, fz=fz)


def tol_set(res):
    """Extent of the shifts whose RMSE is within 0.001 rad of the minimum (coarse grid and fine box)."""
    dxg, dzg = np.meshgrid(rl.COARSE, rl.COARSE); fxg, fzg = np.meshgrid(res['fx'], res['fz'])
    x = np.r_[dxg.ravel(), fxg.ravel()]; z = np.r_[dzg.ravel(), fzg.ravel()]; v = np.r_[res['coarse'].ravel(), res['fine'].ravel()]
    ok = v <= res['value'] + rl.TOL_SET
    rad, tan = rl.components(x[ok], z[ok], STAR)
    return dict(tol_n_points=int(ok.sum()), tol_dx_min=float(x[ok].min()), tol_dx_max=float(x[ok].max()),
                tol_dz_min=float(z[ok].min()), tol_dz_max=float(z[ok].max()),
                tol_radial_min=float(rad.min()), tol_radial_max=float(rad.max()),
                tol_tangential_min=float(tan.min()), tol_tangential_max=float(tan.max()),
                tol_touches_search_boundary=bool((abs(abs(x[ok]) - rl.COARSE[-1]) < 1e-6).any() or (abs(abs(z[ok]) - rl.COARSE[-1]) < 1e-6).any()))


def vec(prefix, dx, dz, star=True):
    d = {prefix + '_dx_nm': dx, prefix + '_dz_nm': dz, prefix + '_norm_nm': float(np.hypot(dx, dz))}
    if star:
        r, t = rl.components(dx, dz, STAR); d[prefix + '_radial_nm'] = float(r); d[prefix + '_spoke_normal_nm'] = float(t)
    return d


def curve_rows(base, state, ctx, pt, shift):
    rt = ec.ring_table(n=ctx.n, pixel_nm=ctx.px); rows = []
    for j in range(65):
        r = dict(base, state=state, shift_dx_nm=shift[0], shift_dz_nm=shift[1], bin_index=j, period_center_nm=rt[j]['period_center_nm'],
                 ring_count=rt[j]['ring_count'], C_GT=float(pt['C_GT'][j]), C_GT_valid=bool(pt['C_GT_valid'][j]))
        if 'C_res' in pt:
            t = pt['terms']
            r.update(half_FRC_raw=float(pt['half_FRC'][j]), half_valid=bool(pt['half_valid'][j]), halfbit=float(pt['halfbit'][j]),
                     C_res=float(pt['C_res'][j]), C_res_prime=float(pt['C_res_prime'][j]), term_GG=float(t[0][j]), term_GE2=float(t[1][j]),
                     term_E1G=float(t[2][j]), term_E1E2=float(t[3][j]), P_GT=float(pt['P_GT'][j]))
        rows.append(r)
    return rows


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def main(cond):
    t0 = time.time(); condno, grid = CONDITIONS[cond]; OUT.mkdir(parents=True, exist_ok=True)
    assert rl.selftest()
    members = build_members(cond); ctxs = [Ctx(m, grid) for m in members]; star = grid == '116'
    print(cond, 'members', [m['mid'] for m in members], round(time.time() - t0, 1), flush=True)
    base = dict(condition=cond, condition_no=condno, grid='116 nm C146' if star else 'native C297', label=rl.EXPLORATORY)
    groups = {'all_full': list(range(len(members)))}
    a_cc = [i for i, m in enumerate(members) if m['variant'] == 'A' and m['series'] == 'cc']
    if a_cc and len(a_cc) < len(members):
        groups['A_cc'] = a_cc
    for i, c in enumerate(ctxs):
        assert np.allclose(c.gp, ctxs[0].gp, atol=1e-10, rtol=0), 'different GT inside one condition'
    gmask = {g: np.logical_and.reduce([ctxs[i].mask for i in idx]) for g, idx in groups.items()}
    gp = ctxs[0].gp; gpc = np.conj(np.exp(1j * gp)); c0 = ctxs[0]

    # Coarse pass, all members in lockstep (individual maps and mean images)
    nm = len(members); nf = 25
    maps = dict(rmse=np.empty((nm, 73, 73)), mae=np.empty((nm, 73, 73)), pb=np.empty((nm, 73, 73)),
                cc=np.empty((nm, 73, 73, nf)), cf=np.empty((nm, 73, 73, nf)))
    gmaps = {g: dict(rmse=np.empty((73, 73)), pb=np.empty((73, 73)), cc=np.empty((73, 73, nf)), cf=np.empty((73, 73, nf))) for g in groups}
    gens = [c.M['shifters']['full'].sweep(rl.COARSE, rl.COARSE) for c in ctxs]
    for items in zip(*gens):
        ix, iz = items[0][0], items[0][1]; q = []
        for k, (c, (_, _, U)) in enumerate(zip(ctxs, items)):
            maps['rmse'][k, iz, ix], maps['mae'][k, iz, ix] = rl.fast_circ(U, c.tuc, c.mask)
            p = c.phase_fast(U); maps['pb'][k, iz, ix] = c.pb(p); rc = c.ringcorr(p)
            maps['cc'][k, iz, ix] = rc[0]; maps['cf'][k, iz, ix] = rc[1]
            q.append(rl.fast_unwrap_self(np.angle(U), c.mask) if star else p)
        for g, idx in groups.items():
            mean = np.mean([q[i] for i in idx], axis=0)
            gmaps[g]['rmse'][iz, ix] = rl.fast_circ(np.exp(1j * mean), gpc, gmask[g])[0]
            gmaps[g]['pb'][iz, ix] = c0.pb(mean); rc = c0.ringcorr(mean); gmaps[g]['cc'][iz, ix] = rc[0]; gmaps[g]['cf'][iz, ix] = rc[1]
    print('coarse pass done', round(time.time() - t0, 1), flush=True)

    rows = []; curves = []; regc = []; n2rows = []; n2vals = []
    for k, (m, c) in enumerate(zip(members, ctxs)):
        sh = c.M['shifters']['full']; id_ = dict(base, member=m['mid'], variant=m['variant'], series=m['series'])
        A = two_stage(sh, lambda U: rl.fast_circ(U, c.tuc, c.mask)[0], False, maps['rmse'][k])
        B = two_stage(sh, lambda U: c.pb(c.phase_fast(U)), True, maps['pb'][k])
        p0 = c.point(0., 0.); pA = c.point(A['dx'], A['dz']); pB = c.point(B['dx'], B['dz'])
        assert abs(p0['rmse'] - m['lib_rmse']) < 1e-9, (m['mid'], p0['rmse'], m['lib_rmse'])
        assert abs(maps['rmse'][k, 36, 36] - p0['rmse']) < 1e-9 and abs(pA['fast_rmse'] - pA['rmse']) < 1e-9 and abs(pA['rmse'] - A['value']) < 1e-9
        assert abs(maps['cc'][k, 36, 36, 0] - p0['C_GT'][c.rc]) < 1e-9 and abs(maps['cf'][k, 36, 36, 0] - p0['C_GT'][c.rf]) < 1e-9
        if m['lib_c16'] is not None:
            assert abs(p0['C_GT'][16] - m['lib_c16']) < 1e-9
        row = dict(id_, ring_coarse_index=c.rc, ring_fine_index=c.rf, files=c.M['files'], truth_path=c.M['truth_path'],
                   rmse_unregistered_rad=p0['rmse'], mae_unregistered_rad=p0['mae'], rmse_library_rad=m['lib_rmse'],
                   **vec('REGA', A['dx'], A['dz'], star), REGA_boundary_no_optimum_in_range=A['boundary'],
                   rmse_REGA_rad_lower_bound=pA['rmse'], mae_REGA_rad=pA['mae'],
                   rmse_relative_change=(p0['rmse'] - pA['rmse']) / p0['rmse'], **tol_set(A),
                   **vec('REGB', B['dx'], B['dz'], star), REGB_boundary_no_optimum_in_range=B['boundary'],
                   pearson_B_unregistered=p0['pearson_B'], pearson_B_REGB=pB['pearson_B'],
                   rmse_REGB_rad=pB['rmse'], mae_REGB_rad=pB['mae'])
        for name, j in (('ringC', c.rc), ('ringF', c.rf)):
            row[f'C_GT_{name}_unregistered'] = float(p0['C_GT'][j]); row[f'C_GT_{name}_REGA_upward_biased'] = float(pA['C_GT'][j])
            row[f'C_GT_{name}_REGB'] = float(pB['C_GT'][j])
            for st, pt in (('unregistered', p0), ('REGA', pA), ('REGB', pB)):
                if pt.get('C_res') is not None:
                    row[f'C_res_{name}_{st}'] = float(pt['C_res'][j]); row[f'C_res_prime_{name}_{st}'] = float(pt['C_res_prime'][j])
                    row[f'half_FRC_{name}_{st}'] = float(pt['half_FRC'][j])
        row['all_rings_C_GT_fine_negative_three_states'] = bool(p0['C_GT'][c.rf] < 0 and pA['C_GT'][c.rf] < 0 and pB['C_GT'][c.rf] < 0)
        row['spectral_fidelity_error'] = '; '.join(f'{st}: {pt["sf_error"]}' for st, pt in (('unregistered', p0), ('REGA', pA), ('REGB', pB)) if pt.get('sf_error'))
        # U = sup of C_GT over the whole coarse search box, an upward-biased bound; N2 null from the same box
        for name, key, j in (('ringC', 'cc', c.rc), ('ringF', 'cf', c.rf)):
            mp = maps[key][k]; U = mp.reshape(-1, nf).max(axis=0); L = mp.reshape(-1, nf).min(axis=0); pre = mp[36, 36]
            kk = int(np.argmax(mp[..., 0])); row[f'U_{name}_sup_upward_biased'] = float(U[0]); row[f'inf_{name}'] = float(L[0])
            row[f'U_{name}_argmax_dx_nm'] = float(rl.COARSE[kk % 73]); row[f'U_{name}_argmax_dz_nm'] = float(rl.COARSE[kk // 73])
            nullU = U[1:]; nullpre = pre[1:]
            n2rows.append(dict(id_, ring=name, ring_index=j, C_GT_unregistered=float(pre[0]), U_real=float(U[0]),
                               null_n=24, null_pre_min=float(nullpre.min()), null_pre_max=float(nullpre.max()),
                               null_pre_q95=float(np.quantile(nullpre, .95)), null_abs_pre_q95=float(np.quantile(abs(nullpre), .95)),
                               null_pre_q05=float(np.quantile(nullpre, .05)),
                               pre_percentile_in_null=float(100 * np.mean(nullpre <= pre[0])),
                               abs_pre_percentile_in_null_abs=float(100 * np.mean(abs(nullpre) <= abs(pre[0]))),
                               null_U_min=float(nullU.min()), null_U_median=float(np.median(nullU)), null_U_max=float(nullU.max()),
                               null_U_q95=float(np.quantile(nullU, .95)), U_percentile_in_null=float(100 * np.mean(nullU <= U[0])),
                               U_real_le_null_q95=bool(U[0] <= np.quantile(nullU, .95)),
                               abs_pre_le_null_abs_q95=bool(abs(pre[0]) <= np.quantile(abs(nullpre), .95))))
            for f, (fname, _) in enumerate(c.fakes):
                n2vals.append(dict(id_, ring=name, ring_index=j, fake_gt=fname, C_unregistered=float(pre[f + 1]), U_sup=float(U[f + 1])))
        rows.append(row)
        for st, pt, shf in (('unregistered', p0, (0., 0.)), ('REG-A', pA, (A['dx'], A['dz'])), ('REG-B', pB, (B['dx'], B['dz']))):
            curves += curve_rows(id_, st, c, pt, shf)
        # REG-C: position corrections, forward drift and half-to-half shifts, no ground truth
        rc_ = dict(id_)
        for role in c.M['files']:
            s = rl.tsv_stats(Path(c.M['files'][role]).parent / 'frame_corrections_final.tsv', ('pos_corr_x_nm', 'pos_corr_z_nm'))
            if s:
                rc_.update({f'poscorr_{role}_{kk}': v for kk, v in s.items()})
        s = rl.tsv_stats(Path(c.M['forward_dir']) / 'stability_timeline.tsv', ('shift_x_nm', 'shift_z_nm'))
        if s:
            rc_.update({f'forward_drift_{kk}': v for kk, v in s.items()}); rc_['forward_dir'] = c.M['forward_dir']
        if 'even' in c.M['shifters']:
            S = c.M['shifters']; ph0 = {r: c.phase_exact(S[r].at(0., 0.)) for r in ('full', 'even', 'odd')}
            for nm_, mov, fix in (('even_onto_odd', 'even', 'odd'), ('full_onto_even', 'full', 'even')):
                pbt = rl.PearsonB(ph0[fix], c.R.w); r_ = two_stage(S[mov], lambda U: pbt(c.phase_fast(U)), True)
                rc_.update(vec(nm_, r_['dx'], r_['dz'], star)); rc_[nm_ + '_pearson'] = r_['value']; rc_[nm_ + '_pearson_at_zero'] = pbt(ph0[mov])
                rc_[nm_ + '_boundary'] = r_['boundary']
        regc.append(rc_)
        print('member done', m['mid'], round(time.time() - t0, 1), flush=True)

    # Mean images
    grows = []
    for g, idx in groups.items():
        def mean_at(fx, fz, exact=False):
            gens = [ctxs[i].M['shifters']['full'].sweep(fx, fz) for i in idx]; out = {}
            for items in zip(*gens):
                ph = [(avg.unwrap_self(np.angle(U), ctxs[i].mask)[0] if exact else rl.fast_unwrap_self(np.angle(U), ctxs[i].mask))
                      for i, (_, _, U) in zip(idx, items)]
                out[(items[0][0], items[0][1])] = np.mean(ph, axis=0)
            return out

        def search(mapname, maximize):
            dxg, dzg = np.meshgrid(rl.COARSE, rl.COARSE); k = rl.pick(gmaps[g][mapname].ravel(), dxg, dzg, maximize)
            cx = float(dxg.ravel()[k]); cz = float(dzg.ravel()[k]); fx = rl.fine_axes(cx); fz = rl.fine_axes(cz)
            fxg, fzg = np.meshgrid(fx, fz); fine = np.empty(fxg.shape)
            for (ix, iz), mean in mean_at(fx, fz).items():
                fine[iz, ix] = rl.fast_circ(np.exp(1j * mean), gpc, gmask[g])[0] if mapname == 'rmse' else c0.pb(mean)
            k2 = rl.pick(fine.ravel(), fxg, fzg, maximize)
            return dict(dx=float(fxg.ravel()[k2]), dz=float(fzg.ravel()[k2]), value=float(fine.ravel()[k2]), boundary=rl.on_boundary(cx, cz),
                        coarse=gmaps[g][mapname], fine=fine, fx=fx, fz=fz)

        def exact(dx, dz):
            mean = mean_at([dx], [dz], exact=True)[(0, 0)]; gm, _, disp = avg.phase_metrics(mean, gp, gmask[g])
            gf = calculate_frc(disp, gp, c0.px); return dict(rmse=gm['rmse_circ_rad'], mae=gm['mae_circ_rad'], C_GT=gf['signed'], C_GT_valid=gf['valid'])

        A = search('rmse', False); B = search('pb', True); p0 = exact(0., 0.); pA = exact(A['dx'], A['dz']); pB = exact(B['dx'], B['dz'])
        assert abs(pA['rmse'] - A['value']) < 1e-7, (pA['rmse'], A['value'])
        gid = dict(base, member=f'mean image [{g}]', group=g, n_included=len(idx), members=[members[i]['mid'] for i in idx])
        row = dict(gid, ring_coarse_index=c0.rc, ring_fine_index=c0.rf, rmse_unregistered_rad=p0['rmse'], mae_unregistered_rad=p0['mae'],
                   **vec('REGA', A['dx'], A['dz'], star), REGA_boundary_no_optimum_in_range=A['boundary'], rmse_REGA_rad_lower_bound=pA['rmse'],
                   mae_REGA_rad=pA['mae'], rmse_relative_change=(p0['rmse'] - pA['rmse']) / p0['rmse'], **tol_set(A),
                   **vec('REGB', B['dx'], B['dz'], star), REGB_boundary_no_optimum_in_range=B['boundary'], rmse_REGB_rad=pB['rmse'], mae_REGB_rad=pB['mae'])
        for name, key, j in (('ringC', 'cc', c0.rc), ('ringF', 'cf', c0.rf)):
            row[f'C_GT_{name}_unregistered'] = float(p0['C_GT'][j]); row[f'C_GT_{name}_REGA_upward_biased'] = float(pA['C_GT'][j])
            row[f'C_GT_{name}_REGB'] = float(pB['C_GT'][j]); mp = gmaps[g][key].reshape(-1, nf)
            row[f'U_{name}_sup_upward_biased'] = float(mp[:, 0].max()); row[f'inf_{name}'] = float(mp[:, 0].min())
            nullU = mp[:, 1:].max(axis=0); row[f'null_U_{name}_q95'] = float(np.quantile(nullU, .95)); row[f'null_U_{name}_max'] = float(nullU.max())
            row[f'U_{name}_percentile_in_null'] = float(100 * np.mean(nullU <= mp[:, 0].max()))
        grows.append(row)
        for st, pt, shf in (('unregistered', p0, (0., 0.)), ('REG-A', pA, (A['dx'], A['dz'])), ('REG-B', pB, (B['dx'], B['dz']))):
            curves += curve_rows(dict(base, member=gid['member'], variant='mean', series=g), st, c0, pt, shf)
        print('group done', g, round(time.time() - t0, 1), flush=True)

    # N1: bias of the method; the ground truth shifted by a known amount plays the reconstruction
    n1 = []
    if cond == 'reference':
        c = ctxs[0]; gs = c.M['gt_shifter']; g0 = c.M['gt_native']
        for kind in ('x', 'diagonal'):
            for d in rl.N1_SHIFTS:
                tx, tz = (d, 0.) if kind == 'x' else (d, d)
                u = rl.shift_matrix(gs.nz, tz / gs.px) @ g0 @ rl.shift_matrix(gs.nx, tx / gs.px).T
                s = rl.Shifter(u, gs.px, gs.Ax, gs.Az)
                r = two_stage(s, lambda U: rl.fast_circ(U, c.tuc, c.mask)[0], False)

                def at(dx, dz):
                    U = s.at(dx, dz); gm, _ = e.gt_metrics(U, c.tu, c.mask); p = e.phasefield(U)[0]
                    gf = calculate_frc(e.aligned_display(p, c.gp, c.mask), c.gp, 116.0); return gm, gf['signed']
                g_in, c_in = at(0., 0.); g_out, c_out = at(r['dx'], r['dz']); g_true, c_true = at(-tx, -tz)
                n1.append(dict(base, geometry=c.m['mid'], direction=kind, true_shift_dx_nm=tx, true_shift_dz_nm=tz,
                               expected_REGA_dx_nm=-tx, expected_REGA_dz_nm=-tz, REGA_dx_nm=r['dx'], REGA_dz_nm=r['dz'],
                               error_dx_nm=r['dx'] + tx, error_dz_nm=r['dz'] + tz, boundary=r['boundary'],
                               rmse_shifted_unregistered_rad=g_in['rmse_circ_rad'], rmse_after_REGA_rad=g_out['rmse_circ_rad'],
                               rmse_at_exact_inverse_rad=g_true['rmse_circ_rad'],
                               C_GT_16_shifted=float(c_in[16]), C_GT_36_shifted=float(c_in[36]),
                               C_GT_16_after_REGA=float(c_out[16]), C_GT_36_after_REGA=float(c_out[36]),
                               artificial_change_C16=float(c_out[16] - 1), artificial_change_C36=float(c_out[36] - 1),
                               min_C_GT_all_valid_rings_after_REGA=float(np.nanmin(c_out[2:]))))
        print('N1 done', round(time.time() - t0, 1), flush=True)

    np.savez_compressed(OUT / f'{cond}_maps.npz', coarse_nm=rl.COARSE, members=np.array([m['mid'] for m in members]),
                        rmse=maps['rmse'], mae=maps['mae'], pearson_B=maps['pb'], C_ringC=maps['cc'].astype(np.float32), C_ringF=maps['cf'].astype(np.float32),
                        fake_names=np.array(['GT'] + [n for n, _ in ctxs[0].fakes]),
                        **{f'group_{g}_{kk}': v for g, d in gmaps.items() for kk, v in d.items()})
    (OUT / f'{cond}.json').write_text(json.dumps(clean(dict(condition=cond, label=rl.EXPLORATORY, seconds=time.time() - t0,
                                                            members=rows, groups=grows, curves=curves, regc=regc, n2=n2rows, n2_values=n2vals, n1=n1)),
                                                 ensure_ascii=False, allow_nan=False))
    print('written', OUT / f'{cond}.json', round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
