#!/usr/bin/env python3
"""Registration bound U and null test N2 for all 65 rings and the band means (Supplement 1, S7).

On the star the ground-truth power at the 417 nm ring is only 4.2% of that at the 923 nm ring (below 5%), so
results at ring 36 are repeated with the mean over the fine band and with the substitute ring 37.  Repeats the
coarse shift search (73 x 73 shifts, 11.6 nm step, +-417.6 nm) of run_registration.py for the full
reconstructions, against the real and the 24 unrelated ground truths, and writes <condition>_bands.json.
Run as:  python run_registration_bands.py <reference|broad_low|d030>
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
import run_registration as rr
from evalchain import _v_evaluate_final as e
from evalchain._v_frc_core import _geometry, calculate_frc

warnings.filterwarnings('ignore', message='.*encountered in matmul')
OUT = rr.OUT
NB = 65


class AllRings:
    """Signed ring correlation of one image against a stack of targets, all 65 rings at once.
    Same window, mean removal and ring geometry as calculate_frc."""

    def __init__(self, n, pixel_nm, targets):
        g = _geometry(int(n), float(pixel_nm), NB, .99)
        self.keep = np.flatnonzero(g['keep']); ri = g['ri']; self.order = np.argsort(ri, kind='stable')
        rs = ri[self.order]; self.present = np.unique(rs); self.starts = np.searchsorted(rs, self.present)
        self.w = np.outer(np.hanning(n), np.hanning(n))
        G = np.stack([self._spec(t) for t in targets])                       # [T, K] ring-sorted
        self.Gr = np.ascontiguousarray(G.real); self.Gi = np.ascontiguousarray(G.imag)
        self.Gp = self._sum(self.Gr ** 2 + self.Gi ** 2)                      # [T, 65]

    def _spec(self, a):
        return np.fft.fft2((a - a.mean()) * self.w).ravel()[self.keep][self.order]

    def _sum(self, x):
        out = np.zeros(x.shape[:-1] + (NB,)); out[..., self.present] = np.add.reduceat(x, self.starts, axis=-1); return out

    def corr(self, p):
        F = self._spec(p); num = self._sum(self.Gr * F.real + self.Gi * F.imag); pw = self._sum(F.real ** 2 + F.imag ** 2)
        with np.errstate(invalid='ignore', divide='ignore'):
            return num / np.sqrt(pw[None, :] * self.Gp)                      # [T, 65]


def q95(v):
    return float(np.quantile(v, .95))


def main(cond):
    t0 = time.time(); condno, grid = rr.CONDITIONS[cond]; assert grid == '116'
    members = rr.build_members(cond); rows = []; rt = ec.ring_table()
    prev = {m['member']: m for m in json.loads((OUT / f'{cond}.json').read_text())['members']}
    bands = dict(BAND_C=np.array(ec.BAND_C), BAND_F=np.array(ec.BAND_F))
    for m in members:
        c = rr.Ctx(m, grid); names = ['GT'] + [n for n, _ in c.fakes]
        AR = AllRings(c.n, c.px, [c.gp] + [a for _, a in c.fakes])
        valid = np.asarray(calculate_frc(c.gp, c.gp, c.px)['valid'], bool)
        for b in bands.values():
            assert valid[b].all()
        real = np.empty((73, 73, NB)); fmax = np.full((24, NB), -np.inf); zero = None
        bmap = {b: np.empty((73, 73, 25)) for b in bands}
        for ix, iz, U in c.M['shifters']['full'].sweep(rl.COARSE, rl.COARSE):
            C = AR.corr(c.phase_fast(U)); real[iz, ix] = C[0]; fmax = np.fmax(fmax, C[1:])
            for b, idx in bands.items():
                bmap[b][iz, ix] = C[:, idx].mean(axis=1)
            if ix == 36 and iz == 36:
                zero = C.copy()
        # Checks: the fast all-ring correlation equals calculate_frc at zero shift; rings 16 and 36 equal stored values
        p0 = e.phasefield(c.M['shifters']['full'].at(0., 0.))[0]
        ref = calculate_frc(e.aligned_display(p0, c.gp, c.mask), c.gp, c.px)['signed']
        assert np.nanmax(abs(zero[0][valid] - ref[valid])) < 1e-9
        pm = prev[m['mid']]
        assert abs(real[..., 16].max() - pm['U_ringC_sup_upward_biased']) < 1e-9 and abs(real[..., 36].max() - pm['U_ringF_sup_upward_biased']) < 1e-9
        assert abs(zero[0][36] - pm['C_GT_ringF_unregistered']) < 1e-9
        base = dict(condition=cond, condition_no=condno, grid='116 nm C146', label=rl.EXPLORATORY, member=m['mid'], variant=m['variant'],
                    series=m['series'], search_box='73 x 73 shifts, 11.6 nm step, +-417.6 nm (coarse box of prereg 4.6)')
        ratio = AR.Gp[0] / AR.Gp[0][16]
        for j in range(NB):
            if not valid[j]:
                continue
            mp = real[..., j]; k = int(np.argmax(mp)); nu = fmax[:, j]; npre = zero[1:, j]
            rows.append(dict(base, location=f'ring {j}', bin_index=j, period_center_nm=rt[j]['period_center_nm'], n_rings=1,
                             P_GT_over_P_GT16=float(ratio[j]), C_GT_unregistered=float(zero[0][j]), U_sup_upward_biased=float(mp.max()),
                             inf=float(mp.min()), U_argmax_dx_nm=float(rl.COARSE[k % 73]), U_argmax_dz_nm=float(rl.COARSE[k // 73]),
                             null_n=24, null_abs_unregistered_q95=q95(abs(npre)), null_unregistered_min=float(npre.min()),
                             null_unregistered_max=float(npre.max()), null_U_median=float(np.median(nu)), null_U_q95=q95(nu),
                             null_U_max=float(nu.max()), U_percentile_in_null=float(100 * np.mean(nu <= mp.max())),
                             U_real_le_null_q95=bool(mp.max() <= q95(nu)),
                             abs_unregistered_le_null_abs_q95=bool(abs(zero[0][j]) <= q95(abs(npre)))))
        for b, idx in bands.items():
            mp = bmap[b][..., 0]; k = int(np.argmax(mp)); nu = bmap[b][..., 1:].reshape(-1, 24).max(axis=0); npre = bmap[b][36, 36, 1:]
            rows.append(dict(base, location=b, bin_index=None, period_center_nm=None, n_rings=len(idx), P_GT_over_P_GT16=None,
                             C_GT_unregistered=float(mp[36, 36]), U_sup_upward_biased=float(mp.max()), inf=float(mp.min()),
                             U_argmax_dx_nm=float(rl.COARSE[k % 73]), U_argmax_dz_nm=float(rl.COARSE[k // 73]), null_n=24,
                             null_abs_unregistered_q95=q95(abs(npre)), null_unregistered_min=float(npre.min()),
                             null_unregistered_max=float(npre.max()), null_U_median=float(np.median(nu)), null_U_q95=q95(nu),
                             null_U_max=float(nu.max()), U_percentile_in_null=float(100 * np.mean(nu <= mp.max())),
                             U_real_le_null_q95=bool(mp.max() <= q95(nu)),
                             abs_unregistered_le_null_abs_q95=bool(abs(mp[36, 36]) <= q95(abs(npre)))))
        print('member done', m['mid'], round(time.time() - t0, 1), flush=True)
    (OUT / f'{cond}_bands.json').write_text(json.dumps(rr.clean(dict(condition=cond, label=rl.EXPLORATORY, seconds=time.time() - t0, rows=rows)),
                                                       ensure_ascii=False, allow_nan=False))
    print('written', OUT / f'{cond}_bands.json', round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
