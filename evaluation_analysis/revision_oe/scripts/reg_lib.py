"""Helpers for the sub-pixel rigid registration of reconstructions to the ground truth (Sec. 2.5, Supplement 1, S7).

A shift (dx, dz) in nm is applied to the reconstruction, u'(x, z) = u(x - dx, z - dz), as a phase ramp in the
2-D FFT of the native unit phasor (no interpolation smoothing), followed by the usual resampling to the 116 nm
grid and phase extraction.  The ground truth, the illumination mask and the evaluation region do not move.
Shift and resampling are separable linear operators, so U(dx, dz) = (Wz Sz(dz)) u (Wx Sx(dx))^T is evaluated
with pre-multiplied matrices; ``selftest`` checks this against shifting the whole array.
"""
from pathlib import Path
import csv

import h5py
import numpy as np

import evalchain as ec
from evalchain import _v_evaluate_final as e
from evalchain import _v_evaluate_averages as avg
from evalchain._v_frc_core import _geometry, calculate_frc
from evalchain._v_evaluate_archive import objload

STEP_COARSE = 11.6                                   # nm, coarse search step
COARSE = np.arange(-36, 37) * STEP_COARSE            # 73 points, +-417.6 nm
FINE_OFF = np.arange(-11, 12) * 1.0                  # 1 nm grid inside the +-11.6 nm box (integer offsets -11..+11)
TOL_SET = 1e-3                                       # rad, tolerance set: RMSE within 0.001 rad of the minimum
N1_SHIFTS = (14.25, 28.5, 57.0, 104.0, 116.0)        # nm, known shifts of the ground truth for null test N1
EXPLORATORY = 'exploratory (first-analysis data)'


# Fourier-shift operators
def shift_matrix(n, d_px):
    """N x N matrix S with S @ v = ifft(exp(-2 pi i f d) fft(v)): v shifted by +d pixels."""
    ph = np.exp(-2j * np.pi * np.fft.fftfreq(n) * float(d_px))
    return np.fft.ifft(ph[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0)


class Shifter:
    """Shift-then-sample operator for one native complex field.

    ``Ax`` (mx x Nx) and ``Az`` (mz x Nz) are the real sampling operators of the unshifted evaluation
    (resampling matrices to the 116 nm grid, or row selections on the native grid).
    """

    def __init__(self, u, px_nm, Ax, Az):
        self.u = np.asarray(u, complex); self.px = float(px_nm)
        self.Ax = np.asarray(Ax, float); self.Az = np.asarray(Az, float)
        self.nz, self.nx = self.u.shape
        assert self.Ax.shape[1] == self.nx and self.Az.shape[1] == self.nz

    def opx(self, dx_nm):
        return self.Ax @ shift_matrix(self.nx, dx_nm / self.px)

    def opz(self, dz_nm):
        return self.Az @ shift_matrix(self.nz, dz_nm / self.px)

    def at(self, dx_nm, dz_nm):
        return (self.opz(dz_nm) @ self.u) @ self.opx(dx_nm).T

    def sweep(self, dxs, dzs):
        """Yield (ix, iz, U) for the outer product of shifts; U is the sampled complex field."""
        m = self.Ax.shape[0]
        sel = bool(np.all((self.Ax == 0) | (self.Ax == 1)) and np.all(self.Ax.sum(axis=1) == 1))
        if sel:
            # Ax is a pure column selection (native grid): shift the rows by FFT and slice.
            # Same operator as the matrix path, (L S(dx)^T)[:, cols], only cheaper.
            cols = np.argmax(self.Ax, axis=1); f = np.fft.fftfreq(self.nx)
            ph = [np.exp(-2j * np.pi * f * (dx / self.px)) for dx in dxs]
            for iz, dz in enumerate(dzs):
                FL = np.fft.fft(self.opz(dz) @ self.u, axis=1)
                for ix in range(len(dxs)):
                    yield ix, iz, np.fft.ifft(FL * ph[ix], axis=1)[:, cols]
            return
        RT = np.concatenate([self.opx(dx).T for dx in dxs], axis=1)          # Nx x (len*m)
        for iz, dz in enumerate(dzs):
            T = (self.opz(dz) @ self.u) @ RT
            for ix in range(len(dxs)):
                yield ix, iz, T[:, ix * m:(ix + 1) * m]


# Ring spectra with the same window and ring geometry as calculate_frc
class Rings:
    def __init__(self, n, pixel_nm, rings):
        g = _geometry(int(n), float(pixel_nm), 65, .99)
        self.keep = g['keep']; self.ri = g['ri']; self.count = g['count']; self.edges = g['edges']; self.freq = g['freq']
        self.w = np.outer(np.hanning(n), np.hanning(n)); self.rings = tuple(int(r) for r in rings)
        full = np.flatnonzero(self.keep)
        self.idx = [full[self.ri == r] for r in self.rings]                   # flat indices of the ring members
        self.n = n

    def spec(self, a):
        return np.fft.fft2((a - a.mean()) * self.w).ravel()

    def ring_spec(self, a):
        F = self.spec(a); return [F[i] for i in self.idx]

    @staticmethod
    def corr(Fa, Fb):
        return float(np.sum((Fa * np.conj(Fb)).real) / np.sqrt(np.sum(abs(Fa) ** 2) * np.sum(abs(Fb) ** 2)))


def ring_for_period(n, pixel_nm, period_nm):
    g = _geometry(int(n), float(pixel_nm), 65, .99)
    return int(np.searchsorted(g['edges'], 1000 / float(period_nm)) - 1)


# Fast per-shift metrics; the reported points are re-evaluated with the exact functions
def fast_circ(U, tu_conj, mask):
    """Circular RMSE and MAE (rad) with the global phase constant re-estimated, as in gt_metrics."""
    rel = U * tu_conj; rel = rel / np.maximum(abs(rel), 1e-30)
    v = rel[mask]; alpha = np.angle(v.mean()); err = np.angle(v * np.exp(-1j * alpha))
    return float(np.sqrt(np.mean(err * err))), float(np.mean(abs(err)))


def fast_phasefield(U):
    """Phase field of U as in the main evaluation, without its metadata."""
    return e.phasefield(U)[0]


def fast_unwrap_self(p, mask):
    """Fast version of unwrap_self: the 2-D unwrap is skipped when the wrapped field has no branch jump.

    Unwrapping can then still differ by a multiple of 2 pi, so the caller re-checks reported points exactly.
    """
    unit = np.exp(1j * np.asarray(p, float)); origin = float(np.angle(np.mean(unit[mask])))
    wrapped = np.angle(unit * np.exp(-1j * origin))
    jumps = int((abs(np.diff(wrapped, axis=0)) > np.pi).sum() + (abs(np.diff(wrapped, axis=1)) > np.pi).sum())
    if jumps:
        return avg.unwrap_self(p, mask)[0]
    return wrapped - float(np.mean(wrapped[mask]))


class PearsonB:
    """Score of REG-B: Pearson correlation of Hann-windowed, mean-removed phases."""

    def __init__(self, target_phase, w):
        self.w = w; b = ((target_phase - target_phase.mean()) * w).ravel(); b = b - b.mean()
        self.b = b / np.sqrt(np.sum(b * b))

    def __call__(self, p):
        a = ((p - p.mean()) * self.w).ravel(); a = a - a.mean()
        return float(np.dot(a, self.b) / np.sqrt(np.dot(a, a)))


# Unrelated ground truths for null test N2
def n2_fakes(gp):
    """24 unrelated 'ground truths' made from the GT phase on the evaluation grid.

    Four symmetry copies (x flip, z flip, 180 deg rotation, transpose) and 20 cyclic shifts with integer
    pixel offsets drawn from 20..126; column 0 of the draw is x (axis 1), column 1 is z (axis 0).
    """
    rng = np.random.default_rng([20261111, 0, 9])
    offs = rng.integers(20, 127, size=(20, 2))
    fakes = [('flip_x', gp[:, ::-1]), ('flip_z', gp[::-1, :]), ('rot180', gp[::-1, ::-1]), ('transpose', gp.T)]
    for k, (ox, oz) in enumerate(offs):
        fakes.append((f'cyc_x{int(ox)}_z{int(oz)}', np.roll(np.roll(gp, int(oz), axis=0), int(ox), axis=1)))
    return [(n, np.ascontiguousarray(a)) for n, a in fakes]


# Two-stage search
def pick(values, dxg, dzg, maximize=False):
    """Index of the optimum; ties are broken by the smaller shift magnitude."""
    v = np.asarray(values, float); best = np.nanmax(v) if maximize else np.nanmin(v)
    cand = np.flatnonzero(v == best); mag = np.hypot(dxg.ravel()[cand], dzg.ravel()[cand])
    return int(cand[np.argmin(mag)])


def fine_axes(c):
    """1 nm grid inside the +-11.6 nm box around a coarse optimum, clipped to the search range."""
    a = c + FINE_OFF
    return a[(a >= COARSE[0] - 1e-9) & (a <= COARSE[-1] + 1e-9)]


def on_boundary(dx, dz):
    return bool(abs(abs(dx) - COARSE[-1]) < 1e-6 or abs(abs(dz) - COARSE[-1]) < 1e-6)


def components(dx, dz, star_xy, field_xy=(0.0, 0.0)):
    """Radial / spoke-normal components of a shift at the field centre.

    r_hat points from the star centre to the field centre (along the spokes there);
    t_hat = r_hat rotated by +90 deg in the (x, z) plane = (-r_z, r_x) (normal to the spokes).
    """
    rx = field_xy[0] - star_xy[0]; rz = field_xy[1] - star_xy[1]; n = float(np.hypot(rx, rz))
    if n == 0:
        return None, None
    rx /= n; rz /= n
    return dx * rx + dz * rz, -dx * rz + dz * rx


# Quantities that do not use the ground truth (REG-C)
def tsv_stats(path, cols, where=None):
    path = Path(path)
    if not path.exists():
        return None
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    if where:
        rows = [r for r in rows if all(r[k] == v for k, v in where.items())]
    out = dict(n=len(rows))
    for c in cols:
        v = np.array([float(r[c]) for r in rows], float)
        out[c + '_mean'] = float(v.mean()); out[c + '_sd'] = float(v.std(ddof=1)) if len(v) > 1 else None
    return out


# Loaders: native unit phasors and everything the unshifted evaluation needs
def member_inventory(run, variant='A'):
    """Triplet of a realization (variant 'A': full, even, odd) or its second-seed full reconstruction ('B')."""
    d = ec.load_triplet(run); x = d['x_m'] * 1e6; z = d['z_m'] * 1e6
    Wx = e.weights(x, ec.GRID146); Wz = e.weights(z, ec.GRID146)
    truth = ec.load_truth(run['truth_path'], d['x_m'], d['z_m'], run['forward_config'])
    assert truth['valid'].all()
    gt_native = np.exp(1j * truth['phase']); tu = Wz @ gt_native @ Wx.T; gp = e.phasefield(tu)[0]
    px = d['pixel_nm']; native = {}; files = {}
    if variant == 'A':
        for role, obj in d['objects'].items():
            native[role] = obj / np.maximum(abs(obj), 1e-30); files[role] = run[role]['path']
        illum = Wz @ d['illumination'] @ Wx.T
    else:
        spec = run['B_full']; obj, ill = ec.read_object(spec, d['x_m'], d['z_m'])
        native['full'] = obj / np.maximum(abs(obj), 1e-30); files['full'] = spec['path']; illum = Wz @ ill @ Wx.T
    sh = {role: Shifter(u, px, Wx, Wz) for role, u in native.items()}
    return dict(shifters=sh, tu=tu, gp=gp, mask=illum >= .25, px=px, files=files, gt_native=gt_native,
                gt_shifter=Shifter(gt_native, px, Wx, Wz), truth_path=run['truth_path'],
                forward_dir=str(Path(run['forward_config']).parent))


def member_control(m, variant):
    """Same-input control run of the angular-spread / count study, read as in the control evaluation."""
    m = ec.remap(m); sh = {}; files = {}; illum = None; tu = None; gt_native = None; gts = None; px = None
    roles = [('full', 'full')] + ([('even', 'half1'), ('odd', 'half2')] if variant == 'A' else [])
    for role, key in roles:
        x, z, obj, il, attrs = objload(Path(m[key + '_path'])); Wx = e.weights(x, ec.GRID146); Wz = e.weights(z, ec.GRID146)
        px = float(np.median(np.diff(x))) * 1000
        sh[role] = Shifter(obj / np.maximum(abs(obj), 1e-30), px, Wx, Wz); files[role] = m[key + '_path']
        if role == 'full':
            illum = Wz @ il @ Wx.T
            truth = ec.load_truth(m['gt_path'], x * 1e-6, z * 1e-6, m['forward_config_path'])
            needed = np.outer(np.any(abs(Wz) > 0, axis=0), np.any(abs(Wx) > 0, axis=0))
            assert truth['valid'][needed].all()
            gt_native = np.exp(1j * np.nan_to_num(truth['phase'], nan=0)); tu = Wz @ gt_native @ Wx.T
            gts = Shifter(gt_native, px, Wx, Wz)
    return dict(shifters=sh, tu=tu, gp=e.phasefield(tu)[0], mask=illum >= .25, px=px, files=files, gt_native=gt_native,
                gt_shifter=gts, truth_path=m['gt_path'], forward_dir=str(Path(m['forward_config_path']).parent))


def member_native297(full_path, gt_path, forward_config, n=297):
    """Phantom on the native grid: the cropped object is Fourier-shifted and the centred 297-pixel square
    is evaluated, with ground truth and mask as in the native-grid evaluation of Sec. 3.4."""
    half = (n - 1) // 2
    with h5py.File(full_path, 'r') as h:
        xx = h['object_x_m'][:]; zz = h['object_z_m'][:]; cx = int(np.argmin(abs(xx))); cz = int(np.argmin(abs(zz)))
        xc = h['object_crop_x_m'][:]; zc = h['object_crop_z_m'][:]
        ix = int(np.argmin(abs(xx - xc[0]))); iz = int(np.argmin(abs(zz - zc[0])))
        obj = h['object_real'][iz:iz + len(zc), ix:ix + len(xc)].astype(float) + 1j * h['object_imag'][iz:iz + len(zc), ix:ix + len(xc)].astype(float)
        il = h['illumination_map'][:]; sx = slice(cx - half, cx + half + 1); sz = slice(cz - half, cz + half + 1)
        illum = il[sz, sx].astype(float) / float(il.max()); x = xx[sx]; z = zz[sz]
    jx = cx - half - ix; jz = cz - half - iz; assert jx >= 8 and jz >= 8 and jx + n <= len(xc) - 8 and jz + n <= len(zc) - 8
    Ax = np.zeros((n, len(xc))); Ax[np.arange(n), jx + np.arange(n)] = 1
    Az = np.zeros((n, len(zc))); Az[np.arange(n), jz + np.arange(n)] = 1
    truth = ec.load_truth(gt_path, x, z, forward_config); assert truth['valid'].all()
    mask = (illum >= .25) & truth['valid']; assert mask.mean() >= .9
    px = float(np.median(np.diff(x))) * 1e9
    tu = np.exp(1j * truth['phase']); gp = e.phasefield(tu)[0]
    return dict(shifters=dict(full=Shifter(obj / np.maximum(abs(obj), 1e-30), px, Ax, Az)), tu=tu, gp=gp, mask=mask, px=px,
                files=dict(full=str(full_path)), truth_path=str(gt_path), forward_dir=str(Path(forward_config).parent),
                gt_native=None, gt_shifter=None, margin_px=(int(jx), int(jz)))


# Self-test
def selftest():
    from scipy.ndimage import fourier_shift
    rng = np.random.default_rng(0); u = np.exp(1j * rng.normal(size=(40, 52)))
    Ax = rng.normal(size=(7, 52)); Az = rng.normal(size=(5, 40)); s = Shifter(u, 57.0, Ax, Az)
    for dx, dz in ((0., 0.), (11.6, -23.2), (104.3, 417.6)):
        ref = np.fft.ifft2(fourier_shift(np.fft.fft2(u), (dz / 57.0, dx / 57.0)))
        assert np.max(abs(s.at(dx, dz) - Az @ ref @ Ax.T)) < 1e-10
    got = {(ix, iz): U.copy() for ix, iz, U in s.sweep([0., 11.6], [-5.0, 3.0, 9.0])}
    assert np.max(abs(got[(1, 2)] - s.at(11.6, 9.0))) < 1e-10
    Sx = np.zeros((9, 52)); Sx[np.arange(9), 20 + np.arange(9)] = 1; s2 = Shifter(u, 57.0, Sx, Az)
    for ix, iz, U in s2.sweep([0., 11.6, -77.7], [-5.0, 9.0]):
        assert np.max(abs(U - s2.at([0., 11.6, -77.7][ix], [-5.0, 9.0][iz]))) < 1e-10      # FFT path == matrix path
    v = np.zeros(32); v[10] = 1; assert int(np.argmax((shift_matrix(32, 3) @ v).real)) == 13      # +d moves features by +d
    a = rng.normal(size=(146, 146)); b = rng.normal(size=(146, 146)); R = Rings(146, 116.0, (16, 36))
    f = calculate_frc(a, b, 116.0); Fa = R.ring_spec(a); Fb = R.ring_spec(b)
    assert abs(Rings.corr(Fa[0], Fb[0]) - f['signed'][16]) < 1e-12 and abs(Rings.corr(Fa[1], Fb[1]) - f['signed'][36]) < 1e-12
    assert len(n2_fakes(a)) == 24
    return True
