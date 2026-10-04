"""CuPy rPIE port of the frozen CPU engine's reconstruct_dataset().

Design
------
The frozen engine ``core/batey_lmj_rpie_reconstruct_benchmark_v6_4.py`` is
imported (never edited, never copied) and *everything* except the numerical
inner loop is reused verbatim: config defaults, geometry inference, dataset
loading, corrections initialisation, half-dataset independence, PSD / FRC /
headline analysis, HDF5 + MAT writers, diagnostics plots.

Only ``reconstruct_dataset`` is replaced (``load_yaml`` is only wrapped to expand
path variables; see the end of this file).  ``run()`` in the frozen module resolves
both through the module globals at call time, so rebinding them is sufficient and
leaves the file byte identical on disk.

Numerical contract
------------------
Every update expression is transcribed one-for-one:
  frame extraction -> tilt phase -> exit wave -> fft2c (ortho, shifted)
  -> Gaussian modulus projection with detector binning, global detector scale
  and per-frame relative fluence -> ifft2c -> rPIE object update
  -> rPIE probe update (gated by update_probe_start/stop_iter) -> probe support
  -> per-frame fluence refinement -> per-frame tilt refinement,
sequentially over a per-iteration shuffled frame order drawn from the *same*
NumPy Generator as the CPU engine.  The sequential position update is NOT
batched.  End of iteration: illumination reset, amplitude clip, resolution
guardrails, probe-norm normalisation, correction-field smoothing.

Scalars that the CPU engine holds as Python floats and that feed the *next*
frame (fluence, tilts) are synced back to host each frame, exactly as on CPU.
The two rPIE denominators' max-power reductions and the per-frame relative
error stay resident on device (they are consumed only by device expressions or
by a once-per-iteration host reduction), which removes ~3 of 4 syncs per frame
without changing any expression.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import signal
import sys
import time
from functools import partial as _partial
from pathlib import Path
from typing import Any

import h5py
import numpy as np

CORE_DIR = Path(__file__).resolve().parent.parent
FROZEN_ENGINE = CORE_DIR / "batey_lmj_rpie_reconstruct_benchmark_v6_4.py"
FROZEN_MD5 = "3471ea215dd6884f95e1d803fd9592b1"


def load_frozen_engine(verify_md5: bool = True):
    """Import the frozen CPU engine from its path without touching sys.path."""
    if verify_md5:
        import hashlib
        h = hashlib.md5(FROZEN_ENGINE.read_bytes()).hexdigest()
        if h != FROZEN_MD5:
            raise RuntimeError(
                f"frozen engine md5 mismatch: {h} != {FROZEN_MD5}. "
                "The upstream engine must stay byte-identical."
            )
    name = "batey_lmj_rpie_reconstruct_benchmark_v6_4"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, FROZEN_ENGINE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E = load_frozen_engine()

# Campaign output naming.  The ENGINE dataset name (== the forward input directory)
# stays h5_full / h5_half_A / h5_half_B, because it keys half_dataset_independence
# (`is_half_dataset_name`), the per-dataset seed offsets and the dataset_overrides.
# Only the OUTPUT directory is renamed, to the campaign's even/odd vocabulary.
#
# A == even and B == odd is not a convention we chose: the forward simulator assigns
# `is_half_A = (sidx % 2 == 0)`, i.e. half A collects the EVEN temporal subframes.
DEFAULT_OUTPUT_ALIASES = {
    "h5_full": "full",
    "h5_half_A": "even",            # binomial-thinning halves (c02 default, decision C28)
    "h5_half_B": "odd",
    "h5_half_A_epoch": "even_epoch",  # legacy first-half/second-half exposure split,
    "h5_half_B_epoch": "odd_epoch",   # kept as the control for the thinning-vs-epoch test
}


def output_alias(cfg: dict, dataset_name: str) -> str:
    aliases = dict(DEFAULT_OUTPUT_ALIASES)
    aliases.update((cfg.get("gpu", {}) or {}).get("output_dataset_aliases", {}) or {})
    return str(aliases.get(dataset_name, dataset_name))

import cupy as cp  # noqa: E402  (imported after the engine so CUDA init is late)

# ---------------------------------------------------------------------------
# GPU primitives -- one-for-one with the frozen engine's NumPy versions
# ---------------------------------------------------------------------------


def fft2c_g(x):
    return cp.fft.fftshift(
        cp.fft.fft2(cp.fft.ifftshift(x, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )


def ifft2c_g(x):
    return cp.fft.fftshift(
        cp.fft.ifft2(cp.fft.ifftshift(x, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )


def bin_sum_g(img, by, bx):
    ny, nx = img.shape
    if ny % by != 0 or nx % bx != 0:
        raise ValueError(f"cannot bin image of shape {img.shape} by ({by}, {bx})")
    return img.reshape(ny // by, by, nx // bx, bx).sum(axis=(1, 3))


def expand_blocks_g(img, by, bx):
    return cp.repeat(cp.repeat(img, by, axis=0), bx, axis=1)


def extract_view_bilinear_g(obj, m, patch_shape):
    npz, npx = patch_shape
    s00 = obj[m.iz:m.iz + npz, m.ix:m.ix + npx]
    s01 = obj[m.iz:m.iz + npz, m.ix + 1:m.ix + 1 + npx]
    s10 = obj[m.iz + 1:m.iz + 1 + npz, m.ix:m.ix + npx]
    s11 = obj[m.iz + 1:m.iz + 1 + npz, m.ix + 1:m.ix + 1 + npx]
    return m.w00 * s00 + m.w01 * s01 + m.w10 * s10 + m.w11 * s11


def scatter_add_bilinear_g(obj, m, patch_delta):
    npz, npx = patch_delta.shape
    obj[m.iz:m.iz + npz, m.ix:m.ix + npx] += m.w00 * patch_delta
    obj[m.iz:m.iz + npz, m.ix + 1:m.ix + 1 + npx] += m.w01 * patch_delta
    obj[m.iz + 1:m.iz + 1 + npz, m.ix:m.ix + npx] += m.w10 * patch_delta
    obj[m.iz + 1:m.iz + 1 + npz, m.ix + 1:m.ix + 1 + npx] += m.w11 * patch_delta


def build_illumination_map_g(object_shape, mappings, probe_intensity):
    illum = cp.zeros(object_shape, dtype=cp.float32)
    patch = probe_intensity.astype(cp.float32, copy=False)
    for m in mappings:
        scatter_add_bilinear_g(illum, m, patch)
    return illum


def linear_tilt_phase_matrix_g(x_m, z_m, wavelength, tilt_x_rad, tilt_z_rad):
    if tilt_x_rad == 0.0 and tilt_z_rad == 0.0:
        return cp.ones((z_m.size, x_m.size), dtype=cp.complex64)
    k = 2.0 * math.pi / wavelength
    px = cp.exp(1j * k * x_m * float(tilt_x_rad))
    pz = cp.exp(1j * k * z_m * float(tilt_z_rad))
    return cp.asarray(pz[:, None] * px[None, :], dtype=cp.complex64)


def rpie_denominator_g(local_power, max_power, alpha, eps):
    return (1.0 - alpha) * local_power + alpha * max_power + eps


def epie_denominator_g(max_power, shape, eps):
    return cp.full(shape, max_power + eps, dtype=cp.float32)


def frame_modulus_projection_g(psi_det, measured_counts, oversample,
                               global_detector_scale, fluence_rel, eps):
    """Gaussian modulus projection.  rel_err is returned as a 0-d device scalar."""
    pred_intensity = cp.abs(psi_det) ** 2
    pred_binned_raw = bin_sum_g(pred_intensity, oversample, oversample) if oversample > 1 else pred_intensity
    pred_counts_base = float(global_detector_scale) * pred_binned_raw
    pred_counts = max(float(fluence_rel), eps) * pred_counts_base
    scale_phys = cp.sqrt((measured_counts + eps) / (pred_counts + eps))
    scale_comp = expand_blocks_g(scale_phys, oversample, oversample) if oversample > 1 else scale_phys
    psi_corr = psi_det * scale_comp
    rel_err = (cp.sqrt(cp.mean((pred_counts - measured_counts) ** 2, dtype=cp.float64))
               / (cp.mean(measured_counts, dtype=cp.float64) + eps))
    return psi_corr, pred_binned_raw.astype(cp.float32), pred_counts.astype(cp.float32), rel_err


def apply_object_constraints_g(obj, cfg):
    if bool(cfg.get("clip_object_amplitude", False)):
        amp = cp.abs(obj)
        ph = cp.angle(obj)
        amp = cp.clip(amp, float(cfg.get("clip_min", 0.0)), float(cfg.get("clip_max", 1.2)))
        obj[...] = amp * cp.exp(1j * ph)


def normalize_probe_norm_g(probe, obj, target_norm, eps=1e-12):
    current = float(cp.sqrt(cp.sum(cp.abs(probe) ** 2, dtype=cp.float64)))
    if current <= eps:
        return
    scale = float(target_norm) / current
    probe *= scale
    obj /= scale


def radial_frequency_map_g(shape, dz_m, dx_m):
    nz, nx = shape
    fz = cp.fft.fftshift(cp.fft.fftfreq(nz, d=dz_m))
    fx = cp.fft.fftshift(cp.fft.fftfreq(nx, d=dx_m))
    FX, FZ = cp.meshgrid(fx, fz, indexing="xy")
    return cp.sqrt(FX * FX + FZ * FZ)


def butterworth_lowpass_mask_g(shape, dz_m, dx_m, cutoff_lp_per_m, order):
    rr = radial_frequency_map_g(shape, dz_m, dx_m)
    cutoff = max(float(cutoff_lp_per_m), 1e-30)
    return 1.0 / cp.sqrt(1.0 + (rr / cutoff) ** (2 * int(order)))


def apply_resolution_guardrail_g(field, dx_m, dz_m, half_period_nm, order, mix,
                                 background=0.0 + 0.0j):
    if half_period_nm <= 0:
        return field
    cutoff_lp_per_m = 1.0 / (2.0 * half_period_nm * 1e-9)
    # field may be (nz, nx) or a mode stack (n_modes, nz, nx); the mask is 2-D and
    # broadcasts over the leading mode axis
    mask = butterworth_lowpass_mask_g(field.shape[-2:], dz_m, dx_m, cutoff_lp_per_m, order=order)
    delta = field - background
    filt = ifft2c_g(fft2c_g(delta) * mask)
    return cp.asarray(background + (1.0 - mix) * delta + mix * filt, dtype=field.dtype)


def maybe_apply_regularization_g(cfg, iter_idx, object_est, probe_est,
                                 object_dx_m, object_dz_m, probe_dx_m, probe_dz_m,
                                 probe_support):
    rcfg = cfg.get("regularization", {})

    ocfg = rcfg.get("object_resolution_guardrail", {})
    if bool(ocfg.get("enabled", False)):
        start_it = int(ocfg.get("start_iter", 1))
        stop_it = int(ocfg.get("stop_iter", start_it))
        target = E.linear_schedule(iter_idx, start_it, stop_it,
                                   float(ocfg.get("start_half_period_nm", 1500.0)),
                                   float(ocfg.get("end_half_period_nm", 900.0)))
        bg = complex(float(ocfg.get("background_real", 1.0)), float(ocfg.get("background_imag", 0.0)))
        object_est = apply_resolution_guardrail_g(
            object_est, dx_m=object_dx_m, dz_m=object_dz_m, half_period_nm=target,
            order=int(ocfg.get("order", 6)), mix=float(ocfg.get("mix", 1.0)), background=bg)

    pcfg = rcfg.get("probe_resolution_guardrail", {})
    if bool(pcfg.get("enabled", False)):
        start_it = int(pcfg.get("start_iter", 1))
        stop_it = int(pcfg.get("stop_iter", start_it))
        target = E.linear_schedule(iter_idx, start_it, stop_it,
                                   float(pcfg.get("start_half_period_nm", 1200.0)),
                                   float(pcfg.get("end_half_period_nm", 850.0)))
        probe_est = apply_resolution_guardrail_g(
            probe_est, dx_m=probe_dx_m, dz_m=probe_dz_m, half_period_nm=target,
            order=int(pcfg.get("order", 6)), mix=float(pcfg.get("mix", 0.25)),
            background=0.0 + 0.0j)
        if probe_support is not None:
            probe_est *= probe_support

    return object_est, probe_est


def predict_open_counts_raw_g(probe_est, oversample):
    psi = fft2c_g(probe_est)
    inten = cp.abs(psi) ** 2
    return bin_sum_g(inten, oversample, oversample) if oversample > 1 else inten


# ---------------------------------------------------------------------------
# Exposure fraction -- defect E5-a (decision C216)
# ---------------------------------------------------------------------------
# `global_detector_scale` calibrates predicted counts against the OPEN BEAM,
# which is always recorded at FULL exposure.  A binomially thinned half carries
# half the photons, so reusing the same open-beam total makes a half run's
# global scale ~2x too large.  With `probe_norm` fixed and fluence clipped to
# [0.7, 1.3] the solver cannot absorb it there, so it lands in object amplitude
# (observed 0.64-0.68 ~ 1/sqrt(2)).  Every half-based conclusion computed before
# this fix is suspect.
#
# Fix: scale the open-beam total by this dataset's exposure relative to the open
# beam's.  Object transmission cancels in the ratio dataset/full, so that ratio
# IS the exposure fraction.  For the full dataset the factor is exactly 1.0 and
# IEEE754 guarantees x * 1.0 == x, so the full path is bit-identical BY
# CONSTRUCTION (also checked empirically).
REFERENCE_DATASET_NAME = "h5_full"
COUNT_STATS_COLUMN = {
    "h5_full": "realized_sum_full",
    "h5_half_A": "realized_sum_A",
    "h5_half_B": "realized_sum_B",
}


def _exposure_fraction_from_count_stats(bundle, ref_name):
    """Ratio from the forward sidecar, restricted to the bundle's own frames."""
    import csv
    col = COUNT_STATS_COLUMN.get(str(bundle.name))
    ref_col = COUNT_STATS_COLUMN.get(str(ref_name))
    tsv = Path(bundle.data_dir).parent / "count_stats.tsv"
    if col is None or ref_col is None or not tsv.exists():
        return None
    want = {int(i) for i in np.asarray(bundle.frame_indices).ravel().tolist()}
    num = den = 0.0
    with open(tsv, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            try:
                if int(row["file_idx"]) not in want:
                    continue
                num += float(row[col])
                den += float(row[ref_col])
            except (KeyError, ValueError):
                return None
    if not (num > 0.0 and den > 0.0):
        return None
    return float(num) / float(den), f"count_stats.tsv[{col}/{ref_col}] over {len(want)} frames"


def _exposure_fraction_from_sibling(bundle, ref_name):
    """Ratio measured directly against the sibling full dataset's frames."""
    import h5py
    ref_dir = Path(bundle.data_dir).parent / str(ref_name)
    if not ref_dir.is_dir():
        return None
    num = float(np.sum(bundle.counts, dtype=np.float64))
    den = 0.0
    n_read = 0
    for fp in bundle.file_paths:
        rp = ref_dir / Path(fp).name
        if not rp.exists():
            return None
        with h5py.File(rp, "r") as hf:
            den += float(np.sum(np.asarray(hf[bundle.detector_dataset_name][()],
                                           dtype=np.float64)))
        n_read += 1
    if not (num > 0.0 and den > 0.0):
        return None
    return float(num) / den, f"sibling_frames[{ref_name}] over {n_read} frames"


def resolve_exposure_fraction(cfg, bundle):
    """(fraction, provenance) for this dataset relative to the open beam's exposure."""
    spec = (cfg.get("input", {}) or {}).get("exposure_fraction", "auto")
    if isinstance(spec, bool):
        spec = "auto" if spec else "off"
    if isinstance(spec, (int, float)):
        return float(spec), "config:input.exposure_fraction"
    mode = str(spec.get("mode", "auto") if isinstance(spec, dict) else spec).lower()
    ref = str((spec.get("reference") if isinstance(spec, dict) else None)
              or REFERENCE_DATASET_NAME)
    if mode in ("off", "none", "disabled"):
        return 1.0, "disabled:input.exposure_fraction"
    if str(bundle.name) == ref:
        return 1.0, "reference_dataset_exact"
    for fn in (_exposure_fraction_from_count_stats, _exposure_fraction_from_sibling):
        got = fn(bundle, ref)
        if got is not None:
            return got
    raise RuntimeError(
        f"cannot determine the exposure fraction for dataset '{bundle.name}' "
        f"(data_dir={bundle.data_dir}, reference='{ref}'). The open beam is a "
        f"FULL-exposure measurement, so using it unscaled would set "
        f"global_detector_scale wrong by 1/fraction (defect E5-a). Supply "
        f"input.exposure_fraction explicitly rather than defaulting to 1.0."
    )


def validate_exposure_fraction(frac, provenance, dataset_name):
    if not (np.isfinite(frac) and 0.0 < frac <= 1.05):
        raise RuntimeError(f"exposure fraction {frac!r} for '{dataset_name}' is out of "
                           f"range (0, 1.05] (source: {provenance})")
    if E.is_half_dataset_name(dataset_name) and abs(frac - 0.5) > 0.05:
        raise RuntimeError(f"'{dataset_name}' is a half dataset but its measured exposure "
                           f"fraction is {frac:.4f}, not ~0.5 (source: {provenance}). "
                           f"Refusing to run on an exposure model this far off.")
    if (not E.is_half_dataset_name(dataset_name)) and frac < 0.95:
        raise RuntimeError(f"'{dataset_name}' is not a half dataset but its measured "
                           f"exposure fraction is {frac:.4f} (source: {provenance}).")
    return True


def compute_global_detector_scale_g(open_beam_g, probe_est, oversample, eps,
                                    exposure_fraction=1.0):
    if open_beam_g is None:
        return 1.0
    pred_open = predict_open_counts_raw_g(probe_est, oversample)
    denom = float(cp.sum(pred_open, dtype=cp.float64))
    if denom <= eps:
        return 1.0
    # exposure_fraction is exactly 1.0 for the full dataset -> bit-identical
    return (float(exposure_fraction)
            * float(cp.sum(open_beam_g, dtype=cp.float64)) / denom)


def compute_centroid_xy_g(img, threshold_rel=0.0, window_rel=1.0, sigma_px=0.0):
    import cupyx.scipy.ndimage as cndi
    arr = img.astype(cp.float64, copy=False)
    if sigma_px > 0:
        arr = cndi.gaussian_filter(arr, sigma=sigma_px)
    nz, nx = arr.shape
    if 0.0 < window_rel < 1.0:
        wz = max(3, int(round(window_rel * nz)))
        wx = max(3, int(round(window_rel * nx)))
        z0 = nz // 2 - wz // 2
        x0 = nx // 2 - wx // 2
        arr = arr[z0:z0 + wz, x0:x0 + wx]
        offset_z, offset_x = z0, x0
    else:
        offset_z = offset_x = 0
    maxv = float(cp.max(arr))
    if maxv <= 0.0:
        return 0.0, 0.0
    if threshold_rel > 0:
        arr = cp.where(arr >= threshold_rel * maxv, arr, 0.0)
    total = float(cp.sum(arr))
    if total <= 0.0:
        return 0.0, 0.0
    zz, xx = cp.indices(arr.shape, dtype=cp.float64)
    cx = float(cp.sum(arr * xx) / total) + offset_x
    cz = float(cp.sum(arr * zz) / total) + offset_z
    return cx, cz


def estimate_detector_shift_from_lowfreq_g(measured_counts, predicted_counts,
                                           sigma_px, window_rel, threshold_rel):
    cx_m, cz_m = compute_centroid_xy_g(measured_counts, threshold_rel, window_rel, sigma_px)
    cx_p, cz_p = compute_centroid_xy_g(predicted_counts, threshold_rel, window_rel, sigma_px)
    return cx_m - cx_p, cz_m - cz_p


# ---------------------------------------------------------------------------
# Mixed-state (multi-mode) rPIE  -- ADDITIVE OPTION, absent from the frozen engine
# ---------------------------------------------------------------------------
# Batey et al. reconstruct with a mixed-state ePIE: their PtyREX parameter sweep
# includes "the number of source states" (p. 8-9).  The D-COH diagnostic showed a
# single-mode solver cannot reconstruct the object at the anchor's derived source
# angular width of 181.8 urad.  This adds Thibault-Menzel mode summation while
# keeping the rPIE update form of the single-mode solver.
#
#   psi_m   = O_view * P_m          (one exit wave per probe mode)
#   I_pred  = sum_m |F[psi_m]|^2    (modes add in INTENSITY -- they are mutually
#                                    incoherent, which is the whole point)
#   Psi'_m  = Psi_m * sqrt(I_meas / I_pred)      (ONE common modulus scale)
#   dO      = beta_O * sum_m conj(P_m) dpsi_m / [(1-a_O) sum_m|P_m|^2
#                                                + a_O max(sum_m|P_m|^2) + eps]
#   dP_m    = beta_P * conj(O_view) dpsi_m / [(1-a_P)|O_view|^2
#                                             + a_P max|O_view|^2 + eps]
#
# At n_modes = 1 every sum collapses to its single term, so this code path is
# bit-identical to the single-mode path.  That is asserted as a regression test
# (`mixed_state.force_multimode_path: true` routes N=1 through here).


def hermite_gauss_modes(prior, n_modes, x_m, z_m, weights=None):
    """Initial probe modes: the approximate prior modulated by a Hermite-Gauss
    basis, Gram-Schmidt orthonormalised, then scaled by sqrt(weight_m).

    Mode 0 is the prior itself, so N=1 reproduces the single-mode initialisation
    exactly and larger N only adds structure orthogonal to it.
    """
    if int(n_modes) <= 1:
        # exact identity, so the N=1 multi-mode path is bit-identical to the
        # single-mode path (a normalise-then-rescale round trip would not be)
        return prior[None, :, :].copy()
    nz, nx = prior.shape
    inten = cp.abs(prior) ** 2
    tot = float(cp.sum(inten))
    zz = cp.asarray(z_m, dtype=cp.float64)[:, None]
    xx = cp.asarray(x_m, dtype=cp.float64)[None, :]
    cz = float(cp.sum(inten * zz) / tot); cx = float(cp.sum(inten * xx) / tot)
    sz = float(cp.sqrt(cp.sum(inten * (zz - cz) ** 2) / tot))
    sx = float(cp.sqrt(cp.sum(inten * (xx - cx) ** 2) / tot))
    u = (xx - cx) / max(sx, 1e-30); v = (zz - cz) / max(sz, 1e-30)

    def herm(n, t):
        h0 = cp.ones_like(t); 
        if n == 0:
            return h0
        h1 = 2.0 * t
        for k in range(2, n + 1):
            h0, h1 = h1, 2.0 * t * h1 - 2.0 * (k - 1) * h0
        return h1

    order = sorted(((p + q, p, q) for p in range(6) for q in range(6)))[:int(n_modes)]
    modes = []
    for _, pq, qq in order:
        m = prior * (herm(pq, u) * herm(qq, v)).astype(prior.dtype)
        for prev in modes:                       # Gram-Schmidt
            m = m - prev * (cp.sum(cp.conj(prev) * m) / cp.sum(cp.conj(prev) * prev))
        nrm = cp.sqrt(cp.sum(cp.abs(m) ** 2))
        if float(nrm) <= 0:
            m = cp.zeros_like(prior); nrm = cp.asarray(1.0)
        modes.append(m / nrm)
    P = cp.stack(modes, axis=0)
    if weights is None:
        weights = default_mode_weights(int(n_modes))
    w = cp.asarray(np.asarray(weights, dtype=np.float64)[:int(n_modes)])
    w = w / cp.sum(w)
    total_norm = cp.sqrt(cp.sum(cp.abs(prior) ** 2))
    P = P * cp.sqrt(w)[:, None, None] * total_norm
    return P.astype(prior.dtype)


def tilt_modes(prior, n_modes, x_m, z_m, wavelength, angular_fwhm_urad):
    """Probe modes for a spatially incoherent SOURCE, i.e. a far-field convolution.

    `partial_coherence.model: gaussian_source_image` convolves the DETECTOR
    intensity with a Gaussian of angular width `angular_fwhm_urad`.  In mode
    language that is not an amplitude modulation of the probe -- it is a set of
    source points illuminating the sample from slightly different **directions**:

        P_m(r) = P_0(r) * exp(i k (theta_x,m x + theta_z,m z))

    with the mode weights given by the source's angular distribution.  A tilt is
    a pure phase ramp, so |P_m| is unchanged and every mode keeps the prior's
    support -- exactly the physics the forward model implements, and a different
    subspace from a Hermite-Gauss amplitude basis.

    Angles are placed on the Gauss-Hermite quadrature nodes of the Gaussian, which
    is its optimal N-point discretisation; weights are the quadrature weights.
    """
    n_side = int(math.ceil(math.sqrt(int(n_modes))))
    nodes, wts = np.polynomial.hermite_e.hermegauss(n_side)   # weight exp(-t^2/2)
    sigma = float(angular_fwhm_urad) * 1e-6 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    k = 2.0 * math.pi / float(wavelength)
    cand = []
    for iz, tz in enumerate(nodes):
        for ix, tx in enumerate(nodes):
            cand.append((float(wts[iz] * wts[ix]), float(tx) * sigma, float(tz) * sigma))
    cand.sort(key=lambda c: -c[0])
    cand = cand[:int(n_modes)]
    w = np.asarray([c[0] for c in cand], dtype=np.float64); w /= w.sum()
    xg = cp.asarray(x_m, dtype=cp.float64)[None, :]
    zg = cp.asarray(z_m, dtype=cp.float64)[:, None]
    total_norm = cp.sqrt(cp.sum(cp.abs(prior) ** 2))
    modes = []
    for (wi, tx, tz) in cand:
        ramp = cp.exp(1j * k * (xg * tx + zg * tz)).astype(prior.dtype)
        modes.append(prior * ramp)
    P = cp.stack(modes, axis=0)
    P = P / cp.sqrt(cp.sum(cp.abs(P) ** 2, axis=(1, 2), keepdims=True))
    P = P * cp.asarray(np.sqrt(w))[:, None, None] * total_norm
    return P.astype(prior.dtype), [float(v) for v in w], [(c[1], c[2]) for c in cand]


def default_mode_weights(n_modes: int, center_fraction: float = 0.75):
    """Fallback occupation numbers, used until a physical rule is supplied.

    Mode 0 holds `center_fraction`; the rest decay geometrically.  Replaced
    verbatim by `mixed_state.mode_weights` when that is provided.
    """
    if n_modes <= 1:
        return [1.0]
    rest = np.geomspace(1.0, 0.15, n_modes - 1)
    rest = rest / rest.sum() * (1.0 - center_fraction)
    return [center_fraction] + list(rest)


def _n_needed_for(z, target):
    """Modes required to reach `target`, from the FULL spectrum in this npz.

    Searched on `full_2d_cum` when present: the exported `weights` / `cum_weights`
    cover only the retained modes and stop below 1.0, so searchsorted past their end
    returns the array length -- a plausible wrong count (C189).  Returns None
    rather than a guess if no array in the file reaches the target.
    """
    import numpy as _np
    for key in ("full_2d_cum",):
        if key in getattr(z, "files", []):
            c = _np.asarray(z[key]).ravel()
            if c.size and c.max() >= target:
                return int(_np.searchsorted(c, target) + 1)
    return None


def orthogonalise_modes(P):
    """Re-orthogonalise the probe modes by SVD of the mode stack.

    Standard mixed-state practice: without it the modes drift toward each other
    and the extra states stop being independent.  Preserves total power and the
    span, so it changes the basis, not the model.
    """
    n = P.shape[0]
    A = P.reshape(n, -1)
    U, S, Vh = cp.linalg.svd(A, full_matrices=False)
    return (cp.diag(S) @ Vh).reshape(P.shape).astype(P.dtype)


def mode_occupancy(P):
    p = cp.sum(cp.abs(P) ** 2, axis=(1, 2))
    t = float(cp.sum(p))
    return [float(v) / t for v in cp.asnumpy(p)] if t > 0 else [0.0] * P.shape[0]


def frame_modulus_projection_mm(psi_det, measured_counts, oversample,
                                global_detector_scale, fluence_rel, eps):
    """Modulus projection over a mode stack: intensities add, one common scale."""
    pred_intensity = cp.sum(cp.abs(psi_det) ** 2, axis=0)
    pred_binned_raw = bin_sum_g(pred_intensity, oversample, oversample) if oversample > 1 else pred_intensity
    pred_counts_base = float(global_detector_scale) * pred_binned_raw
    pred_counts = max(float(fluence_rel), eps) * pred_counts_base
    scale_phys = cp.sqrt((measured_counts + eps) / (pred_counts + eps))
    scale_comp = expand_blocks_g(scale_phys, oversample, oversample) if oversample > 1 else scale_phys
    psi_corr = psi_det * scale_comp[None, :, :]
    rel_err = (cp.sqrt(cp.mean((pred_counts - measured_counts) ** 2, dtype=cp.float64))
               / (cp.mean(measured_counts, dtype=cp.float64) + eps))
    return psi_corr, pred_binned_raw.astype(cp.float32), pred_counts.astype(cp.float32), rel_err


def compute_global_detector_scale_mm(open_beam_g, P, oversample, eps,
                                     exposure_fraction=1.0):
    if open_beam_g is None:
        return 1.0
    inten = cp.sum(cp.abs(fft2c_g(P)) ** 2, axis=0)
    pred_open = bin_sum_g(inten, oversample, oversample) if oversample > 1 else inten
    denom = float(cp.sum(pred_open, dtype=cp.float64))
    if denom <= eps:
        return 1.0
    # exposure_fraction is exactly 1.0 for the full dataset -> bit-identical
    return (float(exposure_fraction)
            * float(cp.sum(open_beam_g, dtype=cp.float64)) / denom)


def normalize_probe_norm_mm(P, obj, target_norm, eps=1e-12):
    current = float(cp.sqrt(cp.sum(cp.abs(P) ** 2, dtype=cp.float64)))
    if current <= eps:
        return
    scale = float(target_norm) / current
    P *= scale
    obj /= scale

# ---------------------------------------------------------------------------
# Blur-aware modulus projection -- ADDITIVE OPTION (physics-informed control)
# ---------------------------------------------------------------------------
# Mixed state gives the solver FREE modes, and the blur can then be explained
# either by the illumination or by a softened object -- rPIE has no preference
# (the identifiability problem this campaign identified).  This option removes
# that freedom instead of adding to it: the source's angular distribution is a
# KNOWN, FIXED kernel, so the only unknown left is the object.
#
# The forward model applies exactly this operation (forward v6_sweep :1979-1980):
#   det_comp = apply_source_blur(det_comp, sigma_comp_px, truncate)   # comp grid
#   det_phys = bin_sum(det_comp, oversample, oversample)              # then bin
# so the inverse matches it term for term:
#   I_c = |Psi|^2  ->  I_c (*) G  ->  bin  ->  compare to I_meas
#   Psi' = Psi * sqrt(I_meas / (I_c (*) G))     ratio applied to the coherent field
#
# sigma is read from the forward case's own simulation_summary.json, so it is
# flux- and seed-independent by construction and can never be tuned per case.


def forward_blur_sigma_comp_px(case_dir) -> tuple[float, float]:
    """(sigma on the computational grid, truncate) from the forward's own summary."""
    import json as _json
    f = Path(case_dir) / "simulation_summary.json"
    if not f.exists():
        return 0.0, 4.0
    pc = (_json.loads(f.read_text()) or {}).get("partial_coherence", {}) or {}
    if not pc.get("applied", False):
        return 0.0, 4.0
    return (float(pc.get("detector_blur_sigma_comp_px", 0.0)),
            float(pc.get("kernel_truncate_sigma", 4.0)))


def pinhole_airy_reference(shape, det_pixel_m, wavelength_m, z_det_m, aperture_diameter_m):
    """Fraunhofer intensity of a circular pinhole -- the coherent reference beam.

    I(r) = [2 J1(x)/x]^2,  x = pi D r / (lambda z).  First zero at 1.22 lambda z / D.
    Computed on the detector's physical grid.  This is the reference the direct-beam
    width must be compared against; the approximate prior probe cannot serve because
    its far field is broader than the measured beam.
    """
    from scipy.special import j1
    nz, nx = shape
    zz, xx = np.indices((nz, nx), dtype=np.float64)
    r = np.hypot(zz - nz // 2, xx - nx // 2) * float(det_pixel_m)
    x = np.pi * float(aperture_diameter_m) * r / (float(wavelength_m) * float(z_det_m))
    with np.errstate(invalid="ignore", divide="ignore"):
        img = (2.0 * j1(x) / x) ** 2
    img[~np.isfinite(img)] = 1.0
    return cp.asarray(img)


def estimate_blur_sigma_from_data(open_beam_g, probe_est, oversample, window_rel=0.6,
                                  background_percentile=20.0, coherent_reference=None):
    """Estimate the source-blur sigma FROM THE DATA, not from the forward config.

    A real experiment does not know the source angular width; it has to be read off
    the direct beam.  The measured open beam is the pinhole's coherent diffraction
    pattern convolved with the source angular distribution, so in second moments

        m2(measured) = m2(coherent) + m2(source)      (widths add in quadrature)

    The coherent reference is the prior probe's own far field, which the
    reconstruction already has.  Returns sigma on the COMPUTATIONAL grid, so it is
    directly comparable to `detector_blur_sigma_comp_px` -- but it is derived only
    from the open-beam measurement and the probe prior.

    Returns (sigma_comp_px, diagnostics dict).
    """
    if open_beam_g is None:
        return 0.0, {"error": "no open beam"}
    meas = cp.asarray(open_beam_g, dtype=cp.float64)
    if coherent_reference is not None:
        coh = cp.asarray(coherent_reference, dtype=cp.float64)
    else:
        # The approximate prior probe is NOT a usable coherent reference: its
        # far field is BROADER than the measured beam (measured m2 210 vs prior
        # 334 px^2 on the anchor), which makes the quadrature difference negative.
        # c01 D45 already recorded this prior's 98.95% open-beam residual.
        coh = cp.abs(fft2c_g(probe_est)) ** 2
        if coh.ndim == 3:
            coh = cp.sum(coh, axis=0)
        coh = bin_sum_g(coh, oversample, oversample) if oversample > 1 else coh

    def m2(img):
        nz, nx = img.shape
        wz = max(4, int(round(window_rel * nz))); wx = max(4, int(round(window_rel * nx)))
        z0, x0 = nz // 2 - wz // 2, nx // 2 - wx // 2
        a = img[z0:z0 + wz, x0:x0 + wx]
        bg = cp.percentile(a, background_percentile)
        a = cp.maximum(a - bg, 0.0)
        tot = float(cp.sum(a))
        if tot <= 0:
            return float("nan"), (0.0, 0.0)
        zz, xx = cp.indices(a.shape, dtype=cp.float64)
        cz = float(cp.sum(a * zz) / tot); cx = float(cp.sum(a * xx) / tot)
        r2 = (zz - cz) ** 2 + (xx - cx) ** 2
        return float(cp.sum(a * r2) / tot), (cz + z0, cx + x0)

    m2_meas, c_meas = m2(meas)
    m2_coh, c_coh = m2(coh)
    # 2-D Gaussian: m2 = 2 sigma^2
    var = (m2_meas - m2_coh) / 2.0
    sigma_phys = float(np.sqrt(var)) if var > 0 else 0.0
    return sigma_phys * oversample, {
        "m2_measured_px2": m2_meas, "m2_coherent_px2": m2_coh,
        "sigma_phys_px": sigma_phys, "sigma_comp_px": sigma_phys * oversample,
        "centroid_measured": c_meas, "centroid_coherent": c_coh,
        "window_rel": window_rel, "background_percentile": background_percentile,
        "method": "second-moment quadrature difference of open beam vs prior far field"}


def apply_source_blur_g(img, sigma_px, truncate=4.0):
    """Match forward `apply_source_blur`: constant(0) padding, same truncation."""
    if not sigma_px or sigma_px < 1e-3:
        return img
    import cupyx.scipy.ndimage as cndi
    return cndi.gaussian_filter(img, sigma=float(sigma_px), mode="constant", cval=0.0,
                                truncate=float(truncate))


def frame_modulus_projection_blur(psi_det, measured_counts, oversample,
                                  global_detector_scale, fluence_rel, eps,
                                  blur_sigma_comp_px=0.0, blur_truncate=4.0):
    """Single-mode projection with the known source blur folded into the forward."""
    pred_intensity = cp.abs(psi_det) ** 2
    pred_intensity = apply_source_blur_g(pred_intensity, blur_sigma_comp_px, blur_truncate)
    pred_binned_raw = bin_sum_g(pred_intensity, oversample, oversample) if oversample > 1 else pred_intensity
    pred_counts_base = float(global_detector_scale) * pred_binned_raw
    pred_counts = max(float(fluence_rel), eps) * pred_counts_base
    scale_phys = cp.sqrt((measured_counts + eps) / (pred_counts + eps))
    scale_comp = expand_blocks_g(scale_phys, oversample, oversample) if oversample > 1 else scale_phys
    psi_corr = psi_det * scale_comp
    rel_err = (cp.sqrt(cp.mean((pred_counts - measured_counts) ** 2, dtype=cp.float64))
               / (cp.mean(measured_counts, dtype=cp.float64) + eps))
    return psi_corr, pred_binned_raw.astype(cp.float32), pred_counts.astype(cp.float32), rel_err


_BLUR_NORM_CACHE: dict = {}


def blur_constant_norm(shape, sigma_comp_px, truncate):
    """B(ones) for this grid and kernel, cached.  C03-016.

    The RL projection is `psi' = psi * sqrt(B^T[I_meas/(B I_pred)])`.  At the
    solution the ratio is 1, so psi' == psi requires B(1) == 1.  It is not: the
    blur loses mass off the array edge, so B(1) falls to 0.268 at the corner and
    0.517 at edge-mid (1.000000 in the interior), and psi is shrunk to 51.7% at
    the corner AT THE EXACT SOLUTION -- measured, T1_fixedpoint_check.

    Dividing the adjoint result by this makes B(1)/B(1) == 1 by construction, so
    the fixed point holds to machine precision everywhere including the boundary,
    without changing the interior where B(1) was already 1 to 2.4e-07.

    sigma = 0 makes apply_source_blur_g the identity, so the norm is exactly ones
    and the sigma -> 0 reduction to the standard projection is preserved.
    """
    key = (tuple(shape), float(sigma_comp_px), float(truncate))
    n = _BLUR_NORM_CACHE.get(key)
    if n is None:
        n = apply_source_blur_g(cp.ones(shape, dtype=cp.float32),
                                sigma_comp_px, truncate)
        n = cp.maximum(n, 1e-6)      # guard: the corner value is ~0.27, never near 0
        _BLUR_NORM_CACHE[key] = n
    return n


def frame_modulus_projection_blur_rl(psi_det, measured_counts, oversample,
                                     global_detector_scale, fluence_rel, eps,
                                     blur_sigma_comp_px=0.0, blur_truncate=4.0):
    """Blur-aware projection in the EXACT (Richardson-Lucy / gradient) form.

    `frame_modulus_projection_blur` forms ratio = I_meas / blur(I_pred) and applies
    sqrt(ratio) straight to psi.  That is only a valid projection when the ratio is
    constant across the kernel, which fails badly here: sigma is 8.670155 detector
    px against a 3.01 px speckle.  The gradient of the blurred-intensity data term
    applies the ADJOINT of the blur to the ratio first:

        psi' = psi * sqrt( B^T [ I_meas / (B I_pred) ] )

    B is exactly self-adjoint for this kernel and boundary mode -- <Bx,y> vs <x,By>
    agrees to 2.2e-16 on both the 264^2 and 1056^2 grids -- so B^T is the same call.

    sigma -> 0 makes apply_source_blur_g the identity, so both this and the plain
    projection reduce to the standard modulus projection bit-for-bit (C119).
    """
    pred_intensity = cp.abs(psi_det) ** 2
    pred_blur = apply_source_blur_g(pred_intensity, blur_sigma_comp_px, blur_truncate)
    pred_binned_raw = bin_sum_g(pred_blur, oversample, oversample) if oversample > 1 else pred_blur
    pred_counts_base = float(global_detector_scale) * pred_binned_raw
    pred_counts = max(float(fluence_rel), eps) * pred_counts_base
    ratio_phys = (measured_counts + eps) / (pred_counts + eps)
    ratio_comp = expand_blocks_g(ratio_phys, oversample, oversample) if oversample > 1 else ratio_phys
    # the adjoint step the plain form omits
    ratio_adj = apply_source_blur_g(ratio_comp, blur_sigma_comp_px, blur_truncate)
    # C03-016: divide by B(ones) so the operator preserves constants at the
    # boundary too.  Without it psi is displaced by 4% overall (48% at the worst
    # edge pixel) AT THE EXACT SOLUTION, i.e. truth is not a fixed point.
    ratio_adj = ratio_adj / blur_constant_norm(ratio_adj.shape, blur_sigma_comp_px,
                                               blur_truncate)
    psi_corr = psi_det * cp.sqrt(cp.maximum(ratio_adj, 0.0))
    rel_err = (cp.sqrt(cp.mean((pred_counts - measured_counts) ** 2, dtype=cp.float64))
               / (cp.mean(measured_counts, dtype=cp.float64) + eps))
    return psi_corr, pred_binned_raw.astype(cp.float32), pred_counts.astype(cp.float32), rel_err


def compute_global_detector_scale_blur(open_beam_g, probe_est, oversample, eps,
                                       blur_sigma_comp_px=0.0, blur_truncate=4.0,
                                       exposure_fraction=1.0):
    if open_beam_g is None:
        return 1.0
    inten = cp.abs(fft2c_g(probe_est)) ** 2
    inten = apply_source_blur_g(inten, blur_sigma_comp_px, blur_truncate)
    pred_open = bin_sum_g(inten, oversample, oversample) if oversample > 1 else inten
    denom = float(cp.sum(pred_open, dtype=cp.float64))
    if denom <= eps:
        return 1.0
    # exposure_fraction is exactly 1.0 for the full dataset -> bit-identical
    return (float(exposure_fraction)
            * float(cp.sum(open_beam_g, dtype=cp.float64)) / denom)

# ---------------------------------------------------------------------------
# Iterative position refinement  (ADDITIVE OPTION -- absent from the frozen engine)
# ---------------------------------------------------------------------------
# The frozen engine has fluence and tilt refinement but NO position refinement:
# `apply_position_correction` only applies an offset fixed at initialisation
# (c01 D46/D54).  Under the c02 contract the truth drift is withheld
# (`initialize_from_stability_timeline: false`), so a ~100 nm rms drift stays in
# the model as a permanent per-frame error.  That is the leading candidate for
# the observed error creep, and this is its prespecified remedy.
#
# Method (standard first-order least squares, e.g. Odstrcil et al. 2018):
#   the extracted view obeys  O_view(u; t) = O(u + t/dx), so
#       psi = O_view * P   and   d(psi)/d(t/dx) = (dO_view/du) * P = G
#   to first order the residual satisfies
#       delta_psi = psi_corrected - psi_predicted ~= G_x dx_pix + G_z dz_pix
#   which is a real 2x2 least-squares problem in (dx_pix, dz_pix):
#       A_kl = Re<G_k, G_l>,  b_k = Re<G_k, delta_psi>,  delta = A^-1 b
#   Tikhonov-regularised, damped, clipped per step and in total.
#
# The estimator uses ONLY the measured data and the current object/probe
# estimates.  It never reads the truth drift; ground truth enters only as a
# scoring metric in the synthetic validation, computed outside the engine.


def _remap_one(tx_m, tz_m, patch_x0, patch_z0, obj_x0, obj_z0, dx_m, dz_m,
               npx, npz, nx, nz):
    """Rebuild one PositionMap after its position moved.  Mirrors the frozen
    `build_mappings_on_existing_axes` exactly; returns None if out of canvas."""
    x0 = (tx_m + patch_x0 - obj_x0) / dx_m
    z0 = (tz_m + patch_z0 - obj_z0) / dz_m
    ix = int(math.floor(x0)); iz = int(math.floor(z0))
    fx = float(x0 - ix); fz = float(z0 - iz)
    if ix < 0 or iz < 0 or ix + npx + 1 > nx or iz + npz + 1 > nz:
        return None
    return E.PositionMap(ix=ix, iz=iz, fx=fx, fz=fz,
                         w00=(1.0 - fx) * (1.0 - fz), w01=fx * (1.0 - fz),
                         w10=(1.0 - fx) * fz, w11=fx * fz)


def estimate_position_shift(obj_view, probe_frame, delta_exit, tikhonov=1e-3,
                            min_grad_power_rel=1e-6):
    """Least-squares sub-pixel position shift, in OBJECT PIXELS (dz, dx)."""
    gz, gx = cp.gradient(obj_view)              # d/d(row), d/d(col)
    Gx = gx * probe_frame
    Gz = gz * probe_frame
    axx = float(cp.sum(cp.real(cp.conj(Gx) * Gx), dtype=cp.float64))
    azz = float(cp.sum(cp.real(cp.conj(Gz) * Gz), dtype=cp.float64))
    axz = float(cp.sum(cp.real(cp.conj(Gx) * Gz), dtype=cp.float64))
    bx = float(cp.sum(cp.real(cp.conj(Gx) * delta_exit), dtype=cp.float64))
    bz = float(cp.sum(cp.real(cp.conj(Gz) * delta_exit), dtype=cp.float64))
    tr = axx + azz
    if not np.isfinite(tr) or tr <= 0:
        return 0.0, 0.0
    lam = float(tikhonov) * tr / 2.0
    axx += lam; azz += lam
    det = axx * azz - axz * axz
    if abs(det) <= min_grad_power_rel * tr * tr:
        return 0.0, 0.0
    dx_pix = (azz * bx - axz * bz) / det
    dz_pix = (axx * bz - axz * bx) / det
    if not (np.isfinite(dx_pix) and np.isfinite(dz_pix)):
        return 0.0, 0.0
    return float(dz_pix), float(dx_pix)


def inject_synthetic_position_error(corrections, positions, cfg_pr, out_dir):
    """TEST PATH ONLY.  Adds a known AR(1)-correlated position error so that the
    refiner can be scored on data whose error is known exactly.  Never enabled in
    production configs; the injected field is written out so scoring needs no
    access to the truth drift."""
    st = (cfg_pr.get("synthetic_test", {}) or {})
    if not bool(st.get("enabled", False)):
        return None
    rms = float(st.get("rms_nm", 100.0)) * 1e-9
    rho = float(st.get("ar1_rho", 0.8))
    rng = np.random.default_rng(int(st.get("seed", 777)))
    n = len(corrections)
    ex = np.zeros(n); ez = np.zeros(n)
    sd = math.sqrt(max(1e-12, 1.0 - rho * rho))
    for k in range(n):
        if k == 0:
            ex[k] = rng.normal(); ez[k] = rng.normal()
        else:
            ex[k] = rho * ex[k - 1] + sd * rng.normal()
            ez[k] = rho * ez[k - 1] + sd * rng.normal()
    ex *= rms / (np.std(ex) + 1e-30); ez *= rms / (np.std(ez) + 1e-30)
    for k, c in enumerate(corrections):
        c.pos_dx_m += float(ex[k]); c.pos_dz_m += float(ez[k])
        c.init_pos_source += "+synthetic_err"
    lines = ["file_idx\tinjected_dx_m\tinjected_dz_m\tinit_dx_m\tinit_dz_m"]
    for k, (c, pos) in enumerate(zip(corrections, positions)):
        lines.append(f"{pos.file_idx}\t{ex[k]:.12e}\t{ez[k]:.12e}\t"
                     f"{c.pos_dx_m:.12e}\t{c.pos_dz_m:.12e}")
    (out_dir / "synthetic_position_error.tsv").write_text("\n".join(lines) + "\n",
                                                          encoding="utf-8")
    return {"rms_nm": float(st.get("rms_nm", 100.0)), "ar1_rho": rho,
            "seed": int(st.get("seed", 777)),
            "realised_rms_nm": float(np.sqrt(np.mean(ex**2 + ez**2)) * 1e9)}


# ---------------------------------------------------------------------------
# Checkpointing, convergence selection, async PNG
# ---------------------------------------------------------------------------
_INTERRUPTED = {"flag": False, "sig": None}


def _install_signal_handlers():
    def _h(signum, frame):
        _INTERRUPTED["flag"] = True
        _INTERRUPTED["sig"] = int(signum)
        print(f"\n[GPU-rPIE] signal {signum} received -> will checkpoint at the "
              f"end of the current iteration and exit.", flush=True)
    for s in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(s, _h)
        except (ValueError, OSError):
            pass


def convergence_window(n_iter: int) -> int:
    """Tail-slope window, long enough to average out the plateau ripple.

    Measured on a 200-iteration production run: the converged plateau carries a
    ripple of period **6.1 iterations** and amplitude 2.1 % of the mean, driven by
    `correction.correction_field_smoothing.every = 6` (the smoothing pass perturbs
    the per-frame fluence/tilt fields, the error jumps, then recovers).  The true
    plateau trend is -0.022 %/iter over 140 iterations, i.e. flat.

    With the legacy 10-iteration window, **49 % of stopping points on that flat
    plateau are judged "diverging"** -- the verdict measures where you happened to
    stop, not the reconstruction.  Widening the window to ~8 ripple periods drops
    that to 1 % (w=50) and 0 % (w=60), so the window scales with the run length.
    """
    return int(max(10, min(int(n_iter) // 4, 60)))


def tail_slope_pct_per_iter(err, window: int | None = None) -> float:
    """Trend of the last `window` iterations, in % of the window mean per iteration.

    PRIMARY convergence criterion (campaign decision D35): gauge independent,
    unlike final/min which is inflated ~45x by a common photometric mis-scale.
    """
    e = np.asarray(err, dtype=np.float64)
    if e.size < 3:
        return float("nan")
    window = convergence_window(e.size) if window is None else int(window)
    w = e[-int(min(window, e.size)):]
    x = np.arange(w.size, dtype=np.float64)
    slope = float(np.polyfit(x, w, 1)[0])
    m = float(np.mean(w))
    return 100.0 * slope / m if m > 0 else float("nan")


def select_convergence_checkpoint(err, candidates, window: int | None = None,
                                  ratio_tol: float = 1.05) -> dict:
    """Data-driven checkpoint pick.  Uses the error curve ONLY.

    Prespecified rule (never looks at GT, FRC, PSD or the x1/xm comparison):
      pick the LARGEST candidate iteration k with
         (a) trailing `window`-iteration slope up to k  <= 0  %/iter   and
         (b) err[k] <= ratio_tol * min(err[1..k])
      fall back to argmin(err) if no candidate qualifies.
    """
    e = np.asarray(err, dtype=np.float64)
    window = convergence_window(e.size) if window is None else int(window)
    cands = sorted(int(c) for c in candidates if 1 <= int(c) <= e.size)
    chosen, reason = None, "fallback_argmin"
    for k in reversed(cands):
        s = tail_slope_pct_per_iter(e[:k], window)
        # ripple-aware: compare against the plateau median, not the global
        # minimum, which on a rippling plateau is just the lowest trough
        tail = e[max(0, k - window):k]
        med = float(np.median(tail)) if tail.size else float(np.min(e[:k]))
        r = float(e[k - 1] / med) if med > 0 else float("inf")
        if np.isfinite(s) and s <= 0.0 and r <= ratio_tol:
            # Name the test that actually ran.  The ratio is against the
            # PLATEAU MEDIAN, not the global minimum: on a rippling plateau the
            # minimum is just the lowest trough, so "final/min" would condemn a
            # perfectly converged run.  The old string said "final/min<=1.05"
            # and sat next to a `final_over_min` field of 1.10, which reads as
            # the rule being violated when it was not.
            chosen, reason = k, ("tail_slope(<=k)<=0 and "
                                 "err[k]/plateau_median(<=k)<=%.2f" % ratio_tol)
            break
    if chosen is None:
        chosen = int(np.argmin(e)) + 1
        if chosen not in cands and cands:
            chosen = min(cands, key=lambda c: abs(c - chosen))
    return {
        "selected_iter": int(chosen),
        "selection_rule": reason,
        "candidates": cands,
        "argmin_iter": int(np.argmin(e)) + 1,
        "final_over_min": float(e[-1] / np.min(e)) if np.min(e) > 0 else float("nan"),
        "final_over_plateau_median": float(
            e[-1] / np.median(e[-min(window, e.size):])) if e.size else float("nan"),
        "tail_slope_pct_per_iter": tail_slope_pct_per_iter(e, window),
        "tail_slope_pct_per_iter_w10": tail_slope_pct_per_iter(e, 10),
        "window": int(window),
        "plateau_ripple_ptp_pct": float(
            100.0 * np.ptp(e[-min(window, e.size):]) / np.mean(e[-min(window, e.size):]))
        if e.size else float("nan"),
    }


class PngPool:
    """Renders PNG sets in worker processes so the GPU loop never blocks."""

    def __init__(self, workers: int = 1):
        self.ex = None
        self.futs = []
        if workers <= 0:
            return
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        here = str(Path(__file__).resolve().parent)
        os.environ["PYTHONPATH"] = here + os.pathsep + os.environ.get("PYTHONPATH", "")
        os.environ.setdefault("MPLBACKEND", "Agg")
        try:
            self.ex = ProcessPoolExecutor(max_workers=int(workers),
                                          mp_context=mp.get_context("spawn"))
        except Exception as exc:  # pragma: no cover
            print(f"[GPU-rPIE] PNG pool unavailable ({exc}); rendering inline.", flush=True)
            self.ex = None

    def submit(self, payload: dict):
        if self.ex is None:
            import png_writer
            png_writer.write_snapshot(payload)
            return
        import png_writer  # ensures import errors surface in the parent first
        self.futs.append(self.ex.submit(png_writer.write_snapshot, payload))

    def drain(self, timeout: float = 900.0):
        for f in self.futs:
            try:
                f.result(timeout=timeout)
            except Exception as exc:  # pragma: no cover
                print(f"[GPU-rPIE] PNG worker error: {exc}", flush=True)
        self.futs = []

    def close(self):
        self.drain()
        if self.ex is not None:
            self.ex.shutdown(wait=True)
            self.ex = None


def _write_checkpoint(ckpt_dir: Path, it: int, object_est, probe_est, error_curve,
                      corrections, rng, global_detector_scale, extra: dict) -> Path:
    d = ckpt_dir / f"iter_{it:04d}"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "_state_partial.npz"
    np.savez(
        tmp,
        object_real=cp.asnumpy(object_est.real), object_imag=cp.asnumpy(object_est.imag),
        probe_real=cp.asnumpy(probe_est.real), probe_imag=cp.asnumpy(probe_est.imag),
        error_curve=np.asarray(error_curve, dtype=np.float64),
        pos_dx_m=np.asarray([c.pos_dx_m for c in corrections], dtype=np.float64),
        pos_dz_m=np.asarray([c.pos_dz_m for c in corrections], dtype=np.float64),
        tilt_x_rad=np.asarray([c.tilt_x_rad for c in corrections], dtype=np.float64),
        tilt_z_rad=np.asarray([c.tilt_z_rad for c in corrections], dtype=np.float64),
        fluence_rel=np.asarray([c.fluence_rel for c in corrections], dtype=np.float64),
        iteration=np.int64(it),
        global_detector_scale=np.float64(global_detector_scale),
    )
    os.replace(tmp, d / "state.npz")
    meta = {"iteration": int(it), "rng_state": json.loads(json.dumps(
        rng.bit_generator.state, default=lambda o: int(o) if isinstance(o, (np.integer,)) else str(o))),
        **extra}
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    (ckpt_dir / "LATEST").write_text(f"iter_{it:04d}\n", encoding="utf-8")
    return d


def _load_checkpoint(ckpt_dir: Path):
    latest = ckpt_dir / "LATEST"
    if not latest.exists():
        return None
    d = ckpt_dir / latest.read_text().strip()
    if not (d / "state.npz").exists():
        return None
    z = np.load(d / "state.npz")
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    return {"dir": d, "npz": z, "meta": meta, "iteration": int(z["iteration"])}


def _forward_angular_fwhm_urad(case_dir) -> float:
    """Source angular FWHM of the forward case, read from its own used_config.

    Explicit `angular_fwhm_urad` if present, else the geometry:
    source_fwhm_um * mirror_magnification / image_distance_from_sample_m.
    Returns 0.0 when partial coherence is disabled.
    """
    import yaml as _yaml
    f = Path(case_dir) / "used_config.yaml"
    if not f.exists():
        return 0.0
    c = (_yaml.safe_load(f.read_text()) or {}).get("partial_coherence", {}) or {}
    if not c.get("enabled", False):
        return 0.0
    if c.get("angular_fwhm_urad") is not None:
        return float(c["angular_fwhm_urad"])
    return (float(c["source_fwhm_um"]) * float(c["mirror_magnification"])
            / float(c["image_distance_from_sample_m"]))


def dominant_mode(P):
    """The 2-D probe every downstream consumer expects.

    For a mode stack this is the most-occupied state; the full stack is written
    separately as `probe_modes_*` plus `probe_mode_occupancy`.
    """
    if P.ndim == 2:
        return P
    k = int(cp.argmax(cp.sum(cp.abs(P) ** 2, axis=(1, 2))))
    return P[k]


def _png_payload(tag, out_dir, object_est, probe_est, illum_map, crop_slices,
                 object_x_m, object_z_m, probe_x_m, probe_z_m, error_curve,
                 conv_meta, amp_vlim=None, unwrap=True):
    cz, cx = crop_slices
    obj_c = cp.asnumpy(object_est[cz, cx])
    oext = [float(object_x_m[cx][0] * 1e6), float(object_x_m[cx][-1] * 1e6),
            float(object_z_m[cz][0] * 1e6), float(object_z_m[cz][-1] * 1e6)]
    pext = [float(probe_x_m[0] * 1e6), float(probe_x_m[-1] * 1e6),
            float(probe_z_m[0] * 1e6), float(probe_z_m[-1] * 1e6)]
    return {
        "out_dir": str(out_dir), "title": tag,
        "object_crop": obj_c, "probe": cp.asnumpy(dominant_mode(probe_est)),
        "illumination": cp.asnumpy(illum_map[cz, cx]) if illum_map is not None else None,
        "object_extent_um": oext, "probe_extent_um": pext,
        "error_curve": list(map(float, error_curve)),
        "conv_meta": {"title": tag, **(conv_meta or {})},
        "amp_vmin": None if amp_vlim is None else amp_vlim[0],
        "amp_vmax": None if amp_vlim is None else amp_vlim[1],
        "unwrap": unwrap,
    }


# ---------------------------------------------------------------------------
# GPU reconstruct_dataset -- drop-in replacement for E.reconstruct_dataset
# ---------------------------------------------------------------------------
def truth_object_on_canvas(case_dir, object_x_m, object_z_m, dtype):
    """Truth complex object placed on the reconstruction canvas.  DIAGNOSTIC ONLY.

    Exists for one experiment: start the solver AT truth and see whether it stays.
    It is never a legitimate initialisation for a reported reconstruction.

    Convention taken from the scorer, which is what every GT comparison in this
    campaign already uses:  phase = -gold_thickness_m * phase_rad_per_m_of_gold.
    Amplitude follows from the same complex refractive index: with n = 1 - delta -
    i*beta the transmission is exp(i k (n-1) t) = exp(-i k delta t) * exp(-k beta t),
    and since phase_rad_per_m_of_gold == k*delta, the attenuation exponent is
    (beta/delta) * |phase|.  So no new physics constant is introduced -- the ratio
    is read from the file's own au_beta / au_delta attributes.

    SELF-CHECK -- CORRECTED, C03-029.  The earlier claim here, that a correct truth
    object must drive the residual at iteration 1 to "essentially zero" on noiseless
    data, is FALSE, and error_curve[0] must not be used to validate this function.
    Measured (qa/T1_frozen_truth_residual.py, qa/T1_fixedpoint_check.md):

      * The engine's rel_err normalises by the MEAN of the stored counts while these
        diffraction frames have RMS/MEAN = 19.9, so it multiplies any global scale
        offset ~20x.  A PERFECT frozen truth state reads 0.41 in these units.
      * error_curve[0] of a truth start reads 0.198 -- indistinguishable from a cold
        start -- because the solver removes the scale offset within sweep 0.
      * The valid check is the forward-model convention (T3_truth_floor_definition.md): refit one
        global scale per frame and normalise by RMS.  Under it this operator gives
        3.67e-4 over 40 frames against the 3.823e-4 single-energy floor (0.96x), so
        the forward is verified.

    KNOWN LIMIT of the placement below: the canvas origin sits a constant 0.4278 px
    off the truth grid (pitches identical), so the nearest-index crop starts a run at
    2.52e-3 = 6.60x floor rather than 1.13x.  Pre-shifting does not fix it -- it
    composes with the engine's own bilinear view extraction and double-smooths
    (bilinear 5.65x, Fourier 6.00x, crop 6.60x).  The cost is the resampling itself
    and is a property of the shared canvas, not of the solver.
    """
    import h5py as _h5
    # Prefer the forward simulation's complex export (C03-017): it carries the object
    # transmission directly on the FULL 1684^2 grid.  The earlier reconstruction from
    # the 543^2 thickness crop was phase-exact (|r| = 1.0000 at iteration 0) but its
    # amplitude was wrong and the crop cannot supply a 1056^2 patch, giving
    # err[0] = 0.197 instead of the ~3.8e-4 single-energy floor.  Using the export
    # removes both problems and needs no physics reconstruction in this module.
    fc = Path(case_dir) / "truth_complex.h5"
    if fc.exists():
        with _h5.File(fc, "r") as h:
            obj = (np.asarray(h["object_transmission_real"][()], dtype=np.float32)
                   + 1j * np.asarray(h["object_transmission_imag"][()], dtype=np.float32))
            tx = np.asarray(h["object_x_m"][()], dtype=np.float64)
            tz = np.asarray(h["object_z_m"][()], dtype=np.float64)
        # The truth grid and the canvas share a pitch and the canvas is a sub-window
        # of the truth, so the correct operation is a CROP, not a scatter.  The
        # scatter version mapped every truth coordinate below the canvas range onto
        # index 0 -- 25 columns stacked on one column -- which is why err[0] came out
        # at 0.197 (519x the 3.8e-4 floor) instead of near it.
        dt = float(np.diff(tx)[0]); dc = float(np.diff(object_x_m)[0])
        if not np.isclose(dt, dc, rtol=1e-9):
            raise ValueError(f"truth pitch {dt:.6e} != canvas pitch {dc:.6e}")
        i0 = int(np.argmin(np.abs(tx - object_x_m[0])))
        j0 = int(np.argmin(np.abs(tz - object_z_m[0])))
        if (i0 + object_x_m.size > tx.size) or (j0 + object_z_m.size > tz.size):
            raise ValueError("canvas is not contained in the truth grid")
        off = max(abs(tx[i0] - object_x_m[0]), abs(tz[j0] - object_z_m[0]))
        out = np.ascontiguousarray(
            obj[j0:j0 + object_z_m.size, i0:i0 + object_x_m.size]).astype(np.complex64)
        print(f"[GPU-rPIE] truth crop [{j0}:{j0+object_z_m.size}, {i0}:{i0+object_x_m.size}]"
              f"  residual grid offset {off:.3e} m ({off/dc:.3f} px)", flush=True)
        print(f"[GPU-rPIE] truth object from truth_complex.h5 {obj.shape} -> canvas "
              f"{out.shape}  (DIAGNOSTIC ONLY; single-energy residual floor ~3.8e-4)",
              flush=True)
        return out.astype(dtype)
    f = Path(case_dir) / "truth_object_maps.h5"
    if not f.exists():
        raise FileNotFoundError(f"initial_object=truth_object_h5 but neither "
                                f"truth_complex.h5 nor {f} is present")
    with _h5.File(f, "r") as h:
        t_au = np.asarray(h["gold_thickness_m"][()], dtype=np.float64)
        tx = np.asarray(h["x_m"][()], dtype=np.float64)
        tz = np.asarray(h["z_m"][()], dtype=np.float64)
        k_phase = float(h.attrs["phase_rad_per_m_of_gold"])
        beta = float(h.attrs["au_beta_at_center"])
        delta = float(h.attrs["au_delta_at_center"])
    phase = -t_au * k_phase
    amp = np.exp(-(beta / delta) * np.abs(phase))
    truth = (amp * np.exp(1j * phase)).astype(np.complex64)
    out = np.ones((object_z_m.size, object_x_m.size), dtype=np.complex64)
    # place by COORDINATE, not by index: the truth crop and the recon canvas are
    # different shapes and the crop offset lives in the truth file's own axes
    iz = np.searchsorted(object_z_m, tz)
    ix = np.searchsorted(object_x_m, tx)
    okz = (iz >= 0) & (iz < object_z_m.size)
    okx = (ix >= 0) & (ix < object_x_m.size)
    out[np.ix_(iz[okz], ix[okx])] = truth[np.ix_(okz, okx)]
    print(f"[GPU-rPIE] truth object placed: crop {truth.shape} -> canvas {out.shape}, "
          f"phase range [{phase.min():.4f}, {phase.max():.4f}] rad, "
          f"amp range [{amp.min():.4f}, {amp.max():.4f}]  (DIAGNOSTIC ONLY)", flush=True)
    return out.astype(dtype)


def reconstruct_dataset_gpu(
    cfg: dict[str, Any],
    geometry,
    bundle,
    probe_file: Path | None,
    open_beam_file: Path | None,
    instability_init: dict,
    output_root: Path,
    common_canvas_info: dict | None = None,
) -> Path:
    np_ = np
    recon_cfg = cfg["reconstruction"]
    analysis_cfg = cfg["analysis"]
    corr_cfg = cfg["correction"]
    gcfg = cfg.get("gpu", {}) or {}

    dtype = E.as_complex_dtype(recon_cfg.get("dtype", "complex64"))
    cdt = cp.complex64 if dtype == np.complex64 else cp.complex128
    eps = 1e-8 if dtype == np.complex64 else 1e-12

    det_nx = geometry.detector_pixels_x
    det_nz = geometry.detector_pixels_z
    oversample = geometry.detector_oversample
    comp_nx = det_nx * oversample
    comp_nz = det_nz * oversample
    lam = E.wavelength_m(geometry.energy_eV)

    probe_attrs: dict[str, Any] = {}
    if probe_file is not None and probe_file.exists():
        probe_file_data, probe_x_m, probe_z_m, probe_attrs = E.load_probe_h5(probe_file)
        if probe_file_data.shape != (comp_nz, comp_nx):
            raise ValueError(f"probe file shape {probe_file_data.shape} does not match "
                             f"detector oversampled grid {(comp_nz, comp_nx)}")
    else:
        dx = geometry.sample_pixel_m
        probe_x_m = (np.arange(comp_nx) - comp_nx // 2) * dx
        probe_z_m = (np.arange(comp_nz) - comp_nz // 2) * dx
        probe_file_data = None

    dx_m = float(np.mean(np.diff(probe_x_m)))
    dz_m = float(np.mean(np.diff(probe_z_m)))

    out_name = output_alias(cfg, bundle.name)
    out_dir = output_root / out_name
    diag_dir = out_dir / "diagnostics"
    ckpt_dir = out_dir / "checkpoints"
    resume = bool(gcfg.get("resume", True))
    overwrite = bool(cfg["output"].get("overwrite", False))
    resume_state = _load_checkpoint(ckpt_dir) if (resume and ckpt_dir.exists()) else None
    if overwrite and resume_state is None:
        E.ensure_dir(out_dir, overwrite=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    E.save_yaml(out_dir / "used_reconstruction_config.yaml", cfg)

    open_beam = None
    if open_beam_file is not None and open_beam_file.exists():
        open_beam = E.load_open_beam_h5(open_beam_file)
        if open_beam.shape != (det_nz, det_nx):
            raise ValueError(f"open_beam shape {open_beam.shape} != expected {(det_nz, det_nx)}")

    bundle, low_sum_removed = E.maybe_filter_low_sum_frames(cfg, bundle, open_beam)

    dataset_seed = E.derive_dataset_random_seed(cfg, bundle.name)
    corrections = E.make_initial_corrections(cfg, bundle, open_beam, instability_init, geometry)
    half_indep_corr_rng = np.random.default_rng(int(dataset_seed) + 11)
    half_independence_corr_meta = E.apply_half_dataset_independence(
        cfg, bundle.name, bundle.positions, None, None, corrections, None, half_indep_corr_rng)
    if bool(cfg.get("half_dataset_independence", {}).get("save_diagnostics", True)) and \
            half_independence_corr_meta.get("applied", False):
        E.save_json(diag_dir / "half_dataset_independence_corrections_summary.json",
                    half_independence_corr_meta)
    if bool(corr_cfg.get("save_initial_corrections_tsv", True)):
        E.save_corrections_tsv(out_dir / "frame_corrections_initial.tsv", bundle.positions, corrections)
        for fld, ttl, sc, un, cm in [
            ("pos_dx_m", "Initial position correction X", 1e9, "nm", "coolwarm"),
            ("pos_dz_m", "Initial position correction Z", 1e9, "nm", "coolwarm"),
            ("tilt_x_rad", "Initial tilt correction X", 1e6, "urad", "coolwarm"),
            ("tilt_z_rad", "Initial tilt correction Z", 1e6, "urad", "coolwarm"),
            ("fluence_rel", "Initial relative fluence", 1.0, "a.u.", "viridis")]:
            nm = {"pos_dx_m": "init_pos_corr_x_nm", "pos_dz_m": "init_pos_corr_z_nm",
                  "tilt_x_rad": "init_tilt_corr_x_urad", "tilt_z_rad": "init_tilt_corr_z_urad",
                  "fluence_rel": "init_fluence_rel"}[fld]
            E.plot_correction_maps(diag_dir / f"{nm}.png", bundle.positions, corrections, fld, ttl, sc, un, cmap=cm)

    pr_cfg = corr_cfg.get("position_refinement", {}) or {}
    synth_meta = inject_synthetic_position_error(corrections, bundle.positions, pr_cfg, out_dir)
    if synth_meta:
        print(f"[GPU-rPIE] SYNTHETIC position error injected (test path): {synth_meta}", flush=True)

    eff_positions = E.corrected_positions(
        bundle, corrections, apply_position=bool(corr_cfg.get("apply_position_correction", True)))
    lines_used = ["file_idx\trow_idx\tcol_idx\ttx_nom_m\ttz_nom_m\ttx_eff_m\ttz_eff_m"]
    for p_nom, p_eff in zip(bundle.positions, eff_positions):
        lines_used.append(
            f"{p_nom.file_idx}\t{p_nom.row_idx if p_nom.row_idx is not None else -1}\t"
            f"{p_nom.col_idx if p_nom.col_idx is not None else -1}\t"
            f"{p_nom.tx_m:.12e}\t{p_nom.tz_m:.12e}\t{p_eff.tx_m:.12e}\t{p_eff.tz_m:.12e}")
    (out_dir / "positions_used.tsv").write_text("\n".join(lines_used) + "\n", encoding="utf-8")

    if common_canvas_info:
        object_x_m = np.asarray(common_canvas_info["object_x_m"], dtype=np.float64)
        object_z_m = np.asarray(common_canvas_info["object_z_m"], dtype=np.float64)
        mappings = E.build_mappings_on_existing_axes(eff_positions, probe_x_m, probe_z_m, object_x_m, object_z_m)
    else:
        object_x_m, object_z_m, mappings = E.build_object_axes(
            eff_positions, probe_x_m, probe_z_m, dx_m, dz_m,
            extra_margin_px=int(recon_cfg.get("object_extra_margin_px", 96)),
            size_multiple=int(recon_cfg.get("object_size_multiple", 32)),
            explicit_size_px=(None if recon_cfg.get("object_size_px") in {None, "", "null"}
                              else int(recon_cfg["object_size_px"])))

    recon_cfg_seeded = dict(recon_cfg)
    recon_cfg_seeded["random_seed"] = int(dataset_seed)

    # --- initialisation stays on the CPU (identical RNG / scipy.ndimage path) ---
    if str(recon_cfg.get("initial_object", "")).lower() == "truth_object_h5":
        object_h = truth_object_on_canvas(bundle.data_dir.parent, object_x_m, object_z_m, dtype)
    else:
        object_h = E.initialize_object(recon_cfg_seeded, (object_z_m.size, object_x_m.size), dtype=dtype)
    probe_h = E.initialize_probe(recon_cfg_seeded, probe_file=probe_file, open_beam_file=open_beam_file,
                                 probe_shape=(comp_nz, comp_nx), oversample=oversample, dtype=dtype,
                                 fft_workers=int(recon_cfg.get("fft_workers", -1)))
    probe_support_h = None
    if bool(recon_cfg.get("enforce_probe_support", True)):
        probe_support_h = E.make_probe_support(
            probe_h, threshold_rel=float(recon_cfg.get("probe_support_threshold_rel", 0.02)),
            dilation_px=int(recon_cfg.get("probe_support_dilation_px", 12)),
            blur_sigma_px=float(recon_cfg.get("probe_support_blur_sigma_px", 4.0)))
        probe_h *= probe_support_h

    indep_rng = np.random.default_rng(int(dataset_seed) + 17)
    half_independence_field_meta = E.apply_half_dataset_independence(
        cfg, bundle.name, bundle.positions, object_h, probe_h, None, probe_support_h, indep_rng)
    half_independence_meta = {
        "applied": bool(half_independence_corr_meta.get("applied", False)
                        or half_independence_field_meta.get("applied", False)),
        "dataset_name": bundle.name, "seed": int(dataset_seed),
        "corrections": half_independence_corr_meta, "fields": half_independence_field_meta}
    if bool(cfg.get("half_dataset_independence", {}).get("save_diagnostics", True)) and \
            half_independence_meta.get("applied", False):
        E.save_json(diag_dir / "half_dataset_independence_summary.json", half_independence_meta)
        for fld, ttl, sc, un, cm in [
            ("pos_dx_m", "Position correction X after half-dataset independence", 1e9, "nm", "coolwarm"),
            ("pos_dz_m", "Position correction Z after half-dataset independence", 1e9, "nm", "coolwarm"),
            ("tilt_x_rad", "Tilt correction X after half-dataset independence", 1e6, "urad", "coolwarm"),
            ("tilt_z_rad", "Tilt correction Z after half-dataset independence", 1e6, "urad", "coolwarm"),
            ("fluence_rel", "Relative fluence after half-dataset independence", 1.0, "a.u.", "viridis")]:
            nm = {"pos_dx_m": "indep_pos_corr_x_nm", "pos_dz_m": "indep_pos_corr_z_nm",
                  "tilt_x_rad": "indep_tilt_corr_x_urad", "tilt_z_rad": "indep_tilt_corr_z_urad",
                  "fluence_rel": "indep_fluence_rel"}[fld]
            E.plot_correction_maps(diag_dir / f"{nm}.png", bundle.positions, corrections, fld, ttl, sc, un, cmap=cm)

    ms_cfg = cfg.get("mixed_state", {}) or {}
    n_modes = int(ms_cfg.get("n_modes", 1))
    use_mm = bool(n_modes > 1 or ms_cfg.get("force_multimode_path", False))
    ortho_every = int(ms_cfg.get("orthogonalize_every", 10))

    pc_cfg = cfg.get("partial_coherence", {}) or {}
    _pc_mode = str(pc_cfg.get("mode", "none")).lower()
    use_blur = _pc_mode in ("blur_aware_projection", "blur_aware_rl")
    use_blur_rl = _pc_mode == "blur_aware_rl"
    blur_sigma, blur_trunc, blur_source = 0.0, 4.0, "n/a"
    if use_blur:
        if n_modes > 1:
            raise ValueError(f"partial_coherence.mode={_pc_mode} and mixed_state.n_modes>1 "
                             "both model the same source blur; enabling both double-counts it")
        sig = pc_cfg.get("sigma_comp_px")
        blur_source = "forward_config"
        if bool(pc_cfg.get("kernel_from_data", False)):
            # DEFERRED: this estimate needs `probe_est`, which only exists after the
            # arrays are moved to the GPU further down.  Two releases in a row died
            # with UnboundLocalError here (open_beam_g, then probe_est) because the
            # block was patched variable-by-variable instead of being moved.  It now
            # runs once, after every dependency exists.  Audited dependencies:
            # open_beam(1077) lam(1046) oversample(1043) bundle(1083) out_dir(1064)
            # are all defined above; probe_est(1230) is not, hence the deferral.
            blur_source = "kernel_from_data_pending"
        elif sig in (None, "", "null"):
            blur_sigma, blur_trunc = forward_blur_sigma_comp_px(bundle.data_dir.parent)
        else:
            blur_sigma, blur_trunc = float(sig), float(pc_cfg.get("truncate", 4.0))
            blur_source = "explicit"
        if blur_source not in ("kernel_from_data", "kernel_from_data_pending"):
            print(f"[GPU-rPIE] blur-aware projection: sigma = {blur_sigma:.4f} computational px "
                  f"(truncate {blur_trunc}), source = {blur_source}", flush=True)

    # --- move the main computational arrays to the GPU ---
    dev = int(gcfg.get("device", 0))
    cp.cuda.Device(dev).use()
    t_up = time.time()
    object_est = cp.asarray(object_h, dtype=cdt)
    probe_est = cp.asarray(probe_h, dtype=cdt)
    if blur_source == "kernel_from_data_pending":
        # Estimate sigma from the direct beam alone, as a real experiment must.
        # Reference is the analytic pinhole Airy pattern from the geometry, NOT the
        # approximate prior probe (whose far field is broader than the measurement).
        import yaml as _yaml
        uc = _yaml.safe_load((bundle.data_dir.parent / "used_config.yaml").read_text())
        det_px = float(uc["detector"]["pixel_size_um"]) * 1e-6
        zdet = float(uc["geometry"]["sample_to_detector_m"])
        dpin = float((uc.get("pinhole") or {}).get("diameter_um", 5.0)) * 1e-6
        airy = pinhole_airy_reference(open_beam.shape, det_px, lam, zdet, dpin)
        _ob_g = None if open_beam is None else cp.asarray(open_beam)
        est, est_diag = estimate_blur_sigma_from_data(
            _ob_g, probe_est, oversample,
            window_rel=float(pc_cfg.get("kernel_window_rel", 0.4)),
            coherent_reference=airy)
        blur_sigma, blur_trunc = est, float(pc_cfg.get("truncate", 4.0))
        blur_source = "kernel_from_data"
        gt_sig, _ = forward_blur_sigma_comp_px(bundle.data_dir.parent)
        est_diag["forward_config_sigma_comp_px"] = gt_sig
        est_diag["ratio_to_forward_config"] = (est / gt_sig) if gt_sig else float("nan")
        E.save_json(out_dir / "kernel_from_data.json", est_diag)
        print(f"[GPU-rPIE] blur kernel FROM DATA: sigma = {blur_sigma:.4f} comp px "
              f"({100*est_diag['ratio_to_forward_config']:.1f}% of the forward value "
              f"{gt_sig:.4f}); estimated from the open beam vs the pinhole Airy reference",
              flush=True)

    mode_meta: dict[str, Any] = {}
    if use_mm:
        basis = str(ms_cfg.get("basis", "tilt")).lower()
        init_npz = ms_cfg.get("modes_init_npz")
        if init_npz is False:
            # explicit opt-out: never auto-detect.  Required so that dropping a
            # coherent_modes_init.npz into a forward case cannot silently convert an
            # already-queued tilt-basis run into a Mercer run and destroy the
            # basis-dependency comparison.
            init_npz = None
        elif init_npz in (None, "", "null"):
            cand = bundle.data_dir.parent / "coherent_modes_init.npz"
            init_npz = str(cand) if cand.exists() else None
        if init_npz and Path(init_npz).exists() and n_modes > 1:
            # physical modes supplied with the forward case: Mercer eigenmodes of the
            # mutual coherence, supplied as (n, nz, nx) complex + weights
            z = np.load(init_npz)
            key = "modes" if "modes" in z else ("probe_modes" if "probe_modes" in z else None)
            M = np.asarray(z[key]) if key else (np.asarray(z["modes_real"]) + 1j * np.asarray(z["modes_imag"]))
            w = np.asarray(z["weights"]) if "weights" in z else np.sum(np.abs(M) ** 2, axis=(1, 2))
            k = min(int(n_modes), M.shape[0])
            idx = np.argsort(-w)[:k]
            M = M[idx]
            Mg = cp.asarray(M.astype(np.complex64))
            Mg = Mg / cp.sqrt(cp.sum(cp.abs(Mg) ** 2, axis=(1, 2), keepdims=True))
            # The supplied weights are NOT normalised: they sum to the fraction of the
            # full Mercer spectrum these N modes capture.  Report that number from the
            # file's own metadata -- recomputing sum(w)/sum(w) would trivially give 1.0
            # and hide the truncation.
            captured = float(np.sum(np.asarray(w, dtype=np.float64)[idx]))
            meta_j = {}
            if "meta" in z.files:
                try:
                    meta_j = json.loads(str(np.asarray(z["meta"]).ravel()[0]))
                except Exception:
                    meta_j = {}
            # `captured` is sum(w[idx]) -- what THIS RUN's N modes capture.  The npz
            # meta's `captured_weight` is the FILE's total over all exported modes
            # (1.0 for a full spectrum), so letting it override made every run look
            # fully converged and MODES_INFEASIBLE always False -- including d182
            # N=16, which truly captures 0.2564.  Keep both, and never conflate them.
            captured_file = float(meta_j.get("captured_weight", float("nan")))
            ww = cp.asarray(np.asarray(w, dtype=np.float64)[idx]); ww = ww / cp.sum(ww)
            probe_est = (Mg * cp.sqrt(ww)[:, None, None]
                         * cp.sqrt(cp.sum(cp.abs(probe_est) ** 2))).astype(cdt)
            n_modes = k
            import hashlib as _hl
            _md5 = _hl.md5(Path(init_npz).read_bytes()).hexdigest()
            mode_meta = {"basis": "supplied_eigenmodes", "source": str(init_npz),
                         "source_md5": _md5,
                         "captured_weight_file_total": captured_file,
                         "n_available": int(M.shape[0]), "n_used": int(k),
                         "captured_weight_fraction": captured,
                         # RECOMPUTED, never inherited (qa 19.8).  The npz meta's
                         # n_needed_for_0.90 is the FILE's answer under the file's own
                         # target and mode set; a run with a different target or a
                         # truncated spectrum needs its own number.  Searched on
                         # full_2d_cum so a truncated array cannot return a plausible
                         # wrong count (C189).
                         "n_needed_for_target": _n_needed_for(z, float(
                             ms_cfg.get("cum_weight_target", 0.90))),
                         "cum_weight_target": float(ms_cfg.get("cum_weight_target", 0.90)),
                         "n_needed_for_0.90_FILE_META_DO_NOT_USE":
                             meta_j.get("n_needed_for_0.90"),
                         "supplier_meta": meta_j,
                         "weights_normalised": [float(v) for v in cp.asnumpy(ww)]}
            print(f"[GPU-rPIE] mixed state: {k} SUPPLIED eigenmode(s) from {Path(init_npz).name}, "
                  f"capturing {captured*100:.2f}% of the full Mercer spectrum "
                  f"({meta_j.get('n_needed_for_0.90','?')} modes would be needed for 90%), "
                  f"occupancy {['%.4f' % v for v in mode_occupancy(probe_est)]}", flush=True)
        elif basis == "tilt" and n_modes > 1:
            fwhm = ms_cfg.get("angular_fwhm_urad")
            if fwhm in (None, "", "null"):
                fwhm = _forward_angular_fwhm_urad(bundle.data_dir.parent)
            probe_est, w, angs = tilt_modes(probe_est, n_modes, probe_x_m, probe_z_m, lam, fwhm)
            mode_meta = {"basis": "tilt", "angular_fwhm_urad": float(fwhm),
                         "weights": w,
                         "tilt_urad": [[a[0] * 1e6, a[1] * 1e6] for a in angs]}
            print(f"[GPU-rPIE] mixed state: {n_modes} TILT mode(s) for a "
                  f"{fwhm:.1f} urad source, occupancy "
                  f"{['%.4f' % v for v in mode_occupancy(probe_est)]}", flush=True)
        else:
            probe_est = hermite_gauss_modes(probe_est, n_modes, probe_x_m, probe_z_m,
                                            ms_cfg.get("mode_weights"))
            mode_meta = {"basis": "hermite_gauss"}
            print(f"[GPU-rPIE] mixed state: {n_modes} Hermite-Gauss mode(s), "
                  f"occupancy {['%.4f' % v for v in mode_occupancy(probe_est)]}", flush=True)
    probe_support = None if probe_support_h is None else cp.asarray(probe_support_h, dtype=cp.float32)
    counts_g = cp.asarray(bundle.counts)                       # (n, det_nz, det_nx) float32
    open_beam_g = None if open_beam is None else cp.asarray(open_beam)
    probe_x_g = cp.asarray(probe_x_m)
    probe_z_g = cp.asarray(probe_z_m)
    cp.cuda.Stream.null.synchronize()
    upload_s = time.time() - t_up

    probe_intensity_total = (cp.sum(cp.abs(probe_est) ** 2, axis=0) if use_mm
                             else cp.abs(probe_est) ** 2)
    illum_map = build_illumination_map_g(object_est.shape, mappings, probe_intensity_total)
    if common_canvas_info and "crop_slices" in common_canvas_info:
        crop_slices = common_canvas_info["crop_slices"]
    else:
        crop_slices = E.compute_crop_slices(cp.asnumpy(illum_map),
                                            float(analysis_cfg.get("crop_illumination_threshold_rel", 0.02)))
    illum_reset_mask = illum_map < (float(recon_cfg.get("illumination_reset_threshold_rel", 1e-6))
                                    * float(cp.max(illum_map)))

    stxm_img, stxm_title = E.build_stxm_preview(bundle, open_beam)
    if stxm_img is not None and bool(analysis_cfg.get("save_stxm_png", True)):
        E.save_plot_image(diag_dir / "stxm_preview.png", stxm_img, stxm_title or "STXM preview", cmap="magma")

    png_pool = PngPool(int(gcfg.get("png_workers", 1)))
    import png_writer as PW  # noqa: F401  (fail fast in the parent if unavailable)

    def _submit_named(payload):
        if png_pool.ex is not None:
            png_pool.futs.append(png_pool.ex.submit(PW.write_named, payload))
        else:
            PW.write_named(payload)

    def _submit_diag(payload):
        if png_pool.ex is not None:
            png_pool.futs.append(png_pool.ex.submit(PW.write_engine_diagnostics, payload))
        else:
            PW.write_engine_diagnostics(payload)

    if bool(analysis_cfg.get("save_png", True)):
        cz0, cx0 = crop_slices
        _submit_named({"out_dir": str(diag_dir), "filename": "probe_initial.png",
                       "z": cp.asnumpy(dominant_mode(probe_est)), "x_um": probe_x_m * 1e6,
                       "z_um": probe_z_m * 1e6, "title": "Initial probe"})
        _submit_named({"out_dir": str(diag_dir), "filename": "object_initial.png",
                       "z": cp.asnumpy(object_est[cz0, cx0]), "x_um": object_x_m[cx0] * 1e6,
                       "z_um": object_z_m[cz0] * 1e6, "title": "Initial object"})

    method = E.choose_update_method(recon_cfg.get("method", "rPIE"))
    beta_o = float(recon_cfg.get("beta_object", 0.70))
    beta_p = float(recon_cfg.get("beta_probe", 0.05))
    alpha_o = float(recon_cfg.get("alpha_object", 0.10))
    alpha_p = float(recon_cfg.get("alpha_probe", 0.12))
    update_probe_start = int(recon_cfg.get("update_probe_start_iter", 10))
    update_probe_stop = recon_cfg.get("update_probe_stop_iter", None)
    update_probe_stop = None if update_probe_stop in {None, "", "null"} else int(update_probe_stop)
    n_iterations = int(recon_cfg.get("n_iterations", 80))
    rng = np.random.default_rng(int(recon_cfg.get("random_seed", 12345)))

    n_frames = bundle.counts.shape[0]
    order_base = np.arange(n_frames, dtype=np.int64)
    patch_shape = probe_est.shape
    probe_norm_target = float(cp.sqrt(cp.sum(cp.abs(probe_est) ** 2, dtype=cp.float64)))
    patch_shape = probe_est.shape[-2:]
    error_curve: list[float] = []
    pred_preview = None

    flu_cfg = corr_cfg.get("iterative_fluence_refinement", {})
    tilt_iter_cfg = corr_cfg.get("iterative_tilt_refinement", {})
    smooth_cfg = corr_cfg.get("correction_field_smoothing", {})

    # geometry constants for rebuilding a single mapping after a position moves
    remap_args = dict(patch_x0=float(probe_x_m[0]), patch_z0=float(probe_z_m[0]),
                      obj_x0=float(object_x_m[0]), obj_z0=float(object_z_m[0]),
                      dx_m=float(np.mean(np.diff(object_x_m))),
                      dz_m=float(np.mean(np.diff(object_z_m))),
                      npx=int(probe_x_m.size), npz=int(probe_z_m.size),
                      nx=int(object_x_m.size), nz=int(object_z_m.size))
    pos_ref_stats = {"n_updates": 0, "n_rejected_out_of_canvas": 0,
                     "n_clipped_step": 0, "n_clipped_total": 0}
    _proj_blur = _partial(frame_modulus_projection_blur_rl if use_blur_rl
                          else frame_modulus_projection_blur,
                          blur_sigma_comp_px=blur_sigma, blur_truncate=blur_trunc)

    # Defect E5-a (C216): the open beam is a FULL-exposure measurement, so the
    # calibration it supplies must be scaled by this dataset's own exposure.
    exposure_fraction, exposure_fraction_source = resolve_exposure_fraction(cfg, bundle)
    validate_exposure_fraction(exposure_fraction, exposure_fraction_source, bundle.name)
    print(f"[GPU-rPIE] {bundle.name}: exposure_fraction={exposure_fraction:.6f} "
          f"(source: {exposure_fraction_source})", flush=True)

    if use_mm:
        _gds = _partial(compute_global_detector_scale_mm,
                        exposure_fraction=exposure_fraction)
    elif use_blur:
        _gds = _partial(compute_global_detector_scale_blur,
                        blur_sigma_comp_px=blur_sigma, blur_truncate=blur_trunc,
                        exposure_fraction=exposure_fraction)
    else:
        _gds = _partial(compute_global_detector_scale_g,
                        exposure_fraction=exposure_fraction)
    global_detector_scale = _gds(open_beam_g, probe_est, oversample, eps)

    # ---- resume -----------------------------------------------------------
    start_iter = 1
    if resume_state is not None:
        z = resume_state["npz"]
        object_est = cp.asarray(z["object_real"].astype(np.float32) + 1j * z["object_imag"].astype(np.float32), dtype=cdt)
        probe_est = cp.asarray(z["probe_real"].astype(np.float32) + 1j * z["probe_imag"].astype(np.float32), dtype=cdt)
        error_curve = [float(v) for v in z["error_curve"]]
        for i, c in enumerate(corrections):
            c.pos_dx_m = float(z["pos_dx_m"][i]); c.pos_dz_m = float(z["pos_dz_m"][i])
            c.tilt_x_rad = float(z["tilt_x_rad"][i]); c.tilt_z_rad = float(z["tilt_z_rad"][i])
            c.fluence_rel = float(z["fluence_rel"][i])
        global_detector_scale = float(z["global_detector_scale"])
        # A checkpoint written before the E5-a fix carries a global scale that is
        # 1/exposure_fraction too large; silently resuming it would reintroduce
        # the defect and mix two calibrations in one output (cf. C125).
        ckpt_frac = resume_state["meta"].get("exposure_fraction")
        if ckpt_frac is None or abs(float(ckpt_frac) - exposure_fraction) > 1e-9:
            raise RuntimeError(
                f"refusing to resume {bundle.name} from {ckpt_dir}: checkpoint "
                f"exposure_fraction={ckpt_frac!r} but this run resolves "
                f"{exposure_fraction:.6f}. A checkpoint predating the E5-a fix "
                f"carries a global_detector_scale that is 1/fraction too large. "
                f"Start a fresh output directory instead of resuming.")
        start_iter = int(resume_state["iteration"]) + 1
        st = resume_state["meta"].get("rng_state")
        if st:
            try:
                rng.bit_generator.state = st
            except Exception:
                print("[GPU-rPIE] WARNING: RNG state could not be restored; "
                      "shuffle order after resume differs from an uninterrupted run.", flush=True)
        print(f"[GPU-rPIE] resuming {bundle.name} at iteration {start_iter}/{n_iterations}", flush=True)

    _install_signal_handlers()
    equiv_dump = os.environ.get("RPIE_EQUIV_DUMP")
    ckpt_every = int(gcfg.get("checkpoint_every", 25))
    png_every = int(gcfg.get("png_every", 25))
    ckpt_time_s = float(gcfg.get("checkpoint_time_s", 0))
    engine_png_every = int(analysis_cfg.get("save_every", 5))
    gpu_log: list[dict] = []
    t_last_ckpt = time.time()
    interrupted = False

    def _snapshot(it_now, tag):
        cm = select_convergence_checkpoint(error_curve, [len(error_curve)]) if error_curve else {}
        cm["fluence_residual_std"] = float(np.std([c.fluence_rel for c in corrections]))
        cm["fluence_residual_mean_abs_dev"] = float(np.mean(np.abs(
            np.asarray([c.fluence_rel for c in corrections]) - 1.0)))
        d = _write_checkpoint(ckpt_dir, it_now, object_est, probe_est, error_curve, corrections,
                              rng, global_detector_scale,
                              {"tag": tag, "dataset": bundle.name, "n_iterations": n_iterations,
                               "exposure_fraction": float(exposure_fraction),
                               "exposure_fraction_source": str(exposure_fraction_source),
                               **cm})
        png_pool.submit(_png_payload(f"{bundle.name} iter {it_now}", d, object_est, probe_est,
                                     illum_map, crop_slices, object_x_m, object_z_m,
                                     probe_x_m, probe_z_m, error_curve, cm))
        return d

    # geometry constants for rebuilding a single mapping after a position moves
    remap_args = dict(patch_x0=float(probe_x_m[0]), patch_z0=float(probe_z_m[0]),
                      obj_x0=float(object_x_m[0]), obj_z0=float(object_z_m[0]),
                      dx_m=float(np.mean(np.diff(object_x_m))),
                      dz_m=float(np.mean(np.diff(object_z_m))),
                      npx=int(probe_x_m.size), npz=int(probe_z_m.size),
                      nx=int(object_x_m.size), nz=int(object_z_m.size))
    pos_ref_stats = {"n_updates": 0, "n_rejected_out_of_canvas": 0,
                     "n_clipped_step": 0, "n_clipped_total": 0}
    _proj_blur = _partial(frame_modulus_projection_blur_rl if use_blur_rl
                          else frame_modulus_projection_blur,
                          blur_sigma_comp_px=blur_sigma, blur_truncate=blur_trunc)

    snapshots_enabled = (ckpt_every > 0) or (png_every > 0)
    if start_iter == 1 and snapshots_enabled:
        _snapshot(0, "initial")

    # ---- main loop --------------------------------------------------------
    try:
        for it in range(start_iter, n_iterations + 1):
            t_it = time.time()
            if bool(flu_cfg.get("enabled", True)) and open_beam_g is not None:
                every = max(1, int(flu_cfg.get("recompute_global_scale_every", 1)))
                if it == 1 or (every > 0 and (it - 1) % every == 0):
                    global_detector_scale = _gds(open_beam_g, probe_est, oversample, eps)

            frame_order = order_base.copy()
            if bool(recon_cfg.get("shuffle_each_iteration", True)):
                rng.shuffle(frame_order)

            do_tilt_refine = (bool(corr_cfg.get("enabled", True))
                              and bool(corr_cfg.get("apply_tilt_correction", True))
                              and bool(tilt_iter_cfg.get("enabled", True)))
            if do_tilt_refine:
                start = int(tilt_iter_cfg.get("start_iter", 12))
                every = max(1, int(tilt_iter_cfg.get("every", 6)))
                stop = tilt_iter_cfg.get("stop_iter", None)
                stop = None if stop in {None, "", "null"} else int(stop)
                do_tilt_refine = it >= start and ((it - start) % every == 0) and (stop is None or it <= stop)

            do_fluence_refine = (bool(corr_cfg.get("enabled", True))
                                 and bool(corr_cfg.get("apply_fluence_correction", True))
                                 and bool(flu_cfg.get("enabled", True)))
            if do_fluence_refine:
                start = int(flu_cfg.get("start_iter", 1))
                every = max(1, int(flu_cfg.get("every", 1)))
                stop = flu_cfg.get("stop_iter", None)
                stop = None if stop in {None, "", "null"} else int(stop)
                do_fluence_refine = it >= start and ((it - start) % every == 0) and (stop is None or it <= stop)

            do_pos_refine = (bool(corr_cfg.get("enabled", True))
                             and bool(corr_cfg.get("apply_position_correction", True))
                             and bool(pr_cfg.get("enabled", False)))
            if do_pos_refine:
                start = int(pr_cfg.get("start_iter", 20))
                every = max(1, int(pr_cfg.get("every", 1)))
                stop = pr_cfg.get("stop_iter", None)
                stop = None if stop in {None, "", "null"} else int(stop)
                do_pos_refine = it >= start and ((it - start) % every == 0) and (stop is None or it <= stop)

            it_errs = []
            from tqdm import tqdm
            pbar = tqdm(frame_order, desc=f"{bundle.name} iter {it:03d}/{n_iterations}",
                        unit="frame", disable=bool(gcfg.get("quiet_progress", False)))
            for n_done, idx in enumerate(pbar):
                idx = int(idx)
                m = mappings[idx]
                meas = counts_g[idx]
                corr = corrections[idx]

                if bool(corr_cfg.get("apply_tilt_correction", True)):
                    tilt_phase = linear_tilt_phase_matrix_g(probe_x_g, probe_z_g, lam,
                                                            corr.tilt_x_rad, corr.tilt_z_rad)
                else:
                    tilt_phase = 1.0
                probe_frame = probe_est * tilt_phase

                obj_view = extract_view_bilinear_g(object_est, m, patch_shape)
                exit_pred = (obj_view[None, :, :] * probe_frame) if use_mm else (obj_view * probe_frame)

                psi_det = fft2c_g(exit_pred)
                _proj = (frame_modulus_projection_mm if use_mm else
                         (_proj_blur if use_blur else frame_modulus_projection_g))
                psi_corr, pred_binned_raw, pred_counts, rel_err = _proj(
                    psi_det, meas, oversample=oversample,
                    global_detector_scale=global_detector_scale,
                    fluence_rel=corr.fluence_rel if bool(corr_cfg.get("apply_fluence_correction", True)) else 1.0,
                    eps=eps)
                exit_corr = ifft2c_g(psi_corr)
                delta_exit = exit_corr - exit_pred

                # modes are mutually incoherent: their POWERS add in the object
                # denominator, and their contributions SUM in the numerator
                probe_power = (cp.sum(cp.abs(probe_frame) ** 2, axis=0) if use_mm
                               else cp.abs(probe_frame) ** 2)
                obj_power = cp.abs(obj_view) ** 2
                if method == "rpie":
                    denom_o = rpie_denominator_g(probe_power, cp.max(probe_power), alpha_o, eps)
                    denom_p = rpie_denominator_g(obj_power, cp.max(obj_power), alpha_p, eps)
                else:
                    denom_o = epie_denominator_g(float(cp.max(probe_power)), patch_shape, eps)
                    denom_p = epie_denominator_g(float(cp.max(obj_power)), patch_shape, eps)

                if use_mm:
                    # beta_o is a scalar and distributes over the mode sum, so it is
                    # applied to each term BEFORE summing.  That keeps the float32
                    # operation order identical to the single-mode expression below,
                    # which is what makes the N=1 regression bit-exact.
                    obj_patch_delta = cp.sum(
                        beta_o * cp.conj(probe_frame) * delta_exit, axis=0) / denom_o
                else:
                    obj_patch_delta = beta_o * cp.conj(probe_frame) * delta_exit / denom_o
                scatter_add_bilinear_g(object_est, m, obj_patch_delta.astype(object_est.dtype, copy=False))

                allow_probe = it >= update_probe_start and (update_probe_stop is None or it <= update_probe_stop)
                if allow_probe:
                    if use_mm:
                        probe_delta = beta_p * cp.conj(obj_view)[None, :, :] * delta_exit / denom_p
                    else:
                        probe_delta = beta_p * cp.conj(obj_view) * delta_exit / denom_p
                    if isinstance(tilt_phase, cp.ndarray):
                        probe_delta = probe_delta * cp.conj(tilt_phase)
                    probe_est += probe_delta.astype(probe_est.dtype, copy=False)
                    if probe_support is not None:
                        probe_est *= probe_support

                if do_fluence_refine:
                    pred_counts_base = global_detector_scale * pred_binned_raw
                    clip_total = tuple(float(v) for v in flu_cfg.get("clip_total_rel", [0.70, 1.30]))
                    corr.fluence_rel = E.update_fluence_rel(
                        corr.fluence_rel,
                        measured_counts=cp.asnumpy(meas),
                        pred_counts_base=cp.asnumpy(pred_counts_base),
                        damping=float(flu_cfg.get("damping", 0.18)),
                        clip_step_fraction=float(flu_cfg.get("clip_step_fraction", 0.05)),
                        clip_total_rel=clip_total, eps=eps)

                if do_tilt_refine:
                    dx_px, dz_px = estimate_detector_shift_from_lowfreq_g(
                        meas, pred_counts,
                        sigma_px=float(tilt_iter_cfg.get("sigma_px", 2.0)),
                        window_rel=float(tilt_iter_cfg.get("window_rel", 0.35)),
                        threshold_rel=float(corr_cfg.get("open_beam_centroid_threshold_rel", 0.02)))
                    damp = float(tilt_iter_cfg.get("update_damping", 0.18))
                    dtx = damp * dx_px * geometry.detector_pixel_um * 1e-6 / geometry.sample_to_detector_m
                    dtz = damp * dz_px * geometry.detector_pixel_um * 1e-6 / geometry.sample_to_detector_m
                    step_clip = float(tilt_iter_cfg.get("clip_step_urad", 0.05)) * 1e-6
                    total_clip = float(tilt_iter_cfg.get("clip_total_urad", 1.20)) * 1e-6
                    dtx = float(np.clip(dtx, -step_clip, step_clip))
                    dtz = float(np.clip(dtz, -step_clip, step_clip))
                    corr.tilt_x_rad = float(np.clip(corr.tilt_x_rad + dtx, -total_clip, total_clip))
                    corr.tilt_z_rad = float(np.clip(corr.tilt_z_rad + dtz, -total_clip, total_clip))

                if do_pos_refine:
                    dz_pix, dx_pix = estimate_position_shift(
                        obj_view, probe_frame, delta_exit,
                        tikhonov=float(pr_cfg.get("tikhonov", 1e-3)),
                        min_grad_power_rel=float(pr_cfg.get("min_grad_power_rel", 1e-6)))
                    damp = float(pr_cfg.get("damping", 0.7))
                    step_clip = float(pr_cfg.get("clip_step_nm", 15.0)) * 1e-9
                    total_clip_m = float(pr_cfg.get("clip_total_nm", 350.0)) * 1e-9
                    ddx = damp * dx_pix * remap_args["dx_m"]
                    ddz = damp * dz_pix * remap_args["dz_m"]
                    if abs(ddx) > step_clip or abs(ddz) > step_clip:
                        pos_ref_stats["n_clipped_step"] += 1
                    ddx = float(np.clip(ddx, -step_clip, step_clip))
                    ddz = float(np.clip(ddz, -step_clip, step_clip))
                    nx_m = float(np.clip(corr.pos_dx_m + ddx, -total_clip_m, total_clip_m))
                    nz_m = float(np.clip(corr.pos_dz_m + ddz, -total_clip_m, total_clip_m))
                    if abs(corr.pos_dx_m + ddx) > total_clip_m or abs(corr.pos_dz_m + ddz) > total_clip_m:
                        pos_ref_stats["n_clipped_total"] += 1
                    p_nom = bundle.positions[idx]
                    new_map = _remap_one(p_nom.tx_m + nx_m, p_nom.tz_m + nz_m, **remap_args)
                    if new_map is None:
                        pos_ref_stats["n_rejected_out_of_canvas"] += 1
                    else:
                        corr.pos_dx_m, corr.pos_dz_m = nx_m, nz_m
                        mappings[idx] = new_map
                        pos_ref_stats["n_updates"] += 1

                it_errs.append(rel_err)
                pred_preview = pred_counts
                if (n_done % 64) == 63 and not bool(gcfg.get("quiet_progress", False)):
                    pbar.set_postfix(err=f"{float(cp.mean(cp.stack(it_errs[-8:]))):.3e}")

            if bool(recon_cfg.get("object_reset_outside_illumination", True)):
                object_est[illum_reset_mask] = cp.asarray(1.0 + 0.0j, dtype=object_est.dtype)

            apply_object_constraints_g(object_est, recon_cfg)
            object_est, probe_est = maybe_apply_regularization_g(
                cfg, iter_idx=it, object_est=object_est, probe_est=probe_est,
                object_dx_m=float(np.mean(np.diff(object_x_m))),
                object_dz_m=float(np.mean(np.diff(object_z_m))),
                probe_dx_m=dx_m, probe_dz_m=dz_m, probe_support=probe_support)
            if use_mm:
                normalize_probe_norm_mm(probe_est, object_est, probe_norm_target, eps=eps)
                if ortho_every > 0 and it % ortho_every == 0:
                    probe_est = orthogonalise_modes(probe_est)
                    if probe_support is not None:
                        probe_est *= probe_support
            else:
                normalize_probe_norm_g(probe_est, object_est, probe_norm_target, eps=eps)

            if equiv_dump:
                dd = Path(equiv_dump); dd.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dd / f"gpu_iter_{it:04d}.npz",
                                    obj=cp.asnumpy(object_est), prb=cp.asnumpy(probe_est))

            if bool(corr_cfg.get("enabled", True)) and bool(smooth_cfg.get("enabled", True)):
                every = max(1, int(smooth_cfg.get("every", 6)))
                if it % every == 0:
                    fields = [str(v) for v in smooth_cfg.get("fields", ["tilt_x_rad", "tilt_z_rad", "fluence_rel"])]
                    E.smooth_correction_fields(bundle.positions, corrections,
                                               sigma_positions=float(smooth_cfg.get("sigma_positions", 0.9)),
                                               fields=fields)

            # once-per-iteration host reduction: identical algorithm to the CPU engine
            error_curve.append(float(np.mean(cp.asnumpy(cp.stack(it_errs)))) if it_errs else float("nan"))

            dt = time.time() - t_it
            gpu_log.append({"iter": it, "seconds": dt,
                            "frames_per_s": (n_frames / dt) if dt > 0 else float("nan"),
                            "error": error_curve[-1],
                            "gpu_mem_used_bytes": int(cp.get_default_memory_pool().used_bytes())})

            if bool(analysis_cfg.get("save_png", True)) and (
                    it == 1 or it == n_iterations or (engine_png_every > 0 and it % engine_png_every == 0)):
                cz, cx = crop_slices
                payload = {
                    "out_dir": str(diag_dir), "iter": it,
                    "object_crop": cp.asnumpy(object_est[cz, cx]),
                    "probe": cp.asnumpy(dominant_mode(probe_est)),
                    "illumination": cp.asnumpy(illum_map[cz, cx]),
                    "object_x_um": object_x_m[cx] * 1e6, "object_z_um": object_z_m[cz] * 1e6,
                    "probe_x_um": probe_x_m * 1e6, "probe_z_um": probe_z_m * 1e6,
                    "error_curve": list(map(float, error_curve)),
                    "predicted_detector": cp.asnumpy(pred_preview) if pred_preview is not None else None}
                _submit_diag(payload)

            need_ckpt = (ckpt_every > 0 and (it % ckpt_every == 0 or it == n_iterations))
            if ckpt_time_s > 0 and (time.time() - t_last_ckpt) >= ckpt_time_s:
                need_ckpt = True
            if need_ckpt or (png_every > 0 and (it % png_every == 0 or it == n_iterations)):
                _snapshot(it, "periodic")
                t_last_ckpt = time.time()

            if _INTERRUPTED["flag"]:
                interrupted = True
                _snapshot(it, f"interrupted_signal_{_INTERRUPTED['sig']}")
                break
    except BaseException as exc:
        try:
            if snapshots_enabled or True:
                _snapshot(len(error_curve), f"exception_{type(exc).__name__}")
        finally:
            png_pool.close()
        raise

    E.save_json(out_dir / "gpu_iteration_log.json", {
        "device": dev, "upload_seconds": upload_s, "n_frames": int(n_frames),
        "iterations": gpu_log,
        "median_iter_seconds": float(np.median([g["seconds"] for g in gpu_log])) if gpu_log else float("nan"),
        "median_frames_per_s": float(np.median([g["frames_per_s"] for g in gpu_log])) if gpu_log else float("nan"),
        "peak_pool_bytes": int(cp.get_default_memory_pool().total_bytes()),
        "interrupted": interrupted})

    conv = select_convergence_checkpoint(
        error_curve, sorted({0, *range(0, n_iterations + 1, max(1, ckpt_every)), len(error_curve)}))
    conv["fluence_residual_std"] = float(np.std([c.fluence_rel for c in corrections]))
    E.save_json(out_dir / "convergence_selection.json", conv)

    if interrupted:
        png_pool.close()
        print(f"[GPU-rPIE] {bundle.name}: interrupted after iteration {len(error_curve)}; "
              f"checkpoint + PNG written under {ckpt_dir}", flush=True)
        raise SystemExit(130)

    # ---- final products: identical writers, host arrays -------------------
    object_h = cp.asnumpy(object_est)
    probe_modes_h = cp.asnumpy(probe_est) if use_mm else None
    mode_occ = mode_occupancy(probe_est) if use_mm else [1.0]
    probe_h = cp.asnumpy(dominant_mode(probe_est))
    illum_h = cp.asnumpy(illum_map)
    # The frozen engine recomputes the final crop from THIS dataset's own
    # illumination map, so full/even/odd end up with different crop origins and
    # shapes (measured 1-2 px / 414x415 vs 417x416 vs 416x416).  That breaks the
    # campaign's P3 requirement that the three share one ROI, and it makes a naive
    # index-wise comparison of object_crop look like a translation.  With
    # gpu.use_common_canvas_crop_for_output (default true) every dataset of a case
    # is cropped on the shared common-canvas ROI instead.  Numerics are untouched:
    # only which sub-rectangle of the identical 1632^2 canvas is stored changes.
    if bool(gcfg.get("use_common_canvas_crop_for_output", True)) and \
            common_canvas_info and "crop_slices" in common_canvas_info:
        crop_slices = common_canvas_info["crop_slices"]
        crop_source = "common_canvas"
    else:
        crop_slices = E.compute_crop_slices(
            illum_h, float(analysis_cfg.get("crop_illumination_threshold_rel", 0.02)))
        crop_source = "per_dataset_illumination"
    metadata = {
        "dataset_name": bundle.name, "n_frames": n_frames,
        "detector_dataset_name": bundle.detector_dataset_name,
        "energy_eV": geometry.energy_eV, "sample_pixel_nm": geometry.sample_pixel_m * 1e9,
        "oversample": oversample, "method": method, "n_iterations": n_iterations,
        "beta_object": beta_o, "beta_probe": beta_p, "alpha_object": alpha_o, "alpha_probe": alpha_p,
        "probe_prior_is_truth": bool(probe_attrs.get("is_truth_probe", False)),
        "probe_prior_model": str(probe_attrs.get("model", "unknown")),
        "dataset_random_seed": int(dataset_seed),
        "half_dataset_independence_applied": bool(half_independence_meta.get("applied", False)),
        "final_error": error_curve[-1] if error_curve else float("nan"),
        "primary_evaluation_metric": "single_image_phase_psd" if bool(
            analysis_cfg.get("psd_analysis", {}).get("enabled", True)) else "frc_optional",
        "global_detector_scale": float(global_detector_scale),
        "exposure_fraction": float(exposure_fraction),
        "exposure_fraction_source": str(exposure_fraction_source),
        "mean_abs_position_corr_nm": float(np.mean([math.hypot(c.pos_dx_m, c.pos_dz_m) for c in corrections]) * 1e9),
        "mean_abs_tilt_corr_urad": float(np.mean([math.hypot(c.tilt_x_rad, c.tilt_z_rad) for c in corrections]) * 1e6),
        "mean_fluence_rel": float(np.mean([c.fluence_rel for c in corrections])),
        "n_low_sum_frames_removed": len(low_sum_removed),
        "common_canvas_enabled": bool(common_canvas_info),
        "blur_aware_projection": bool(use_blur),
        "blur_aware_form": ("richardson_lucy_adjoint" if use_blur_rl else
                            "ratio_only" if use_blur else "n/a"),
        "blur_sigma_comp_px": float(blur_sigma),
        "blur_sigma_source": blur_source if use_blur else "n/a",
        "n_probe_modes": int(n_modes if use_mm else 1),
        # Flat, unambiguous keys for downstream tables.  The evaluator reads the mode
        # count from what the RUN recorded and writes "N=unrecorded" if absent (no
        # backfill by convention), so these must be present at write time, not
        # reconstructed later.  Duplicating `n_modes` alongside `n_probe_modes` costs
        # nothing and removes an alias guess (C199).
        "n_modes": int(n_modes if use_mm else 1),
        "basis": str(mode_meta.get("basis", "single_mode" if not use_mm else "unknown")),
        "modes_init_npz": str(mode_meta.get("source", "")),
        "modes_init_npz_md5": str(mode_meta.get("source_md5", "")),
        "captured_cum_weight": float(mode_meta.get("captured_weight_fraction", 1.0)
                                     if use_mm else 1.0),
        "cum_weight_target": float(ms_cfg.get("cum_weight_target", 0.90)) if use_mm else 0.0,
        "MODES_INFEASIBLE": bool(
            use_mm and float(mode_meta.get("captured_weight_fraction", 1.0))
            < float(ms_cfg.get("cum_weight_target", 0.90))),
        "mode_basis": json.dumps(mode_meta),
        "mixed_state_path": bool(use_mm),
        "mode_occupancy": json.dumps([round(v, 6) for v in mode_occ]),
        "mode_orthogonalize_every": int(ortho_every) if use_mm else 0,
        "position_refinement_enabled": bool(pr_cfg.get("enabled", False)),
        "position_refinement_stats": json.dumps(pos_ref_stats),
        "synthetic_position_error": json.dumps(synth_meta) if synth_meta else "",
        "crop_source": crop_source,
        "engine_dataset_name": bundle.name,
        "output_dataset_name": out_name,
        "half_role": {"h5_full": "full", "h5_half_A": "even", "h5_half_B": "odd"}.get(
            bundle.name, "full"),
        "half_split_note": ("forward assigns is_half_A = (subframe_idx % 2 == 0), "
                            "so h5_half_A == EVEN temporal subframes and h5_half_B == ODD"),
        "compute_backend": "cupy_gpu", "cupy_version": cp.__version__,
        "gpu_name": cp.cuda.runtime.getDeviceProperties(dev)["name"].decode(),
        "selected_convergence_iter": int(conv["selected_iter"]),
    }

    recon_h5 = out_dir / "reconstruction.h5"
    if bool(cfg.get("output", {}).get("write_reconstruction_h5", True)):
        E.save_reconstruction_h5(recon_h5, object_h, probe_h, illum_h, object_x_m, object_z_m,
                                 probe_x_m, probe_z_m, np.asarray(error_curve, dtype=np.float32),
                                 crop_slices, metadata, bundle.positions, bundle.frame_indices, corrections)
    if use_mm:
        # VALUE-SOURCE ASSERTIONS (qa check 19.8).  The bug these catch: an npz
        # `meta` aggregate describes the FILE (all exported modes), and silently
        # substituting it for a run-level quantity yields a plausible number from
        # the correct file with nothing raising -- captured_cum_weight read
        # 0.99999999 for an N=11 run whose true capture is 0.9122, which in turn
        # made MODES_INFEASIBLE False for every run including d182 N=16 (0.2564).
        # n_modes consistency: the recorded count must match the mode stack that was
        # actually used, and cannot exceed what the file supplies.  A run that asked
        # for more modes than the file holds is silently truncated by the loader, so
        # without this the h5 would advertise an N the reconstruction never used.
        _nu = int(mode_meta.get("n_used", n_modes) or n_modes)
        _na = int(mode_meta.get("n_available", _nu) or _nu)
        assert _nu <= _na, (
            f"n_modes consistency: n_used {_nu} > n_available {_na}; the mode file "
            "cannot supply the requested count.")
        assert int(n_modes) == _nu == int(probe_modes_h.shape[0]), (
            f"n_modes consistency: config n_modes {int(n_modes)}, mode_meta n_used "
            f"{_nu}, probe stack {int(probe_modes_h.shape[0])} disagree.")
        _cap = float(mode_meta.get("captured_weight_fraction", float("nan")))
        _navail = int(mode_meta.get("n_available", 0) or 0)
        _nused = int(mode_meta.get("n_used", n_modes) or n_modes)
        _src = mode_meta.get("source")
        if _src and Path(_src).exists() and np.isfinite(_cap):
            _w = np.sort(np.asarray(np.load(_src)["weights"], dtype=np.float64))[::-1]
            _expect = float(_w[:min(_nused, _w.size)].sum())
            if not np.isclose(_cap, _expect, rtol=1e-9, atol=1e-12):
                raise ValueError(
                    f"captured_cum_weight {_cap!r} != sum(weights[:{_nused}]) {_expect!r}. "
                    "A run-level quantity must be recomputed from this run's N, never "
                    "inherited from the mode file's meta.")
            _ftot = float(mode_meta.get("captured_weight_file_total", float("nan")))
            if _navail and _nused < _navail and np.isfinite(_ftot) \
                    and np.isclose(_cap, _ftot, rtol=1e-9, atol=1e-12):
                raise ValueError(
                    f"captured_cum_weight equals the mode FILE total ({_ftot}) while "
                    f"only {_nused} of {_navail} modes are used -- a file-level "
                    "aggregate has been substituted for a run-level one.")

    if use_mm and recon_h5.exists():
        # STRUCTURAL CHECK, not just a documented claim: probe_mode_occupancy has
        # one entry per mode, so axis 0 of the stack is the axis whose length equals
        # len(occupancy).  Assert it at write time so a transposed stack fails here,
        # where the fix is cheap, instead of downstream where it slices without error.
        _occ = np.asarray(mode_occ, dtype=np.float64)
        if probe_modes_h.shape[0] != _occ.size:
            raise ValueError(
                f"probe_modes axis 0 is {probe_modes_h.shape[0]} but there are "
                f"{_occ.size} occupancy entries; the stack is not modes-first. "
                "Convention: (n_modes, nz, nx), sorted by descending occupancy.")
        with h5py.File(recon_h5, "a") as hf:
            hf.create_dataset("probe_modes_real", data=np.real(probe_modes_h), compression="gzip")
            hf.create_dataset("probe_modes_imag", data=np.imag(probe_modes_h), compression="gzip")
            hf.create_dataset("probe_mode_occupancy", data=np.asarray(mode_occ, dtype=np.float64))
            hf.attrs["probe_is_dominant_mode"] = True
            # STATE THE CONVENTION, do not leave it to be inferred from the shape.
            # A (N, nz, nx) stack and an (nz, nx, N) stack slice without error and
            # look interchangeable; the supplied mode files also use a leading mode
            # axis, so a silent mismatch would produce plausible wrong data.  Same
            # failure family as the truncated cum_weights array (C189).
            hf.attrs["probe_modes_axis_order"] = "modes_first: (n_modes, nz, nx)"
            hf.attrs["probe_modes_sorted_by"] = "descending occupancy"
            # A consumer can verify the convention against the file rather than
            # trusting this attribute: len(probe_mode_occupancy) == modes axis.
            hf.attrs["probe_modes_axis_check"] = (
                "axis 0 of probe_modes_* is the axis whose length equals "
                "len(probe_mode_occupancy); verified at write time")
            hf.attrs["object_is_2d"] = True
            hf.attrs["object_mode_axis"] = ("none -- mixed-state ptychography has ONE object "
                                            "and several illumination modes; a mode axis on "
                                            "the object would model something the method does "
                                            "not claim. Modes live on the probe only.")

    if bool(cfg.get("output", {}).get("write_reconstruction_mat", True)):
        E.save_reconstruction_mat(out_dir / "reconstruction.mat", object_h, probe_h, illum_h,
                                  object_x_m, object_z_m, probe_x_m, probe_z_m,
                                  np.asarray(error_curve, dtype=np.float32), crop_slices, metadata,
                                  bundle.positions, bundle.frame_indices, corrections)

    psd_summary = None
    psd_cfg = analysis_cfg.get("psd_analysis", {})
    if bool(psd_cfg.get("write_psd_ready_mat", True)):
        E.save_psd_ready_mat(out_dir / str(psd_cfg.get("mat_filename", "psd_ready.mat")),
                             object_h, object_x_m, object_z_m, crop_slices, bundle.positions, corrections)
    if bool(psd_cfg.get("enabled", True)):
        psd_summary = E.analyze_reconstruction_psd(out_dir, object_est=object_h, object_x_m=object_x_m,
                                                   object_z_m=object_z_m, crop_slices=crop_slices,
                                                   positions=bundle.positions, corrections=corrections,
                                                   psd_cfg=psd_cfg)
    resolution_headline_summary = None
    if bool(analysis_cfg.get("headline_resolution", {}).get("enabled", True)):
        resolution_headline_summary = E.run_resolution_headline_suite(
            cfg, out_dir, diag_dir, object_est=object_h, object_x_m=object_x_m, object_z_m=object_z_m,
            crop_slices=crop_slices, overview_psd_summary=psd_summary)

    if bool(pr_cfg.get("enabled", False)):
        eff_final = E.corrected_positions(
            bundle, corrections, apply_position=bool(corr_cfg.get("apply_position_correction", True)))
        lines = ["file_idx\trow_idx\tcol_idx\ttx_nom_m\ttz_nom_m\ttx_eff_m\ttz_eff_m"]
        for p_nom, p_eff in zip(bundle.positions, eff_final):
            lines.append(
                f"{p_nom.file_idx}\t{p_nom.row_idx if p_nom.row_idx is not None else -1}\t"
                f"{p_nom.col_idx if p_nom.col_idx is not None else -1}\t"
                f"{p_nom.tx_m:.12e}\t{p_nom.tz_m:.12e}\t{p_eff.tx_m:.12e}\t{p_eff.tz_m:.12e}")
        (out_dir / "positions_used.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        E.save_json(out_dir / "position_refinement_summary.json",
                    {**pos_ref_stats, "config": pr_cfg,
                     "mean_abs_pos_corr_nm": float(np.mean(
                         [math.hypot(c.pos_dx_m, c.pos_dz_m) for c in corrections]) * 1e9),
                     "synthetic": synth_meta})

    if bool(corr_cfg.get("save_final_corrections_tsv", True)):
        E.save_corrections_tsv(out_dir / "frame_corrections_final.tsv", bundle.positions, corrections)
        for fld, ttl, sc, un, cm, nm in [
            ("pos_dx_m", "Final position correction X", 1e9, "nm", "coolwarm", "final_pos_corr_x_nm"),
            ("pos_dz_m", "Final position correction Z", 1e9, "nm", "coolwarm", "final_pos_corr_z_nm"),
            ("tilt_x_rad", "Final tilt correction X", 1e6, "urad", "coolwarm", "final_tilt_corr_x_urad"),
            ("tilt_z_rad", "Final tilt correction Z", 1e6, "urad", "coolwarm", "final_tilt_corr_z_urad"),
            ("fluence_rel", "Final relative fluence", 1.0, "a.u.", "viridis", "final_fluence_rel")]:
            E.plot_correction_maps(diag_dir / f"{nm}.png", bundle.positions, corrections, fld, ttl, sc, un, cmap=cm)

    summary = {**metadata, "psd_summary": psd_summary,
               "object_shape": list(object_h.shape), "probe_shape": list(probe_h.shape),
               "crop_z": [crop_slices[0].start, crop_slices[0].stop],
               "crop_x": [crop_slices[1].start, crop_slices[1].stop],
               "object_extent_um": [float(object_x_m[0] * 1e6), float(object_x_m[-1] * 1e6),
                                    float(object_z_m[0] * 1e6), float(object_z_m[-1] * 1e6)],
               "frame_indices_used": [int(v) for v in bundle.frame_indices],
               "low_sum_removed_file_idx": [int(v) for v in low_sum_removed],
               "half_dataset_independence": half_independence_meta,
               "resolution_headline": resolution_headline_summary,
               "convergence_selection": conv}
    E.save_json(out_dir / "reconstruction_summary.json", summary)

    if bool(analysis_cfg.get("save_png", True)):
        cz, cx = crop_slices
        for pl in ({"out_dir": str(diag_dir), "filename": "object_final.png", "z": object_h[cz, cx],
                    "x_um": object_x_m[cx] * 1e6, "z_um": object_z_m[cz] * 1e6, "title": "Final object"},
                   {"out_dir": str(diag_dir), "filename": "probe_final.png", "z": probe_h,
                    "x_um": probe_x_m * 1e6, "z_um": probe_z_m * 1e6, "title": "Final probe"}):
            _submit_named(pl)
        E.save_plot_image(diag_dir / "illumination_final.png", illum_h[cz, cx], "Illumination map",
                          extent=[float(object_x_m[cx][0] * 1e6), float(object_x_m[cx][-1] * 1e6),
                                  float(object_z_m[cz][0] * 1e6), float(object_z_m[cz][-1] * 1e6)], cmap="magma")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        ax.plot(np.arange(1, len(error_curve) + 1), error_curve, "-o", ms=3)
        ax.set_xlabel("Iteration"); ax.set_ylabel("Relative detector error")
        ax.set_title(f"Error curve - {bundle.name}"); ax.grid(True, alpha=0.3)
        fig.savefig(diag_dir / "error_curve_final.png", dpi=150); plt.close(fig)

    png_pool.close()
    return recon_h5


_ORIGINAL_RECONSTRUCT_DATASET = E.reconstruct_dataset


def install(device: int | None = None) -> None:
    """Rebind the frozen module's reconstruct_dataset to the GPU implementation."""
    if device is not None:
        cp.cuda.Device(int(device)).use()
    E.reconstruct_dataset = reconstruct_dataset_gpu


def uninstall() -> None:
    E.reconstruct_dataset = _ORIGINAL_RECONSTRUCT_DATASET


# ---------------------------------------------------------------------------
# FRC alignment audit
# ---------------------------------------------------------------------------
def install_alignment_audit() -> list:
    """Record and grade every shift `align_complex_objects` applies inside the half FRC.

    The frozen engine registers the two halves on `1 - |O|` with
    `phase_cross_correlation(..., upsample_factor=10)` and applies the result
    unconditionally, without recording it.  On a Siemens star the amplitude
    correlation surface can be nearly flat (measured: peak 0.1591 at (-10,-9) with
    a rival at 0.1280, and the phase channel disagreeing by 5 px), so this
    estimator can lock onto a spurious peak ~10 px out.  A wrongly shifted pair
    decorrelates at high frequency and reports a falsely POOR resolution, silently.

    This wrapper changes no numerics.  It records, per call, the shift actually
    applied, the same shift re-estimated from the phase channel, the absolute
    correlation peak, and how far that peak stands above its best rival, then
    grades the registration.
    """
    import numpy as _np
    records: list = []
    orig = E.align_complex_objects

    def _peak_stats(a, b):
        """Absolute peak height, value at zero shift, and peak-to-rival ratio."""
        A = a - a.mean(); B = b - b.mean()
        C = _np.fft.ifft2(_np.fft.fft2(B) * _np.conj(_np.fft.fft2(A))).real
        C = _np.fft.fftshift(C) / (_np.linalg.norm(A) * _np.linalg.norm(B) + 1e-30)
        c0 = C.shape[0] // 2, C.shape[1] // 2
        pz, px_ = _np.unravel_index(int(_np.argmax(C)), C.shape)
        zz, xx = _np.indices(C.shape)
        far = _np.hypot(zz - pz, xx - px_) > 3.0        # rivals well away from the peak
        best_far = float(C[far].max()) if far.any() else 0.0
        return (float(C.max()), float(C[c0]),
                (float(C.max()) / best_far) if best_far > 0 else float("inf"))

    def wrapped(ref, mov):
        rec: dict = {}
        try:
            from skimage.registration import phase_cross_correlation as _pcc
            amp_ref, amp_mov = 1.0 - _np.abs(ref), 1.0 - _np.abs(mov)
            s_amp, _, _ = _pcc(amp_ref, amp_mov, upsample_factor=10)

            def _gp(o):
                return _np.angle(o * _np.exp(-1j * _np.angle(_np.sum(o * _np.abs(o)))))
            s_ph, _, _ = _pcc(_gp(ref), _gp(mov), upsample_factor=10)
            pk, z0, ambig = _peak_stats(amp_ref, amp_mov)
            mag = float(_np.hypot(*s_amp))
            disagree = float(_np.hypot(*(_np.asarray(s_amp) - _np.asarray(s_ph))))
            # A sub-pixel shift is usually harmless -- but only if the two channels
            # are not wildly inconsistent.  Measured failure this rule originally
            # missed: CO_030 had a 0.80 px applied shift with the amplitude and phase
            # channels 35.5 px apart, because the object was absent and the phase
            # channel was pure noise.  A sub-pixel shift must therefore ALSO show
            # roughly consistent channels before it is waved through.
            ok = (mag < 1.0 and disagree <= 2.0) or (disagree <= 0.5 and ambig >= 1.5)
            rec = {
                "applied_shift_px_zx": [float(s_amp[0]), float(s_amp[1])],
                "applied_shift_magnitude_px": mag,
                "phase_channel_shift_px_zx": [float(s_ph[0]), float(s_ph[1])],
                "amp_vs_phase_disagreement_px": disagree,
                "corr_peak": pk,
                "corr_at_zero_shift": z0,
                "peak_over_best_rival_beyond_3px": ambig,
                "shift_is_subpixel": bool(mag < 1.0),
                "amp_phase_agree_within_0p5px": bool(disagree <= 0.5),
                "peak_unambiguous_ratio_ge_1p5": bool(ambig >= 1.5),
                "verdict": ("ok" if ok else
                            "ILL-CONDITIONED: large shift, channels disagree or the peak "
                            "has a close rival -- treat this FRC resolution as unreliable"),
            }
        except Exception as exc:
            rec = {"error": str(exc)}
        records.append(rec)
        return orig(ref, mov)

    E.align_complex_objects = wrapped
    return records


# ---------------------------------------------------------------------------
# Path variables in configuration files
# ---------------------------------------------------------------------------
# Configuration files may give paths as ${PTYCHOLAB_SIM_ROOT}/... (or
# ${PTYCHOLAB_SIM_DATA_ROOT}/...).  The frozen engine must stay byte-identical, so the
# variables are expanded here: E.run() and run_gpu.py read every YAML file through
# E.load_yaml, which is resolved through the module globals at call time (the same
# mechanism as for E.reconstruct_dataset).  Unset variables default to the simulation
# project root, i.e. the folder that contains core/ (the data root to the project root).
os.environ.setdefault("PTYCHOLAB_SIM_ROOT", str(CORE_DIR.parent))
os.environ.setdefault("PTYCHOLAB_SIM_DATA_ROOT", os.environ["PTYCHOLAB_SIM_ROOT"])


def expand_config_vars(obj):
    """os.path.expandvars on every string of a loaded configuration."""
    if isinstance(obj, dict):
        return {k: expand_config_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_config_vars(v) for v in obj]
    return os.path.expandvars(obj) if isinstance(obj, str) else obj


_frozen_load_yaml = E.load_yaml


def _load_yaml_expanding(path):
    return expand_config_vars(_frozen_load_yaml(path))


E.load_yaml = _load_yaml_expanding
