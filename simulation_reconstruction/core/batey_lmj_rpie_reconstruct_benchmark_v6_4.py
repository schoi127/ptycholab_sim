#!/usr/bin/env python3
"""
batey_lmj_rpie_reconstruct_benchmark_v6_4.py
================================

rPIE/ePIE reconstruction script tuned for the outputs of
`batey_lmj_ptycho_forward_benchmark_v6.py`.

Relative to the v2 reconstruction stack, this version keeps the same core
single-state engine but adds several compensations that are useful specifically
for the v3 forward model:

1) automatic exclusion of `recommended_bad_positions.txt`
2) initialization of position / tilt / fluence corrections from the v3 summary
   TSV files when present
3) a global detector-count scale derived from `open_beam_detector.h5`
4) per-frame relative fluence refinement during reconstruction
5) milder tilt refinement plus optional smoothing of correction fields across
   the scan grid
6) optional Fourier-domain resolution guardrails, intended as a practical proxy
   for the mixed-state / temporal-averaging mismatch that is present in the
   forward model but not explicitly modeled in this single-state inverse
7) dataset-specific YAML overrides, so `h5_full` and the two half datasets can
   be reconstructed with slightly different regularization strengths

The intent is not to exactly reproduce the full inverse machinery of the Batey
paper, but to provide a stable and transparent reconstruction script that lands in the same benchmarked *resolution regime* when used with the anchored forward model, and exports PSD-ready products for single-image radial power-spectrum analysis. In this revised version, PSD uses the entire reconstructed object crop by default and half-dataset FRC is enabled by default.

V6.4 changes
----------
This revision explicitly tries to make the half-dataset reconstructions converge
more independently, so that half A/B FRC is less likely to saturate at ~1 across
the full bandwidth. It adds

- dataset-name-derived seed decorrelation
- optional half-dataset-only correlated perturbations of the initial object and probe
- optional half-dataset-only jitter of the initial correction fields
- easier per-dataset reduction of shared regularization / smoothing through YAML

The intent is not to make the half reconstructions arbitrarily disagree, but to
reduce artificial agreement caused by identical seeds and overly shared priors.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy import fft as sfft
from scipy import ndimage as ndi
from scipy.io import savemat
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import savgol_filter
from scipy.signal.windows import hann, tukey
from scipy.stats import linregress, theilslopes
from tqdm import tqdm

try:
    from skimage.registration import phase_cross_correlation
except Exception:  # pragma: no cover
    phase_cross_correlation = None

try:
    from skimage.restoration import unwrap_phase as skimage_unwrap_phase
except Exception:  # pragma: no cover
    skimage_unwrap_phase = None


# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
DEFAULT_CONFIG: dict[str, Any] = {
    "input": {
        "data_root": ".",
        "datasets": ["h5_full", "h5_half_A", "h5_half_B"],
        "positions_tsv": "positions.tsv",
        "probe_h5": "probe_at_sample_plane.h5",
        "open_beam_h5": "open_beam_detector.h5",
        "used_config_yaml": "used_config.yaml",
        "simulation_summary_json": "simulation_summary.json",
        "recommended_bad_positions_txt": "recommended_bad_positions.txt",
        "position_instability_summary_tsv": "position_instability_summary.tsv",
        "stability_timeline_tsv": "stability_timeline.tsv",
        "dataset_name": None,
        "file_glob": "*.h5",
        "preload_all_data": True,
    },
    "filtering": {
        "auto_exclude_recommended_bad_positions": True,
        "manual_exclude_file_idx": [],
        "manual_exclude_file_txt": None,
        "exclude_if_frame_sum_fraction_of_open_below": None,
        "write_excluded_positions_report": True,
    },
    "geometry": {
        "energy_eV": None,
        "detector_pixel_um": None,
        "detector_pixels_x": None,
        "detector_pixels_z": None,
        "detector_oversample": None,
        "sample_to_detector_m": None,
    },
    "reconstruction": {
        "method": "rPIE",
        "n_iterations": 80,
        "beta_object": 0.70,
        "beta_probe": 0.05,
        "alpha_object": 0.10,
        "alpha_probe": 0.12,
        "update_probe_start_iter": 10,
        "update_probe_stop_iter": 50,
        "shuffle_each_iteration": True,
        "random_seed": 12345,
        "object_extra_margin_px": 96,
        "object_size_px": None,
        "object_size_multiple": 32,
        "object_reset_outside_illumination": True,
        "illumination_reset_threshold_rel": 1e-6,
        "dtype": "complex64",
        "fft_workers": -1,
        "initial_object": "ones",
        "initial_probe": "from_probe_h5",
        "probe_phase_perturb_std_rad": 0.00,
        "probe_amp_blur_sigma_px": 0.00,
        "enforce_probe_support": True,
        "probe_support_threshold_rel": 0.02,
        "probe_support_dilation_px": 12,
        "probe_support_blur_sigma_px": 4.0,
        "clip_object_amplitude": True,
        "clip_min": 0.05,
        "clip_max": 1.05,
        "max_frames": None,
    },

    "half_dataset_independence": {
        "enabled": True,
        "apply_only_to_half_datasets": True,
        "dataset_seed_offsets": {
            "h5_full": 0,
            "h5_half_A": 10001,
            "h5_half_B": 20002,
        },
        "save_diagnostics": True,
        "object_phase_std_rad": 0.030,
        "object_amp_std": 0.010,
        "object_corr_len_px": 14.0,
        "probe_phase_std_rad": 0.018,
        "probe_amp_std": 0.008,
        "probe_corr_len_px": 10.0,
        "correction_position_jitter_nm": 18.0,
        "correction_tilt_jitter_urad": 0.035,
        "correction_fluence_jitter_rel": 0.015,
        "correction_corr_len_positions": 1.3,
        "reapply_probe_support_after_jitter": True,
    },
    "correction": {
        "enabled": True,
        "apply_position_correction": True,
        "apply_tilt_correction": True,
        "apply_fluence_correction": True,
        "initialize_from_position_instability_summary": True,
        "initialize_from_stability_timeline": True,
        "beam_shift_to_sample_correction_sign": -1.0,
        "tilt_sign_from_summary": 1.0,
        "position_init_clip_nm": 350.0,
        "tilt_init_clip_urad": 1.2,
        "fluence_init_clip_rel": [0.75, 1.25],
        "fallback_tilt_init_from_open_beam_centroid": True,
        "open_beam_centroid_threshold_rel": 0.02,
        "open_beam_centroid_damping": 0.30,
        "open_beam_centroid_sigma_px": 2.0,
        "open_beam_centroid_window_rel": 0.35,
        "iterative_fluence_refinement": {
            "enabled": True,
            "start_iter": 1,
            "every": 1,
            "stop_iter": None,
            "damping": 0.18,
            "clip_step_fraction": 0.05,
            "clip_total_rel": [0.70, 1.30],
            "recompute_global_scale_every": 1,
        },
        "iterative_tilt_refinement": {
            "enabled": True,
            "start_iter": 12,
            "every": 6,
            "stop_iter": 42,
            "sigma_px": 2.0,
            "window_rel": 0.35,
            "update_damping": 0.18,
            "clip_step_urad": 0.05,
            "clip_total_urad": 1.20,
        },
        "correction_field_smoothing": {
            "enabled": True,
            "every": 6,
            "sigma_positions": 0.9,
            "fields": ["tilt_x_rad", "tilt_z_rad", "fluence_rel"],
        },
        "save_initial_corrections_tsv": True,
        "save_final_corrections_tsv": True,
    },
    "regularization": {
        # Weak resolution guardrails that keep the single-state inverse from
        # chasing unsupported fine detail in the presence of mixed-state /
        # temporal averaging. This is a practical stabilizer, not a claim that
        # the true experimental inverse should be explicitly low-pass filtered.
        "object_resolution_guardrail": {
            "enabled": True,
            "start_iter": 1,
            "stop_iter": 42,
            "start_half_period_nm": 1200.0,
            "end_half_period_nm": 465.0,
            "order": 6,
            "mix": 1.0,
            "background_real": 1.0,
            "background_imag": 0.0,
        },
        "probe_resolution_guardrail": {
            "enabled": True,
            "start_iter": 1,
            "stop_iter": 24,
            "start_half_period_nm": 900.0,
            "end_half_period_nm": 430.0,
            "order": 6,
            "mix": 0.35,
        },
    },
    "analysis": {
        "save_png": True,
        "save_every": 5,
        "save_stxm_png": True,
        "crop_illumination_threshold_rel": 0.02,
        "compute_half_frc": True,
        "frc_channel": "auto",
        "frc_threshold": "half-bit",
        "phase_unwrap": False,
        "phase_valid_amplitude_threshold": 0.05,
        "frc_overlap_resampling": {
            "enabled": True,
            "min_overlap_samples_axis": 16,
            "target_pixel_size_mode": "coarser",
            "interpolation_order": 1,
        },
        "psd_analysis": {
            "enabled": True,
            "write_psd_ready_mat": True,
            "mat_filename": "psd_ready.mat",
            "mode": "phase",
            "normalize_01": True,
            "use_object_crop_full": True,
            "roi_um": [-3.0, 3.0, -3.0, 3.0],
            "use_positions_crop": False,
            "window": "tukey",
            "nbins": 600,
            "min_samples_per_bin": 32,
            "nyq_safety_native": 0.98,
            "fmin_eval": 5.0,
            "save_png": True,
        },
    },
    # Optional per-dataset overrides. Applied by deep merge onto the already
    # user-customized config before reconstructing each dataset.
    "dataset_overrides": {},
    "output": {
        "out_root": "batey_lmj_rpie_recons_benchmark_v6",
        "overwrite": False,
        "write_reconstruction_h5": True,
        "write_reconstruction_mat": True,
    },
}



# Additional v6.3 analysis defaults
DEFAULT_CONFIG["analysis"].setdefault("frc_window", "tukey")
DEFAULT_CONFIG["analysis"].setdefault("frc_tukey_alpha", 0.25)
DEFAULT_CONFIG["analysis"].setdefault("frc_detrend_mode", "quadratic")
DEFAULT_CONFIG["analysis"].setdefault("frc_plot_x_axis", "full_period_nm")
DEFAULT_CONFIG["analysis"].setdefault("resolution_center_mode", "zero")
DEFAULT_CONFIG["analysis"].setdefault("resolution_manual_center_um", [0.0, 0.0])
DEFAULT_CONFIG["analysis"].setdefault("resolution_robust_shift_percentiles", [1.0, 99.0])
DEFAULT_CONFIG["analysis"].setdefault("star_aware_psd", {
    "enabled": True,
    "n_star": 36,
    "radius_range_um": None,
    "period_range_full_nm": [700.0, 1300.0],
    "annulus_soft_edge_um": 0.15,
    "phase_unwrap": True,
    "detrend_mode": "quadratic",
    "window": "tukey",
    "tukey_alpha": 0.25,
    "nbins": 600,
    "min_samples_per_bin": 32,
    "fit_band_cycles_per_um": [0.45, 2.20],
    "floor_band_fraction_of_nyq": [0.80, 0.97],
    "save_png": True,
    "save_h5": True,
    "save_mat": True,
})
DEFAULT_CONFIG["analysis"].setdefault("spoke_contrast", {
    "enabled": True,
    "n_star": 36,
    "radius_range_um": None,
    "period_range_full_nm": [500.0, 1800.0],
    "n_radii": 400,
    "n_theta": 2048,
    "smooth_window": 11,
    "smooth_polyorder": 2,
    "threshold_michelson": 0.15,
    "min_consecutive": 5,
    "quantiles": [10.0, 90.0],
    "save_png": True,
    "save_h5": True,
    "save_mat": True,
})
DEFAULT_CONFIG["analysis"].setdefault("headline_resolution", {
    "enabled": True,
    "method_preference": ["spoke_contrast", "star_aware_psd", "frc"],
    "write_overlay_png": True,
    "overlay_filename": "object_final_resolution_overlay.png",
    "save_summary_json": True,
})

DEFAULT_CONFIG.setdefault("common_canvas", {
    "enabled": True,
    "extra_margin_px": 24,
    "crop_pad_px": 12,
    "use_filtered_nominal_positions": True,
    "use_probe_for_crop": True,
})
DEFAULT_CONFIG["analysis"].setdefault("frc_cutoff_rule", {
    "mode": "sustained_downcrossing",
    "min_full_period_nm_search": 250.0,
    "max_full_period_nm_search": 5000.0,
    "smooth_window": 9,
    "smooth_polyorder": 2,
    "require_peak_margin": 0.05,
    "sustain_bins": 4,
    "ignore_first_bins": 3,
})
DEFAULT_CONFIG["output"].setdefault("write_benchmark_resolution_summary", True)

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def deep_update(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in other.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_dir(path: Path, overwrite: bool = False) -> None:
    if path.exists() and overwrite:
        for child in path.rglob("*"):
            if child.is_file():
                child.unlink()
        for child in sorted(path.rglob("*"), reverse=True):
            if child.is_dir():
                try:
                    child.rmdir()
                except OSError:
                    pass
    path.mkdir(parents=True, exist_ok=True)


def natural_key(s: str) -> list[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def sorted_h5_files(path: Path, glob_pattern: str) -> list[Path]:
    files = sorted(path.glob(glob_pattern), key=lambda p: natural_key(p.name))
    return [p for p in files if p.is_file()]


def guess_dataset_name(h5_path: Path) -> str:
    candidates: list[tuple[str, tuple[int, ...], str]] = []
    with h5py.File(h5_path, "r") as hf:
        def visitor(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset) and obj.ndim == 2 and np.issubdtype(obj.dtype, np.number):
                candidates.append(("/" + name, obj.shape, str(obj.dtype)))
        hf.visititems(visitor)
    if not candidates:
        raise RuntimeError(f"could not find a 2D numeric dataset in {h5_path}")
    candidates.sort(key=lambda x: (-(np.prod(x[1])), x[0]))
    return candidates[0][0]


def find_dataset_file_index(name: str) -> int | None:
    m = re.search(r"(\d+)(?=\.h5$)", name)
    if m:
        return int(m.group(1))
    return None


def fft2c(x: np.ndarray, workers: int = -1) -> np.ndarray:
    return sfft.fftshift(
        sfft.fft2(sfft.ifftshift(x, axes=(-2, -1)), axes=(-2, -1), norm="ortho", workers=workers),
        axes=(-2, -1),
    )


def ifft2c(x: np.ndarray, workers: int = -1) -> np.ndarray:
    return sfft.fftshift(
        sfft.ifft2(sfft.ifftshift(x, axes=(-2, -1)), axes=(-2, -1), norm="ortho", workers=workers),
        axes=(-2, -1),
    )


def bin_sum(img: np.ndarray, by: int, bx: int) -> np.ndarray:
    ny, nx = img.shape
    if ny % by != 0 or nx % bx != 0:
        raise ValueError(f"cannot bin image of shape {img.shape} by ({by}, {bx})")
    return img.reshape(ny // by, by, nx // bx, bx).sum(axis=(1, 3))


def expand_blocks(img: np.ndarray, by: int, bx: int) -> np.ndarray:
    return np.repeat(np.repeat(img, by, axis=0), bx, axis=1)


def save_yaml(path: Path, data: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_plot_image(path: Path, arr: np.ndarray, title: str, extent: list[float] | None = None, cmap: str = "viridis", cbar: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    im = ax.imshow(arr, origin="lower", cmap=cmap, extent=extent, aspect="equal")
    ax.set_title(title)
    if extent is not None:
        ax.set_xlabel("x [um]")
        ax.set_ylabel("z [um]")
    if cbar:
        fig.colorbar(im, ax=ax)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def complex_to_hsv_image(z: np.ndarray, amp_gamma: float = 1.0) -> np.ndarray:
    amp = np.abs(z)
    maxv = float(np.max(amp))
    if maxv > 0:
        amp = amp / maxv
    amp = amp ** amp_gamma
    ph = (np.angle(z) + np.pi) / (2.0 * np.pi)
    hsv = np.stack([ph, np.ones_like(amp), amp], axis=-1)
    import matplotlib.colors as mcolors
    return mcolors.hsv_to_rgb(hsv)


def save_complex_png(path: Path, z: np.ndarray, x_um: np.ndarray, z_um: np.ndarray, title: str) -> None:
    extent = [float(x_um[0]), float(x_um[-1]), float(z_um[0]), float(z_um[-1])]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    im0 = axes[0].imshow(np.abs(z), origin="lower", extent=extent, cmap="gray", aspect="equal")
    axes[0].set_title(title + " amplitude")
    axes[1].imshow(np.angle(z), origin="lower", extent=extent, cmap="twilight", aspect="equal")
    axes[1].set_title(title + " phase")
    axes[2].imshow(complex_to_hsv_image(z), origin="lower", extent=extent, aspect="equal")
    axes[2].set_title(title + " complex HSV")
    for ax in axes:
        ax.set_xlabel("x [um]")
        ax.set_ylabel("z [um]")
    fig.colorbar(im0, ax=axes[0])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def wavelength_m(energy_eV: float) -> float:
    return 1239.8419843320026e-9 / float(energy_eV)


def as_complex_dtype(name: str) -> np.dtype:
    key = str(name).lower()
    if key in {"complex64", "c64"}:
        return np.complex64
    if key in {"complex128", "c128"}:
        return np.complex128
    raise ValueError(f"unsupported complex dtype: {name}")


def load_tsv_dicts(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows.append(dict(row))
    return rows


def safe_float(v: Any, default: float = 0.0) -> float:
    if v in {None, "", "null"}:
        return float(default)
    return float(v)


def linear_schedule(iter_idx: int, start_iter: int, stop_iter: int, start_value: float, end_value: float) -> float:
    if stop_iter <= start_iter:
        return float(end_value)
    if iter_idx <= start_iter:
        return float(start_value)
    if iter_idx >= stop_iter:
        return float(end_value)
    t = (iter_idx - start_iter) / float(stop_iter - start_iter)
    return float((1.0 - t) * start_value + t * end_value)

def is_half_dataset_name(name: str) -> bool:
    key = str(name).lower()
    return ("half_a" in key) or ("half_b" in key) or key.endswith("half") or key.startswith("half_")


def stable_name_offset(name: str) -> int:
    total = 0
    for i, ch in enumerate(str(name)):
        total += (i + 1) * ord(ch)
    return int(total)


def derive_dataset_random_seed(cfg: dict[str, Any], dataset_name: str) -> int:
    base = int(cfg.get("reconstruction", {}).get("random_seed", 12345))
    hcfg = cfg.get("half_dataset_independence", {}) or {}
    offsets = hcfg.get("dataset_seed_offsets", {}) or {}
    if dataset_name in offsets:
        return int(base + int(offsets[dataset_name]))
    return int(base + (stable_name_offset(dataset_name) % 1000003))


def correlated_real_field(shape: tuple[int, int], sigma: float, corr_len_px: float, rng: np.random.Generator) -> np.ndarray:
    if sigma <= 0.0:
        return np.zeros(shape, dtype=np.float32)
    arr = rng.normal(size=shape).astype(np.float32)
    if corr_len_px > 0:
        arr = ndi.gaussian_filter(arr, sigma=float(corr_len_px), mode="reflect")
    arr -= float(np.mean(arr))
    std = float(np.std(arr))
    if std > 0:
        arr /= std
    return (float(sigma) * arr).astype(np.float32)


def correlated_position_field(positions: list[PositionRecord], sigma: float, corr_len_positions: float, rng: np.random.Generator) -> np.ndarray:
    if sigma <= 0.0:
        return np.zeros(len(positions), dtype=np.float64)
    rows = [p.row_idx for p in positions if p.row_idx is not None]
    cols = [p.col_idx for p in positions if p.col_idx is not None]
    if len(rows) != len(positions) or len(cols) != len(positions):
        return rng.normal(scale=float(sigma), size=len(positions)).astype(np.float64)
    nz = max(rows) + 1
    nx = max(cols) + 1
    arr = rng.normal(size=(nz, nx)).astype(np.float32)
    if corr_len_positions > 0:
        arr = ndi.gaussian_filter(arr, sigma=float(corr_len_positions), mode="reflect")
    arr -= float(np.mean(arr))
    std = float(np.std(arr))
    if std > 0:
        arr /= std
    out = np.empty(len(positions), dtype=np.float64)
    for i, p in enumerate(positions):
        out[i] = float(arr[int(p.row_idx), int(p.col_idx)]) * float(sigma)
    return out


def apply_half_dataset_independence(
    cfg: dict[str, Any],
    dataset_name: str,
    positions: list[PositionRecord],
    object_est: np.ndarray | None,
    probe_est: np.ndarray | None,
    corrections: list[FrameCorrection] | None,
    probe_support: np.ndarray | None,
    rng: np.random.Generator,
) -> dict[str, Any]:
    hcfg = cfg.get("half_dataset_independence", {}) or {}
    enabled = bool(hcfg.get("enabled", True))
    only_half = bool(hcfg.get("apply_only_to_half_datasets", True))
    if (not enabled) or (only_half and not is_half_dataset_name(dataset_name)):
        return {"applied": False, "dataset_name": dataset_name}

    applied_object = False
    applied_probe = False
    applied_corrections = False

    if object_est is not None:
        obj_phase = correlated_real_field(
            object_est.shape,
            sigma=float(hcfg.get("object_phase_std_rad", 0.0)),
            corr_len_px=float(hcfg.get("object_corr_len_px", 12.0)),
            rng=rng,
        )
        obj_amp = correlated_real_field(
            object_est.shape,
            sigma=float(hcfg.get("object_amp_std", 0.0)),
            corr_len_px=float(hcfg.get("object_corr_len_px", 12.0)),
            rng=rng,
        )
        if np.any(obj_phase) or np.any(obj_amp):
            object_est *= (1.0 + obj_amp).astype(object_est.real.dtype, copy=False) * np.exp(1j * obj_phase.astype(np.float64))
            applied_object = True

    if probe_est is not None:
        probe_phase = correlated_real_field(
            probe_est.shape,
            sigma=float(hcfg.get("probe_phase_std_rad", 0.0)),
            corr_len_px=float(hcfg.get("probe_corr_len_px", 8.0)),
            rng=rng,
        )
        probe_amp = correlated_real_field(
            probe_est.shape,
            sigma=float(hcfg.get("probe_amp_std", 0.0)),
            corr_len_px=float(hcfg.get("probe_corr_len_px", 8.0)),
            rng=rng,
        )
        if np.any(probe_phase) or np.any(probe_amp):
            probe_est *= (1.0 + probe_amp).astype(probe_est.real.dtype, copy=False) * np.exp(1j * probe_phase.astype(np.float64))
            if probe_support is not None and bool(hcfg.get("reapply_probe_support_after_jitter", True)):
                probe_est *= probe_support
            applied_probe = True

    if corrections is not None:
        pos_jx = correlated_position_field(positions, float(hcfg.get("correction_position_jitter_nm", 0.0)) * 1e-9, float(hcfg.get("correction_corr_len_positions", 1.3)), rng)
        pos_jz = correlated_position_field(positions, float(hcfg.get("correction_position_jitter_nm", 0.0)) * 1e-9, float(hcfg.get("correction_corr_len_positions", 1.3)), rng)
        tilt_jx = correlated_position_field(positions, float(hcfg.get("correction_tilt_jitter_urad", 0.0)) * 1e-6, float(hcfg.get("correction_corr_len_positions", 1.3)), rng)
        tilt_jz = correlated_position_field(positions, float(hcfg.get("correction_tilt_jitter_urad", 0.0)) * 1e-6, float(hcfg.get("correction_corr_len_positions", 1.3)), rng)
        flu_j = correlated_position_field(positions, float(hcfg.get("correction_fluence_jitter_rel", 0.0)), float(hcfg.get("correction_corr_len_positions", 1.3)), rng)

        ccfg = cfg.get("correction", {}) or {}
        pos_clip_m = float(ccfg.get("position_init_clip_nm", 350.0)) * 1e-9
        tilt_clip_rad = float(ccfg.get("tilt_init_clip_urad", 1.2)) * 1e-6
        flu_min, flu_max = [float(v) for v in ccfg.get("fluence_init_clip_rel", [0.75, 1.25])]

        for i, corr in enumerate(corrections):
            corr.pos_dx_m = float(np.clip(corr.pos_dx_m + pos_jx[i], -pos_clip_m, pos_clip_m))
            corr.pos_dz_m = float(np.clip(corr.pos_dz_m + pos_jz[i], -pos_clip_m, pos_clip_m))
            corr.tilt_x_rad = float(np.clip(corr.tilt_x_rad + tilt_jx[i], -tilt_clip_rad, tilt_clip_rad))
            corr.tilt_z_rad = float(np.clip(corr.tilt_z_rad + tilt_jz[i], -tilt_clip_rad, tilt_clip_rad))
            corr.fluence_rel = float(np.clip(corr.fluence_rel * (1.0 + flu_j[i]), flu_min, flu_max))
            corr.init_pos_source += "+half_indep"
            corr.init_tilt_source += "+half_indep"
            corr.init_fluence_source += "+half_indep"
        applied_corrections = True

    return {
        "applied": bool(applied_object or applied_probe or applied_corrections),
        "dataset_name": dataset_name,
        "applied_object": applied_object,
        "applied_probe": applied_probe,
        "applied_corrections": applied_corrections,
        "object_phase_std_rad": float(hcfg.get("object_phase_std_rad", 0.0)),
        "object_amp_std": float(hcfg.get("object_amp_std", 0.0)),
        "probe_phase_std_rad": float(hcfg.get("probe_phase_std_rad", 0.0)),
        "probe_amp_std": float(hcfg.get("probe_amp_std", 0.0)),
        "correction_position_jitter_nm": float(hcfg.get("correction_position_jitter_nm", 0.0)),
        "correction_tilt_jitter_urad": float(hcfg.get("correction_tilt_jitter_urad", 0.0)),
        "correction_fluence_jitter_rel": float(hcfg.get("correction_fluence_jitter_rel", 0.0)),
    }


# -----------------------------------------------------------------------------
# Data containers
# -----------------------------------------------------------------------------
@dataclass
class Geometry:
    energy_eV: float
    detector_pixel_um: float
    detector_pixels_x: int
    detector_pixels_z: int
    detector_oversample: int
    sample_to_detector_m: float
    sample_pixel_m: float


@dataclass
class PositionRecord:
    file_idx: int
    tx_m: float
    tz_m: float
    row_idx: int | None = None
    col_idx: int | None = None


@dataclass
class PositionMap:
    ix: int
    iz: int
    fx: float
    fz: float
    w00: float
    w01: float
    w10: float
    w11: float


@dataclass
class DatasetBundle:
    name: str
    data_dir: Path
    file_paths: list[Path]
    frame_indices: np.ndarray
    counts: np.ndarray
    positions: list[PositionRecord]
    detector_dataset_name: str


@dataclass
class FrameCorrection:
    file_idx: int
    pos_dx_m: float = 0.0
    pos_dz_m: float = 0.0
    tilt_x_rad: float = 0.0
    tilt_z_rad: float = 0.0
    fluence_rel: float = 1.0
    init_pos_source: str = "zero"
    init_tilt_source: str = "zero"
    init_fluence_source: str = "unity"


# -----------------------------------------------------------------------------
# Loaders / inference
# -----------------------------------------------------------------------------
def load_positions_tsv(path: Path) -> list[PositionRecord]:
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        raise ValueError(f"empty positions file: {path}")
    header = lines[0].strip().split("\t")
    cols = {name: i for i, name in enumerate(header)}
    req = {"file_idx", "tx_m", "tz_m"}
    missing = req - set(cols)
    if missing:
        raise ValueError(f"positions TSV missing columns: {sorted(missing)}")
    out: list[PositionRecord] = []
    for line in lines[1:]:
        parts = line.strip().split("\t")
        if len(parts) < len(header):
            continue
        out.append(
            PositionRecord(
                file_idx=int(parts[cols["file_idx"]]),
                tx_m=float(parts[cols["tx_m"]]),
                tz_m=float(parts[cols["tz_m"]]),
                row_idx=int(parts[cols["row_idx"]]) if "row_idx" in cols else None,
                col_idx=int(parts[cols["col_idx"]]) if "col_idx" in cols else None,
            )
        )
    return out


def load_probe_h5(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    with h5py.File(path, "r") as hf:
        if "probe_real" in hf and "probe_imag" in hf:
            probe = hf["probe_real"][()] + 1j * hf["probe_imag"][()]
        else:
            raise ValueError(f"probe file {path} missing probe_real/probe_imag datasets")
        x_m = hf["x_m"][()]
        z_m = hf["z_m"][()]
        attrs = dict(hf.attrs)
    return probe, x_m, z_m, attrs


def load_open_beam_h5(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as hf:
        if "open_beam_expected_counts" in hf:
            return np.asarray(hf["open_beam_expected_counts"][()], dtype=np.float32)
        if "open_beam_raw" in hf:
            return np.asarray(hf["open_beam_raw"][()], dtype=np.float32)
        for key in hf.keys():
            ds = hf[key]
            if isinstance(ds, h5py.Dataset) and ds.ndim == 2:
                return np.asarray(ds[()], dtype=np.float32)
    raise ValueError(f"no usable open-beam dataset in {path}")


def infer_geometry(
    cfg: dict[str, Any],
    used_cfg: dict[str, Any] | None,
    summary: dict[str, Any] | None,
    probe_x_m: np.ndarray | None,
    probe_z_m: np.ndarray | None,
) -> Geometry:
    gcfg = cfg.get("geometry", {})

    energy_eV = gcfg.get("energy_eV")
    if energy_eV is None and used_cfg is not None:
        energy_eV = used_cfg.get("energy", {}).get("center_eV")
    if energy_eV is None and summary is not None:
        energy_eV = summary.get("energy", {}).get("center_eV")
    if energy_eV is None:
        raise ValueError("could not infer energy_eV")

    det_px_um = gcfg.get("detector_pixel_um")
    if det_px_um is None and used_cfg is not None:
        det_px_um = used_cfg.get("detector", {}).get("pixel_size_um")
    if det_px_um is None and summary is not None:
        det_px_um = summary.get("paper_geometry", {}).get("detector_pixel_size_um")
    if det_px_um is None:
        raise ValueError("could not infer detector_pixel_um")

    det_nx = gcfg.get("detector_pixels_x")
    det_nz = gcfg.get("detector_pixels_z")
    if det_nx is None and used_cfg is not None:
        det_nx = used_cfg.get("detector", {}).get("pixels_x")
    if det_nz is None and used_cfg is not None:
        det_nz = used_cfg.get("detector", {}).get("pixels_z")
    if (det_nx is None or det_nz is None) and summary is not None:
        det = summary.get("paper_geometry", {}).get("detector_pixels")
        if det is not None:
            det_nx = det_nx or det[0]
            det_nz = det_nz or det[1]
    if det_nx is None or det_nz is None:
        raise ValueError("could not infer detector pixel counts")

    oversample = gcfg.get("detector_oversample")
    if oversample is None and used_cfg is not None:
        oversample = used_cfg.get("detector", {}).get("oversample")
    if oversample is None:
        raise ValueError("could not infer detector oversample")

    z_det = gcfg.get("sample_to_detector_m")
    if z_det is None and used_cfg is not None:
        z_det = used_cfg.get("geometry", {}).get("sample_to_detector_m")
    if z_det is None and summary is not None:
        z_det = summary.get("paper_geometry", {}).get("sample_to_detector_m")
    if z_det is None:
        raise ValueError("could not infer sample_to_detector_m")

    if probe_x_m is not None:
        sample_pixel_m = float(np.mean(np.diff(probe_x_m)))
    elif summary is not None:
        sample_pixel_m = float(summary["sample_plane_sampling"]["pixel_nm"]) * 1e-9
    else:
        lam = wavelength_m(float(energy_eV))
        sample_pixel_m = lam * float(z_det) / (float(det_px_um) * 1e-6 * int(det_nx))

    return Geometry(
        energy_eV=float(energy_eV),
        detector_pixel_um=float(det_px_um),
        detector_pixels_x=int(det_nx),
        detector_pixels_z=int(det_nz),
        detector_oversample=int(oversample),
        sample_to_detector_m=float(z_det),
        sample_pixel_m=float(sample_pixel_m),
    )


def load_bad_positions(
    cfg: dict[str, Any],
    recommended_txt: Path | None,
    summary: dict[str, Any] | None,
) -> set[int]:
    out: set[int] = set()
    fcfg = cfg.get("filtering", {})

    if bool(fcfg.get("auto_exclude_recommended_bad_positions", True)):
        if recommended_txt is not None and recommended_txt.exists():
            for line in recommended_txt.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s:
                    out.add(int(s))
        elif summary is not None:
            vals = summary.get("stability", {}).get("recommended_bad_positions_zero_based_file_idx")
            if vals is not None:
                out.update(int(v) for v in vals)
            else:
                vals = summary.get("recommended_bad_positions_zero_based_file_idx")
                if vals is not None:
                    out.update(int(v) for v in vals)

    for v in fcfg.get("manual_exclude_file_idx", []) or []:
        out.add(int(v))

    manual_txt = fcfg.get("manual_exclude_file_txt")
    if manual_txt not in {None, "", "null"}:
        p = Path(manual_txt)
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s:
                    out.add(int(s))
    return out


def load_position_instability_init(
    cfg: dict[str, Any],
    position_summary_tsv: Path | None,
    stability_timeline_tsv: Path | None,
) -> dict[int, dict[str, float | str]]:
    ccfg = cfg.get("correction", {})
    out: dict[int, dict[str, float | str]] = {}

    if bool(ccfg.get("initialize_from_position_instability_summary", True)) and position_summary_tsv is not None and position_summary_tsv.exists():
        rows = load_tsv_dicts(position_summary_tsv)
        for row in rows:
            idx = int(row["file_idx"])
            out[idx] = {
                "mean_shift_x_nm": safe_float(row.get("mean_shift_x_nm"), 0.0),
                "mean_shift_z_nm": safe_float(row.get("mean_shift_z_nm"), 0.0),
                "mean_tilt_x_urad": safe_float(row.get("mean_tilt_x_urad"), 0.0),
                "mean_tilt_z_urad": safe_float(row.get("mean_tilt_z_urad"), 0.0),
                "mean_intensity_scale": safe_float(row.get("mean_intensity_scale"), 1.0),
                "source": "position_instability_summary.tsv",
            }
        return out

    if bool(ccfg.get("initialize_from_stability_timeline", True)) and stability_timeline_tsv is not None and stability_timeline_tsv.exists():
        rows = load_tsv_dicts(stability_timeline_tsv)
        acc: dict[int, dict[str, list[float]]] = {}
        for row in rows:
            idx = int(row["file_idx"])
            item = acc.setdefault(idx, {"sx": [], "sz": [], "tx": [], "tz": [], "int": []})
            item["sx"].append(safe_float(row.get("shift_x_nm"), 0.0))
            item["sz"].append(safe_float(row.get("shift_z_nm"), 0.0))
            item["tx"].append(safe_float(row.get("tilt_x_urad"), 0.0))
            item["tz"].append(safe_float(row.get("tilt_z_urad"), 0.0))
            item["int"].append(safe_float(row.get("intensity_scale"), 1.0))
        for idx, item in acc.items():
            out[idx] = {
                "mean_shift_x_nm": float(np.mean(item["sx"])) if item["sx"] else 0.0,
                "mean_shift_z_nm": float(np.mean(item["sz"])) if item["sz"] else 0.0,
                "mean_tilt_x_urad": float(np.mean(item["tx"])) if item["tx"] else 0.0,
                "mean_tilt_z_urad": float(np.mean(item["tz"])) if item["tz"] else 0.0,
                "mean_intensity_scale": float(np.mean(item["int"])) if item["int"] else 1.0,
                "source": "stability_timeline.tsv",
            }
    return out


def load_dataset_bundle(
    dataset_name: str,
    data_dir: Path,
    positions_all: list[PositionRecord],
    detector_dataset_name: str | None,
    file_glob: str,
    preload_all: bool,
    max_frames: int | None,
    exclude_file_idx: set[int] | None = None,
) -> DatasetBundle:
    file_paths = sorted_h5_files(data_dir, file_glob)
    if not file_paths:
        raise FileNotFoundError(f"no HDF5 files found in {data_dir} matching {file_glob}")

    if detector_dataset_name is None:
        detector_dataset_name = guess_dataset_name(file_paths[0])

    exclude = exclude_file_idx or set()
    pos_by_idx = {p.file_idx: p for p in positions_all}
    chosen_paths: list[Path] = []
    chosen_pos: list[PositionRecord] = []
    chosen_indices: list[int] = []

    for fp in file_paths:
        frame_idx = find_dataset_file_index(fp.name)
        if frame_idx is None:
            frame_idx = len(chosen_paths)
        if frame_idx in exclude:
            continue
        if frame_idx not in pos_by_idx:
            continue
        chosen_paths.append(fp)
        chosen_pos.append(pos_by_idx[frame_idx])
        chosen_indices.append(frame_idx)

    if not chosen_paths:
        raise RuntimeError(f"could not match any usable file in {data_dir} to positions.tsv")

    if max_frames is not None:
        chosen_paths = chosen_paths[: int(max_frames)]
        chosen_pos = chosen_pos[: int(max_frames)]
        chosen_indices = chosen_indices[: int(max_frames)]

    with h5py.File(chosen_paths[0], "r") as hf:
        arr0 = np.asarray(hf[detector_dataset_name][()], dtype=np.float32)
    ny, nx = arr0.shape

    if preload_all:
        counts = np.empty((len(chosen_paths), ny, nx), dtype=np.float32)
        counts[0] = arr0
        for i, fp in enumerate(tqdm(chosen_paths[1:], desc=f"Loading {dataset_name}", unit="frame"), start=1):
            with h5py.File(fp, "r") as hf:
                counts[i] = np.asarray(hf[detector_dataset_name][()], dtype=np.float32)
    else:
        raise NotImplementedError("preload_all_data=False is not implemented in this script version")

    return DatasetBundle(
        name=dataset_name,
        data_dir=data_dir,
        file_paths=chosen_paths,
        frame_indices=np.asarray(chosen_indices, dtype=np.int64),
        counts=counts,
        positions=chosen_pos,
        detector_dataset_name=detector_dataset_name,
    )


# -----------------------------------------------------------------------------
# Object / probe mapping
# -----------------------------------------------------------------------------
def build_object_axes(
    positions: list[PositionRecord],
    probe_x_m: np.ndarray,
    probe_z_m: np.ndarray,
    dx_m: float,
    dz_m: float,
    extra_margin_px: int,
    size_multiple: int,
    explicit_size_px: int | None,
) -> tuple[np.ndarray, np.ndarray, list[PositionMap]]:
    if len(probe_x_m) < 2 or len(probe_z_m) < 2:
        raise ValueError("probe axes must contain at least two samples")
    npx = probe_x_m.size
    npz = probe_z_m.size

    patch_x0 = float(probe_x_m[0])
    patch_x1 = float(probe_x_m[-1]) + dx_m
    patch_z0 = float(probe_z_m[0])
    patch_z1 = float(probe_z_m[-1]) + dz_m

    x_start_min = min(p.tx_m + patch_x0 for p in positions)
    x_end_max = max(p.tx_m + patch_x1 for p in positions)
    z_start_min = min(p.tz_m + patch_z0 for p in positions)
    z_end_max = max(p.tz_m + patch_z1 for p in positions)

    nx_req = int(math.ceil((x_end_max - x_start_min) / dx_m)) + 1 + 2 * extra_margin_px
    nz_req = int(math.ceil((z_end_max - z_start_min) / dz_m)) + 1 + 2 * extra_margin_px

    if explicit_size_px is not None:
        nx = max(nx_req, int(explicit_size_px))
        nz = max(nz_req, int(explicit_size_px))
    else:
        nx = nx_req
        nz = nz_req

    if size_multiple > 1:
        nx = int(math.ceil(nx / size_multiple) * size_multiple)
        nz = int(math.ceil(nz / size_multiple) * size_multiple)

    obj_x0 = x_start_min - extra_margin_px * dx_m
    obj_z0 = z_start_min - extra_margin_px * dz_m
    obj_x_m = obj_x0 + np.arange(nx) * dx_m
    obj_z_m = obj_z0 + np.arange(nz) * dz_m

    mappings: list[PositionMap] = []
    for p in positions:
        x0 = (p.tx_m + patch_x0 - obj_x0) / dx_m
        z0 = (p.tz_m + patch_z0 - obj_z0) / dz_m
        ix = int(math.floor(x0))
        iz = int(math.floor(z0))
        fx = float(x0 - ix)
        fz = float(z0 - iz)
        if ix < 0 or iz < 0 or ix + npx + 1 > nx or iz + npz + 1 > nz:
            raise ValueError(
                f"object grid too small for position tx={p.tx_m:.3e}, tz={p.tz_m:.3e} -> ix={ix}, iz={iz}, "
                f"probe={npx}x{npz}, object={nx}x{nz}"
            )
        w00 = (1.0 - fx) * (1.0 - fz)
        w01 = fx * (1.0 - fz)
        w10 = (1.0 - fx) * fz
        w11 = fx * fz
        mappings.append(PositionMap(ix=ix, iz=iz, fx=fx, fz=fz, w00=w00, w01=w01, w10=w10, w11=w11))
    return obj_x_m, obj_z_m, mappings


def extract_view_bilinear(obj: np.ndarray, m: PositionMap, patch_shape: tuple[int, int]) -> np.ndarray:
    npz, npx = patch_shape
    s00 = obj[m.iz:m.iz + npz, m.ix:m.ix + npx]
    s01 = obj[m.iz:m.iz + npz, m.ix + 1:m.ix + 1 + npx]
    s10 = obj[m.iz + 1:m.iz + 1 + npz, m.ix:m.ix + npx]
    s11 = obj[m.iz + 1:m.iz + 1 + npz, m.ix + 1:m.ix + 1 + npx]
    return m.w00 * s00 + m.w01 * s01 + m.w10 * s10 + m.w11 * s11


def scatter_add_bilinear(obj: np.ndarray, m: PositionMap, patch_delta: np.ndarray) -> None:
    npz, npx = patch_delta.shape
    obj[m.iz:m.iz + npz, m.ix:m.ix + npx] += m.w00 * patch_delta
    obj[m.iz:m.iz + npz, m.ix + 1:m.ix + 1 + npx] += m.w01 * patch_delta
    obj[m.iz + 1:m.iz + 1 + npz, m.ix:m.ix + npx] += m.w10 * patch_delta
    obj[m.iz + 1:m.iz + 1 + npz, m.ix + 1:m.ix + 1 + npx] += m.w11 * patch_delta


def build_illumination_map(object_shape: tuple[int, int], mappings: list[PositionMap], probe_intensity: np.ndarray) -> np.ndarray:
    illum = np.zeros(object_shape, dtype=np.float32)
    patch = probe_intensity.astype(np.float32, copy=False)
    for m in mappings:
        scatter_add_bilinear(illum, m, patch)
    return illum


# -----------------------------------------------------------------------------
# Initializers / constraints
# -----------------------------------------------------------------------------
def make_probe_support(probe: np.ndarray, threshold_rel: float, dilation_px: int, blur_sigma_px: float) -> np.ndarray:
    amp = np.abs(probe)
    thr = float(threshold_rel) * float(np.max(amp))
    mask = amp >= thr
    if dilation_px > 0:
        mask = ndi.binary_dilation(mask, iterations=int(dilation_px))
    support = mask.astype(np.float32)
    if blur_sigma_px > 0:
        support = ndi.gaussian_filter(support, sigma=float(blur_sigma_px))
        maxv = float(np.max(support))
        if maxv > 0:
            support /= maxv
    return support.astype(np.float32)


def initialize_probe(
    recon_cfg: dict[str, Any],
    probe_file: Path | None,
    open_beam_file: Path | None,
    probe_shape: tuple[int, int],
    oversample: int,
    dtype: np.dtype,
    fft_workers: int,
) -> np.ndarray:
    mode = str(recon_cfg.get("initial_probe", "from_probe_h5")).lower()

    if mode == "from_probe_h5":
        if probe_file is None or not probe_file.exists():
            raise FileNotFoundError("initial_probe=from_probe_h5 but probe_h5 is missing")
        probe, _, _, _ = load_probe_h5(probe_file)
        if probe.shape != probe_shape:
            raise ValueError(f"probe_h5 shape {probe.shape} != expected {probe_shape}")
    elif mode == "from_open_beam":
        if open_beam_file is None or not open_beam_file.exists():
            raise FileNotFoundError("initial_probe=from_open_beam but open_beam_h5 is missing")
        open_counts = load_open_beam_h5(open_beam_file)
        open_comp = expand_blocks(open_counts / float(oversample * oversample), oversample, oversample)
        amp = np.sqrt(np.maximum(open_comp, 0.0))
        probe = ifft2c(amp.astype(np.complex64), workers=fft_workers)
    elif mode == "flat":
        probe = np.ones(probe_shape, dtype=np.complex64)
    else:
        raise ValueError(f"unknown initial_probe mode: {mode}")

    blur_sigma = float(recon_cfg.get("probe_amp_blur_sigma_px", 0.0))
    if blur_sigma > 0:
        amp = ndi.gaussian_filter(np.abs(probe), sigma=blur_sigma)
        ph = np.angle(probe)
        probe = amp * np.exp(1j * ph)

    ph_std = float(recon_cfg.get("probe_phase_perturb_std_rad", 0.0))
    if ph_std > 0:
        rng = np.random.default_rng(int(recon_cfg.get("random_seed", 12345)) + 101)
        probe = probe * np.exp(1j * rng.normal(0.0, ph_std, size=probe.shape))

    return np.asarray(probe, dtype=dtype)


def initialize_object(recon_cfg: dict[str, Any], object_shape: tuple[int, int], dtype: np.dtype) -> np.ndarray:
    mode = str(recon_cfg.get("initial_object", "ones")).lower()
    rng = np.random.default_rng(int(recon_cfg.get("random_seed", 12345)))
    if mode == "ones":
        return np.ones(object_shape, dtype=dtype)
    if mode == "random_phase":
        return np.exp(1j * rng.uniform(-0.05, 0.05, size=object_shape)).astype(dtype)
    if mode == "ones_plus_random_phase":
        return (np.ones(object_shape, dtype=np.complex64) * np.exp(1j * rng.normal(0.0, 0.03, size=object_shape))).astype(dtype)
    if mode == "ones_plus_correlated_phase":
        phase = correlated_real_field(object_shape, sigma=0.03, corr_len_px=12.0, rng=rng)
        amp = 1.0 + correlated_real_field(object_shape, sigma=0.01, corr_len_px=12.0, rng=rng)
        return np.asarray(amp * np.exp(1j * phase), dtype=dtype)
    raise ValueError(f"unknown initial_object mode: {mode}")


def apply_object_constraints(obj: np.ndarray, cfg: dict[str, Any]) -> None:
    if bool(cfg.get("clip_object_amplitude", False)):
        amp = np.abs(obj)
        ph = np.angle(obj)
        amp = np.clip(amp, float(cfg.get("clip_min", 0.0)), float(cfg.get("clip_max", 1.2)))
        obj[...] = amp * np.exp(1j * ph)


def normalize_probe_norm(probe: np.ndarray, obj: np.ndarray, target_norm: float, eps: float = 1e-12) -> None:
    current = float(np.sqrt(np.sum(np.abs(probe) ** 2, dtype=np.float64)))
    if current <= eps:
        return
    scale = float(target_norm) / current
    probe *= scale
    obj /= scale


def linear_tilt_phase_matrix(x_m: np.ndarray, z_m: np.ndarray, wavelength: float, tilt_x_rad: float, tilt_z_rad: float) -> np.ndarray:
    if tilt_x_rad == 0.0 and tilt_z_rad == 0.0:
        return np.ones((z_m.size, x_m.size), dtype=np.complex64)
    k = 2.0 * math.pi / wavelength
    px = np.exp(1j * k * x_m * float(tilt_x_rad))
    pz = np.exp(1j * k * z_m * float(tilt_z_rad))
    return np.asarray(pz[:, None] * px[None, :], dtype=np.complex64)


# -----------------------------------------------------------------------------
# Correction helpers
# -----------------------------------------------------------------------------
def compute_centroid_xy(img: np.ndarray, threshold_rel: float = 0.0, window_rel: float = 1.0, sigma_px: float = 0.0) -> tuple[float, float]:
    arr = np.asarray(img, dtype=np.float64)
    if sigma_px > 0:
        arr = ndi.gaussian_filter(arr, sigma=sigma_px)
    nz, nx = arr.shape
    if 0.0 < window_rel < 1.0:
        wz = max(3, int(round(window_rel * nz)))
        wx = max(3, int(round(window_rel * nx)))
        z0 = nz // 2 - wz // 2
        x0 = nx // 2 - wx // 2
        arr = arr[z0:z0 + wz, x0:x0 + wx]
        offset_z = z0
        offset_x = x0
    else:
        offset_z = 0
        offset_x = 0
    maxv = float(np.max(arr))
    if maxv <= 0.0:
        return 0.0, 0.0
    if threshold_rel > 0:
        arr = np.where(arr >= threshold_rel * maxv, arr, 0.0)
    total = float(np.sum(arr))
    if total <= 0.0:
        return 0.0, 0.0
    zz, xx = np.indices(arr.shape, dtype=np.float64)
    cx = float(np.sum(arr * xx) / total) + offset_x
    cz = float(np.sum(arr * zz) / total) + offset_z
    return cx, cz


def estimate_detector_shift_from_lowfreq(
    measured_counts: np.ndarray,
    predicted_counts: np.ndarray,
    sigma_px: float,
    window_rel: float,
    threshold_rel: float,
) -> tuple[float, float]:
    cx_m, cz_m = compute_centroid_xy(measured_counts, threshold_rel=threshold_rel, window_rel=window_rel, sigma_px=sigma_px)
    cx_p, cz_p = compute_centroid_xy(predicted_counts, threshold_rel=threshold_rel, window_rel=window_rel, sigma_px=sigma_px)
    return cx_m - cx_p, cz_m - cz_p


def predict_open_counts_raw(probe_est: np.ndarray, oversample: int, fft_workers: int) -> np.ndarray:
    psi = fft2c(probe_est, workers=fft_workers)
    inten = np.abs(psi) ** 2
    return bin_sum(inten, oversample, oversample) if oversample > 1 else inten


def compute_global_detector_scale(open_beam: np.ndarray | None, probe_est: np.ndarray, oversample: int, fft_workers: int, eps: float) -> float:
    if open_beam is None:
        return 1.0
    pred_open = predict_open_counts_raw(probe_est, oversample, fft_workers)
    denom = float(np.sum(pred_open, dtype=np.float64))
    if denom <= eps:
        return 1.0
    return float(np.sum(open_beam, dtype=np.float64)) / denom


def make_initial_corrections(
    cfg: dict[str, Any],
    bundle: DatasetBundle,
    open_beam: np.ndarray | None,
    instability_init: dict[int, dict[str, float | str]],
    geometry: Geometry,
) -> list[FrameCorrection]:
    ccfg = cfg.get("correction", {})
    if not bool(ccfg.get("enabled", True)):
        return [FrameCorrection(file_idx=p.file_idx) for p in bundle.positions]

    pos_sign = float(ccfg.get("beam_shift_to_sample_correction_sign", -1.0))
    tilt_sign = float(ccfg.get("tilt_sign_from_summary", 1.0))
    pos_clip_m = float(ccfg.get("position_init_clip_nm", 350.0)) * 1e-9
    tilt_clip_rad = float(ccfg.get("tilt_init_clip_urad", 1.2)) * 1e-6
    flu_min, flu_max = [float(v) for v in ccfg.get("fluence_init_clip_rel", [0.75, 1.25])]

    out: list[FrameCorrection] = []
    for idx, pos in enumerate(bundle.positions):
        rec = FrameCorrection(file_idx=pos.file_idx)
        init = instability_init.get(pos.file_idx)
        if init is not None:
            rec.pos_dx_m = pos_sign * float(init.get("mean_shift_x_nm", 0.0)) * 1e-9
            rec.pos_dz_m = pos_sign * float(init.get("mean_shift_z_nm", 0.0)) * 1e-9
            rec.tilt_x_rad = tilt_sign * float(init.get("mean_tilt_x_urad", 0.0)) * 1e-6
            rec.tilt_z_rad = tilt_sign * float(init.get("mean_tilt_z_urad", 0.0)) * 1e-6
            rec.fluence_rel = float(init.get("mean_intensity_scale", 1.0))
            src = str(init.get("source", "instability"))
            rec.init_pos_source = src
            rec.init_tilt_source = src
            rec.init_fluence_source = src

        if open_beam is not None and bool(ccfg.get("fallback_tilt_init_from_open_beam_centroid", True)):
            sigma_px = float(ccfg.get("open_beam_centroid_sigma_px", 2.0))
            thr = float(ccfg.get("open_beam_centroid_threshold_rel", 0.02))
            window_rel = float(ccfg.get("open_beam_centroid_window_rel", 0.35))
            damping = float(ccfg.get("open_beam_centroid_damping", 0.30))
            dx_px, dz_px = estimate_detector_shift_from_lowfreq(bundle.counts[idx], open_beam, sigma_px=sigma_px, window_rel=window_rel, threshold_rel=thr)
            rec.tilt_x_rad += damping * dx_px * geometry.detector_pixel_um * 1e-6 / geometry.sample_to_detector_m
            rec.tilt_z_rad += damping * dz_px * geometry.detector_pixel_um * 1e-6 / geometry.sample_to_detector_m
            if rec.init_tilt_source == "zero":
                rec.init_tilt_source = "open_beam_centroid"
            elif rec.init_tilt_source != "open_beam_centroid":
                rec.init_tilt_source += "+open_beam_centroid"

        rec.pos_dx_m = float(np.clip(rec.pos_dx_m, -pos_clip_m, pos_clip_m))
        rec.pos_dz_m = float(np.clip(rec.pos_dz_m, -pos_clip_m, pos_clip_m))
        rec.tilt_x_rad = float(np.clip(rec.tilt_x_rad, -tilt_clip_rad, tilt_clip_rad))
        rec.tilt_z_rad = float(np.clip(rec.tilt_z_rad, -tilt_clip_rad, tilt_clip_rad))
        rec.fluence_rel = float(np.clip(rec.fluence_rel, flu_min, flu_max))
        out.append(rec)
    return out


def corrected_positions(bundle: DatasetBundle, corrections: list[FrameCorrection], apply_position: bool) -> list[PositionRecord]:
    out: list[PositionRecord] = []
    for p, c in zip(bundle.positions, corrections):
        out.append(
            PositionRecord(
                file_idx=p.file_idx,
                row_idx=p.row_idx,
                col_idx=p.col_idx,
                tx_m=p.tx_m + (c.pos_dx_m if apply_position else 0.0),
                tz_m=p.tz_m + (c.pos_dz_m if apply_position else 0.0),
            )
        )
    return out


def save_corrections_tsv(path: Path, positions: list[PositionRecord], corrections: list[FrameCorrection]) -> None:
    lines = [
        "file_idx\trow_idx\tcol_idx\ttx_nom_um\ttz_nom_um\tpos_corr_x_nm\tpos_corr_z_nm\ttilt_x_urad\ttilt_z_urad\tfluence_rel\tinit_pos_source\tinit_tilt_source\tinit_fluence_source\ttx_eff_um\ttz_eff_um"
    ]
    for p, c in zip(positions, corrections):
        tx_eff = p.tx_m + c.pos_dx_m
        tz_eff = p.tz_m + c.pos_dz_m
        lines.append(
            f"{p.file_idx}\t{p.row_idx if p.row_idx is not None else -1}\t{p.col_idx if p.col_idx is not None else -1}\t"
            f"{p.tx_m * 1e6:.6f}\t{p.tz_m * 1e6:.6f}\t{c.pos_dx_m * 1e9:.6f}\t{c.pos_dz_m * 1e9:.6f}\t"
            f"{c.tilt_x_rad * 1e6:.6f}\t{c.tilt_z_rad * 1e6:.6f}\t{c.fluence_rel:.8f}\t"
            f"{c.init_pos_source}\t{c.init_tilt_source}\t{c.init_fluence_source}\t"
            f"{tx_eff * 1e6:.6f}\t{tz_eff * 1e6:.6f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_correction_maps(path: Path, positions: list[PositionRecord], corrections: list[FrameCorrection], field: str, title: str, unit_scale: float, unit: str, cmap: str = "coolwarm") -> None:
    rows = [p.row_idx for p in positions if p.row_idx is not None]
    cols = [p.col_idx for p in positions if p.col_idx is not None]
    if len(rows) != len(positions) or len(cols) != len(positions):
        return
    nz = max(rows) + 1
    nx = max(cols) + 1
    img = np.full((nz, nx), np.nan, dtype=np.float64)
    for p, c in zip(positions, corrections):
        val = getattr(c, field) * unit_scale
        img[int(p.row_idx), int(p.col_idx)] = val
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    im = ax.imshow(img, origin="lower", cmap=cmap, aspect="equal")
    ax.set_title(f"{title} [{unit}]")
    ax.set_xlabel("scan col")
    ax.set_ylabel("scan row")
    fig.colorbar(im, ax=ax)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def smooth_correction_fields(positions: list[PositionRecord], corrections: list[FrameCorrection], sigma_positions: float, fields: list[str]) -> None:
    rows = [p.row_idx for p in positions if p.row_idx is not None]
    cols = [p.col_idx for p in positions if p.col_idx is not None]
    if len(rows) != len(positions) or len(cols) != len(positions):
        return
    nz = max(rows) + 1
    nx = max(cols) + 1
    for field in fields:
        img = np.zeros((nz, nx), dtype=np.float64)
        w = np.zeros((nz, nx), dtype=np.float64)
        for p, c in zip(positions, corrections):
            r = int(p.row_idx)
            cidx = int(p.col_idx)
            img[r, cidx] = float(getattr(c, field))
            w[r, cidx] = 1.0
        img_s = ndi.gaussian_filter(img * w, sigma=sigma_positions, mode="nearest")
        w_s = ndi.gaussian_filter(w, sigma=sigma_positions, mode="nearest")
        out = np.divide(img_s, np.maximum(w_s, 1e-12), out=np.zeros_like(img_s), where=w_s > 0)
        for p, corr in zip(positions, corrections):
            setattr(corr, field, float(out[int(p.row_idx), int(p.col_idx)]))


# -----------------------------------------------------------------------------
# Guardrails / regularization
# -----------------------------------------------------------------------------
def radial_frequency_map(shape: tuple[int, int], dz_m: float, dx_m: float) -> np.ndarray:
    nz, nx = shape
    fz = np.fft.fftshift(np.fft.fftfreq(nz, d=dz_m))
    fx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx_m))
    FX, FZ = np.meshgrid(fx, fz, indexing="xy")
    return np.sqrt(FX * FX + FZ * FZ)


def butterworth_lowpass_mask(shape: tuple[int, int], dz_m: float, dx_m: float, cutoff_lp_per_m: float, order: int) -> np.ndarray:
    rr = radial_frequency_map(shape, dz_m, dx_m)
    cutoff = max(float(cutoff_lp_per_m), 1e-30)
    return 1.0 / np.sqrt(1.0 + (rr / cutoff) ** (2 * int(order)))


def apply_resolution_guardrail(
    field: np.ndarray,
    dx_m: float,
    dz_m: float,
    half_period_nm: float,
    order: int,
    mix: float,
    background: complex = 0.0 + 0.0j,
    workers: int = -1,
) -> np.ndarray:
    if half_period_nm <= 0:
        return field
    cutoff_lp_per_m = 1.0 / (2.0 * half_period_nm * 1e-9)
    mask = butterworth_lowpass_mask(field.shape, dz_m, dx_m, cutoff_lp_per_m, order=order)
    delta = field - background
    filt = ifft2c(fft2c(delta, workers=workers) * mask, workers=workers)
    return np.asarray(background + (1.0 - mix) * delta + mix * filt, dtype=field.dtype)


def maybe_apply_regularization(
    cfg: dict[str, Any],
    iter_idx: int,
    object_est: np.ndarray,
    probe_est: np.ndarray,
    object_dx_m: float,
    object_dz_m: float,
    probe_dx_m: float,
    probe_dz_m: float,
    probe_support: np.ndarray | None,
    workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    rcfg = cfg.get("regularization", {})

    ocfg = rcfg.get("object_resolution_guardrail", {})
    if bool(ocfg.get("enabled", False)):
        start_it = int(ocfg.get("start_iter", 1))
        stop_it = int(ocfg.get("stop_iter", start_it))
        target = linear_schedule(
            iter_idx,
            start_it,
            stop_it,
            float(ocfg.get("start_half_period_nm", 1500.0)),
            float(ocfg.get("end_half_period_nm", 900.0)),
        )
        bg = complex(float(ocfg.get("background_real", 1.0)), float(ocfg.get("background_imag", 0.0)))
        object_est = apply_resolution_guardrail(
            object_est,
            dx_m=object_dx_m,
            dz_m=object_dz_m,
            half_period_nm=target,
            order=int(ocfg.get("order", 6)),
            mix=float(ocfg.get("mix", 1.0)),
            background=bg,
            workers=workers,
        )

    pcfg = rcfg.get("probe_resolution_guardrail", {})
    if bool(pcfg.get("enabled", False)):
        start_it = int(pcfg.get("start_iter", 1))
        stop_it = int(pcfg.get("stop_iter", start_it))
        target = linear_schedule(
            iter_idx,
            start_it,
            stop_it,
            float(pcfg.get("start_half_period_nm", 1200.0)),
            float(pcfg.get("end_half_period_nm", 850.0)),
        )
        probe_est = apply_resolution_guardrail(
            probe_est,
            dx_m=probe_dx_m,
            dz_m=probe_dz_m,
            half_period_nm=target,
            order=int(pcfg.get("order", 6)),
            mix=float(pcfg.get("mix", 0.25)),
            background=0.0 + 0.0j,
            workers=workers,
        )
        if probe_support is not None:
            probe_est *= probe_support

    return object_est, probe_est


# -----------------------------------------------------------------------------
# Reconstruction core helpers
# -----------------------------------------------------------------------------
def choose_update_method(name: str) -> str:
    key = str(name).strip().lower()
    if key in {"rpie", "r-pie"}:
        return "rpie"
    if key in {"epie", "e-pie"}:
        return "epie"
    raise ValueError(f"unsupported reconstruction.method: {name}")


def rpie_denominator(local_power: np.ndarray, max_power: float, alpha: float, eps: float) -> np.ndarray:
    return (1.0 - alpha) * local_power + alpha * max_power + eps


def epie_denominator(max_power: float, shape: tuple[int, int], eps: float) -> np.ndarray:
    return np.full(shape, max_power + eps, dtype=np.float32)


def frame_modulus_projection(
    psi_det: np.ndarray,
    measured_counts: np.ndarray,
    oversample: int,
    global_detector_scale: float,
    fluence_rel: float,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    pred_intensity = np.abs(psi_det) ** 2
    pred_binned_raw = bin_sum(pred_intensity, oversample, oversample) if oversample > 1 else pred_intensity
    pred_counts_base = float(global_detector_scale) * pred_binned_raw
    pred_counts = max(float(fluence_rel), eps) * pred_counts_base
    scale_phys = np.sqrt((measured_counts + eps) / (pred_counts + eps))
    scale_comp = expand_blocks(scale_phys, oversample, oversample) if oversample > 1 else scale_phys
    psi_corr = psi_det * scale_comp
    rel_err = float(
        np.sqrt(np.mean((pred_counts - measured_counts) ** 2, dtype=np.float64))
        / (np.mean(measured_counts, dtype=np.float64) + eps)
    )
    return psi_corr, pred_binned_raw.astype(np.float32), pred_counts.astype(np.float32), rel_err


def update_fluence_rel(
    current_rel: float,
    measured_counts: np.ndarray,
    pred_counts_base: np.ndarray,
    damping: float,
    clip_step_fraction: float,
    clip_total_rel: tuple[float, float],
    eps: float,
) -> float:
    denom = float(np.sum(pred_counts_base * pred_counts_base, dtype=np.float64))
    if denom <= eps:
        return current_rel
    rel_opt = float(np.sum(measured_counts * pred_counts_base, dtype=np.float64) / denom)
    rel_opt = max(rel_opt, eps)
    ratio = rel_opt / max(current_rel, eps)
    step_low = max(1.0 - float(clip_step_fraction), eps)
    step_high = 1.0 + float(clip_step_fraction)
    ratio = float(np.clip(ratio, step_low, step_high))
    updated = float(current_rel) * math.exp(float(damping) * math.log(ratio))
    return float(np.clip(updated, float(clip_total_rel[0]), float(clip_total_rel[1])))


def compute_crop_slices(illum: np.ndarray, threshold_rel: float) -> tuple[slice, slice]:
    thr = float(threshold_rel) * float(np.max(illum))
    mask = illum >= thr
    if not np.any(mask):
        return slice(0, illum.shape[0]), slice(0, illum.shape[1])
    zz, xx = np.nonzero(mask)
    return slice(int(zz.min()), int(zz.max()) + 1), slice(int(xx.min()), int(xx.max()) + 1)


def build_stxm_preview(bundle: DatasetBundle, open_beam: np.ndarray | None) -> tuple[np.ndarray | None, str | None]:
    if not bundle.positions:
        return None, None
    rows = [p.row_idx for p in bundle.positions if p.row_idx is not None]
    cols = [p.col_idx for p in bundle.positions if p.col_idx is not None]
    if len(rows) != len(bundle.positions) or len(cols) != len(bundle.positions):
        return None, None
    nz = max(rows) + 1
    nx = max(cols) + 1
    img = np.full((nz, nx), np.nan, dtype=np.float32)
    frame_sums = bundle.counts.sum(axis=(1, 2), dtype=np.float64)
    if open_beam is not None:
        open_sum = float(np.sum(open_beam, dtype=np.float64))
        scale = open_sum if open_sum > 0 else 1.0
        values = (frame_sums / scale).astype(np.float32)
        title = "STXM-like transmission preview (frame_sum / open_sum)"
    else:
        values = frame_sums.astype(np.float32)
        title = "Frame-sum preview"
    for val, p in zip(values, bundle.positions):
        img[int(p.row_idx), int(p.col_idx)] = val
    return img, title


def render_iteration_diagnostics(
    out_dir: Path,
    iter_idx: int,
    object_est: np.ndarray,
    probe_est: np.ndarray,
    illum_map: np.ndarray,
    object_x_m: np.ndarray,
    object_z_m: np.ndarray,
    probe_x_m: np.ndarray,
    probe_z_m: np.ndarray,
    crop_slices: tuple[slice, slice],
    errors: Iterable[float],
) -> None:
    cz, cx = crop_slices
    x_um = object_x_m[cx] * 1e6
    z_um = object_z_m[cz] * 1e6
    save_complex_png(out_dir / f"object_iter_{iter_idx:04d}.png", object_est[cz, cx], x_um, z_um, f"Object iter {iter_idx}")
    save_complex_png(out_dir / f"probe_iter_{iter_idx:04d}.png", probe_est, probe_x_m * 1e6, probe_z_m * 1e6, f"Probe iter {iter_idx}")
    save_plot_image(
        out_dir / f"illumination_iter_{iter_idx:04d}.png",
        illum_map[cz, cx],
        f"Illumination map iter {iter_idx}",
        extent=[float(x_um[0]), float(x_um[-1]), float(z_um[0]), float(z_um[-1])],
        cmap="magma",
    )
    err_list = list(errors)
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.plot(np.arange(1, len(err_list) + 1), err_list, "-o", ms=3)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Relative detector error")
    ax.set_title("Reconstruction error")
    ax.grid(True, alpha=0.3)
    fig.savefig(out_dir / f"error_curve_iter_{iter_idx:04d}.png", dpi=150)
    plt.close(fig)




def _matlab_safe_field_name(name: str, max_len: int = 63) -> str:
    key = re.sub(r"[^0-9A-Za-z_]", "_", str(name))
    if not key:
        key = "field"
    if key[0].isdigit():
        key = "f_" + key
    if len(key) <= max_len:
        return key
    import hashlib
    suffix = hashlib.md5(key.encode("utf-8")).hexdigest()[:8]
    keep = max_len - 9
    return key[:keep] + "_" + suffix


def _matlab_sanitize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {_matlab_safe_field_name(k): _matlab_sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if all(isinstance(v, (str, int, float, bool, np.number)) for v in value):
            try:
                return np.asarray(value)
            except Exception:
                return json.dumps(list(value))
        return json.dumps(value)
    if isinstance(value, (str, int, float, bool, np.number, np.ndarray)) or value is None:
        return value
    return json.dumps(value)


def _savemat_robust(path: Path, mdict: dict[str, Any]) -> None:
    clean = {_matlab_safe_field_name(k): _matlab_sanitize_value(v) for k, v in mdict.items()}
    savemat(path, clean, do_compression=True, long_field_names=True)


def save_reconstruction_h5(
    path: Path,
    object_est: np.ndarray,
    probe_est: np.ndarray,
    illum_map: np.ndarray,
    object_x_m: np.ndarray,
    object_z_m: np.ndarray,
    probe_x_m: np.ndarray,
    probe_z_m: np.ndarray,
    errors: np.ndarray,
    crop_slices: tuple[slice, slice],
    metadata: dict[str, Any],
    positions: list[PositionRecord],
    frame_indices: np.ndarray,
    corrections: list[FrameCorrection],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cz, cx = crop_slices
    with h5py.File(path, "w") as hf:
        hf.create_dataset("object_real", data=np.real(object_est), compression="gzip")
        hf.create_dataset("object_imag", data=np.imag(object_est), compression="gzip")
        hf.create_dataset("probe_real", data=np.real(probe_est), compression="gzip")
        hf.create_dataset("probe_imag", data=np.imag(probe_est), compression="gzip")
        hf.create_dataset("illumination_map", data=illum_map, compression="gzip")
        hf.create_dataset("object_x_m", data=object_x_m)
        hf.create_dataset("object_z_m", data=object_z_m)
        hf.create_dataset("probe_x_m", data=probe_x_m)
        hf.create_dataset("probe_z_m", data=probe_z_m)
        hf.create_dataset("error_curve", data=errors)
        hf.create_dataset("object_crop_real", data=np.real(object_est[cz, cx]), compression="gzip")
        hf.create_dataset("object_crop_imag", data=np.imag(object_est[cz, cx]), compression="gzip")
        hf.create_dataset("object_crop_x_m", data=object_x_m[cx])
        hf.create_dataset("object_crop_z_m", data=object_z_m[cz])
        hf.create_dataset("frame_indices", data=frame_indices)
        hf.create_dataset("position_tx_nom_m", data=np.asarray([p.tx_m for p in positions], dtype=np.float64))
        hf.create_dataset("position_tz_nom_m", data=np.asarray([p.tz_m for p in positions], dtype=np.float64))
        hf.create_dataset("position_corr_x_m", data=np.asarray([c.pos_dx_m for c in corrections], dtype=np.float64))
        hf.create_dataset("position_corr_z_m", data=np.asarray([c.pos_dz_m for c in corrections], dtype=np.float64))
        hf.create_dataset("tilt_corr_x_rad", data=np.asarray([c.tilt_x_rad for c in corrections], dtype=np.float64))
        hf.create_dataset("tilt_corr_z_rad", data=np.asarray([c.tilt_z_rad for c in corrections], dtype=np.float64))
        hf.create_dataset("fluence_rel", data=np.asarray([c.fluence_rel for c in corrections], dtype=np.float64))
        for k, v in metadata.items():
            try:
                hf.attrs[k] = v
            except TypeError:
                hf.attrs[k] = json.dumps(v)


def save_reconstruction_mat(
    path: Path,
    object_est: np.ndarray,
    probe_est: np.ndarray,
    illum_map: np.ndarray,
    object_x_m: np.ndarray,
    object_z_m: np.ndarray,
    probe_x_m: np.ndarray,
    probe_z_m: np.ndarray,
    errors: np.ndarray,
    crop_slices: tuple[slice, slice],
    metadata: dict[str, Any],
    positions: list[PositionRecord],
    frame_indices: np.ndarray,
    corrections: list[FrameCorrection],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cz, cx = crop_slices
    mdict = {
        "object": np.asarray(object_est),
        "probe": np.asarray(probe_est),
        "illumination_map": np.asarray(illum_map),
        "object_x_m": np.asarray(object_x_m),
        "object_z_m": np.asarray(object_z_m),
        "probe_x_m": np.asarray(probe_x_m),
        "probe_z_m": np.asarray(probe_z_m),
        "error_curve": np.asarray(errors),
        "object_crop": np.asarray(object_est[cz, cx]),
        "object_crop_x_m": np.asarray(object_x_m[cx]),
        "object_crop_z_m": np.asarray(object_z_m[cz]),
        "crop_z_start": cz.start,
        "crop_z_stop": cz.stop,
        "crop_x_start": cx.start,
        "crop_x_stop": cx.stop,
        "frame_indices": np.asarray(frame_indices),
        "position_tx_nom_m": np.asarray([p.tx_m for p in positions], dtype=np.float64),
        "position_tz_nom_m": np.asarray([p.tz_m for p in positions], dtype=np.float64),
        "position_corr_x_m": np.asarray([c.pos_dx_m for c in corrections], dtype=np.float64),
        "position_corr_z_m": np.asarray([c.pos_dz_m for c in corrections], dtype=np.float64),
        "tilt_corr_x_rad": np.asarray([c.tilt_x_rad for c in corrections], dtype=np.float64),
        "tilt_corr_z_rad": np.asarray([c.tilt_z_rad for c in corrections], dtype=np.float64),
        "fluence_rel": np.asarray([c.fluence_rel for c in corrections], dtype=np.float64),
    }
    meta_clean = {}
    for k, v in metadata.items():
        if isinstance(v, (str, int, float, bool, np.number)):
            meta_clean[k] = v
        else:
            meta_clean[k] = json.dumps(v)
    mdict["metadata"] = meta_clean
    _savemat_robust(path, mdict)


def maybe_filter_low_sum_frames(
    cfg: dict[str, Any],
    bundle: DatasetBundle,
    open_beam: np.ndarray | None,
) -> tuple[DatasetBundle, list[int]]:
    thr_frac = cfg.get("filtering", {}).get("exclude_if_frame_sum_fraction_of_open_below")
    if thr_frac in {None, "", "null"} or open_beam is None:
        return bundle, []
    thr_frac = float(thr_frac)
    open_sum = float(np.sum(open_beam, dtype=np.float64))
    if open_sum <= 0:
        return bundle, []
    keep_mask = []
    removed: list[int] = []
    for idx, counts in zip(bundle.frame_indices, bundle.counts):
        val = float(np.sum(counts, dtype=np.float64)) / open_sum
        keep = val >= thr_frac
        keep_mask.append(keep)
        if not keep:
            removed.append(int(idx))
    keep_mask_arr = np.asarray(keep_mask, dtype=bool)
    if np.all(keep_mask_arr):
        return bundle, []
    if not np.any(keep_mask_arr):
        raise RuntimeError(f"all frames in {bundle.name} were filtered out by low frame-sum threshold")
    filtered = DatasetBundle(
        name=bundle.name,
        data_dir=bundle.data_dir,
        file_paths=[p for p, k in zip(bundle.file_paths, keep_mask_arr) if k],
        frame_indices=bundle.frame_indices[keep_mask_arr],
        counts=bundle.counts[keep_mask_arr],
        positions=[p for p, k in zip(bundle.positions, keep_mask_arr) if k],
        detector_dataset_name=bundle.detector_dataset_name,
    )
    return filtered, removed


# -----------------------------------------------------------------------------
# Common canvas helpers
# -----------------------------------------------------------------------------
def pad_crop_slices(crop: tuple[slice, slice], shape: tuple[int, int], pad_px: int) -> tuple[slice, slice]:
    cz, cx = crop
    z0 = max(0, int(cz.start) - int(pad_px))
    z1 = min(shape[0], int(cz.stop) + int(pad_px))
    x0 = max(0, int(cx.start) - int(pad_px))
    x1 = min(shape[1], int(cx.stop) + int(pad_px))
    return slice(z0, z1), slice(x0, x1)


def build_mappings_on_existing_axes(
    positions: list[PositionRecord],
    probe_x_m: np.ndarray,
    probe_z_m: np.ndarray,
    object_x_m: np.ndarray,
    object_z_m: np.ndarray,
) -> list[PositionMap]:
    dx_m = float(np.mean(np.diff(object_x_m)))
    dz_m = float(np.mean(np.diff(object_z_m)))
    nx = int(object_x_m.size)
    nz = int(object_z_m.size)
    npx = int(probe_x_m.size)
    npz = int(probe_z_m.size)
    patch_x0 = float(probe_x_m[0])
    patch_z0 = float(probe_z_m[0])
    obj_x0 = float(object_x_m[0])
    obj_z0 = float(object_z_m[0])
    mappings: list[PositionMap] = []
    for p in positions:
        x0 = (p.tx_m + patch_x0 - obj_x0) / dx_m
        z0 = (p.tz_m + patch_z0 - obj_z0) / dz_m
        ix = int(math.floor(x0))
        iz = int(math.floor(z0))
        fx = float(x0 - ix)
        fz = float(z0 - iz)
        if ix < 0 or iz < 0 or ix + npx + 1 > nx or iz + npz + 1 > nz:
            raise ValueError(
                f"fixed common canvas too small for position tx={p.tx_m:.3e}, tz={p.tz_m:.3e} -> "
                f"ix={ix}, iz={iz}, probe={npx}x{npz}, object={nx}x{nz}"
            )
        w00 = (1.0 - fx) * (1.0 - fz)
        w01 = fx * (1.0 - fz)
        w10 = (1.0 - fx) * fz
        w11 = fx * fz
        mappings.append(PositionMap(ix=ix, iz=iz, fx=fx, fz=fz, w00=w00, w01=w01, w10=w10, w11=w11))
    return mappings


def build_common_canvas_info(
    cfg: dict[str, Any],
    positions_ref: list[PositionRecord],
    probe_x_m: np.ndarray,
    probe_z_m: np.ndarray,
    probe_intensity: np.ndarray,
) -> dict[str, Any]:
    ccfg = cfg.get("common_canvas", {}) or {}
    recon_cfg = cfg.get("reconstruction", {}) or {}
    if not bool(ccfg.get("enabled", True)):
        return {}
    extra_margin = int(recon_cfg.get("object_extra_margin_px", 96)) + int(ccfg.get("extra_margin_px", 24))
    object_x_m, object_z_m, mappings = build_object_axes(
        positions_ref,
        probe_x_m,
        probe_z_m,
        float(np.mean(np.diff(probe_x_m))),
        float(np.mean(np.diff(probe_z_m))),
        extra_margin_px=extra_margin,
        size_multiple=int(recon_cfg.get("object_size_multiple", 32)),
        explicit_size_px=(None if recon_cfg.get("object_size_px") in {None, "", "null"} else int(recon_cfg["object_size_px"])),
    )
    illum = build_illumination_map((object_z_m.size, object_x_m.size), mappings, np.asarray(probe_intensity, dtype=np.float32))
    crop = compute_crop_slices(illum, float(cfg.get("analysis", {}).get("crop_illumination_threshold_rel", 0.02)))
    crop = pad_crop_slices(crop, illum.shape, int(ccfg.get("crop_pad_px", 12)))
    return {
        "object_x_m": np.asarray(object_x_m, dtype=np.float64),
        "object_z_m": np.asarray(object_z_m, dtype=np.float64),
        "crop_slices": crop,
        "illumination_nominal": illum,
        "n_positions_ref": len(positions_ref),
        "source": "filtered_nominal_positions",
    }


# -----------------------------------------------------------------------------
# Reconstruction
# -----------------------------------------------------------------------------
def reconstruct_dataset(
    cfg: dict[str, Any],
    geometry: Geometry,
    bundle: DatasetBundle,
    probe_file: Path | None,
    open_beam_file: Path | None,
    instability_init: dict[int, dict[str, float | str]],
    output_root: Path,
    common_canvas_info: dict[str, Any] | None = None,
) -> Path:
    recon_cfg = cfg["reconstruction"]
    analysis_cfg = cfg["analysis"]
    corr_cfg = cfg["correction"]
    dtype = as_complex_dtype(recon_cfg.get("dtype", "complex64"))
    fft_workers = int(recon_cfg.get("fft_workers", -1))
    eps = 1e-8 if dtype == np.complex64 else 1e-12

    det_nx = geometry.detector_pixels_x
    det_nz = geometry.detector_pixels_z
    oversample = geometry.detector_oversample
    comp_nx = det_nx * oversample
    comp_nz = det_nz * oversample
    lam = wavelength_m(geometry.energy_eV)

    probe_attrs: dict[str, Any] = {}
    if probe_file is not None and probe_file.exists():
        probe_file_data, probe_x_m, probe_z_m, probe_attrs = load_probe_h5(probe_file)
        if probe_file_data.shape != (comp_nz, comp_nx):
            raise ValueError(
                f"probe file shape {probe_file_data.shape} does not match detector oversampled grid {(comp_nz, comp_nx)}"
            )
    else:
        dx = geometry.sample_pixel_m
        dz = geometry.sample_pixel_m
        probe_x_m = (np.arange(comp_nx) - comp_nx // 2) * dx
        probe_z_m = (np.arange(comp_nz) - comp_nz // 2) * dz
        probe_file_data = None

    dx_m = float(np.mean(np.diff(probe_x_m)))
    dz_m = float(np.mean(np.diff(probe_z_m)))

    out_dir = output_root / bundle.name
    diag_dir = out_dir / "diagnostics"
    ensure_dir(out_dir, overwrite=bool(cfg["output"].get("overwrite", False)))
    diag_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(out_dir / "used_reconstruction_config.yaml", cfg)

    open_beam = None
    if open_beam_file is not None and open_beam_file.exists():
        open_beam = load_open_beam_h5(open_beam_file)
        if open_beam.shape != (det_nz, det_nx):
            raise ValueError(f"open_beam shape {open_beam.shape} != expected {(det_nz, det_nx)}")

    bundle, low_sum_removed = maybe_filter_low_sum_frames(cfg, bundle, open_beam)

    dataset_seed = derive_dataset_random_seed(cfg, bundle.name)
    corrections = make_initial_corrections(cfg, bundle, open_beam, instability_init, geometry)
    half_indep_corr_rng = np.random.default_rng(int(dataset_seed) + 11)
    half_independence_corr_meta = apply_half_dataset_independence(
        cfg,
        bundle.name,
        bundle.positions,
        None,
        None,
        corrections,
        None,
        half_indep_corr_rng,
    )
    if bool(cfg.get("half_dataset_independence", {}).get("save_diagnostics", True)) and half_independence_corr_meta.get("applied", False):
        save_json(diag_dir / "half_dataset_independence_corrections_summary.json", half_independence_corr_meta)
    if bool(corr_cfg.get("save_initial_corrections_tsv", True)):
        save_corrections_tsv(out_dir / "frame_corrections_initial.tsv", bundle.positions, corrections)
        plot_correction_maps(diag_dir / "init_pos_corr_x_nm.png", bundle.positions, corrections, "pos_dx_m", "Initial position correction X", 1e9, "nm")
        plot_correction_maps(diag_dir / "init_pos_corr_z_nm.png", bundle.positions, corrections, "pos_dz_m", "Initial position correction Z", 1e9, "nm")
        plot_correction_maps(diag_dir / "init_tilt_corr_x_urad.png", bundle.positions, corrections, "tilt_x_rad", "Initial tilt correction X", 1e6, "urad")
        plot_correction_maps(diag_dir / "init_tilt_corr_z_urad.png", bundle.positions, corrections, "tilt_z_rad", "Initial tilt correction Z", 1e6, "urad")
        plot_correction_maps(diag_dir / "init_fluence_rel.png", bundle.positions, corrections, "fluence_rel", "Initial relative fluence", 1.0, "a.u.", cmap="viridis")

    eff_positions = corrected_positions(bundle, corrections, apply_position=bool(corr_cfg.get("apply_position_correction", True)))
    lines_used = ["file_idx\trow_idx\tcol_idx\ttx_nom_m\ttz_nom_m\ttx_eff_m\ttz_eff_m"]
    for p_nom, p_eff in zip(bundle.positions, eff_positions):
        lines_used.append(
            f"{p_nom.file_idx}\t{p_nom.row_idx if p_nom.row_idx is not None else -1}\t{p_nom.col_idx if p_nom.col_idx is not None else -1}\t"
            f"{p_nom.tx_m:.12e}\t{p_nom.tz_m:.12e}\t{p_eff.tx_m:.12e}\t{p_eff.tz_m:.12e}"
        )
    (out_dir / "positions_used.tsv").write_text("\n".join(lines_used) + "\n", encoding="utf-8")

    if common_canvas_info:
        object_x_m = np.asarray(common_canvas_info["object_x_m"], dtype=np.float64)
        object_z_m = np.asarray(common_canvas_info["object_z_m"], dtype=np.float64)
        mappings = build_mappings_on_existing_axes(eff_positions, probe_x_m, probe_z_m, object_x_m, object_z_m)
    else:
        object_x_m, object_z_m, mappings = build_object_axes(
            eff_positions,
            probe_x_m,
            probe_z_m,
            dx_m,
            dz_m,
            extra_margin_px=int(recon_cfg.get("object_extra_margin_px", 96)),
            size_multiple=int(recon_cfg.get("object_size_multiple", 32)),
            explicit_size_px=(None if recon_cfg.get("object_size_px") in {None, "", "null"} else int(recon_cfg["object_size_px"])),
        )

    recon_cfg_seeded = dict(recon_cfg)
    recon_cfg_seeded["random_seed"] = int(dataset_seed)

    object_est = initialize_object(recon_cfg_seeded, (object_z_m.size, object_x_m.size), dtype=dtype)
    probe_est = initialize_probe(
        recon_cfg_seeded,
        probe_file=probe_file,
        open_beam_file=open_beam_file,
        probe_shape=(comp_nz, comp_nx),
        oversample=oversample,
        dtype=dtype,
        fft_workers=fft_workers,
    )

    probe_support = None
    if bool(recon_cfg.get("enforce_probe_support", True)):
        probe_support = make_probe_support(
            probe_est,
            threshold_rel=float(recon_cfg.get("probe_support_threshold_rel", 0.02)),
            dilation_px=int(recon_cfg.get("probe_support_dilation_px", 12)),
            blur_sigma_px=float(recon_cfg.get("probe_support_blur_sigma_px", 4.0)),
        )
        probe_est *= probe_support

    indep_rng = np.random.default_rng(int(dataset_seed) + 17)
    half_independence_field_meta = apply_half_dataset_independence(
        cfg,
        bundle.name,
        bundle.positions,
        object_est,
        probe_est,
        None,
        probe_support,
        indep_rng,
    )
    half_independence_meta = {
        "applied": bool(half_independence_corr_meta.get("applied", False) or half_independence_field_meta.get("applied", False)),
        "dataset_name": bundle.name,
        "seed": int(dataset_seed),
        "corrections": half_independence_corr_meta,
        "fields": half_independence_field_meta,
    }
    if bool(cfg.get("half_dataset_independence", {}).get("save_diagnostics", True)) and half_independence_meta.get("applied", False):
        save_json(diag_dir / "half_dataset_independence_summary.json", half_independence_meta)
        plot_correction_maps(diag_dir / "indep_pos_corr_x_nm.png", bundle.positions, corrections, "pos_dx_m", "Position correction X after half-dataset independence", 1e9, "nm")
        plot_correction_maps(diag_dir / "indep_pos_corr_z_nm.png", bundle.positions, corrections, "pos_dz_m", "Position correction Z after half-dataset independence", 1e9, "nm")
        plot_correction_maps(diag_dir / "indep_tilt_corr_x_urad.png", bundle.positions, corrections, "tilt_x_rad", "Tilt correction X after half-dataset independence", 1e6, "urad")
        plot_correction_maps(diag_dir / "indep_tilt_corr_z_urad.png", bundle.positions, corrections, "tilt_z_rad", "Tilt correction Z after half-dataset independence", 1e6, "urad")
        plot_correction_maps(diag_dir / "indep_fluence_rel.png", bundle.positions, corrections, "fluence_rel", "Relative fluence after half-dataset independence", 1.0, "a.u.", cmap="viridis")

    illum_map = build_illumination_map(object_est.shape, mappings, np.abs(probe_est) ** 2)
    if common_canvas_info and "crop_slices" in common_canvas_info:
        crop_slices = common_canvas_info["crop_slices"]
    else:
        crop_slices = compute_crop_slices(illum_map, float(analysis_cfg.get("crop_illumination_threshold_rel", 0.02)))
    illum_reset_mask = illum_map < (float(recon_cfg.get("illumination_reset_threshold_rel", 1e-6)) * float(np.max(illum_map)))

    stxm_img, stxm_title = build_stxm_preview(bundle, open_beam)
    if stxm_img is not None and bool(analysis_cfg.get("save_stxm_png", True)):
        save_plot_image(diag_dir / "stxm_preview.png", stxm_img, stxm_title or "STXM preview", cmap="magma")

    if bool(analysis_cfg.get("save_png", True)):
        save_complex_png(diag_dir / "probe_initial.png", probe_est, probe_x_m * 1e6, probe_z_m * 1e6, "Initial probe")
        cz, cx = crop_slices
        save_complex_png(diag_dir / "object_initial.png", object_est[cz, cx], object_x_m[cx] * 1e6, object_z_m[cz] * 1e6, "Initial object")

    method = choose_update_method(recon_cfg.get("method", "rPIE"))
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
    probe_norm_target = float(np.sqrt(np.sum(np.abs(probe_est) ** 2, dtype=np.float64)))
    error_curve: list[float] = []
    pred_preview = None

    flu_cfg = corr_cfg.get("iterative_fluence_refinement", {})
    tilt_iter_cfg = corr_cfg.get("iterative_tilt_refinement", {})
    smooth_cfg = corr_cfg.get("correction_field_smoothing", {})

    global_detector_scale = compute_global_detector_scale(open_beam, probe_est, oversample, fft_workers, eps)

    for it in range(1, n_iterations + 1):
        if bool(flu_cfg.get("enabled", True)) and open_beam is not None:
            every = max(1, int(flu_cfg.get("recompute_global_scale_every", 1)))
            if it == 1 or (every > 0 and (it - 1) % every == 0):
                global_detector_scale = compute_global_detector_scale(open_beam, probe_est, oversample, fft_workers, eps)

        frame_order = order_base.copy()
        if bool(recon_cfg.get("shuffle_each_iteration", True)):
            rng.shuffle(frame_order)

        do_tilt_refine = bool(corr_cfg.get("enabled", True)) and bool(corr_cfg.get("apply_tilt_correction", True)) and bool(tilt_iter_cfg.get("enabled", True))
        if do_tilt_refine:
            start = int(tilt_iter_cfg.get("start_iter", 12))
            every = max(1, int(tilt_iter_cfg.get("every", 6)))
            stop = tilt_iter_cfg.get("stop_iter", None)
            stop = None if stop in {None, "", "null"} else int(stop)
            do_tilt_refine = it >= start and ((it - start) % every == 0) and (stop is None or it <= stop)

        do_fluence_refine = bool(corr_cfg.get("enabled", True)) and bool(corr_cfg.get("apply_fluence_correction", True)) and bool(flu_cfg.get("enabled", True))
        if do_fluence_refine:
            start = int(flu_cfg.get("start_iter", 1))
            every = max(1, int(flu_cfg.get("every", 1)))
            stop = flu_cfg.get("stop_iter", None)
            stop = None if stop in {None, "", "null"} else int(stop)
            do_fluence_refine = it >= start and ((it - start) % every == 0) and (stop is None or it <= stop)

        it_errs: list[float] = []
        pbar = tqdm(frame_order, desc=f"{bundle.name} iter {it:03d}/{n_iterations}", unit="frame")
        for idx in pbar:
            idx = int(idx)
            m = mappings[idx]
            meas = bundle.counts[idx]
            corr = corrections[idx]

            if bool(corr_cfg.get("apply_tilt_correction", True)):
                tilt_phase = linear_tilt_phase_matrix(probe_x_m, probe_z_m, lam, corr.tilt_x_rad, corr.tilt_z_rad)
            else:
                tilt_phase = 1.0
            probe_frame = probe_est * tilt_phase

            obj_view = extract_view_bilinear(object_est, m, patch_shape)
            exit_pred = obj_view * probe_frame

            psi_det = fft2c(exit_pred, workers=fft_workers)
            psi_corr, pred_binned_raw, pred_counts, rel_err = frame_modulus_projection(
                psi_det,
                meas,
                oversample=oversample,
                global_detector_scale=global_detector_scale,
                fluence_rel=corr.fluence_rel if bool(corr_cfg.get("apply_fluence_correction", True)) else 1.0,
                eps=eps,
            )
            exit_corr = ifft2c(psi_corr, workers=fft_workers)
            delta_exit = exit_corr - exit_pred

            probe_power = np.abs(probe_frame) ** 2
            obj_power = np.abs(obj_view) ** 2
            if method == "rpie":
                denom_o = rpie_denominator(probe_power, float(np.max(probe_power)), alpha_o, eps)
                denom_p = rpie_denominator(obj_power, float(np.max(obj_power)), alpha_p, eps)
            else:
                denom_o = epie_denominator(float(np.max(probe_power)), patch_shape, eps)
                denom_p = epie_denominator(float(np.max(obj_power)), patch_shape, eps)

            obj_patch_delta = beta_o * np.conj(probe_frame) * delta_exit / denom_o
            scatter_add_bilinear(object_est, m, obj_patch_delta.astype(object_est.dtype, copy=False))

            allow_probe = it >= update_probe_start and (update_probe_stop is None or it <= update_probe_stop)
            if allow_probe:
                probe_delta = beta_p * np.conj(obj_view) * delta_exit / denom_p
                if isinstance(tilt_phase, np.ndarray):
                    probe_delta = probe_delta * np.conj(tilt_phase)
                probe_est += probe_delta.astype(probe_est.dtype, copy=False)
                if probe_support is not None:
                    probe_est *= probe_support

            if do_fluence_refine:
                pred_counts_base = global_detector_scale * pred_binned_raw
                clip_total = tuple(float(v) for v in flu_cfg.get("clip_total_rel", [0.70, 1.30]))
                corr.fluence_rel = update_fluence_rel(
                    corr.fluence_rel,
                    measured_counts=meas,
                    pred_counts_base=pred_counts_base,
                    damping=float(flu_cfg.get("damping", 0.18)),
                    clip_step_fraction=float(flu_cfg.get("clip_step_fraction", 0.05)),
                    clip_total_rel=clip_total,
                    eps=eps,
                )

            if do_tilt_refine:
                dx_px, dz_px = estimate_detector_shift_from_lowfreq(
                    meas,
                    pred_counts,
                    sigma_px=float(tilt_iter_cfg.get("sigma_px", 2.0)),
                    window_rel=float(tilt_iter_cfg.get("window_rel", 0.35)),
                    threshold_rel=float(corr_cfg.get("open_beam_centroid_threshold_rel", 0.02)),
                )
                dtx = float(tilt_iter_cfg.get("update_damping", 0.18)) * dx_px * geometry.detector_pixel_um * 1e-6 / geometry.sample_to_detector_m
                dtz = float(tilt_iter_cfg.get("update_damping", 0.18)) * dz_px * geometry.detector_pixel_um * 1e-6 / geometry.sample_to_detector_m
                step_clip = float(tilt_iter_cfg.get("clip_step_urad", 0.05)) * 1e-6
                total_clip = float(tilt_iter_cfg.get("clip_total_urad", 1.20)) * 1e-6
                dtx = float(np.clip(dtx, -step_clip, step_clip))
                dtz = float(np.clip(dtz, -step_clip, step_clip))
                corr.tilt_x_rad = float(np.clip(corr.tilt_x_rad + dtx, -total_clip, total_clip))
                corr.tilt_z_rad = float(np.clip(corr.tilt_z_rad + dtz, -total_clip, total_clip))

            it_errs.append(rel_err)
            pred_preview = pred_counts
            if len(it_errs) >= 8:
                pbar.set_postfix(err=f"{np.mean(it_errs[-8:]):.3e}")

        if bool(recon_cfg.get("object_reset_outside_illumination", True)):
            object_est[illum_reset_mask] = np.asarray(1.0 + 0.0j, dtype=object_est.dtype)

        apply_object_constraints(object_est, recon_cfg)
        object_est, probe_est = maybe_apply_regularization(
            cfg,
            iter_idx=it,
            object_est=object_est,
            probe_est=probe_est,
            object_dx_m=float(np.mean(np.diff(object_x_m))),
            object_dz_m=float(np.mean(np.diff(object_z_m))),
            probe_dx_m=dx_m,
            probe_dz_m=dz_m,
            probe_support=probe_support,
            workers=fft_workers,
        )
        normalize_probe_norm(probe_est, object_est, probe_norm_target, eps=eps)

        if bool(corr_cfg.get("enabled", True)) and bool(smooth_cfg.get("enabled", True)):
            every = max(1, int(smooth_cfg.get("every", 6)))
            if it % every == 0:
                fields = [str(v) for v in smooth_cfg.get("fields", ["tilt_x_rad", "tilt_z_rad", "fluence_rel"])]
                smooth_correction_fields(bundle.positions, corrections, sigma_positions=float(smooth_cfg.get("sigma_positions", 0.9)), fields=fields)

        error_curve.append(float(np.mean(it_errs)) if it_errs else float("nan"))

        if bool(analysis_cfg.get("save_png", True)) and (
            it == 1 or it == n_iterations or it % int(analysis_cfg.get("save_every", 5)) == 0
        ):
            crop_slices = common_canvas_info["crop_slices"] if (common_canvas_info and "crop_slices" in common_canvas_info) else compute_crop_slices(illum_map, float(analysis_cfg.get("crop_illumination_threshold_rel", 0.02)))
            render_iteration_diagnostics(
                diag_dir,
                it,
                object_est,
                probe_est,
                illum_map,
                object_x_m,
                object_z_m,
                probe_x_m,
                probe_z_m,
                crop_slices,
                error_curve,
            )
            if pred_preview is not None:
                save_plot_image(diag_dir / f"predicted_detector_iter_{it:04d}.png", pred_preview, f"Predicted detector iter {it}", cmap="magma")

    crop_slices = compute_crop_slices(illum_map, float(analysis_cfg.get("crop_illumination_threshold_rel", 0.02)))
    metadata = {
        "dataset_name": bundle.name,
        "n_frames": n_frames,
        "detector_dataset_name": bundle.detector_dataset_name,
        "energy_eV": geometry.energy_eV,
        "sample_pixel_nm": geometry.sample_pixel_m * 1e9,
        "oversample": oversample,
        "method": method,
        "n_iterations": n_iterations,
        "beta_object": beta_o,
        "beta_probe": beta_p,
        "alpha_object": alpha_o,
        "alpha_probe": alpha_p,
        "probe_prior_is_truth": bool(probe_attrs.get("is_truth_probe", False)),
        "probe_prior_model": str(probe_attrs.get("model", "unknown")),
        "dataset_random_seed": int(dataset_seed),
        "half_dataset_independence_applied": bool(half_independence_meta.get("applied", False)),
        "final_error": error_curve[-1] if error_curve else float("nan"),
        "primary_evaluation_metric": "single_image_phase_psd" if bool(analysis_cfg.get("psd_analysis", {}).get("enabled", True)) else "frc_optional",
        "global_detector_scale": float(global_detector_scale),
        "mean_abs_position_corr_nm": float(np.mean([math.hypot(c.pos_dx_m, c.pos_dz_m) for c in corrections]) * 1e9),
        "mean_abs_tilt_corr_urad": float(np.mean([math.hypot(c.tilt_x_rad, c.tilt_z_rad) for c in corrections]) * 1e6),
        "mean_fluence_rel": float(np.mean([c.fluence_rel for c in corrections])),
        "n_low_sum_frames_removed": len(low_sum_removed),
        "common_canvas_enabled": bool(common_canvas_info),
    }

    recon_h5 = out_dir / "reconstruction.h5"
    if bool(cfg.get("output", {}).get("write_reconstruction_h5", True)):
        save_reconstruction_h5(
            recon_h5,
            object_est,
            probe_est,
            illum_map,
            object_x_m,
            object_z_m,
            probe_x_m,
            probe_z_m,
            np.asarray(error_curve, dtype=np.float32),
            crop_slices,
            metadata,
            bundle.positions,
            bundle.frame_indices,
            corrections,
        )

    recon_mat = out_dir / "reconstruction.mat"
    if bool(cfg.get("output", {}).get("write_reconstruction_mat", True)):
        save_reconstruction_mat(
            recon_mat,
            object_est,
            probe_est,
            illum_map,
            object_x_m,
            object_z_m,
            probe_x_m,
            probe_z_m,
            np.asarray(error_curve, dtype=np.float32),
            crop_slices,
            metadata,
            bundle.positions,
            bundle.frame_indices,
            corrections,
        )

    psd_summary = None
    psd_cfg = analysis_cfg.get("psd_analysis", {})
    if bool(psd_cfg.get("write_psd_ready_mat", True)):
        save_psd_ready_mat(
            out_dir / str(psd_cfg.get("mat_filename", "psd_ready.mat")),
            object_est,
            object_x_m,
            object_z_m,
            crop_slices,
            bundle.positions,
            corrections,
        )
    if bool(psd_cfg.get("enabled", True)):
        psd_summary = analyze_reconstruction_psd(
            out_dir,
            object_est=object_est,
            object_x_m=object_x_m,
            object_z_m=object_z_m,
            crop_slices=crop_slices,
            positions=bundle.positions,
            corrections=corrections,
            psd_cfg=psd_cfg,
        )

    resolution_headline_summary = None
    if bool(analysis_cfg.get("headline_resolution", {}).get("enabled", True)):
        resolution_headline_summary = run_resolution_headline_suite(
            cfg,
            out_dir,
            diag_dir,
            object_est=object_est,
            object_x_m=object_x_m,
            object_z_m=object_z_m,
            crop_slices=crop_slices,
            overview_psd_summary=psd_summary,
        )

    if bool(corr_cfg.get("save_final_corrections_tsv", True)):
        save_corrections_tsv(out_dir / "frame_corrections_final.tsv", bundle.positions, corrections)
        plot_correction_maps(diag_dir / "final_pos_corr_x_nm.png", bundle.positions, corrections, "pos_dx_m", "Final position correction X", 1e9, "nm")
        plot_correction_maps(diag_dir / "final_pos_corr_z_nm.png", bundle.positions, corrections, "pos_dz_m", "Final position correction Z", 1e9, "nm")
        plot_correction_maps(diag_dir / "final_tilt_corr_x_urad.png", bundle.positions, corrections, "tilt_x_rad", "Final tilt correction X", 1e6, "urad")
        plot_correction_maps(diag_dir / "final_tilt_corr_z_urad.png", bundle.positions, corrections, "tilt_z_rad", "Final tilt correction Z", 1e6, "urad")
        plot_correction_maps(diag_dir / "final_fluence_rel.png", bundle.positions, corrections, "fluence_rel", "Final relative fluence", 1.0, "a.u.", cmap="viridis")

    summary = {
        **metadata,
        "psd_summary": psd_summary,
        "object_shape": list(object_est.shape),
        "probe_shape": list(probe_est.shape),
        "crop_z": [crop_slices[0].start, crop_slices[0].stop],
        "crop_x": [crop_slices[1].start, crop_slices[1].stop],
        "object_extent_um": [
            float(object_x_m[0] * 1e6),
            float(object_x_m[-1] * 1e6),
            float(object_z_m[0] * 1e6),
            float(object_z_m[-1] * 1e6),
        ],
        "frame_indices_used": [int(v) for v in bundle.frame_indices],
        "low_sum_removed_file_idx": [int(v) for v in low_sum_removed],
        "half_dataset_independence": half_independence_meta,
        "resolution_headline": resolution_headline_summary,
    }
    save_json(out_dir / "reconstruction_summary.json", summary)

    if bool(analysis_cfg.get("save_png", True)):
        cz, cx = crop_slices
        save_complex_png(diag_dir / "object_final.png", object_est[cz, cx], object_x_m[cx] * 1e6, object_z_m[cz] * 1e6, "Final object")
        save_complex_png(diag_dir / "probe_final.png", probe_est, probe_x_m * 1e6, probe_z_m * 1e6, "Final probe")
        save_plot_image(
            diag_dir / "illumination_final.png",
            illum_map[cz, cx],
            "Illumination map",
            extent=[float(object_x_m[cx][0] * 1e6), float(object_x_m[cx][-1] * 1e6), float(object_z_m[cz][0] * 1e6), float(object_z_m[cz][-1] * 1e6)],
            cmap="magma",
        )
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        ax.plot(np.arange(1, len(error_curve) + 1), error_curve, "-o", ms=3)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Relative detector error")
        ax.set_title(f"Error curve – {bundle.name}")
        ax.grid(True, alpha=0.3)
        fig.savefig(diag_dir / "error_curve_final.png", dpi=150)
        plt.close(fig)

    return recon_h5


# -----------------------------------------------------------------------------
# PSD-ready export + single-image phase-PSD analysis
# -----------------------------------------------------------------------------
def save_psd_ready_mat(
    path: Path,
    object_est: np.ndarray,
    object_x_m: np.ndarray,
    object_z_m: np.ndarray,
    crop_slices: tuple[slice, slice],
    positions: list[PositionRecord],
    corrections: list[FrameCorrection],
) -> None:
    """Export a MATLAB struct aligned with the full reconstructed object crop.

    For PSD-style downstream analysis, the default image should be the entire
    object crop rather than the uncropped canvas. Therefore:
      out.object              complex object *crop* (default PSD target)
      out.object_crop         same as out.object
      out.object_full         full object estimate on the padded canvas
      out.dx_spec             [dy_m, dx_m]
      out.x_m / out.z_m       crop axes in meters
      out.x_full_m / z_full_m full-object axes in meters
      out.positions_real      corrected scan positions [z_m, x_m], recentered
                              to the crop center for easier external PSD use
      out.positions_real_abs  corrected scan positions in the original global
                              object coordinate frame
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    cz, cx = crop_slices
    dy_m = float(np.mean(np.diff(object_z_m)))
    dx_m = float(np.mean(np.diff(object_x_m)))
    object_crop = np.asarray(object_est[cz, cx])
    x_crop_m = np.asarray(object_x_m[cx], dtype=np.float64)
    z_crop_m = np.asarray(object_z_m[cz], dtype=np.float64)

    pos_corr = np.asarray([[c.pos_dz_m, c.pos_dx_m] for c in corrections], dtype=np.float64)
    pos_nom_abs = np.asarray([[p.tz_m, p.tx_m] for p in positions], dtype=np.float64)
    pos_eff_abs = pos_nom_abs + pos_corr

    crop_center = np.asarray([0.5 * (z_crop_m[0] + z_crop_m[-1]), 0.5 * (x_crop_m[0] + x_crop_m[-1])], dtype=np.float64)
    pos_nom_crop = pos_nom_abs - crop_center[None, :]
    pos_eff_crop = pos_eff_abs - crop_center[None, :]

    out_struct = {
        "object": object_crop,
        "object_crop": object_crop,
        "object_full": np.asarray(object_est),
        "dx_spec": np.asarray([dy_m, dx_m], dtype=np.float64),
        "x_m": x_crop_m,
        "z_m": z_crop_m,
        "x_full_m": np.asarray(object_x_m, dtype=np.float64),
        "z_full_m": np.asarray(object_z_m, dtype=np.float64),
        "object_crop_x_m": x_crop_m,
        "object_crop_z_m": z_crop_m,
        "positions_real": pos_eff_crop,
        "positions_nominal_real": pos_nom_crop,
        "positions_real_abs": pos_eff_abs,
        "positions_nominal_real_abs": pos_nom_abs,
        "position_corr_real": pos_corr,
        "crop_z_start": int(cz.start),
        "crop_z_stop": int(cz.stop),
        "crop_x_start": int(cx.start),
        "crop_x_stop": int(cx.stop),
        "object_is_crop_default": 1,
    }
    _savemat_robust(path, {"out": out_struct})


def _psd_unwrap_phase(arr: np.ndarray) -> np.ndarray:
    if skimage_unwrap_phase is not None:
        try:
            return np.asarray(skimage_unwrap_phase(arr), dtype=np.float64)
        except Exception:
            pass
    return np.unwrap(np.unwrap(arr, axis=0), axis=1)


def _psd_normalize_01(img: np.ndarray) -> np.ndarray:
    vmin = float(np.nanmin(img))
    vmax = float(np.nanmax(img))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        return np.zeros_like(img, dtype=np.float64)
    return (img - vmin) / (vmax - vmin)


def _psd_edge_boosted_tukey(N: int, flat: float = 0.7, power: float = 2.0, sym: bool = False) -> np.ndarray:
    alpha = 1.0 - float(flat)
    w = tukey(int(N), alpha=alpha, sym=sym)
    if power != 1.0:
        w = w ** float(power)
    return np.asarray(w, dtype=np.float64)


def _psd_crop_to_roi(arr: np.ndarray, x_m: np.ndarray, z_m: np.ndarray, roi_um: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y0_um, y1_um, x0_um, x1_um = roi_um
    x0_m = float(x0_um) * 1e-6
    x1_m = float(x1_um) * 1e-6
    z0_m = float(y0_um) * 1e-6
    z1_m = float(y1_um) * 1e-6
    ix0 = max(0, int(np.searchsorted(x_m, x0_m, side="left")))
    ix1 = min(x_m.size, int(np.searchsorted(x_m, x1_m, side="right")))
    iz0 = max(0, int(np.searchsorted(z_m, z0_m, side="left")))
    iz1 = min(z_m.size, int(np.searchsorted(z_m, z1_m, side="right")))
    ix1 = max(ix1, ix0 + 2)
    iz1 = max(iz1, iz0 + 2)
    return arr[iz0:iz1, ix0:ix1], x_m[ix0:ix1], z_m[iz0:iz1]


def _psd_positions_bbox_um(positions_eff_m: np.ndarray) -> tuple[float, float, float, float]:
    z_min, x_min = np.nanmin(positions_eff_m, axis=0)
    z_max, x_max = np.nanmax(positions_eff_m, axis=0)
    return float(z_min * 1e6), float(z_max * 1e6), float(x_min * 1e6), float(x_max * 1e6)


def _psd_nyquist_full_coverage(dx_um: float, dy_um: float) -> float:
    return min(1.0 / (2.0 * dx_um), 1.0 / (2.0 * dy_um))


def _psd_bins_from_dxdy(dx_um: float, dy_um: float, nbins: int, safety: float) -> tuple[np.ndarray, float]:
    fnyq = _psd_nyquist_full_coverage(dx_um, dy_um)
    fmax = float(safety) * fnyq
    return np.linspace(0.0, fmax * (1.0 - 1e-6), int(nbins) + 1), fnyq


def _psd_radial_psd(img: np.ndarray, dx_um: float, dy_um: float, bins: np.ndarray, window_mode: str, min_samples_per_bin: int) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = img.shape
    img = img.astype(np.float64) - float(np.nanmean(img))
    if str(window_mode).lower() == "hann":
        wy = hann(ny, sym=False)
        wx = hann(nx, sym=False)
    else:
        wy = _psd_edge_boosted_tukey(ny, flat=0.7, power=2.0, sym=False)
        wx = _psd_edge_boosted_tukey(nx, flat=0.7, power=2.0, sym=False)
    win = np.outer(wy, wx)
    F = np.fft.fftshift(np.fft.fft2(img * win))
    P2 = np.abs(F) ** 2
    fx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx_um))
    fz = np.fft.fftshift(np.fft.fftfreq(ny, d=dy_um))
    FX, FZ = np.meshgrid(fx, fz, indexing="xy")
    fr = np.hypot(FX, FZ)
    nb = len(bins) - 1
    P = np.full(nb, np.nan, dtype=np.float64)
    for i in range(nb):
        m = (fr >= bins[i]) & (fr < bins[i + 1])
        n = int(np.count_nonzero(m))
        if n >= int(min_samples_per_bin):
            P[i] = np.nanmean(P2[m])
    f = 0.5 * (bins[:-1] + bins[1:])
    return f, P


def _psd_hampel(y: np.ndarray, k: int = 3, t0: float = 3.0) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    out = y.copy()
    n = y.size
    for i in range(n):
        i0 = max(0, i - k)
        i1 = min(n, i + k + 1)
        w = y[i0:i1]
        med = np.median(w)
        mad = np.median(np.abs(w - med)) + 1e-12
        if abs(y[i] - med) > t0 * 1.4826 * mad:
            out[i] = med
    return out


def _psd_logbin(f: np.ndarray, P: np.ndarray, bins_per_decade: int = 48) -> tuple[np.ndarray, np.ndarray]:
    m = np.isfinite(f) & (f > 0) & np.isfinite(P) & (P > 0)
    f = f[m]
    P = P[m]
    if f.size < 20:
        return f, P
    logf = np.log10(f)
    dmin = np.floor(logf.min())
    dmax = np.ceil(logf.max())
    n_bins = int((dmax - dmin) * bins_per_decade)
    if n_bins < 12:
        return f, P
    edges = np.logspace(dmin, dmax, n_bins + 1)
    fc = []
    Pc = []
    for i in range(n_bins):
        sel = (f >= edges[i]) & (f < edges[i + 1])
        if np.any(sel):
            fc.append(np.sqrt(edges[i] * edges[i + 1]))
            Pc.append(np.median(P[sel]))
    return np.asarray(fc, dtype=np.float64), np.asarray(Pc, dtype=np.float64)


def _psd_robust_linfit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 6:
        m, b, _, _, _ = linregress(x, y)
        return float(m), float(b)
    try:
        m, b, _, _ = theilslopes(y, x)
        return float(m), float(b)
    except Exception:
        m, b, _, _, _ = linregress(x, y)
        return float(m), float(b)


def _psd_estimate_resolution_shoulder_vs_nyqflat(
    f: np.ndarray,
    P: np.ndarray,
    dx_um: float,
    dy_um: float,
    fmin_eval: float,
    nyq_safety: float,
) -> tuple[float, dict[str, float]]:
    f_nyq = _psd_nyquist_full_coverage(dx_um, dy_um)
    fmin = max(float(fmin_eval), 0.05 * f_nyq)
    m = np.isfinite(f) & (f > fmin) & np.isfinite(P) & (P > 0)
    f = f[m]
    P = P[m]
    if f.size < 24:
        return float("nan"), {}
    fB, PB = _psd_logbin(f, P, bins_per_decade=48)
    if fB.size < 24:
        return float("nan"), {}
    logf = np.log10(fB)
    logP = _psd_hampel(np.log10(PB), k=3, t0=3.0)

    n = logf.size
    i0 = int(np.floor(0.18 * n))
    i1 = int(np.ceil(0.82 * n)) - 1
    if (i1 - i0) < 10:
        return float("nan"), {}
    i_peak = int(np.argmax(PB[i0:i1 + 1])) + i0
    i_peak = max(i0, min(i_peak, i1 - 16))
    best = None
    k_start = max(i_peak + 7, i0 + 8)
    k_end = max(k_start, i1 - 8)
    for k in range(k_start, k_end + 1):
        x1, y1 = logf[i_peak:k + 1], logP[i_peak:k + 1]
        x2, y2 = logf[k + 1:], logP[k + 1:]
        if x1.size < 8 or x2.size < 8:
            continue
        m1, b1 = _psd_robust_linfit(x1, y1)
        m2, b2 = _psd_robust_linfit(x2, y2)
        pen = 0.0
        if m1 > -0.8:
            pen += (m1 + 0.8) ** 2 * 50.0
        if abs(m2) > 0.30:
            pen += (abs(m2) - 0.30) ** 2 * 50.0
        sse = np.mean((y1 - (m1 * x1 + b1)) ** 2) + np.mean((y2 - (m2 * x2 + b2)) ** 2)
        score = sse + pen
        if (best is None) or (score < best["score"]):
            if abs(m1 - m2) < 1e-9:
                continue
            best = {"k": k, "m1": m1, "b1": b1, "m2": m2, "b2": b2, "score": score}
    if best is None or best["m1"] >= -1e-6:
        return float("nan"), {}

    tail_start = max(0, int(np.floor((1.0 - 0.01) * n)))
    mask_frac = np.zeros(n, dtype=bool)
    mask_frac[tail_start:] = True
    mask_abs = fB >= 0.8 * f_nyq
    tail_mask = mask_frac & mask_abs
    if np.count_nonzero(tail_mask) < 12:
        tail_mask = mask_frac | mask_abs
    if np.count_nonzero(tail_mask) < 8:
        return float("nan"), {}
    P_flat = float(np.median(10 ** logP[tail_mask]))
    xk = (math.log10(P_flat) - best["b1"]) / best["m1"]
    f_cut = 10 ** xk
    f_cut = float(np.clip(f_cut, fmin, float(nyq_safety) * f_nyq))
    res_pitch_um = 1.0 / f_cut
    res_hp_um = 0.5 * res_pitch_um
    info = {
        "f_cut": float(f_cut),
        "res_pitch_um": float(res_pitch_um),
        "res_hp_um": float(res_hp_um),
        "m1": float(best["m1"]),
        "b1": float(best["b1"]),
        "P_flat": float(P_flat),
        "f_peak": float(fB[i_peak]),
        "f_nyq": float(f_nyq),
    }
    return float(res_hp_um), info


def analyze_reconstruction_psd(
    out_dir: Path,
    object_est: np.ndarray,
    object_x_m: np.ndarray,
    object_z_m: np.ndarray,
    crop_slices: tuple[slice, slice],
    positions: list[PositionRecord],
    corrections: list[FrameCorrection],
    psd_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run single-image radial PSD analysis on the reconstructed object.

    By default this uses the *entire reconstructed object crop* rather than an
    additional hand-specified ROI, so the PSD metric reflects the same object
    region that is saved and visually inspected in the final reconstruction.
    """
    mode = str(psd_cfg.get("mode", "phase")).lower()
    use_object_crop_full = bool(psd_cfg.get("use_object_crop_full", True))
    roi_raw = psd_cfg.get("roi_um", [-3.0, 3.0, -3.0, 3.0])
    if roi_raw is None or (isinstance(roi_raw, str) and roi_raw.strip().lower() in {"", "null", "none"}):
        roi_um = None
    else:
        roi_um = tuple(float(v) for v in roi_raw)
    use_positions_crop = bool(psd_cfg.get("use_positions_crop", False))
    normalize_01 = bool(psd_cfg.get("normalize_01", True))
    nbins = int(psd_cfg.get("nbins", 600))
    min_samples_per_bin = int(psd_cfg.get("min_samples_per_bin", 32))
    nyq_safety = float(psd_cfg.get("nyq_safety_native", 0.98))
    window = str(psd_cfg.get("window", "tukey"))
    fmin_eval = float(psd_cfg.get("fmin_eval", 5.0))
    save_png = bool(psd_cfg.get("save_png", True))

    positions_eff = np.asarray([[p.tz_m + c.pos_dz_m, p.tx_m + c.pos_dx_m] for p, c in zip(positions, corrections)], dtype=np.float64)

    if mode == "phase":
        img_full = _psd_unwrap_phase(np.angle(object_est).astype(np.float64))
        img_full -= float(np.nanmedian(img_full))
    elif mode == "amplitude":
        img_full = 1.0 - np.abs(object_est).astype(np.float64)
    else:
        raise ValueError(f"unsupported psd mode: {mode}")

    cz, cx = crop_slices
    if use_object_crop_full:
        img_roi = np.asarray(img_full[cz, cx], dtype=np.float64)
        x_roi_m = np.asarray(object_x_m[cx], dtype=np.float64)
        z_roi_m = np.asarray(object_z_m[cz], dtype=np.float64)
        roi_source = "object_crop_full"
    else:
        if use_positions_crop and positions_eff.size > 0:
            bbox = _psd_positions_bbox_um(positions_eff)
            img_roi, x_roi_m, z_roi_m = _psd_crop_to_roi(img_full, object_x_m, object_z_m, bbox)
            roi_source = "positions_bbox"
        else:
            if roi_um is None:
                img_roi = np.asarray(img_full, dtype=np.float64)
                x_roi_m = np.asarray(object_x_m, dtype=np.float64)
                z_roi_m = np.asarray(object_z_m, dtype=np.float64)
                roi_source = "full_object_canvas"
            else:
                img_roi, x_roi_m, z_roi_m = _psd_crop_to_roi(img_full, object_x_m, object_z_m, roi_um)
                roi_source = "roi_um"

    if normalize_01:
        img_roi = _psd_normalize_01(img_roi)

    dx_um = float(np.mean(np.diff(x_roi_m))) * 1e6
    dy_um = float(np.mean(np.diff(z_roi_m))) * 1e6
    bins, f_nyq = _psd_bins_from_dxdy(dx_um, dy_um, nbins=nbins, safety=nyq_safety)
    f_um, P = _psd_radial_psd(img_roi, dx_um, dy_um, bins=bins, window_mode=window, min_samples_per_bin=min_samples_per_bin)
    res_hp_um, info = _psd_estimate_resolution_shoulder_vs_nyqflat(f_um, P, dx_um=dx_um, dy_um=dy_um, fmin_eval=fmin_eval, nyq_safety=nyq_safety)

    summary = {
        "mode": mode,
        "roi_source": roi_source,
        "roi_um": None if roi_um is None else [float(v) for v in roi_um],
        "use_positions_crop": use_positions_crop,
        "use_object_crop_full": use_object_crop_full,
        "dx_um": dx_um,
        "dy_um": dy_um,
        "f_nyq_cycles_per_um": float(f_nyq),
        "resolution_half_pitch_nm": float(res_hp_um * 1000.0) if np.isfinite(res_hp_um) else float("nan"),
        "resolution_full_pitch_nm": float(2.0 * res_hp_um * 1000.0) if np.isfinite(res_hp_um) else float("nan"),
        "f_cut_cycles_per_um": float(info.get("f_cut", float("nan"))),
        "roi_shape": [int(img_roi.shape[0]), int(img_roi.shape[1])],
    }

    save_json(out_dir / f"psd_{mode}_summary.json", summary)
    with h5py.File(out_dir / f"psd_{mode}_curve.h5", "w") as hf:
        hf.create_dataset("frequency_cycles_per_um", data=np.asarray(f_um, dtype=np.float64))
        hf.create_dataset("psd", data=np.asarray(P, dtype=np.float64))
        hf.create_dataset("roi_image", data=np.asarray(img_roi, dtype=np.float64))
        hf.create_dataset("roi_x_m", data=np.asarray(x_roi_m, dtype=np.float64))
        hf.create_dataset("roi_z_m", data=np.asarray(z_roi_m, dtype=np.float64))
        for k, v in summary.items():
            try:
                hf.attrs[k] = v
            except TypeError:
                hf.attrs[k] = json.dumps(v)

    if save_png:
        fig, ax = plt.subplots(figsize=(6.6, 5.0), constrained_layout=True)
        m = np.isfinite(f_um) & (f_um > 0) & np.isfinite(P) & (P > 0)
        ax.loglog(f_um[m], P[m], lw=1.5, label="PSD radial profile")
        if info:
            f_peak = info["f_peak"]
            f_hi = info["f_nyq"]
            if f_hi > f_peak > 0:
                f_line = np.logspace(math.log10(f_peak), math.log10(f_hi), 120)
                P_line = 10 ** (info["m1"] * np.log10(f_line) + info["b1"])
                ax.loglog(f_line, P_line, "--", lw=1.2, label="shoulder fit")
                ax.hlines(info["P_flat"], f_peak, f_hi, colors="tab:red", linestyles="--", linewidth=1.2, label="Nyquist-flat")
                ax.plot(info["f_cut"], info["P_flat"], "o", ms=6, mfc="white", mec="tab:red")
                ax.axvline(info["f_cut"], color="tab:red", ls=":", lw=1.0)
        ax.set_xlabel("Spatial frequency [cycles/µm]")
        ax.set_ylabel("PSD [a.u.]")
        if np.isfinite(summary["resolution_half_pitch_nm"]):
            ax.set_title(f"{mode.capitalize()} PSD resolution = {summary['resolution_half_pitch_nm']:.1f} nm (half-pitch)")
        else:
            ax.set_title(f"{mode.capitalize()} PSD resolution")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(frameon=False, fontsize=10)
        fig.savefig(out_dir / f"psd_{mode}_plot.png", dpi=160)
        plt.close(fig)

        extent = [float(x_roi_m[0] * 1e6), float(x_roi_m[-1] * 1e6), float(z_roi_m[0] * 1e6), float(z_roi_m[-1] * 1e6)]
        save_plot_image(out_dir / f"psd_{mode}_roi.png", img_roi, f"ROI used for {mode} PSD ({roi_source})", extent=extent, cmap="bone")

    return summary



# -----------------------------------------------------------------------------
# v6.3 resolution headline helpers (star-aware PSD + spoke contrast)
# -----------------------------------------------------------------------------
def _res_robust_minmax(arr: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    return float(np.percentile(arr, lo)), float(np.percentile(arr, hi))


def _res_get_center_m(x_m: np.ndarray, z_m: np.ndarray, cfg: dict[str, Any]) -> tuple[float, float]:
    mode = str(cfg["analysis"].get("resolution_center_mode", "zero")).lower()
    if mode == "manual":
        cx_um, cz_um = cfg["analysis"].get("resolution_manual_center_um", [0.0, 0.0])
        return float(cx_um) * 1e-6, float(cz_um) * 1e-6
    if mode == "image_center":
        return float(0.5 * (x_m[0] + x_m[-1])), float(0.5 * (z_m[0] + z_m[-1]))
    if x_m[0] <= 0.0 <= x_m[-1] and z_m[0] <= 0.0 <= z_m[-1]:
        return 0.0, 0.0
    return float(0.5 * (x_m[0] + x_m[-1])), float(0.5 * (z_m[0] + z_m[-1]))


def _res_maybe_unwrap_phase(phase: np.ndarray, enabled: bool) -> np.ndarray:
    if not enabled:
        return np.asarray(phase, dtype=np.float64)
    if skimage_unwrap_phase is not None:
        try:
            return np.asarray(skimage_unwrap_phase(phase), dtype=np.float64)
        except Exception:
            pass
    return np.asarray(np.unwrap(np.unwrap(phase, axis=0), axis=1), dtype=np.float64)


def _res_fit_background_surface(img: np.ndarray, x_m: np.ndarray, z_m: np.ndarray, mode: str, mask: np.ndarray | None = None) -> np.ndarray:
    key = str(mode).lower()
    if key in {"", "none", "off"}:
        return np.zeros_like(img, dtype=np.float64)
    zz, xx = np.meshgrid(z_m, x_m, indexing="ij")
    y = np.asarray(img, dtype=np.float64).ravel()
    Xcols: list[np.ndarray] = [np.ones_like(y), xx.ravel(), zz.ravel()]
    if key == "quadratic":
        Xcols.extend([xx.ravel() ** 2, xx.ravel() * zz.ravel(), zz.ravel() ** 2])
    elif key != "plane":
        raise ValueError(f"unsupported detrend mode: {mode}")
    X = np.stack(Xcols, axis=1)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        if np.count_nonzero(m) >= X.shape[1] + 8:
            X_fit = X[m]
            y_fit = y[m]
        else:
            X_fit = X
            y_fit = y
    else:
        X_fit = X
        y_fit = y
    coef, *_ = np.linalg.lstsq(X_fit, y_fit, rcond=None)
    return (X @ coef).reshape(img.shape)


def _res_make_2d_window(shape: tuple[int, int], mode: str, tukey_alpha: float = 0.25) -> np.ndarray:
    nz, nx = shape
    key = str(mode).lower()
    if key in {"", "none", "off"}:
        return np.ones(shape, dtype=np.float64)
    if key == "hann":
        wz = hann(nz, sym=False)
        wx = hann(nx, sym=False)
    else:
        wz = tukey(nz, alpha=float(tukey_alpha), sym=False)
        wx = tukey(nx, alpha=float(tukey_alpha), sym=False)
    return np.outer(wz, wx).astype(np.float64)


def _res_preprocess_phase(obj: np.ndarray, x_m: np.ndarray, z_m: np.ndarray, *, unwrap: bool, detrend_mode: str, mask: np.ndarray | None = None) -> np.ndarray:
    phase = np.angle(obj)
    phase = _res_maybe_unwrap_phase(phase, unwrap)
    bg = _res_fit_background_surface(phase, x_m, z_m, detrend_mode, mask=mask)
    return np.asarray(phase - bg, dtype=np.float64)


def _res_normalize_01_percentile(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    a, b = _res_robust_minmax(img, lo, hi)
    if b <= a:
        return np.zeros_like(img, dtype=np.float64)
    out = (img - a) / (b - a)
    return np.clip(out, 0.0, 1.0)


def _res_build_annulus_mask(x_m: np.ndarray, z_m: np.ndarray, cx_m: float, cz_m: float, rmin_m: float, rmax_m: float, soft_edge_m: float) -> np.ndarray:
    xx, zz = np.meshgrid(x_m - cx_m, z_m - cz_m, indexing="xy")
    rr = np.hypot(xx, zz)
    if soft_edge_m <= 0.0:
        return ((rr >= rmin_m) & (rr <= rmax_m)).astype(np.float64)
    a = np.clip((rr - rmin_m) / max(soft_edge_m, 1e-18), -60.0, 60.0)
    b = np.clip((rmax_m - rr) / max(soft_edge_m, 1e-18), -60.0, 60.0)
    rise = 1.0 / (1.0 + np.exp(-a))
    fall = 1.0 / (1.0 + np.exp(-b))
    return np.clip(rise * fall, 0.0, 1.0)


def _res_sample_image_bilinear(img: np.ndarray, x_m: np.ndarray, z_m: np.ndarray, xq_m: np.ndarray, zq_m: np.ndarray) -> np.ndarray:
    interp = RegularGridInterpolator((z_m, x_m), img, method="linear", bounds_error=False, fill_value=np.nan)
    pts = np.stack([zq_m, xq_m], axis=-1)
    return interp(pts)


def _res_infer_annulus_from_period_range(n_star: int, period_range_full_nm: list[float]) -> tuple[float, float]:
    pmin_nm, pmax_nm = map(float, period_range_full_nm)
    rmin_um = (pmin_nm * 1e-3) * float(n_star) / (2.0 * math.pi)
    rmax_um = (pmax_nm * 1e-3) * float(n_star) / (2.0 * math.pi)
    return min(rmin_um, rmax_um), max(rmin_um, rmax_um)


def _res_circle_period_nm(radius_um: np.ndarray | float, n_star: int) -> np.ndarray | float:
    r = np.asarray(radius_um, dtype=np.float64)
    return (2.0 * math.pi * r / float(n_star)) * 1000.0


def _res_line_sample_circle(img: np.ndarray, x_m: np.ndarray, z_m: np.ndarray, cx_m: float, cz_m: float, radius_m: float, n_theta: int) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * math.pi, int(n_theta), endpoint=False)
    xq = cx_m + radius_m * np.cos(theta)
    zq = cz_m + radius_m * np.sin(theta)
    prof = _res_sample_image_bilinear(img, x_m, z_m, xq, zq)
    return np.asarray(prof, dtype=np.float64)


def _res_save_roi_png(path: Path, img: np.ndarray, x_m: np.ndarray, z_m: np.ndarray, *, vmin: float | None, vmax: float | None, title: str, overlay: np.ndarray | None = None) -> None:
    extent = [float(x_m[0] * 1e6), float(x_m[-1] * 1e6), float(z_m[0] * 1e6), float(z_m[-1] * 1e6)]
    fig, ax = plt.subplots(figsize=(6.2, 5.4), constrained_layout=True)
    im = ax.imshow(img, origin="lower", extent=extent, aspect="equal", cmap="bone", vmin=vmin, vmax=vmax)
    if overlay is not None:
        ax.imshow(overlay, origin="lower", extent=extent, aspect="equal", cmap="magma", alpha=0.25)
    ax.set_xlabel("x [µm]")
    ax.set_ylabel("z [µm]")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _res_plot_psd(out_png: Path, freq: np.ndarray, psd: np.ndarray, *, title: str, fit_line: tuple[float, float] | None = None, floor_y: float | None = None, cutoff_freq: float | None = None, x_axis: str = "full_period_nm") -> None:
    fig, ax = plt.subplots(figsize=(7.4, 5.2), constrained_layout=True)
    m = np.isfinite(freq) & np.isfinite(psd) & (freq > 0) & (psd > 0)
    x = np.asarray(freq[m], dtype=np.float64)
    y = np.asarray(psd[m], dtype=np.float64)
    key = str(x_axis).lower()
    if key == "frequency":
        ax.loglog(x, y, label="PSD radial profile")
        ax.set_xlabel("Spatial frequency [cycles/µm]")
    elif key == "half_period_nm":
        xx = 500.0 / x
        ax.loglog(xx, y, label="PSD radial profile")
        ax.set_xlabel("Half-period resolution [nm]")
        ax.invert_xaxis()
    else:
        xx = 1000.0 / x
        ax.loglog(xx, y, label="PSD radial profile")
        ax.set_xlabel("Full-period resolution [nm]")
        ax.invert_xaxis()
    ax.set_ylabel("PSD [a.u.]")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    if fit_line is not None:
        slope, intercept = fit_line
        xf = np.asarray(x)
        yf = 10.0 ** (slope * np.log10(xf) + intercept)
        xplot = xf if key == "frequency" else (500.0 / xf if key == "half_period_nm" else 1000.0 / xf)
        ax.loglog(xplot, yf, "--", lw=1.3, label="shoulder fit")
    if floor_y is not None and np.isfinite(floor_y):
        xplot = x if key == "frequency" else (500.0 / x if key == "half_period_nm" else 1000.0 / x)
        ax.loglog(xplot, np.full_like(x, floor_y), ":", lw=1.3, label="HF floor")
    if cutoff_freq is not None and np.isfinite(cutoff_freq) and cutoff_freq > 0:
        if key == "frequency":
            xv = cutoff_freq
            label = f"{cutoff_freq:.3f} cyc/µm"
        elif key == "half_period_nm":
            xv = 500.0 / cutoff_freq
            label = f"{xv:.1f} nm"
        else:
            xv = 1000.0 / cutoff_freq
            label = f"{xv:.1f} nm full period"
        ax.axvline(xv, color="r", ls="--", lw=1.0)
        yref = np.nanmax(y) * 0.35 if y.size else 1.0
        ax.text(xv, yref, label, rotation=90, va="bottom", ha="right")
    ax.legend(frameon=False)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _res_plot_contrast(out_png: Path, radii_um: np.ndarray, full_period_nm: np.ndarray, contrast: np.ndarray, contrast_s: np.ndarray, threshold: float, cross_full_nm: float | None, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 5.2), constrained_layout=True)
    ax.plot(full_period_nm, contrast, alpha=0.35, label="raw Michelson")
    ax.plot(full_period_nm, contrast_s, lw=2.0, label="smoothed Michelson")
    ax.axhline(threshold, color="tab:red", ls="--", lw=1.1, label=f"threshold = {threshold:.2f}")
    if cross_full_nm is not None and np.isfinite(cross_full_nm):
        ax.axvline(cross_full_nm, color="tab:red", ls=":", lw=1.1)
        ax.text(cross_full_nm, 0.05, f"{cross_full_nm:.1f} nm", rotation=90, va="bottom", ha="right")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Full-period resolution [nm]")
    ax.set_ylabel("Michelson contrast")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _res_save_headline_overlay(path: Path, obj_crop: np.ndarray, x_m: np.ndarray, z_m: np.ndarray, headline: dict[str, Any], star_psd: dict[str, Any] | None, spoke: dict[str, Any] | None) -> None:
    phase = _res_preprocess_phase(obj_crop, x_m, z_m, unwrap=True, detrend_mode="quadratic")
    lo, hi = _res_robust_minmax(phase, 1.0, 99.0)
    extent = [float(x_m[0] * 1e6), float(x_m[-1] * 1e6), float(z_m[0] * 1e6), float(z_m[-1] * 1e6)]
    fig, ax = plt.subplots(figsize=(7.0, 6.0), constrained_layout=True)
    im = ax.imshow(phase, origin="lower", extent=extent, aspect="equal", cmap="twilight", vmin=lo, vmax=hi)
    ax.set_xlabel("x [µm]")
    ax.set_ylabel("z [µm]")
    chosen = headline.get("chosen_metric")
    full_nm = headline.get("headline_full_period_nm")
    if full_nm is not None and np.isfinite(full_nm):
        ax.set_title(f"Headline phase resolution = {full_nm:.1f} nm full period ({chosen})")
    else:
        ax.set_title("Headline phase resolution: no finite cutoff")
    lines = []
    if spoke is not None:
        v = spoke.get("resolution_full_period_nm", float("nan"))
        lines.append(f"spoke contrast: {v:.1f} nm" if np.isfinite(v) else "spoke contrast: no finite cutoff")
    if star_psd is not None:
        v = star_psd.get("resolution_full_period_nm", float("nan"))
        lines.append(f"star-aware PSD: {v:.1f} nm" if np.isfinite(v) else "star-aware PSD: no finite cutoff")
    text = "\n".join(lines)
    if text:
        ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top", ha="left", fontsize=10,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.75, edgecolor="0.4"))
    fig.colorbar(im, ax=ax)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _res_run_star_aware_psd(cfg: dict[str, Any], out_dir: Path, obj_crop: np.ndarray, x_m: np.ndarray, z_m: np.ndarray) -> dict[str, Any]:
    scfg = cfg["analysis"].get("star_aware_psd", {})
    if not bool(scfg.get("enabled", True)):
        return {}
    n_star = int(scfg.get("n_star", 36))
    cx_m, cz_m = _res_get_center_m(x_m, z_m, cfg)
    if scfg.get("radius_range_um", None) in {None, "", "null"}:
        rmin_um, rmax_um = _res_infer_annulus_from_period_range(n_star, list(scfg.get("period_range_full_nm", [600.0, 1400.0])))
    else:
        rmin_um, rmax_um = map(float, scfg["radius_range_um"])
    ann = _res_build_annulus_mask(x_m, z_m, cx_m, cz_m, rmin_um * 1e-6, rmax_um * 1e-6, float(scfg.get("annulus_soft_edge_um", 0.15)) * 1e-6)
    phase = _res_preprocess_phase(obj_crop, x_m, z_m, unwrap=bool(scfg.get("phase_unwrap", True)), detrend_mode=str(scfg.get("detrend_mode", "quadratic")), mask=ann > 0.1)
    phase = phase * ann
    win = _res_make_2d_window(phase.shape, str(scfg.get("window", "tukey")), float(scfg.get("tukey_alpha", 0.25)))
    img_use = phase * win
    pixel_size_m = float(np.mean(np.diff(x_m)))
    freq, psd, counts = compute_frc_curve.__globals__['radial_psd'](img_use, pixel_size_m, int(scfg.get("nbins", 600)), int(scfg.get("min_samples_per_bin", 32))) if 'radial_psd' in compute_frc_curve.__globals__ else _radial_psd_fallback(img_use, pixel_size_m, int(scfg.get("nbins", 600)), int(scfg.get("min_samples_per_bin", 32)))
    nyq = 0.5 / (pixel_size_m * 1e6)
    fit_lo, fit_hi = map(float, scfg.get("fit_band_cycles_per_um", [0.45, 2.20]))
    floor_lo_frac, floor_hi_frac = map(float, scfg.get("floor_band_fraction_of_nyq", [0.80, 0.97]))
    fit_mask = np.isfinite(freq) & np.isfinite(psd) & (freq >= fit_lo) & (freq <= fit_hi) & (psd > 0)
    floor_mask = np.isfinite(freq) & np.isfinite(psd) & (freq >= floor_lo_frac * nyq) & (freq <= floor_hi_frac * nyq) & (psd > 0)
    fit_line = _res_fit_loglog_line(freq[fit_mask], psd[fit_mask]) if np.count_nonzero(fit_mask) >= 6 else None
    floor_y = float(np.median(psd[floor_mask])) if np.count_nonzero(floor_mask) >= 4 else float("nan")
    cutoff_freq = float("nan")
    if fit_line is not None and np.isfinite(floor_y) and floor_y > 0 and fit_line[0] != 0.0:
        slope, intercept = fit_line
        xlog = (math.log10(floor_y) - intercept) / slope
        cutoff_freq = 10.0 ** xlog
        if not (np.isfinite(cutoff_freq) and cutoff_freq > 0):
            cutoff_freq = float("nan")
    res_full_nm = float("nan")
    res_half_nm = float("nan")
    if np.isfinite(cutoff_freq) and cutoff_freq > 0:
        res_full_nm = 1000.0 / cutoff_freq
        res_half_nm = 500.0 / cutoff_freq
    summary = {
        "roi_source": "annular_band_of_object_crop_full",
        "center_um": [float(cx_m * 1e6), float(cz_m * 1e6)],
        "annulus_rmin_um": rmin_um,
        "annulus_rmax_um": rmax_um,
        "pixel_size_nm": pixel_size_m * 1e9,
        "nyquist_cycles_per_um": nyq,
        "fit_band_cycles_per_um": [fit_lo, fit_hi],
        "floor_band_fraction_of_nyq": [floor_lo_frac, floor_hi_frac],
        "cutoff_freq_cycles_per_um": cutoff_freq,
        "resolution_full_period_nm": res_full_nm,
        "resolution_half_period_nm": res_half_nm,
        "phase_unwrap": bool(scfg.get("phase_unwrap", True)),
        "detrend_mode": str(scfg.get("detrend_mode", "quadratic")),
        "note": "Quantitative star-aware PSD based on annular-band phase after unwrap + detrend + apodization.",
    }
    save_json(out_dir / "star_aware_psd_summary.json", summary)
    if bool(scfg.get("save_h5", True)):
        with h5py.File(out_dir / "star_aware_psd_curve.h5", "w") as hf:
            hf.create_dataset("freq_cycles_per_um", data=freq)
            hf.create_dataset("psd", data=psd)
            hf.create_dataset("counts_per_bin", data=counts)
            hf.attrs["cutoff_freq_cycles_per_um"] = cutoff_freq if np.isfinite(cutoff_freq) else np.nan
    if bool(scfg.get("save_mat", True)):
        _savemat_robust(out_dir / "star_aware_psd_curve.mat", {
            "freq_cycles_per_um": freq,
            "psd": psd,
            "counts_per_bin": counts,
        })
    if bool(scfg.get("save_png", True)):
        title = "Star-aware phase PSD"
        if np.isfinite(res_full_nm):
            title += f" = {res_full_nm:.1f} nm full period"
        else:
            title += " (no finite cutoff)"
        _res_plot_psd(out_dir / "star_aware_psd_plot.png", freq, psd, title=title, fit_line=fit_line, floor_y=floor_y, cutoff_freq=cutoff_freq, x_axis="full_period_nm")
        lo, hi = _res_robust_minmax(phase, 1.0, 99.0)
        _res_save_roi_png(out_dir / "star_aware_psd_roi.png", phase, x_m, z_m, vmin=lo, vmax=hi, title="ROI used for star-aware phase PSD", overlay=ann)
    return summary


def _radial_psd_fallback(img: np.ndarray, pixel_size_m: float, nbins: int, min_samples_per_bin: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(img, dtype=np.float64)
    arr = arr - float(np.mean(arr))
    F = fft2c(arr)
    P = np.abs(F) ** 2
    nz, nx = arr.shape
    fy = np.fft.fftshift(np.fft.fftfreq(nz, d=pixel_size_m)) * 1e-6
    fx = np.fft.fftshift(np.fft.fftfreq(nx, d=pixel_size_m)) * 1e-6
    FX, FY = np.meshgrid(fx, fy, indexing="xy")
    FR = np.sqrt(FX * FX + FY * FY)
    fmax = min(np.max(np.abs(fx)), np.max(np.abs(fy)))
    edges = np.linspace(0.0, fmax, int(nbins) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    which = np.digitize(FR.ravel(), edges) - 1
    prof = np.full(centers.shape, np.nan, dtype=np.float64)
    counts = np.zeros(centers.shape, dtype=np.int64)
    flatP = P.ravel()
    for i in range(centers.size):
        sel = which == i
        n = int(np.count_nonzero(sel))
        counts[i] = n
        if n >= int(min_samples_per_bin):
            prof[i] = np.mean(flatP[sel])
    return centers, prof, counts


def _res_fit_loglog_line(freq: np.ndarray, psd: np.ndarray) -> tuple[float, float] | None:
    m = np.isfinite(freq) & np.isfinite(psd) & (freq > 0) & (psd > 0)
    if np.count_nonzero(m) < 6:
        return None
    x = np.log10(np.asarray(freq[m], dtype=np.float64))
    y = np.log10(np.asarray(psd[m], dtype=np.float64))
    try:
        slope, intercept, _, _ = theilslopes(y, x)
    except Exception:
        slope, intercept, _, _, _ = linregress(x, y)
    return float(slope), float(intercept)


def _res_run_spoke_contrast(cfg: dict[str, Any], out_dir: Path, obj_crop: np.ndarray, x_m: np.ndarray, z_m: np.ndarray) -> dict[str, Any]:
    scfg = cfg["analysis"].get("spoke_contrast", {})
    if not bool(scfg.get("enabled", True)):
        return {}
    n_star = int(scfg.get("n_star", 36))
    cx_m, cz_m = _res_get_center_m(x_m, z_m, cfg)
    phase = _res_preprocess_phase(obj_crop, x_m, z_m, unwrap=True, detrend_mode="quadratic")
    lo_p, hi_p = map(float, cfg["analysis"].get("resolution_robust_shift_percentiles", [1.0, 99.0]))
    phase_shifted = _res_normalize_01_percentile(phase, lo_p, hi_p)
    if scfg.get("radius_range_um", None) in {None, "", "null"}:
        rmin_um, rmax_um = _res_infer_annulus_from_period_range(n_star, list(scfg.get("period_range_full_nm", [300.0, 2500.0])))
        crop_half = min(abs(x_m[0] - cx_m), abs(x_m[-1] - cx_m), abs(z_m[0] - cz_m), abs(z_m[-1] - cz_m)) * 1e6
        rmax_um = min(rmax_um, 0.95 * crop_half)
    else:
        rmin_um, rmax_um = map(float, scfg["radius_range_um"])
    n_radii = int(scfg.get("n_radii", 400))
    radii_um = np.linspace(rmin_um, rmax_um, n_radii)
    qlo, qhi = map(float, scfg.get("quantiles", [10.0, 90.0]))
    contrast = np.full(n_radii, np.nan, dtype=np.float64)
    harmonic_vis = np.full(n_radii, np.nan, dtype=np.float64)
    n_theta = int(scfg.get("n_theta", 2048))
    for i, r_um in enumerate(radii_um):
        prof = _res_line_sample_circle(phase_shifted, x_m, z_m, cx_m, cz_m, r_um * 1e-6, n_theta)
        prof = prof[np.isfinite(prof)]
        if prof.size < max(64, n_theta // 4):
            continue
        i_lo = float(np.percentile(prof, qlo))
        i_hi = float(np.percentile(prof, qhi))
        contrast[i] = (i_hi - i_lo) / max(i_hi + i_lo, 1e-12)
        prof_c = prof - float(np.mean(prof))
        F = np.fft.rfft(prof_c)
        k = min(n_star, F.size - 1)
        dc = float(np.mean(prof))
        harmonic_vis[i] = 2.0 * np.abs(F[k]) / max(prof.size * max(dc, 1e-12), 1e-12)
    smooth_w = int(scfg.get("smooth_window", 11))
    poly = int(scfg.get("smooth_polyorder", 2))
    if smooth_w % 2 == 0:
        smooth_w += 1
    if smooth_w >= 5 and smooth_w < n_radii:
        fill = np.nanmedian(contrast[np.isfinite(contrast)]) if np.any(np.isfinite(contrast)) else 0.0
        contrast_s = savgol_filter(np.nan_to_num(contrast, nan=fill), smooth_w, poly, mode="interp")
    else:
        contrast_s = np.asarray(contrast)
    thr = float(scfg.get("threshold_michelson", 0.12))
    min_consecutive = max(1, int(scfg.get("min_consecutive", 5)))
    first_idx = None
    good = np.isfinite(contrast_s) & (contrast_s >= thr)
    run = 0
    for i, ok in enumerate(good):
        run = run + 1 if ok else 0
        if run >= min_consecutive:
            first_idx = i - min_consecutive + 1
            break
    res_full_nm = float("nan")
    res_half_nm = float("nan")
    r_cross_um = float("nan")
    if first_idx is not None:
        r_cross_um = float(radii_um[first_idx])
        res_full_nm = float(_res_circle_period_nm(r_cross_um, n_star))
        res_half_nm = 0.5 * res_full_nm
    summary = {
        "center_um": [float(cx_m * 1e6), float(cz_m * 1e6)],
        "n_star": n_star,
        "radius_range_um": [rmin_um, rmax_um],
        "threshold_michelson": thr,
        "min_consecutive": min_consecutive,
        "crossing_radius_um": r_cross_um,
        "resolution_full_period_nm": res_full_nm,
        "resolution_half_period_nm": res_half_nm,
        "note": "Resolution is defined as the first sustained Michelson-contrast crossing from the center outward.",
    }
    save_json(out_dir / "spoke_contrast_summary.json", summary)
    full_period_nm = _res_circle_period_nm(radii_um, n_star)
    if bool(scfg.get("save_h5", True)):
        with h5py.File(out_dir / "spoke_contrast_curve.h5", "w") as hf:
            hf.create_dataset("radii_um", data=radii_um)
            hf.create_dataset("full_period_nm", data=full_period_nm)
            hf.create_dataset("contrast", data=contrast)
            hf.create_dataset("contrast_smooth", data=contrast_s)
            hf.create_dataset("harmonic_visibility", data=harmonic_vis)
    if bool(scfg.get("save_mat", True)):
        _savemat_robust(out_dir / "spoke_contrast_curve.mat", {
            "radii_um": radii_um,
            "full_period_nm": full_period_nm,
            "contrast": contrast,
            "contrast_smooth": contrast_s,
            "harmonic_visibility": harmonic_vis,
        })
    if bool(scfg.get("save_png", True)):
        title = "Siemens-star spoke contrast (phase)"
        if np.isfinite(res_full_nm):
            title += f" = {res_full_nm:.1f} nm full period"
        else:
            title += " (no finite cutoff)"
        _res_plot_contrast(out_dir / "spoke_contrast_plot.png", radii_um, full_period_nm, contrast, contrast_s, thr, res_full_nm if np.isfinite(res_full_nm) else None, title)
        overlay = np.zeros_like(phase_shifted)
        if np.isfinite(r_cross_um):
            overlay = _res_build_annulus_mask(x_m, z_m, cx_m, cz_m, max(0.0, (r_cross_um - 0.15)) * 1e-6, (r_cross_um + 0.15) * 1e-6, 0.04e-6)
        _res_save_roi_png(out_dir / "spoke_contrast_overlay.png", phase_shifted, x_m, z_m, vmin=0.0, vmax=1.0, title="Siemens-star spoke-contrast overlay", overlay=overlay)
    return summary


def _res_choose_headline(star_psd: dict[str, Any] | None, spoke: dict[str, Any] | None, frc: dict[str, Any] | None, pref: list[str]) -> dict[str, Any]:
    metric_to_val = {
        "spoke_contrast": float(spoke.get("resolution_full_period_nm", np.nan)) if spoke else float("nan"),
        "star_aware_psd": float(star_psd.get("resolution_full_period_nm", np.nan)) if star_psd else float("nan"),
        "frc": float(frc.get("resolution_full_period_nm", np.nan)) if frc else float("nan"),
    }
    chosen = None
    val = float("nan")
    for key in pref:
        v = metric_to_val.get(str(key), float("nan"))
        if np.isfinite(v) and v > 0:
            chosen = str(key)
            val = float(v)
            break
    if chosen is None:
        return {"chosen_metric": None, "headline_full_period_nm": float("nan"), "headline_half_period_nm": float("nan")}
    return {"chosen_metric": chosen, "headline_full_period_nm": val, "headline_half_period_nm": 0.5 * val}


def run_resolution_headline_suite(
    cfg: dict[str, Any],
    out_dir: Path,
    diag_dir: Path,
    object_est: np.ndarray,
    object_x_m: np.ndarray,
    object_z_m: np.ndarray,
    crop_slices: tuple[slice, slice],
    overview_psd_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    analysis_cfg = cfg.get("analysis", {})
    rcfg = analysis_cfg.get("headline_resolution", {}) or {}
    cz, cx = crop_slices
    obj_crop = np.asarray(object_est[cz, cx])
    x_crop = np.asarray(object_x_m[cx], dtype=np.float64)
    z_crop = np.asarray(object_z_m[cz], dtype=np.float64)
    star_psd = _res_run_star_aware_psd(cfg, out_dir, obj_crop, x_crop, z_crop) if bool(analysis_cfg.get("star_aware_psd", {}).get("enabled", True)) else {}
    spoke = _res_run_spoke_contrast(cfg, out_dir, obj_crop, x_crop, z_crop) if bool(analysis_cfg.get("spoke_contrast", {}).get("enabled", True)) else {}
    headline = _res_choose_headline(star_psd, spoke, None, list(rcfg.get("method_preference", ["spoke_contrast", "star_aware_psd", "frc"])))
    summary = {
        "headline": headline,
        "overview_psd": overview_psd_summary,
        "star_aware_psd": star_psd,
        "spoke_contrast": spoke,
    }
    if bool(rcfg.get("save_summary_json", True)):
        save_json(out_dir / "resolution_headline_summary.json", summary)
    if bool(rcfg.get("write_overlay_png", True)):
        _res_save_headline_overlay(diag_dir / str(rcfg.get("overlay_filename", "object_final_resolution_overlay.png")), obj_crop, x_crop, z_crop, headline, star_psd, spoke)
    return summary

# -----------------------------------------------------------------------------
# FRC
# -----------------------------------------------------------------------------
def read_reconstruction_h5(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as hf:
        if "object_crop_real" in hf and "object_crop_imag" in hf:
            obj = hf["object_crop_real"][()] + 1j * hf["object_crop_imag"][()]
            x_m = hf["object_crop_x_m"][()]
            z_m = hf["object_crop_z_m"][()]
        else:
            obj = hf["object_real"][()] + 1j * hf["object_imag"][()]
            x_m = hf["object_x_m"][()]
            z_m = hf["object_z_m"][()]
        illum = hf["illumination_map"][()] if "illumination_map" in hf else np.ones_like(obj, dtype=np.float32)
    return obj, illum, x_m, z_m


def align_complex_objects(ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
    ref_img = 1.0 - np.abs(ref)
    mov_img = 1.0 - np.abs(mov)
    if phase_cross_correlation is not None:
        shift, _, _ = phase_cross_correlation(ref_img, mov_img, upsample_factor=10)
        mov_shifted = ndi.fourier_shift(sfft.fftn(mov), shift)
        mov_aligned = sfft.ifftn(mov_shifted)
    else:
        corr = sfft.ifftn(sfft.fftn(ref_img) * np.conj(sfft.fftn(mov_img)))
        iz, ix = np.unravel_index(np.argmax(np.abs(corr)), corr.shape)
        shift = np.array([iz, ix], dtype=np.float64)
        for d, n in enumerate(ref_img.shape):
            if shift[d] > n // 2:
                shift[d] -= n
        mov_shifted = ndi.fourier_shift(sfft.fftn(mov), shift)
        mov_aligned = sfft.ifftn(mov_shifted)
    phase = np.angle(np.sum(ref * np.conj(mov_aligned)))
    mov_aligned *= np.exp(1j * phase)
    return np.asarray(mov_aligned)


def pick_frc_channel(obj_a: np.ndarray, obj_b: np.ndarray, mode: str, phase_amp_threshold: float, phase_unwrap: bool) -> tuple[str, np.ndarray, np.ndarray]:
    key = str(mode).lower()
    amp_a = 1.0 - np.abs(obj_a)
    amp_b = 1.0 - np.abs(obj_b)

    def get_phase(obj: np.ndarray) -> np.ndarray:
        ph = np.angle(obj)
        if phase_unwrap and skimage_unwrap_phase is not None:
            try:
                ph = skimage_unwrap_phase(ph)
            except Exception:
                pass
        return ph

    if key == "amplitude":
        return "amplitude", amp_a, amp_b
    if key == "phase":
        return "phase", get_phase(obj_a), get_phase(obj_b)
    if key != "auto":
        raise ValueError(f"unsupported frc_channel: {mode}")

    ph_a = get_phase(obj_a)
    ph_b = get_phase(obj_b)
    phase_std = float(0.5 * (np.std(ph_a) + np.std(ph_b)))
    amp_std = float(0.5 * (np.std(amp_a) + np.std(amp_b)))
    if phase_std > float(phase_amp_threshold) and phase_std >= 0.25 * amp_std:
        return "phase", ph_a, ph_b
    return "amplitude", amp_a, amp_b


def frc_threshold_curve(n_per_ring: np.ndarray, mode: str) -> np.ndarray:
    mode = str(mode).lower()
    n = np.maximum(np.asarray(n_per_ring, dtype=np.float64), 1.0)
    if mode in {"1/7", "1-7", "one-seventh", "one_seventh"}:
        return np.full_like(n, 1.0 / 7.0)
    if mode in {"one-bit", "one_bit", "1bit", "1-bit"}:
        return (0.5 + 2.4142 / np.sqrt(n)) / (1.5 + 1.4142 / np.sqrt(n))
    if mode in {"half-bit", "half_bit", "1/2bit", "halfbit"}:
        return (0.2071 + 1.9102 / np.sqrt(n)) / (1.2071 + 0.9102 / np.sqrt(n))
    raise ValueError(f"unsupported FRC threshold mode: {mode}")


def _frc_sustained_cutoff_index(freq: np.ndarray, frc: np.ndarray, thr: np.ndarray, rule_cfg: dict[str, Any] | None) -> int | None:
    cfg = rule_cfg or {}
    mode = str(cfg.get("mode", "sustained_downcrossing")).lower()
    if mode in {"first_crossing", "legacy"}:
        for i in range(1, frc.size):
            if np.isfinite(frc[i]) and np.isfinite(thr[i]) and frc[i] < thr[i]:
                return int(i)
        return None
    full_nm = np.where(np.isfinite(freq) & (freq > 0), 1e9 / freq, np.nan)
    d = np.asarray(frc - thr, dtype=np.float64)
    valid = np.isfinite(d) & np.isfinite(full_nm)
    min_nm = float(cfg.get("min_full_period_nm_search", 250.0))
    max_nm = float(cfg.get("max_full_period_nm_search", 5000.0))
    valid &= (full_nm >= min_nm) & (full_nm <= max_nm)
    ignore_first = int(cfg.get("ignore_first_bins", 3))
    if d.size:
        valid[:ignore_first] = False
    idx = np.where(valid)[0]
    if idx.size < 8:
        return None
    d_s = d.copy()
    win = int(cfg.get("smooth_window", 9))
    poly = int(cfg.get("smooth_polyorder", 2))
    if win % 2 == 0:
        win += 1
    if win >= 5 and win < idx.size:
        arr = d_s[idx]
        try:
            d_s[idx] = savgol_filter(arr, win, min(poly, win - 1), mode="interp")
        except Exception:
            pass
    peak_margin = float(cfg.get("require_peak_margin", 0.05))
    peak_rel = int(np.argmax(d_s[idx]))
    peak_idx = int(idx[peak_rel])
    if not np.isfinite(d_s[peak_idx]) or d_s[peak_idx] <= peak_margin:
        return None
    sustain = max(2, int(cfg.get("sustain_bins", 4)))
    for i in range(peak_idx + 1, d_s.size - sustain + 1):
        if not valid[i]:
            continue
        seg = d_s[i:i+sustain]
        if np.all(np.isfinite(seg)) and np.all(seg < 0):
            return int(i)
    return None


def compute_frc_curve(img1: np.ndarray, img2: np.ndarray, pixel_size_m: float, threshold_mode: str, rule_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    a = np.asarray(img1, dtype=np.float64)
    b = np.asarray(img2, dtype=np.float64)
    a -= np.mean(a)
    b -= np.mean(b)
    f1 = fft2c(a)
    f2 = fft2c(b)

    nz, nx = a.shape
    yy, xx = np.indices((nz, nx), dtype=np.float64)
    cy = (nz - 1) / 2.0
    cx = (nx - 1) / 2.0
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_int = rr.astype(np.int32)
    r_max = min(nz, nx) // 2

    frc = np.full(r_max, np.nan, dtype=np.float64)
    freq = np.full(r_max, np.nan, dtype=np.float64)
    counts = np.zeros(r_max, dtype=np.int64)
    for r in range(1, r_max):
        sel = r_int == r
        n = int(np.count_nonzero(sel))
        counts[r] = n
        if n == 0:
            continue
        num = np.sum(f1[sel] * np.conj(f2[sel]))
        den = np.sqrt(np.sum(np.abs(f1[sel]) ** 2) * np.sum(np.abs(f2[sel]) ** 2))
        frc[r] = np.abs(num) / max(np.abs(den), 1e-30)
        freq[r] = r / (max(nx, nz) * pixel_size_m)

    thr = frc_threshold_curve(counts, threshold_mode)
    cutoff_idx = _frc_sustained_cutoff_index(freq, frc, thr, rule_cfg)

    res_half_period_nm = float("nan")
    res_full_period_nm = float("nan")
    cutoff_freq = float("nan")
    if cutoff_idx is not None and np.isfinite(freq[cutoff_idx]) and freq[cutoff_idx] > 0:
        cutoff_freq = float(freq[cutoff_idx])
        res_half_period_nm = 1e9 / (2.0 * cutoff_freq)
        res_full_period_nm = 1e9 / cutoff_freq

    return {
        "frc": frc,
        "freq_lp_per_m": freq,
        "threshold": thr,
        "counts_per_ring": counts,
        "cutoff_idx": cutoff_idx,
        "cutoff_freq_lp_per_m": cutoff_freq,
        "resolution_half_period_nm": res_half_period_nm,
        "resolution_full_period_nm": res_full_period_nm,
    }


def save_frc_outputs(out_dir: Path, frc_result: dict[str, Any], channel: str, pixel_size_m: float, title_suffix: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        out_dir / "frc_summary.json",
        {
            "channel": channel,
            "pixel_size_nm": pixel_size_m * 1e9,
            "resolution_half_period_nm": frc_result["resolution_half_period_nm"],
            "resolution_full_period_nm": frc_result["resolution_full_period_nm"],
            "cutoff_idx": frc_result["cutoff_idx"],
            "cutoff_freq_lp_per_m": frc_result["cutoff_freq_lp_per_m"],
        },
    )
    with h5py.File(out_dir / "frc_curve.h5", "w") as hf:
        hf.create_dataset("frc", data=frc_result["frc"])
        hf.create_dataset("freq_lp_per_m", data=frc_result["freq_lp_per_m"])
        hf.create_dataset("threshold", data=frc_result["threshold"])
        hf.create_dataset("counts_per_ring", data=frc_result["counts_per_ring"])
        hf.attrs["channel"] = channel
        hf.attrs["resolution_half_period_nm"] = frc_result["resolution_half_period_nm"]
        hf.attrs["resolution_full_period_nm"] = frc_result["resolution_full_period_nm"]

    freq = np.asarray(frc_result["freq_lp_per_m"], dtype=np.float64)
    x_full_nm = np.where(np.isfinite(freq) & (freq > 0), 1e9 / freq, np.nan)
    fig, ax = plt.subplots(figsize=(6.7, 4.8), constrained_layout=True)
    ax.plot(x_full_nm, frc_result["frc"], label="FRC")
    ax.plot(x_full_nm, frc_result["threshold"], label="threshold")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Full-period resolution [nm]")
    ax.set_ylabel("Correlation")
    rfull = frc_result["resolution_full_period_nm"]
    if np.isfinite(rfull):
        ax.set_title(f"FRC ({channel}) – {title_suffix} = {rfull:.1f} nm full period")
        ax.axvline(rfull, color="r", ls="--", lw=1.0)
        ax.text(rfull, 0.08, f"{rfull:.1f} nm", rotation=90, va="bottom", ha="right")
    else:
        ax.set_title(f"FRC ({channel}) – {title_suffix} (no finite cutoff)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(out_dir / "frc_plot.png", dpi=150)
    plt.close(fig)
    return out_dir / "frc_summary.json"

def _axis_step(axis: np.ndarray) -> float:
    axis = np.asarray(axis, dtype=np.float64)
    if axis.size < 2:
        raise ValueError("axis must have at least two points")
    return float(np.mean(np.diff(axis)))


def _overlap_indices_from_axes(axis_a: np.ndarray, axis_b: np.ndarray, min_overlap_samples_axis: int = 16) -> tuple[np.ndarray, np.ndarray]:
    axis_a = np.asarray(axis_a, dtype=np.float64)
    axis_b = np.asarray(axis_b, dtype=np.float64)
    if axis_a.size < 2 or axis_b.size < 2:
        raise ValueError("axes must each have at least two points")
    dx = min(abs(_axis_step(axis_a)), abs(_axis_step(axis_b)))
    tol = max(dx * 0.25, 1e-15)
    key_a = np.round(axis_a / tol).astype(np.int64)
    key_b = np.round(axis_b / tol).astype(np.int64)
    _, ia, ib = np.intersect1d(key_a, key_b, assume_unique=False, return_indices=True)
    if ia.size < int(min_overlap_samples_axis):
        raise ValueError("not enough exact overlapping samples between reconstruction axes for FRC")
    return ia, ib


def _interp_complex_regular(obj: np.ndarray, x_src: np.ndarray, z_src: np.ndarray, x_tgt: np.ndarray, z_tgt: np.ndarray, order: int = 1) -> np.ndarray:
    x_src = np.asarray(x_src, dtype=np.float64)
    z_src = np.asarray(z_src, dtype=np.float64)
    x_tgt = np.asarray(x_tgt, dtype=np.float64)
    z_tgt = np.asarray(z_tgt, dtype=np.float64)
    dx = _axis_step(x_src)
    dz = _axis_step(z_src)
    x_idx = (x_tgt - x_src[0]) / dx
    z_idx = (z_tgt - z_src[0]) / dz
    ZZ, XX = np.meshgrid(z_idx, x_idx, indexing="ij")
    coords = np.vstack([ZZ.ravel(), XX.ravel()])
    re = ndi.map_coordinates(np.real(obj), coords, order=int(order), mode="nearest").reshape((z_tgt.size, x_tgt.size))
    im = ndi.map_coordinates(np.imag(obj), coords, order=int(order), mode="nearest").reshape((z_tgt.size, x_tgt.size))
    return re + 1j * im


def _resample_objects_to_physical_overlap(
    obj_a: np.ndarray, x_a: np.ndarray, z_a: np.ndarray,
    obj_b: np.ndarray, x_b: np.ndarray, z_b: np.ndarray,
    *,
    pixel_mode: str = "coarser",
    min_overlap_samples_axis: int = 16,
    interpolation_order: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_a = np.asarray(x_a, dtype=np.float64)
    z_a = np.asarray(z_a, dtype=np.float64)
    x_b = np.asarray(x_b, dtype=np.float64)
    z_b = np.asarray(z_b, dtype=np.float64)
    x0 = max(float(np.min(x_a)), float(np.min(x_b)))
    x1 = min(float(np.max(x_a)), float(np.max(x_b)))
    z0 = max(float(np.min(z_a)), float(np.min(z_b)))
    z1 = min(float(np.max(z_a)), float(np.max(z_b)))
    if not (x1 > x0 and z1 > z0):
        raise ValueError("reconstructions have no physical overlap for FRC")

    dx_a = abs(_axis_step(x_a))
    dx_b = abs(_axis_step(x_b))
    dz_a = abs(_axis_step(z_a))
    dz_b = abs(_axis_step(z_b))
    mode = str(pixel_mode).lower()
    if mode == "finer":
        dx_use = min(dx_a, dx_b)
        dz_use = min(dz_a, dz_b)
    elif mode == "mean":
        dx_use = 0.5 * (dx_a + dx_b)
        dz_use = 0.5 * (dz_a + dz_b)
    else:
        dx_use = max(dx_a, dx_b)
        dz_use = max(dz_a, dz_b)

    nx = int(math.floor((x1 - x0) / dx_use)) + 1
    nz = int(math.floor((z1 - z0) / dz_use)) + 1
    if nx < int(min_overlap_samples_axis) or nz < int(min_overlap_samples_axis):
        raise ValueError("not enough physical overlap samples between reconstruction axes for FRC")

    x_use = x0 + np.arange(nx, dtype=np.float64) * dx_use
    z_use = z0 + np.arange(nz, dtype=np.float64) * dz_use
    obj_a_r = _interp_complex_regular(obj_a, x_a, z_a, x_use, z_use, order=interpolation_order)
    obj_b_r = _interp_complex_regular(obj_b, x_b, z_b, x_use, z_use, order=interpolation_order)
    return obj_a_r, obj_b_r, x_use, z_use, np.asarray([nz, nx], dtype=np.int64)


def _crop_objects_to_common_overlap(
    obj_a: np.ndarray, x_a: np.ndarray, z_a: np.ndarray,
    obj_b: np.ndarray, x_b: np.ndarray, z_b: np.ndarray,
    *,
    min_overlap_samples_axis: int = 16,
    allow_resample: bool = True,
    pixel_mode: str = "coarser",
    interpolation_order: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    try:
        ix_a, ix_b = _overlap_indices_from_axes(x_a, x_b, min_overlap_samples_axis=min_overlap_samples_axis)
        iz_a, iz_b = _overlap_indices_from_axes(z_a, z_b, min_overlap_samples_axis=min_overlap_samples_axis)
        obj_a_c = obj_a[np.ix_(iz_a, ix_a)]
        obj_b_c = obj_b[np.ix_(iz_b, ix_b)]
        x_c = np.asarray(x_a[ix_a], dtype=np.float64)
        z_c = np.asarray(z_a[iz_a], dtype=np.float64)
        if obj_a_c.shape != obj_b_c.shape:
            raise ValueError(f"common-overlap crop mismatch for FRC: {obj_a_c.shape} vs {obj_b_c.shape}")
        meta = {
            "overlap_mode": "exact_axis_intersection",
            "resampled": False,
        }
        return obj_a_c, obj_b_c, x_c, z_c, np.asarray([len(iz_a), len(ix_a)], dtype=np.int64), meta
    except Exception as exc:
        if not allow_resample:
            raise
        obj_a_r, obj_b_r, x_use, z_use, overlap_shape = _resample_objects_to_physical_overlap(
            obj_a, x_a, z_a, obj_b, x_b, z_b,
            pixel_mode=pixel_mode,
            min_overlap_samples_axis=min_overlap_samples_axis,
            interpolation_order=interpolation_order,
        )
        meta = {
            "overlap_mode": "physical_overlap_resampled",
            "resampled": True,
            "resample_reason": str(exc),
            "target_pixel_mode": str(pixel_mode),
            "interpolation_order": int(interpolation_order),
        }
        return obj_a_r, obj_b_r, x_use, z_use, overlap_shape, meta


def _read_reconstruction_for_frc(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as hf:
        use_full = False
        if "object_real" in hf and "object_imag" in hf and "object_x_m" in hf and "object_z_m" in hf:
            try:
                use_full = bool(hf.attrs.get("common_canvas_enabled", False))
            except Exception:
                use_full = False
        if use_full:
            obj = hf["object_real"][()] + 1j * hf["object_imag"][()]
            x_m = hf["object_x_m"][()]
            z_m = hf["object_z_m"][()]
        elif "object_crop_real" in hf and "object_crop_imag" in hf:
            obj = hf["object_crop_real"][()] + 1j * hf["object_crop_imag"][()]
            x_m = hf["object_crop_x_m"][()]
            z_m = hf["object_crop_z_m"][()]
        else:
            obj = hf["object_real"][()] + 1j * hf["object_imag"][()]
            x_m = hf["object_x_m"][()]
            z_m = hf["object_z_m"][()]
    return obj, x_m, z_m


def compute_half_dataset_frc(cfg: dict[str, Any], recon_a: Path, recon_b: Path, out_root: Path) -> Path:
    obj_a, x_a, z_a = _read_reconstruction_for_frc(recon_a)
    obj_b, x_b, z_b = _read_reconstruction_for_frc(recon_b)

    analysis_cfg = cfg["analysis"]
    frc_overlap_cfg = analysis_cfg.get("frc_overlap_resampling", {}) or {}
    obj_a_use, obj_b_use, x_use, z_use, overlap_shape, overlap_meta = _crop_objects_to_common_overlap(
        obj_a, x_a, z_a, obj_b, x_b, z_b,
        min_overlap_samples_axis=int(frc_overlap_cfg.get("min_overlap_samples_axis", 16)),
        allow_resample=bool(frc_overlap_cfg.get("enabled", True)),
        pixel_mode=str(frc_overlap_cfg.get("target_pixel_size_mode", "coarser")),
        interpolation_order=int(frc_overlap_cfg.get("interpolation_order", 1)),
    )
    obj_b_aligned = align_complex_objects(obj_a_use, obj_b_use)

    channel = str(analysis_cfg.get("frc_channel", "auto")).lower()
    if channel == "auto":
        channel = "phase"
    if channel == "amplitude":
        img_a = 1.0 - np.abs(obj_a_use)
        img_b = 1.0 - np.abs(obj_b_aligned)
    else:
        unwrap = bool(analysis_cfg.get("phase_unwrap", True))
        detrend = str(analysis_cfg.get("frc_detrend_mode", "quadratic"))
        img_a = _res_preprocess_phase(obj_a_use, x_use, z_use, unwrap=unwrap, detrend_mode=detrend)
        img_b = _res_preprocess_phase(obj_b_aligned, x_use, z_use, unwrap=unwrap, detrend_mode=detrend)
    win = _res_make_2d_window(img_a.shape, str(analysis_cfg.get("frc_window", "tukey")), float(analysis_cfg.get("frc_tukey_alpha", 0.25)))
    img_a = img_a * win
    img_b = img_b * win

    pixel_size_m = float(np.mean(np.diff(x_use)))
    frc_result = compute_frc_curve(
        img_a, img_b, pixel_size_m=pixel_size_m,
        threshold_mode=str(analysis_cfg.get("frc_threshold", "half-bit")),
        rule_cfg=analysis_cfg.get("frc_cutoff_rule", {}),
    )
    out_dir = out_root / "frc_half_AB"
    title = "half A/B (full object-crop overlap)"
    if overlap_meta.get("resampled", False):
        title += " – resampled"
    out_path = save_frc_outputs(out_dir, frc_result, channel, pixel_size_m, title_suffix=title)

    summary_path = out_dir / "frc_summary.json"
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    data["roi_source"] = "full_object_crop_overlap"
    data["overlap_shape"] = [int(overlap_shape[0]), int(overlap_shape[1])]
    data["x_overlap_um"] = [float(x_use[0] * 1e6), float(x_use[-1] * 1e6)]
    data["z_overlap_um"] = [float(z_use[0] * 1e6), float(z_use[-1] * 1e6)]
    data["frc_window"] = str(analysis_cfg.get("frc_window", "tukey"))
    data["frc_detrend_mode"] = str(analysis_cfg.get("frc_detrend_mode", "quadratic"))
    data["frc_cutoff_rule"] = analysis_cfg.get("frc_cutoff_rule", {})
    data.update(overlap_meta)
    save_json(summary_path, data)
    return out_path

# -----------------------------------------------------------------------------
# High-level runner
# -----------------------------------------------------------------------------
def resolve_paths(cfg: dict[str, Any], cfg_path: Path) -> dict[str, Path | None]:
    base = Path(cfg["input"].get("data_root", "."))
    if not base.is_absolute():
        base = (cfg_path.parent / base).resolve()

    def maybe(name: str) -> Path | None:
        value = cfg["input"].get(name)
        if value in {None, "", "null"}:
            return None
        p = Path(value)
        if not p.is_absolute():
            p = (base / p).resolve()
        return p

    return {
        "data_root": base,
        "positions_tsv": maybe("positions_tsv"),
        "probe_h5": maybe("probe_h5"),
        "open_beam_h5": maybe("open_beam_h5"),
        "used_config_yaml": maybe("used_config_yaml"),
        "simulation_summary_json": maybe("simulation_summary_json"),
        "recommended_bad_positions_txt": maybe("recommended_bad_positions_txt"),
        "position_instability_summary_tsv": maybe("position_instability_summary_tsv"),
        "stability_timeline_tsv": maybe("stability_timeline_tsv"),
    }


def apply_dataset_override(cfg: dict[str, Any], dataset_name: str) -> dict[str, Any]:
    overrides = cfg.get("dataset_overrides", {}) or {}
    ds_override = overrides.get(dataset_name)
    if isinstance(ds_override, dict):
        return deep_update(cfg, ds_override)
    return cfg


def run(cfg_path: Path, datasets_override: list[str] | None = None) -> list[Path]:
    cfg_user = load_yaml(cfg_path)
    cfg_base = deep_update(DEFAULT_CONFIG, cfg_user)
    paths = resolve_paths(cfg_base, cfg_path)

    positions_path = paths["positions_tsv"]
    if positions_path is None or not positions_path.exists():
        raise FileNotFoundError("positions.tsv is required")
    positions_all = load_positions_tsv(positions_path)

    used_cfg = load_yaml(paths["used_config_yaml"]) if paths["used_config_yaml"] and paths["used_config_yaml"].exists() else None
    summary = load_json(paths["simulation_summary_json"]) if paths["simulation_summary_json"] and paths["simulation_summary_json"].exists() else None

    probe_x = probe_z = None
    if paths["probe_h5"] and paths["probe_h5"].exists():
        _, probe_x, probe_z, _ = load_probe_h5(paths["probe_h5"])

    geometry = infer_geometry(cfg_base, used_cfg, summary, probe_x, probe_z)
    bad_positions = load_bad_positions(cfg_base, paths["recommended_bad_positions_txt"], summary)
    instability_init = load_position_instability_init(cfg_base, paths["position_instability_summary_tsv"], paths["stability_timeline_tsv"])

    # Build a common object canvas/crop so full and half datasets land on the same physical grid.
    common_canvas_info: dict[str, Any] | None = None
    ccfg = cfg_base.get("common_canvas", {}) or {}
    if bool(ccfg.get("enabled", True)):
        positions_ref = [p for p in positions_all if p.file_idx not in bad_positions] if bool(ccfg.get("use_filtered_nominal_positions", True)) else list(positions_all)
        if probe_x is not None and probe_z is not None and paths["probe_h5"] and paths["probe_h5"].exists():
            probe_ref, probe_x_ref, probe_z_ref, _ = load_probe_h5(paths["probe_h5"])
            probe_intensity_ref = np.abs(probe_ref) ** 2
            common_canvas_info = build_common_canvas_info(cfg_base, positions_ref, probe_x_ref, probe_z_ref, probe_intensity_ref)
        else:
            det_nx = geometry.detector_pixels_x * geometry.detector_oversample
            det_nz = geometry.detector_pixels_z * geometry.detector_oversample
            dx = geometry.sample_pixel_m
            probe_x_ref = (np.arange(det_nx) - det_nx // 2) * dx
            probe_z_ref = (np.arange(det_nz) - det_nz // 2) * dx
            yy, xx = np.meshgrid(probe_z_ref, probe_x_ref, indexing="ij")
            sigma = 0.25 * max(abs(probe_x_ref[-1]), abs(probe_z_ref[-1]))
            probe_intensity_ref = np.exp(-(yy**2 + xx**2) / max(2*sigma*sigma, 1e-30))
            common_canvas_info = build_common_canvas_info(cfg_base, positions_ref, probe_x_ref, probe_z_ref, probe_intensity_ref)

    input_cfg = cfg_base["input"]
    dataset_name_hint = input_cfg.get("dataset_name")
    file_glob = str(input_cfg.get("file_glob", "*.h5"))
    preload_all = bool(input_cfg.get("preload_all_data", True))
    max_frames = input_cfg.get("max_frames", cfg_base["reconstruction"].get("max_frames", None))
    max_frames = None if max_frames in {None, "", "null"} else int(max_frames)

    datasets = datasets_override or list(input_cfg.get("datasets", []))
    out_root = Path(cfg_base["output"].get("out_root", "batey_lmj_rpie_recons_benchmark_v6"))
    if not out_root.is_absolute():
        out_root = (cfg_path.parent / out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if bool(cfg_base.get("filtering", {}).get("write_excluded_positions_report", True)):
        excluded_report = {
            "excluded_file_idx": sorted(int(v) for v in bad_positions),
            "n_excluded": len(bad_positions),
            "total_nominal_positions": len(positions_all),
            "remaining_nominal_positions": len(positions_all) - len(bad_positions),
        }
        save_json(out_root / "excluded_positions_summary.json", excluded_report)
        if bad_positions:
            (out_root / "excluded_positions.txt").write_text("\n".join(str(v) for v in sorted(bad_positions)) + "\n", encoding="utf-8")

    recon_paths: list[Path] = []
    datasets_finished: list[str] = []

    for ds in datasets:
        data_dir = (paths["data_root"] / ds).resolve()
        if not data_dir.exists() or not data_dir.is_dir():
            print(f"[Skip] dataset directory not found: {data_dir}", file=sys.stderr)
            continue
        print(f"[Load] {ds} from {data_dir}")
        detector_dataset_name = str(dataset_name_hint) if dataset_name_hint not in {None, "", "null"} else None
        if detector_dataset_name is None and used_cfg is not None:
            detector_dataset_name = used_cfg.get("output", {}).get("h5_dataset")

        bundle = load_dataset_bundle(
            dataset_name=ds,
            data_dir=data_dir,
            positions_all=positions_all,
            detector_dataset_name=detector_dataset_name,
            file_glob=file_glob,
            preload_all=preload_all,
            max_frames=max_frames,
            exclude_file_idx=bad_positions,
        )

        cfg_ds = apply_dataset_override(cfg_base, ds)
        recon_h5 = reconstruct_dataset(
            cfg_ds,
            geometry,
            bundle,
            probe_file=paths["probe_h5"],
            open_beam_file=paths["open_beam_h5"],
            instability_init=instability_init,
            output_root=out_root,
            common_canvas_info=common_canvas_info,
        )
        recon_paths.append(recon_h5)
        datasets_finished.append(ds)
        print(f"[Done] {ds} -> {recon_h5}")

    recon_by_name = {p.parent.name: p for p in recon_paths}
    if bool(cfg_base["analysis"].get("compute_half_frc", True)) and "h5_half_A" in recon_by_name and "h5_half_B" in recon_by_name:
        frc_path = compute_half_dataset_frc(cfg_base, recon_by_name["h5_half_A"], recon_by_name["h5_half_B"], out_root)
        print(f"[FRC] saved -> {frc_path}")

    try:
        benchmark_resolution = {}
        full_headline_path = out_root / "h5_full" / "resolution_headline_summary.json"
        if full_headline_path.exists():
            benchmark_resolution["h5_full_headline"] = load_json(full_headline_path)
        frc_sum_path = out_root / "frc_half_AB" / "frc_summary.json"
        if frc_sum_path.exists():
            benchmark_resolution["frc_half_AB"] = load_json(frc_sum_path)
        if benchmark_resolution:
            save_json(out_root / "benchmark_resolution_summary.json", benchmark_resolution)
    except Exception:
        pass

    top_summary = {
        "config_path": str(cfg_path),
        "geometry": asdict(geometry),
        "datasets_requested": datasets,
        "datasets_finished": datasets_finished,
        "excluded_bad_positions": sorted(int(v) for v in bad_positions),
        "n_excluded_bad_positions": len(bad_positions),
        "output_root": str(out_root),
        "common_canvas_enabled": bool(common_canvas_info),
    }
    save_json(out_root / "run_summary.json", top_summary)

    if bool(cfg_base.get("output", {}).get("write_benchmark_resolution_summary", True)):
        bench = {"headline_metric": None, "headline_full_period_nm": float("nan"), "headline_half_period_nm": float("nan"), "source": None, "frc_supplementary": None}
        full_sum = out_root / "h5_full" / "resolution_headline_summary.json"
        if full_sum.exists():
            try:
                d = load_json(full_sum)
                h = d.get("headline", {})
                bench["headline_metric"] = h.get("chosen_metric")
                bench["headline_full_period_nm"] = h.get("headline_full_period_nm")
                bench["headline_half_period_nm"] = h.get("headline_half_period_nm")
                bench["source"] = "h5_full/resolution_headline_summary.json"
            except Exception:
                pass
        frc_sum = out_root / "frc_half_AB" / "frc_summary.json"
        if frc_sum.exists():
            try:
                bench["frc_supplementary"] = load_json(frc_sum)
            except Exception:
                pass
        save_json(out_root / "benchmark_resolution_summary.json", bench)
    return recon_paths


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reconstruct the anchored Batey-style LMJ benchmark forward-simulation outputs with an rPIE/ePIE engine.")
    parser.add_argument("config", type=Path, help="YAML configuration file")
    parser.add_argument("--datasets", nargs="+", default=None, help="Override dataset list, e.g. --datasets h5_full or --datasets h5_half_A h5_half_B")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config.resolve(), datasets_override=args.datasets)


if __name__ == "__main__":
    main()
