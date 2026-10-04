
#!/usr/bin/env python3
"""
batey_lmj_ptycho_forward_benchmark_v4.py
=========================================================================

Anchored-benchmark forward ptychography simulator for the laboratory X-ray geometry
reported by Batey et al. (PRL 126, 193902, 2021).

This script is a benchmark-oriented derivative of the realistic v3 simulator.
Its purpose is not to create the harshest possible non-ideal dataset, but to
anchor the simulation to the Batey-like regime while remaining reconstructable
by the accompanying single-state benchmark inverse and PSD-based evaluation.

Geometry
--------
    equivalent mirror exit wave -> 3.9 m -> 5 um / 50 um-thick W pinhole
                                 -> 1 cm -> Au-on-SiNx Siemens star sample
                                 -> 5.4 m -> pnCCD SLcam (48 um, 264 x 264)

What is new compared with the clean forward model
-------------------------------------------------
1) Exact-probe export is disabled by default.
   The file `probe_at_sample_plane.h5` is now a *deliberately mismatched*
   reconstruction prior, not the truth probe.
2) Source drift / tilt / intensity are correlated over the scan timeline.
3) Each scan position is integrated from multiple coarse temporal subframes.
   Half datasets A/B are formed by odd/even subframe accumulation, mimicking
   the time-split FRC workflow in the paper.
4) Partial coherence is simulated by a mixed-state probe model implemented as
   an incoherent ensemble of mode-dependent beam shifts and tilts.
5) Spectrum, sample, and pinhole are more realistic:
   - spectrum: Ga K-alpha doublet + continuum inside the 8.75-9.75 keV bin,
     filtered by an approximate mirror bandpass and detector energy response;
   - sample: 500 nm Au Siemens star on a SiNx membrane, with complex
     transmission and configurable edge/thickness non-idealities;
   - pinhole: 5 um diameter, 50 um thick tungsten aperture using a simple
     multislice model with soft edges.

Important note
--------------
The built-in material optical constants are intentionally approximate and are
meant to provide a physically reasonable default without extra dependencies.
If you need quantitative absorption/phase accuracy, replace the defaults with
values taken from CXRO/xraylib for the exact materials and energies of
interest.

Typical use
-----------
    python batey_lmj_ptycho_forward_benchmark_v4.py --write-default-config
    python batey_lmj_ptycho_forward_benchmark_v4.py batey_lmj_forward_benchmark_v4.yaml

Outputs
-------
- h5_full/, h5_half_A/, h5_half_B/ diffraction frames
- positions.tsv
- count_stats.tsv
- stability_timeline.tsv
- position_instability_summary.tsv
- open_beam_detector.h5
- probe_at_sample_plane.h5                (approximate reconstruction prior)
- optional truth_probe_debug.h5           (off by default)
- optional truth_object_maps.h5           (off by default; sample.save_truth_maps)
- diagnostics PNGs
- simulation_summary.json / .txt

PtychoLab v10 extension (see core/CHANGES.md)
---------------------------------------------
This vendored copy adds an image-driven object mode and a truth-object export.
Both are additive: with `sample.pattern == "au_on_sinx_siemens_star"` (the
default) every numerical path is byte-identical to the frozen upstream script.

Optional `sample` keys (all default to the legacy behaviour when absent):
    pattern: "image_gold_thickness"   # else legacy Siemens star
    image_path: /abs/path/object.npy  # or .png/.tif; 2-D, values in [0, 1]
    image_extent_um: 40.0             # physical width of the image on the object grid
    save_truth_maps: false            # write truth_object_maps.h5 (any pattern)
    truth_crop_margin_um: 6.0         # truth crop = scan extent + this margin

PtychoLab v10 / campaign c02 extension (see core/CHANGES.md)
------------------------------------------------------------
Three further *additive* options.  All are inert when the corresponding key is
absent, so a legacy star run stays byte-identical to the frozen upstream script.

    partial_coherence:                # van Cittert-Zernike angular (tilt) modes
      enabled: true
      source_fwhm_um: 5.0             # LMJ source spot
      mirror_magnification: 47.2727   # -> effective incoherent source image
      image_distance_from_sample_m: 1.30
      # angular_fwhm_urad: 181.8      # direct override of the two lines above
    energy:
      sample_mode: quantile           # equal-probability samples of the spectrum
      integration: summed             # incoherent sum over all energy samples
    photon_statistics:
      counts_rng_seed: 12345          # independent Poisson stream (flux pairs)
    temporal:
      half_split_mode: binomial_thinning   # Poisson thinning instead of early/late epochs
"""
from __future__ import annotations

import argparse
import copy
import hashlib          # Change 15: engine self-identification
import json
import itertools
import math
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy import fft as sfft
from scipy import ndimage as ndi
from scipy.special import erf

HC_EV_NM = 1239.8419843320026
TWO_PI = 2.0 * math.pi


DEFAULT_CONFIG: dict[str, Any] = {
    "geometry": {
        "mirror_to_pinhole_m": 3.9,
        "mirror_focus_from_mirror_m": 5.2,
        "pinhole_to_sample_m": 0.01,
        "sample_to_detector_m": 5.4,
    },
    "beam_after_mirror": {
        "model": "equivalent_curved_wave",
        "incident_gaussian_fwhm_um": 0.0,
        # Optional weak low-order aberrations at the pinhole plane.
        "aberration": {
            "astigmatism_rad": 0.025,
            "coma_rad": 0.00,
            "reference_radius_um": 6.0,
        },
    },
    "energy": {
        # PtychoLab v10 (c02): optional "sample_mode" ("linspace" = legacy uniform
        # grid, "quantile" = equal-probability samples of the modelled spectrum)
        # and "integration" ("sampled" = legacy one drawn energy per subframe,
        # "summed" = incoherent sum over all energy samples inside every subframe).
        # Not listed as keys so a legacy used_config.yaml stays upstream-identical.
        # Detector bin used in the paper's best reconstruction.
        "model": "realistic_ga_lmj_1kev_bin",
        "center_eV": 9250.0,
        "bin_min_eV": 8750.0,
        "bin_max_eV": 9750.0,
        "n_samples": 5,
        # Approximate detector broadening within the processed spectral cube.
        "detector_resolution_fwhm_eV": 144.0,
        # Approximate mirror spectral filtering around the K-alpha line.
        "mirror_bandpass_sigma_eV": 140.0,
        # Within-bin continuum fraction after the mirror bandpass.
        "continuum_fraction_in_bin": 0.07,
        "continuum_shape": "soft_tail",
        # Approximate Ga K-alpha doublet.
        "lines": [
            {"name": "Ga_Ka1", "center_eV": 9251.0, "relative_weight": 0.67, "intrinsic_fwhm_eV": 4.0},
            {"name": "Ga_Ka2", "center_eV": 9234.0, "relative_weight": 0.33, "intrinsic_fwhm_eV": 4.0},
        ],
    },
    "pinhole": {
        "diameter_um": 5.0,
        "thickness_um": 50.0,
        "multislice_steps": 4,
        "edge_transition_nm": 20.0,
        "ellipticity": 0.006,  # fractional x/z asymmetry
        "center_offset_x_nm": 0.0,
        "center_offset_z_nm": 0.0,
        "taper_half_angle_mrad": 0.0,
        "wall_material": {
            "name": "W",
            "ref_energy_eV": 9250.0,
            "delta_ref": 3.0e-5,
            "beta_ref": 4.0e-6,
            "delta_power": 2.0,
            "beta_power": 2.6,
        },
    },
    "detector": {
        "pixels_x": 264,
        "pixels_z": 264,
        "pixel_size_um": 48.0,
        "oversample": 4,
        "background_counts_per_pixel": 0.0,
    },
    "sample": {
        # PtychoLab v10: "image_gold_thickness" switches to the image-driven
        # object (keys image_path / image_extent_um). Any other value keeps the
        # frozen upstream Siemens-star behaviour. Optional keys are intentionally
        # NOT listed here so that used_config.yaml of a star run stays identical
        # to the upstream one (see core/CHANGES.md).
        "pattern": "au_on_sinx_siemens_star",
        "n_star": 36,
        "outer_sep_um": 4.0,
        "inner_sep_um": 0.05,
        "edge_blur_sigma_nm": 12.0,
        "membrane": {
            "name": "SiNx",
            "thickness_nm": 200.0,
            "delta_ref": 3.5e-6,
            "beta_ref": 7.0e-8,
            "delta_power": 2.0,
            "beta_power": 2.8,
            "thickness_rms_fraction": 0.005,
            "corr_len_um": 2.0,
        },
        "gold": {
            "name": "Au",
            "thickness_nm": 500.0,
            "delta_ref": 3.2e-5,
            "beta_ref": 5.2e-6,
            "delta_power": 2.0,
            "beta_power": 2.5,
            "thickness_rms_fraction": 0.010,
            "corr_len_um": 1.2,
        },
        "save_first_position_mask_png": True,
    },
    "scan": {
        "nx": 20,
        "nz": 20,
        "step_um": 1.0,
        "trajectory": "snake",
        "center_on_origin": True,
    },
    # PtychoLab v10 (c02): an optional top-level "partial_coherence" block adds the
    # van Cittert-Zernike angular-mode continuum of the finite source seen through
    # the condenser mirror.  A tilt on the illumination shifts the far field
    # rigidly, so the incoherent mixture is exactly the coherent detector
    # intensity convolved with the source angular distribution.  It is an
    # independent addition; "mixed_state" below is untouched legacy behaviour.
    "mixed_state": {
        "enabled": True,
        "n_modes": 5,
        "layout": "cross",  # one center + x± + z±
        "mode_shift_sigma_nm": 70.0,
        "mode_tilt_sigma_urad": 0.12,
        "weights_center_fraction": 0.75,
        "random_seed": 20240318,
    },
    "temporal": {
        # Coarse time chunks; each chunk stands in for many 2.5 ms raw frames.
        "subframes_per_position": 4,
        "half_split_mode": "odd_even_subframes",
        "raw_frame_rate_hz": 400.0,
    },
    "benchmark": {
        "primary_metric": "single_image_phase_psd_radial_profile",
        "target_half_pitch_nm": 930.0,
        "acceptable_half_pitch_range_nm": [800.0, 1100.0],
        "notes": [
            "Geometry is fixed to the Batey-like 5 um / 50 um W pinhole, 1 cm sample distance, 48 um 264x264 detector regime.",
            "Half datasets are still written for optional FRC cross-checks, but the benchmark pipeline uses single-image phase PSD as the primary quick metric.",
        ],
    },
    "photon_statistics": {
        # PtychoLab v10 (c02): optional "counts_rng_seed" seeds the Poisson stream
        # independently of "rng_seed" (default: rng_seed + 1000, the legacy value),
        # so an x1/xm flux pair can share the object/timeline realisation while
        # drawing shot noise from separate streams.  Intentionally NOT listed as a
        # key here, so a legacy run's used_config.yaml stays identical to upstream.
        "pinhole_flux_photons_per_s": 5.0e3,
        "exposure_s": 140.0,
        "detector_qe": 1.0,
        "poissonize": True,
        "rng_seed": 5676561,
        "write_half_datasets": True,
    },
    "stability": {
        "enabled": True,
        # Slow correlated drift over the scan. Rough defaults chosen so that the
        # data are noticeably less ideal without becoming unusable.
        "correlation_length_positions": 60.0,
        "rms_shift_nm": 100.0,
        "rms_tilt_urad": 0.25,
        "rms_intensity_fraction": 0.03,
        "shared_coupling_shift_tilt": 0.45,
        "shared_coupling_intensity": 0.40,
        # Optional user-injected outliers similar in spirit to the intensity
        # drop around scan positions 131/132 discussed in the paper.
        "outlier_events": [
            {"position_index_1based": 131, "intensity_scale": 0.86, "extra_tilt_x_urad": 0.35, "extra_tilt_z_urad": -0.10},
            
        ],
        "suggest_remove_positions_below_fraction": 0.82,
    },
    "reconstruction_prior": {
        # This file intentionally contains an approximate probe guess rather
        # than the truth probe, to avoid the inverse crime.
        "write_probe_init_h5": True,
        "filename": "probe_at_sample_plane.h5",
        "model": "simplified_truth_like_probe",
        "full_angle_mrad": 1.0,
        "defocus_mm": 10.0,
        "gaussian_fwhm_um": 5.0,
        "width_error_fraction": 0.05,
        "phase_error_fraction": 0.06,
        "simplified_soft_edge_sigma_nm": 12.0,
        "simplified_aberration_scale": 0.25,
        "simplified_pinhole_multislice_steps": 1,
        "simplified_blur_sigma_px": 0.9,
        "simplified_truth_blend": 0.18,
        "write_truth_probe_h5": False,
        "truth_filename": "truth_probe_debug.h5",
    },
    "performance": {
        "fft_workers": -1,
        "float_dtype": "float32",
        "complex_dtype": "complex64",
    },
    "output": {
        "out_root": "batey_lmj_forward_benchmark_v4",
        "h5_dataset": "/entry/instrument/eiger_3/data",
        "compression": "gzip",
        "overwrite": True,
        "save_png": True,
        "save_open_beam_h5": True,
    },
}


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class Axes2D:
    x_m: np.ndarray
    z_m: np.ndarray
    dx_m: float
    dz_m: float


@dataclass(frozen=True)
class DetectorGrid:
    nx_phys: int
    nz_phys: int
    nx_comp: int
    nz_comp: int
    px_phys_m: float
    px_comp_m: float
    x_phys_m: np.ndarray
    z_phys_m: np.ndarray
    x_comp_m: np.ndarray
    z_comp_m: np.ndarray


@dataclass(frozen=True)
class SampleGrid:
    nx: int
    nz: int
    window_x_m: float
    window_z_m: float
    axes: Axes2D
    pixel_size_m: float


@dataclass(frozen=True)
class ObjectGrid:
    axes: Axes2D
    gold_thickness_m: np.ndarray
    membrane_thickness_m: np.ndarray
    star_mask_soft: np.ndarray
    x_min_m: float
    z_min_m: float


@dataclass(frozen=True)
class Position:
    file_idx: int
    row_idx: int
    col_idx: int
    tx_m: float
    tz_m: float


@dataclass(frozen=True)
class Mode:
    mode_idx: int
    weight: float
    shift_x_m: float
    shift_z_m: float
    tilt_x_rad: float
    tilt_z_rad: float


@dataclass(frozen=True)
class PatchMap:
    ix: int
    iz: int
    fx: float
    fz: float
    w00: float
    w01: float
    w10: float
    w11: float


@dataclass(frozen=True)
class TimelineState:
    global_subframe_idx: int
    file_idx: int
    row_idx: int
    col_idx: int
    subframe_idx: int
    is_half_A: bool
    energy_idx: int
    mode_idx: int
    shift_x_m: float
    shift_z_m: float
    tilt_x_rad: float
    tilt_z_rad: float
    intensity_scale: float
    outlier_applied: bool


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------
def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out

def diff_from_base(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """
    Return only the parts of `other` that differ from `base`.
    Useful for writing compact per-case diff JSON in sweep mode.
    """
    out: dict[str, Any] = {}

    base_keys = set(base.keys()) if isinstance(base, dict) else set()
    other_keys = set(other.keys()) if isinstance(other, dict) else set()

    for key in sorted(other_keys):
        v_other = other[key]
        if key not in base_keys:
            out[key] = v_other
            continue

        v_base = base[key]

        if isinstance(v_base, dict) and isinstance(v_other, dict):
            sub = diff_from_base(v_base, v_other)
            if sub:
                out[key] = sub
        else:
            # numpy scalars and the like can arrive here too, so compare safely
            try:
                same = (v_base == v_other)
                if isinstance(same, np.ndarray):
                    same = bool(np.all(same))
            except Exception:
                same = False

            if not same:
                out[key] = v_other

    return out


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

def ensure_dir(path: Path, overwrite: bool = False) -> None:
    if overwrite and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def wavelength_m(energy_eV: float) -> float:
    return HC_EV_NM / float(energy_eV) * 1e-9


def make_axes(nz: int, nx: int, dz_m: float, dx_m: float) -> Axes2D:
    z_m = (np.arange(nz) - nz // 2) * float(dz_m)
    x_m = (np.arange(nx) - nx // 2) * float(dx_m)
    return Axes2D(x_m=x_m, z_m=z_m, dx_m=float(dx_m), dz_m=float(dz_m))


def as_float_dtype(name: str) -> np.dtype:
    key = str(name).lower()
    if key in {"float32", "f32"}:
        return np.float32
    if key in {"float64", "f64"}:
        return np.float64
    raise ValueError(f"unsupported float dtype: {name}")


def as_complex_dtype(name: str) -> np.dtype:
    key = str(name).lower()
    if key in {"complex64", "c64"}:
        return np.complex64
    if key in {"complex128", "c128"}:
        return np.complex128
    raise ValueError(f"unsupported complex dtype: {name}")


def save_yaml(path: Path, data: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


# Change 17.  Snapshot the engine source AT IMPORT, not at write time.  CPython compiles the
# module at import, so a running process is executing this byte sequence regardless of what the
# file on disk becomes afterwards.  Reading at write time meant that editing the engine while a
# case was in flight stamped that case with the NEW md5 -- output attributed to code that never
# produced it, which is a worse failure than the missing attribution Change 15 removed.
try:
    _ENGINE_SOURCE_BYTES = Path(__file__).resolve().read_bytes()
except Exception:                                    # pragma: no cover
    _ENGINE_SOURCE_BYTES = None


def engine_self_id() -> dict[str, Any]:
    """Change 15 (campaign c02).  Identity of the code that produced this output.

    Read from this module's own file at run time, so a case can never be attributed to the
    wrong engine version by inference from timestamps.  If the source cannot be read the
    reason is recorded rather than a value being invented.
    """
    try:
        b = _ENGINE_SOURCE_BYTES
        if b is None:
            raise RuntimeError("engine source was not readable at import")
        return {"file": Path(__file__).name,
                "md5": hashlib.md5(b).hexdigest(),
                "sha256": hashlib.sha256(b).hexdigest(),
                "bytes": len(b), "lines": b.count(b"\n"),
                "note": ("cross-check against core/provenance.json "
                         "campaign_modifications.<campaign>.version_history; a value not listed "
                         "there means the provenance file is stale, not that this case is bad")}
    except Exception as exc:                      # pragma: no cover
        return {"file": None, "md5": None, "unavailable_because": repr(exc)}


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# -----------------------------------------------------------------------------
# Plotting / I/O helpers
# -----------------------------------------------------------------------------
def save_image(path: Path, arr: np.ndarray, x_m: np.ndarray, z_m: np.ndarray, title: str, unit: str = "um", cmap: str = "viridis") -> None:
    scale = {"m": 1.0, "mm": 1e3, "um": 1e6, "nm": 1e9}[unit]
    extent = [float(x_m[0] * scale), float(x_m[-1] * scale), float(z_m[0] * scale), float(z_m[-1] * scale)]
    fig, ax = plt.subplots(figsize=(5.4, 4.6), constrained_layout=True)
    im = ax.imshow(arr, origin="lower", extent=extent, cmap=cmap, aspect="equal")
    ax.set_title(title)
    ax.set_xlabel(f"x [{unit}]")
    ax.set_ylabel(f"z [{unit}]")
    fig.colorbar(im, ax=ax)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_complex_wave(path_core: Path, wave: np.ndarray, axes: Axes2D, title: str, unit: str = "um") -> None:
    save_image(path_core.with_name(path_core.name + "_intensity.png"), np.abs(wave) ** 2, axes.x_m, axes.z_m, title + " intensity", unit=unit, cmap="magma")
    save_image(path_core.with_name(path_core.name + "_phase.png"), np.angle(wave), axes.x_m, axes.z_m, title + " phase", unit=unit, cmap="twilight")


def save_h5_frame(path: Path, dataset_name: str, data: np.ndarray, compression: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hf:
        if compression:
            hf.create_dataset(dataset_name, data=data, compression=compression)
        else:
            hf.create_dataset(dataset_name, data=data)


def save_probe_h5(path: Path, wave: np.ndarray, axes: Axes2D, *, attrs: dict[str, Any] | None = None) -> None:
    with h5py.File(path, "w") as hf:
        hf.create_dataset("probe_real", data=np.real(wave), compression="gzip")
        hf.create_dataset("probe_imag", data=np.imag(wave), compression="gzip")
        hf.create_dataset("probe_intensity", data=np.abs(wave) ** 2, compression="gzip")
        hf.create_dataset("probe_phase", data=np.angle(wave), compression="gzip")
        hf.create_dataset("x_m", data=axes.x_m)
        hf.create_dataset("z_m", data=axes.z_m)
        if attrs:
            for k, v in attrs.items():
                try:
                    hf.attrs[k] = v
                except TypeError:
                    hf.attrs[k] = json.dumps(v)


# -----------------------------------------------------------------------------
# Coordinate / detector helpers
# -----------------------------------------------------------------------------
def build_detector_grid(det_cfg: dict[str, Any]) -> DetectorGrid:
    nx_phys = int(det_cfg["pixels_x"])
    nz_phys = int(det_cfg["pixels_z"])
    oversample = int(det_cfg["oversample"])
    if oversample < 1:
        raise ValueError("detector.oversample must be >= 1")
    px_phys_m = float(det_cfg["pixel_size_um"]) * 1e-6
    px_comp_m = px_phys_m / oversample
    nx_comp = nx_phys * oversample
    nz_comp = nz_phys * oversample
    x_phys = (np.arange(nx_phys) - nx_phys // 2) * px_phys_m
    z_phys = (np.arange(nz_phys) - nz_phys // 2) * px_phys_m
    x_comp = (np.arange(nx_comp) - nx_comp // 2) * px_comp_m
    z_comp = (np.arange(nz_comp) - nz_comp // 2) * px_comp_m
    return DetectorGrid(
        nx_phys=nx_phys,
        nz_phys=nz_phys,
        nx_comp=nx_comp,
        nz_comp=nz_comp,
        px_phys_m=px_phys_m,
        px_comp_m=px_comp_m,
        x_phys_m=x_phys,
        z_phys_m=z_phys,
        x_comp_m=x_comp,
        z_comp_m=z_comp,
    )


def build_sample_grid(cfg: dict[str, Any], det_grid: DetectorGrid, energy_center_eV: float) -> SampleGrid:
    z_det = float(cfg["geometry"]["sample_to_detector_m"])
    lam0 = wavelength_m(energy_center_eV)
    sample_window_m = lam0 * z_det / det_grid.px_comp_m
    dx = sample_window_m / det_grid.nx_comp
    axes = make_axes(det_grid.nz_comp, det_grid.nx_comp, dx, dx)
    return SampleGrid(
        nx=det_grid.nx_comp,
        nz=det_grid.nz_comp,
        window_x_m=sample_window_m,
        window_z_m=sample_window_m,
        axes=axes,
        pixel_size_m=dx,
    )


def build_scan_positions(scan_cfg: dict[str, Any]) -> list[Position]:
    nx = int(scan_cfg["nx"])
    nz = int(scan_cfg["nz"])
    step_m = float(scan_cfg["step_um"]) * 1e-6
    centered = bool(scan_cfg.get("center_on_origin", True))
    snake = str(scan_cfg.get("trajectory", "snake")).lower() == "snake"

    if centered:
        xs = (np.arange(nx) - (nx - 1) / 2.0) * step_m
        zs = (np.arange(nz) - (nz - 1) / 2.0) * step_m
    else:
        xs = np.arange(nx) * step_m
        zs = np.arange(nz) * step_m

    out: list[Position] = []
    idx = 0
    for row_idx, tz in enumerate(zs):
        if snake and (row_idx % 2 == 1):
            cols = list(range(nx - 1, -1, -1))
        else:
            cols = list(range(nx))
        for col in cols:
            out.append(Position(file_idx=idx, row_idx=row_idx, col_idx=col, tx_m=float(xs[col]), tz_m=float(tz)))
            idx += 1
    return out


# -----------------------------------------------------------------------------
# Optical helpers
# -----------------------------------------------------------------------------
def gaussian_envelope(axes: Axes2D, fwhm_m: float) -> np.ndarray:
    if fwhm_m <= 0.0:
        return np.ones((axes.z_m.size, axes.x_m.size), dtype=np.float64)
    sigma = fwhm_m / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    xx, zz = np.meshgrid(axes.x_m, axes.z_m, indexing="xy")
    return np.exp(-(xx * xx + zz * zz) / (2.0 * sigma * sigma))


def quadratic_converging_phase(axes: Axes2D, wavelength: float, focus_distance_m: float) -> np.ndarray:
    if focus_distance_m == 0.0:
        return np.ones((axes.z_m.size, axes.x_m.size), dtype=np.complex128)
    k = TWO_PI / wavelength
    xx, zz = np.meshgrid(axes.x_m, axes.z_m, indexing="xy")
    return np.exp(-1j * k * (xx * xx + zz * zz) / (2.0 * float(focus_distance_m)))


def linear_tilt_phase(axes: Axes2D, wavelength: float, tilt_x_rad: float, tilt_z_rad: float) -> np.ndarray:
    k = TWO_PI / wavelength
    xx, zz = np.meshgrid(axes.x_m, axes.z_m, indexing="xy")
    return np.exp(1j * k * (xx * float(tilt_x_rad) + zz * float(tilt_z_rad)))


def low_order_aberration_phase(axes: Axes2D, cfg_ab: dict[str, Any]) -> np.ndarray:
    astig = float(cfg_ab.get("astigmatism_rad", 0.0))
    coma = float(cfg_ab.get("coma_rad", 0.0))
    ref_r = float(cfg_ab.get("reference_radius_um", 6.0)) * 1e-6
    if astig == 0.0 and coma == 0.0:
        return np.ones((axes.z_m.size, axes.x_m.size), dtype=np.complex128)
    xx, zz = np.meshgrid(axes.x_m, axes.z_m, indexing="xy")
    xr = xx / max(ref_r, 1e-18)
    zr = zz / max(ref_r, 1e-18)
    phase = astig * (xr * xr - zr * zr) + coma * (xr * (xr * xr + zr * zr))
    return np.exp(1j * phase)


def soft_circular_open_fraction(
    axes: Axes2D,
    diameter_m: float,
    edge_sigma_m: float,
    center_x_m: float = 0.0,
    center_z_m: float = 0.0,
    ellipticity: float = 0.0,
) -> np.ndarray:
    xx, zz = np.meshgrid(axes.x_m - center_x_m, axes.z_m - center_z_m, indexing="xy")
    ex = 1.0 + float(ellipticity)
    ez = 1.0 - float(ellipticity)
    rr = np.sqrt((xx / max(ex, 1e-9)) ** 2 + (zz / max(ez, 1e-9)) ** 2)
    radius = 0.5 * float(diameter_m)
    if edge_sigma_m <= 0.0:
        return (rr <= radius).astype(np.float64)
    arg = (radius - rr) / (math.sqrt(2.0) * edge_sigma_m)
    return 0.5 * (1.0 + erf(arg))


def angular_spectrum_propagate(field: np.ndarray, wavelength: float, dx_m: float, dz_m: float, distance_m: float) -> np.ndarray:
    if distance_m == 0.0:
        return np.array(field, copy=True)
    nz, nx = field.shape
    fx = np.fft.fftfreq(nx, d=dx_m)
    fz = np.fft.fftfreq(nz, d=dz_m)
    FX, FZ = np.meshgrid(fx, fz, indexing="xy")
    root_arg = 1.0 - (wavelength * FX) ** 2 - (wavelength * FZ) ** 2
    prop = np.zeros_like(root_arg, dtype=np.complex128)
    good = root_arg >= 0.0
    bad = ~good
    prop[good] = np.exp(1j * TWO_PI * distance_m / wavelength * np.sqrt(root_arg[good]))
    prop[bad] = np.exp(-TWO_PI * abs(distance_m) / wavelength * np.sqrt(-root_arg[bad]))
    spec = np.fft.fft2(field)
    out = np.fft.ifft2(spec * prop)
    return out


def fraunhofer_intensity_resampled(
    exit_wave: np.ndarray,
    wavelength: float,
    sample_window_m: float,
    z_det_m: float,
    det_grid: DetectorGrid,
    apply_jacobian: bool = False,
) -> np.ndarray:
    """Fraunhofer intensity resampled from the natural pitch onto the fixed grid.

    Change 11 (campaign c02, audit finding G5).  The natural far-field pitch is
    lambda*z/W, so remapping onto the fixed grid compresses or dilates the pattern by
    `scale = px_comp / (lambda z / W)`.  Intensity is an areal density, so conserving
    integrated counts requires a `scale**2` Jacobian.  Without it the summed counts of a
    spectral sample scale as (lambda/lambda0)**2 -- measured +5.6 % at 8988 eV and
    -5.2 % at 9511 eV against the 9250 eV centre, i.e. the spectral weights are biased.

    `apply_jacobian` DEFAULTS TO FALSE so the frozen path is byte-identical and every
    case produced before 2026-09-09 remains reproducible.  Set
    `energy.resample_jacobian: true` to enable the correction.

    Residual after the correction is +-0.3 %, which is the `valid` mask zeroing physical
    pixels beyond the natural grid for lambda < lambda0 -- a genuine truncation, not a
    normalisation error, and not addressed here.
    """
    far = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(exit_wave)))
    inten_nat = np.abs(far) ** 2
    dx_nat = wavelength * z_det_m / sample_window_m
    dx_target = det_grid.px_comp_m
    scale = dx_target / dx_nat
    nz, nx = inten_nat.shape
    ix = (np.arange(nx) - nx // 2) * scale + nx // 2
    iz = (np.arange(nz) - nz // 2) * scale + nz // 2
    s00x = np.floor(ix).astype(np.int64)
    s00z = np.floor(iz).astype(np.int64)
    fx = ix - s00x
    fz = iz - s00z

    x0 = np.clip(s00x, 0, nx - 2)
    z0 = np.clip(s00z, 0, nz - 2)
    valid_x = (s00x >= 0) & (s00x < nx - 1)
    valid_z = (s00z >= 0) & (s00z < nz - 1)
    valid = np.outer(valid_z, valid_x)

    i00 = inten_nat[z0[:, None], x0[None, :]]
    i01 = inten_nat[z0[:, None], (x0 + 1)[None, :]]
    i10 = inten_nat[(z0 + 1)[:, None], x0[None, :]]
    i11 = inten_nat[(z0 + 1)[:, None], (x0 + 1)[None, :]]

    wx0 = (1.0 - fx)[None, :]
    wx1 = fx[None, :]
    wz0 = (1.0 - fz)[:, None]
    wz1 = fz[:, None]

    out = wz0 * (wx0 * i00 + wx1 * i01) + wz1 * (wx0 * i10 + wx1 * i11)
    out *= valid
    if apply_jacobian:
        out = out * (scale ** 2)      # Change 11: areal-density Jacobian, opt-in
    return out


def source_blur_sigma_comp_px(cfg: dict[str, Any], det_grid: DetectorGrid) -> tuple[float | None, dict[str, Any]]:
    """Partial spatial coherence as a far-field blur (PtychoLab v10, campaign c02).

    Van Cittert-Zernike: the field radiated by a distant *incoherent* effective
    source is an incoherent superposition of plane waves whose angular power
    distribution is the source brightness distribution.  Downstream of the
    pinhole every such tilt theta multiplies the exit wave by exp(i k theta . r),
    which shifts the Fraunhofer pattern rigidly by theta * z_det.  The detected
    intensity of the mixture is therefore *exactly* the coherent intensity
    convolved with the source angular distribution mapped onto the detector, so
    the whole mode continuum costs one convolution instead of one FFT per mode.

    Returns (sigma in computational detector pixels or None, info dict).
    """
    pc = cfg.get("partial_coherence") or {}
    if not bool(pc.get("enabled", False)):
        return None, {}
    model = str(pc.get("model", "gaussian_source_image")).lower()
    if model != "gaussian_source_image":
        raise ValueError("partial_coherence.model must be 'gaussian_source_image'")

    ang_fwhm = pc.get("angular_fwhm_urad", None)
    if ang_fwhm is not None:
        angular_fwhm_rad = float(ang_fwhm) * 1e-6
        image_fwhm_m = None
        dist_m = None
    else:
        image_fwhm_um = pc.get("image_fwhm_um", None)
        if image_fwhm_um is None:
            image_fwhm_um = float(pc["source_fwhm_um"]) * float(pc["mirror_magnification"])
        image_fwhm_m = float(image_fwhm_um) * 1e-6
        dist_m = abs(float(pc["image_distance_from_sample_m"]))
        if dist_m <= 0.0:
            raise ValueError("partial_coherence.image_distance_from_sample_m must be > 0")
        angular_fwhm_rad = image_fwhm_m / dist_m

    z_det = float(cfg["geometry"]["sample_to_detector_m"])
    lam0 = wavelength_m(float(cfg["energy"]["center_eV"]))
    fwhm_to_sigma = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    sigma_theta = angular_fwhm_rad * fwhm_to_sigma
    sigma_px = sigma_theta * z_det / det_grid.px_comp_m

    info = {
        "model": model,
        "effective_source_image_fwhm_um": (image_fwhm_m * 1e6) if image_fwhm_m is not None else None,
        "image_distance_from_sample_m": dist_m,
        "angular_fwhm_urad": angular_fwhm_rad * 1e6,
        "angular_sigma_urad": sigma_theta * 1e6,
        "detector_blur_sigma_phys_px": float(sigma_theta * z_det / det_grid.px_phys_m),
        "detector_blur_sigma_comp_px": float(sigma_px),
        "transverse_coherence_length_at_sample_nm": {
            "lambda_over_dtheta": float(lam0 / angular_fwhm_rad * 1e9),
            "gaussian_rms": float(lam0 / (2.0 * math.pi * sigma_theta) * 1e9),
            "first_zero_1p22": float(1.22 * lam0 / angular_fwhm_rad * 1e9),
        },
        "kernel_truncate_sigma": float(pc.get("kernel_truncate_sigma", 4.0)),
    }
    if sigma_px < 1e-3:
        return None, info
    return float(sigma_px), info


def build_source_modes(cfg: dict[str, Any], det_grid: DetectorGrid) -> list[dict[str, float]]:
    """Discrete van Cittert-Zernike source modes (PtychoLab v10, campaign c02, C53).

    `partial_coherence.mode: convolution` (default) treats the mode continuum as a
    pure tilt continuum, which makes the detected intensity an exact convolution
    of the coherent pattern (see `source_blur_sigma_comp_px`).  That model is
    INCOMPLETE: a tilt theta imposed at the pinhole also DISPLACES the probe at
    the sample plane, by the Fresnel tilt-shift theorem,

        Prop_L[f(r) e^{i k theta.r}](r) = e^{i phi} e^{i k theta.r} Prop_L[f](r - theta L)

    with L = pinhole_to_sample.  Here sigma_theta = 77.2 urad and L = 10 mm give
    sigma_d = 772 nm = 13.5 object pixels = 15% of the 5 um probe, which is not
    negligible.  Because
        |FT[P(r - d) T(r)]|^2 == |FT[P(u) T(u + d)]|^2 ,
    the displacement is implemented by extracting the object patch at
    tx_eff = tx - shift with shift = -theta*L, i.e. the OPPOSITE sign pairing to
    the upstream `mixed_state` "cross" layout.  Validated against exact
    tilted-pinhole propagation: residual 1.4% at 1 sigma (tilt-only 15%,
    same-sign pairing 19%).

    Returns a list of {weight, tilt_x_rad, tilt_z_rad, shift_x_m, shift_z_m}.
    """
    pc = cfg.get("partial_coherence") or {}
    sigma_px, info = source_blur_sigma_comp_px(cfg, det_grid)
    if not info:
        return []
    sigma_theta = float(info["angular_sigma_urad"]) * 1e-6
    n1 = int(pc.get("n_modes_1d", 9))
    if n1 < 1:
        raise ValueError("partial_coherence.n_modes_1d must be >= 1")
    quad = str(pc.get("quadrature", "uniform")).lower()
    half = float(pc.get("quad_half_sigma", 3.5))
    if quad == "gauss_hermite":
        nodes, wts = np.polynomial.hermite_e.hermegauss(n1)
        wts = wts / np.sum(wts)
    elif quad == "uniform":
        nodes = np.linspace(-half, half, n1) if n1 > 1 else np.array([0.0])
        wts = np.exp(-0.5 * nodes ** 2)
        wts = wts / np.sum(wts)
    else:
        raise ValueError("partial_coherence.quadrature must be 'uniform' or 'gauss_hermite'")
    L = float(cfg["geometry"]["pinhole_to_sample_m"])
    out: list[dict[str, float]] = []
    for tx, wx in zip(nodes, wts):
        for tz, wz in zip(nodes, wts):
            thx = float(tx) * sigma_theta
            thz = float(tz) * sigma_theta
            out.append({"weight": float(wx * wz), "tilt_x_rad": thx, "tilt_z_rad": thz,
                        "shift_x_m": -thx * L, "shift_z_m": -thz * L})
    tot = sum(o["weight"] for o in out)
    for o in out:
        o["weight"] /= tot
    return out


def apply_source_blur(img: np.ndarray, sigma_px: float | None, truncate: float = 4.0) -> np.ndarray:
    """Convolve a computational-grid detector intensity with the source kernel."""
    if sigma_px is None:
        return img
    return ndi.gaussian_filter(img, sigma=float(sigma_px), mode="constant", cval=0.0, truncate=float(truncate))


def bin_sum(img: np.ndarray, by: int, bx: int) -> np.ndarray:
    nz, nx = img.shape
    if nz % by != 0 or nx % bx != 0:
        raise ValueError(f"cannot bin image {img.shape} by ({by}, {bx})")
    return img.reshape(nz // by, by, nx // bx, bx).sum(axis=(1, 3))


def second_moment_diameter_um(intensity: np.ndarray, axes: Axes2D) -> float:
    img = np.asarray(intensity, dtype=np.float64)
    total = float(np.sum(img))
    if total <= 0.0:
        return float("nan")
    xx, zz = np.meshgrid(axes.x_m, axes.z_m, indexing="xy")
    x2 = float(np.sum(img * xx * xx) / total)
    z2 = float(np.sum(img * zz * zz) / total)
    rms = math.sqrt(max(0.0, x2 + z2))
    return 4.0 * rms * 1e6


# -----------------------------------------------------------------------------
# Spectrum model
# -----------------------------------------------------------------------------
def gaussian_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-12)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))


def build_realistic_energy_axis(cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    ecfg = cfg["energy"]
    model = str(ecfg.get("model", "realistic_ga_lmj_1kev_bin")).lower()

    if model in {"mono", "monochromatic", "single"}:
        e = np.asarray([float(ecfg["center_eV"])], dtype=np.float64)
        w = np.asarray([1.0], dtype=np.float64)
        return e, w, {"model": model}

    if model not in {"realistic_ga_lmj_1kev_bin", "realistic", "ga_lmj"}:
        raise ValueError("energy.model must be 'realistic_ga_lmj_1kev_bin' or 'monochromatic'")

    e_min = float(ecfg["bin_min_eV"])
    e_max = float(ecfg["bin_max_eV"])
    n_samples = int(ecfg["n_samples"])
    e_dense = np.linspace(e_min, e_max, 4001)

    det_sigma = float(ecfg["detector_resolution_fwhm_eV"]) / 2.3548200450309493
    mirror_sigma = float(ecfg["mirror_bandpass_sigma_eV"])
    center = float(ecfg["center_eV"])

    line_pdf = np.zeros_like(e_dense)
    line_info = []
    for line in ecfg.get("lines", []):
        mu = float(line["center_eV"])
        rel = float(line["relative_weight"])
        intrinsic_sigma = float(line.get("intrinsic_fwhm_eV", 0.0)) / 2.3548200450309493
        sigma_total = math.sqrt(det_sigma ** 2 + intrinsic_sigma ** 2)
        line_pdf += rel * gaussian_pdf(e_dense, mu, sigma_total)
        line_info.append({"name": line.get("name", "line"), "center_eV": mu, "relative_weight": rel, "sigma_eV": sigma_total})

    if np.sum(line_pdf) > 0:
        line_pdf /= np.trapezoid(line_pdf, e_dense)

    continuum_shape = str(ecfg.get("continuum_shape", "soft_tail")).lower()
    if continuum_shape == "flat":
        cont_pdf = np.ones_like(e_dense)
    else:
        # Gentle low-energy skew inside the detector bin to mimic residual
        # continuum without over-dominating the K-alpha line.
        scale = 220.0
        cont_pdf = np.exp(-(center - e_dense) / scale)
        cont_pdf[e_dense > center] *= np.exp(-(e_dense[e_dense > center] - center) / 420.0)
        cont_pdf = np.maximum(cont_pdf, 0.0)
    cont_pdf /= np.trapezoid(cont_pdf, e_dense)

    bandpass = gaussian_pdf(e_dense, center, mirror_sigma)
    bandpass /= np.max(bandpass)

    continuum_fraction = float(ecfg.get("continuum_fraction_in_bin", 0.18))
    continuum_fraction = max(0.0, min(1.0, continuum_fraction))
    total_pdf = ((1.0 - continuum_fraction) * line_pdf + continuum_fraction * cont_pdf) * bandpass
    total_pdf = np.maximum(total_pdf, 0.0)
    total_pdf /= np.trapezoid(total_pdf, e_dense)

    # PtychoLab v10 (c02): "sample_mode" selects how the continuous spectrum is
    # reduced to n_samples discrete energies.  The legacy "linspace" grid puts
    # >99.9% of the weight into one sample whenever the line is narrower than the
    # sample spacing, which silently turns the model monochromatic; "quantile"
    # places equal-probability samples so every sample carries weight 1/n.
    sample_mode = str(ecfg.get("sample_mode", "linspace")).lower()
    if sample_mode in {"quantile", "equal_probability"}:
        cdf = np.cumsum(total_pdf)
        cdf = cdf / float(cdf[-1])
        cdf, uniq = np.unique(cdf, return_index=True)
        qs = (np.arange(n_samples) + 0.5) / float(n_samples)
        e_samples = np.interp(qs, cdf, e_dense[uniq])
        weights = np.full(n_samples, 1.0 / float(n_samples), dtype=np.float64)
    elif sample_mode == "linspace":
        e_samples = np.linspace(e_min, e_max, n_samples)
        weights = np.interp(e_samples, e_dense, total_pdf)
        weights = np.maximum(weights, 0.0)
        weights /= np.sum(weights)
    else:
        raise ValueError("energy.sample_mode must be 'linspace' or 'quantile'")

    info = {
        "model": model,
        "bin_min_eV": e_min,
        "bin_max_eV": e_max,
        "detector_sigma_eV": det_sigma,
        "mirror_bandpass_sigma_eV": mirror_sigma,
        "continuum_fraction_in_bin": continuum_fraction,
        "lines": line_info,
    }
    if sample_mode != "linspace":
        info["sample_mode"] = sample_mode
        info["rms_relative_bandwidth"] = float(
            math.sqrt(max(0.0, float(np.sum(weights * (e_samples - np.sum(weights * e_samples)) ** 2)))) / center
        )
    return e_samples.astype(np.float64), weights.astype(np.float64), info


# -----------------------------------------------------------------------------
# Material / sample model
# -----------------------------------------------------------------------------
def material_delta_beta(material_cfg: dict[str, Any], energy_eV: float) -> tuple[float, float]:
    ref_e = float(material_cfg.get("ref_energy_eV", 9250.0))
    delta_ref = float(material_cfg["delta_ref"])
    beta_ref = float(material_cfg["beta_ref"])
    delta_pow = float(material_cfg.get("delta_power", 2.0))
    beta_pow = float(material_cfg.get("beta_power", 2.5))
    scale = ref_e / float(energy_eV)
    delta = delta_ref * (scale ** delta_pow)
    beta = beta_ref * (scale ** beta_pow)
    return float(delta), float(beta)


def transmission_from_thickness(thickness_m: np.ndarray | float, material_cfg: dict[str, Any], energy_eV: float) -> np.ndarray:
    thickness = np.asarray(thickness_m, dtype=np.float64)
    lam = wavelength_m(energy_eV)
    k = TWO_PI / lam
    delta, beta = material_delta_beta(material_cfg, energy_eV)
    return np.exp(-k * beta * thickness - 1j * k * delta * thickness)


def star_radii_from_helper_semantics(n_star: int, outer_sep_um: float, inner_sep_um: float) -> tuple[float, float]:
    delta_theta = math.pi / float(n_star)
    r_out_um = float(outer_sep_um) / delta_theta
    r_in_um = float(inner_sep_um) / delta_theta
    return r_out_um, r_in_um


def make_binary_siemens_star_mask(axes: Axes2D, n_star: int, outer_sep_um: float, inner_sep_um: float,
                                  center_offset_um: tuple[float, float] | list | None = None) -> np.ndarray:
    """Binary Siemens star on the sample grid.

    Change 13 (campaign c02, audit finding G4).  `center_offset_um = (dx, dz)` moves the
    STAR CENTRE relative to the grid origin, so the scan (which stays centred on the
    origin) samples an off-centre field.  The paper's Fig. 2(b) field does not contain
    the star centre: a circle fitted to the dashed arc - which the caption says is
    "centred at the middle of the Siemens star" - puts the centre 30.2 um beyond the
    lower-right corner at a radius of 29.8 um (fig2_fov_digitisation.json).

    Default None reproduces the centred star exactly, so the frozen path is untouched.

    NOTE: radius and spoke count are coupled through period = 2*pi*R/n.  At R = 29.8 um
    the measured 2.63 um spoke period implies n ~ 71, not the n_star = 36 this campaign
    assumes.  Setting the offset WITHOUT also setting n_star gives the paper's radius but
    twice the paper's spoke period.
    """
    r_out_um, r_in_um = star_radii_from_helper_semantics(n_star, outer_sep_um, inner_sep_um)
    r_out_m = r_out_um * 1e-6
    r_in_m = r_in_um * 1e-6
    delta_theta = math.pi / float(n_star)
    xx, zz = np.meshgrid(axes.x_m, axes.z_m, indexing="xy")
    if center_offset_um is not None:
        xx = xx - float(center_offset_um[0]) * 1e-6
        zz = zz - float(center_offset_um[1]) * 1e-6
    rr = np.hypot(xx, zz)
    theta = np.mod(np.arctan2(zz, xx), TWO_PI)
    sector = np.floor(theta / delta_theta).astype(np.int64)
    transmitting = (sector % 2) == 0
    annulus = (rr >= r_in_m) & (rr <= r_out_m)
    return (annulus & transmitting).astype(np.float32)


def star_field_metadata(cfg: dict[str, Any]) -> dict[str, Any]:
    """Star geometry and scan/star placement, for downstream consumers (Change 14, C161).

    SIGN CONVENTION, stated once and used everywhere below.
      * The SCAN FRAME has its origin at the scan centre. `scan.center_on_origin: true`
        means the scan is centred there, so `scan.center_um` is [0, 0] in this frame.
      * `sample.center_offset_um` is the STAR CENTRE expressed in the SCAN FRAME, i.e.
        the mask is evaluated at (x - offset_x, z - offset_z).  So
            star.center_um  ==  sample.center_offset_um            (star seen from the scan)
            scan.center_offset_um  ==  -sample.center_offset_um    (scan seen from the star)
        The two are NEGATIVES of each other; both are emitted so no consumer has to guess.
      * Absent or null offset means the star is centred: star.center_um = [0, 0].

    PERIOD vs SEPARATION: the mask helper's `*_sep_um` is a HALF period
    (r = sep / (pi / n)), so the FULL period at a radius R is 2*pi*R/n.  The values
    reported here as `*_period_um` are FULL periods computed from the config actually
    used - never restated from a specification - so a consumer can check them.
    """
    s = cfg.get("sample", {}) or {}
    n = int(s.get("n_star", 0) or 0)
    off = s.get("center_offset_um") or [0.0, 0.0]
    off = [float(off[0]), float(off[1])]
    pattern = s.get("pattern")
    if pattern != "au_on_sinx_siemens_star":
        # Change 16.  Every non-star config still carries n_star and *_sep_um from the star
        # template and the image path ignores them.  Reporting them here would turn dead keys
        # into an assertion about the object, which is the very failure Change 14 exists to
        # prevent.  Say what the object IS and leave no star-shaped key to be misread.
        return {
            "has_siemens_star": False,
            "pattern": pattern,
            "why_no_star_geometry": ("this case does not use the Siemens-star object, so spoke count, "
                                     "star centre and periods are undefined for it. The config's "
                                     "n_star / *_sep_um keys are inert leftovers of the star template "
                                     "and describe nothing that was simulated."),
            "inert_config_keys_present": {k: s.get(k) for k in
                                          ("n_star", "outer_sep_um", "inner_sep_um")
                                          if k in s},
            "image_path": s.get("image_path"),
            "image_extent_um": s.get("image_extent_um"),
        }
    out: dict[str, Any] = {
        "has_siemens_star": True,
        "n_spokes": n,
        "center_um": off,
        "center_um_frame": "scan frame; origin at the scan centre; +x, +z as in x_m / z_m",
        "pattern": pattern,
    }
    if n > 0:
        dth = math.pi / float(n)
        r_out = float(s.get("outer_sep_um", 0.0)) / dth
        r_in = float(s.get("inner_sep_um", 0.0)) / dth
        out.update({
            "outer_radius_um": r_out,
            "inner_radius_um": r_in,
            "outer_period_um": TWO_PI * r_out / n,
            "inner_period_um": TWO_PI * r_in / n,
            "outer_sep_um_half_period": float(s.get("outer_sep_um", 0.0)),
            "inner_sep_um_half_period": float(s.get("inner_sep_um", 0.0)),
            "radius_from_scan_centre_um": float(math.hypot(off[0], off[1])),
        })
    return out


def load_object_image_array(path: Path) -> np.ndarray:
    """Load a 2-D grayscale Au-occupancy image in [0, 1] (PtychoLab v10 extension).

    Accepts .npy or any matplotlib-readable raster (.png/.tif/...). RGB(A) input
    is reduced to luminance-free plain channel mean; integer input is scaled by
    its dtype maximum. The result is clipped to [0, 1].
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"sample.image_path not found: {path}")
    if path.suffix.lower() == ".npy":
        img = np.load(path)
    else:
        img = plt.imread(path)
    img = np.asarray(img)
    if img.ndim == 3:
        if img.shape[2] >= 3:
            img = np.mean(img[:, :, :3], axis=2)
        else:
            img = img[:, :, 0]
    if img.ndim != 2:
        raise ValueError(f"object image must be 2-D, got shape {np.shape(img)}: {path}")
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        img = img.astype(np.float64) / float(info.max)
    img = np.asarray(img, dtype=np.float32)
    if not np.all(np.isfinite(img)):
        raise ValueError(f"object image contains non-finite values: {path}")
    lo = float(np.min(img))
    hi = float(np.max(img))
    if lo < -1e-3 or hi > 1.0 + 1e-3:
        print(f"[warn] object image range [{lo:.4f}, {hi:.4f}] outside [0, 1]; clipping: {path}")
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def resample_image_to_object_grid(image: np.ndarray, axes: Axes2D, extent_x_m: float) -> np.ndarray:
    """Bilinearly place `image` on the object grid, centred on the origin.

    `extent_x_m` is the physical width (x) covered by the image; the z extent is
    derived from the image aspect ratio so pixels stay square. Rows map to
    increasing z and columns to increasing x (no flip), so the exported truth map
    is index-aligned with the source image. Outside the image the occupancy is 0
    (bare membrane).
    """
    n_rows, n_cols = image.shape
    if extent_x_m <= 0.0:
        raise ValueError("sample.image_extent_um must be positive")
    dx_img = float(extent_x_m) / float(n_cols)
    dz_img = dx_img  # square pixels; z extent follows the aspect ratio
    x0 = -0.5 * float(extent_x_m) + 0.5 * dx_img
    z0 = -0.5 * (dz_img * n_rows) + 0.5 * dz_img
    col = (np.asarray(axes.x_m, dtype=np.float64) - x0) / dx_img
    row = (np.asarray(axes.z_m, dtype=np.float64) - z0) / dz_img
    cc, rr = np.meshgrid(col, row, indexing="xy")
    out = ndi.map_coordinates(
        image.astype(np.float32), np.stack([rr, cc]), order=1, mode="constant", cval=0.0, prefilter=False
    )
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def build_image_object_mask(axes: Axes2D, sample_cfg: dict[str, Any]) -> np.ndarray:
    """Au-occupancy mask from an external image (PtychoLab v10 extension)."""
    image_path = sample_cfg.get("image_path", None)
    if image_path in (None, "", "null"):
        raise ValueError('sample.pattern == "image_gold_thickness" requires sample.image_path')
    image = load_object_image_array(Path(str(image_path)))
    extent_um = float(sample_cfg.get("image_extent_um", 40.0))
    return resample_image_to_object_grid(image, axes, extent_um * 1e-6)


def correlated_random_field(shape: tuple[int, int], corr_len_px: float, rng: np.random.Generator) -> np.ndarray:
    if corr_len_px <= 0.0:
        return np.zeros(shape, dtype=np.float32)
    arr = rng.normal(size=shape).astype(np.float32)
    arr = ndi.gaussian_filter(arr, sigma=float(corr_len_px), mode="reflect")
    arr -= float(np.mean(arr))
    std = float(np.std(arr))
    if std > 0:
        arr /= std
    return arr.astype(np.float32)


def build_object_grid(cfg: dict[str, Any], sample_grid: SampleGrid, positions: list[Position], rng: np.random.Generator) -> ObjectGrid:
    scfg = cfg["sample"]
    mcfg = scfg["membrane"]
    gcfg = scfg["gold"]
    mixed = cfg["mixed_state"]
    stab = cfg["stability"]

    # PtychoLab v10: the object half-extent term comes from the Siemens-star outer
    # radius (legacy) or from image_extent_um/2 for the image-driven object.
    pattern = str(scfg.get("pattern", "au_on_sinx_siemens_star"))
    use_image_object = pattern == "image_gold_thickness"
    if use_image_object:
        star_radius_m = 0.5 * float(scfg.get("image_extent_um", 40.0)) * 1e-6
    else:
        r_out_um, _ = star_radii_from_helper_semantics(int(scfg["n_star"]), float(scfg["outer_sep_um"]), float(scfg["inner_sep_um"]))
        star_radius_m = r_out_um * 1e-6

    txs = np.asarray([p.tx_m for p in positions], dtype=np.float64)
    tzs = np.asarray([p.tz_m for p in positions], dtype=np.float64)
    half_win = 0.5 * sample_grid.window_x_m

    shift_margin_m = 0.0
    if bool(stab.get("enabled", True)):
        shift_margin_m += 5.0 * float(stab.get("rms_shift_nm", 0.0)) * 1e-9
    if bool(mixed.get("enabled", True)):
        shift_margin_m += 4.0 * float(mixed.get("mode_shift_sigma_nm", 0.0)) * 1e-9
    shift_margin_m += 2.0e-6
    # PtychoLab v10 (c02, C79): `partial_coherence.mode: shifted_probes` offsets the
    # extracted patch by up to quad_half_sigma * sigma_theta * pinhole_to_sample
    # (2.7 um at the baseline), which the margin above did not cover.  On the
    # Siemens star the 45.8 um outer radius hides this; on an image object the
    # patch runs off the grid.  The extra margin is an explicit config key so that
    # every rung of a ladder can share one grid (and hence one roughness
    # realisation) whether or not that rung uses the mode sum.
    shift_margin_m += float(scfg.get("object_grid_extra_margin_um", 0.0)) * 1e-6

    x_min = min(float(np.min(txs) - half_win - shift_margin_m), -star_radius_m - 2.0e-6)
    x_max = max(float(np.max(txs) + half_win + shift_margin_m), +star_radius_m + 2.0e-6)
    z_min = min(float(np.min(tzs) - half_win - shift_margin_m), -star_radius_m - 2.0e-6)
    z_max = max(float(np.max(tzs) + half_win + shift_margin_m), +star_radius_m + 2.0e-6)

    dx = sample_grid.pixel_size_m
    nx = int(math.ceil((x_max - x_min) / dx)) + 4
    nz = int(math.ceil((z_max - z_min) / dx)) + 4
    if nx % 2 == 1:
        nx += 1
    if nz % 2 == 1:
        nz += 1

    x_axis = x_min + np.arange(nx) * dx
    z_axis = z_min + np.arange(nz) * dx
    obj_axes = Axes2D(x_m=x_axis, z_m=z_axis, dx_m=dx, dz_m=dx)

    if use_image_object:
        binary_mask = build_image_object_mask(obj_axes, scfg)
    else:
        binary_mask = make_binary_siemens_star_mask(
            obj_axes,
            n_star=int(scfg["n_star"]),
            outer_sep_um=float(scfg["outer_sep_um"]),
            inner_sep_um=float(scfg["inner_sep_um"]),
            center_offset_um=scfg.get("center_offset_um"),   # Change 13 (audit G4)
        )

    edge_sigma_px = float(scfg.get("edge_blur_sigma_nm", 0.0)) * 1e-9 / max(dx, 1e-18)
    if edge_sigma_px > 0.0:
        soft_mask = ndi.gaussian_filter(binary_mask, sigma=edge_sigma_px, mode="nearest")
        soft_mask = np.clip(soft_mask, 0.0, 1.0)
    else:
        soft_mask = binary_mask.astype(np.float32)

    mem_corr_px = float(mcfg.get("corr_len_um", 0.0)) * 1e-6 / max(dx, 1e-18)
    gold_corr_px = float(gcfg.get("corr_len_um", 0.0)) * 1e-6 / max(dx, 1e-18)
    mem_field = correlated_random_field((nz, nx), mem_corr_px, rng)
    gold_field = correlated_random_field((nz, nx), gold_corr_px, rng)

    mem_rms = float(mcfg.get("thickness_rms_fraction", 0.0))
    gold_rms = float(gcfg.get("thickness_rms_fraction", 0.0))

    membrane_thick = float(mcfg["thickness_nm"]) * 1e-9 * np.clip(1.0 + mem_rms * mem_field, 0.2, 5.0)
    gold_thick = float(gcfg["thickness_nm"]) * 1e-9 * soft_mask * np.clip(1.0 + gold_rms * gold_field, 0.0, 5.0)

    return ObjectGrid(
        axes=obj_axes,
        gold_thickness_m=gold_thick.astype(np.float32),
        membrane_thickness_m=membrane_thick.astype(np.float32),
        star_mask_soft=soft_mask.astype(np.float32),
        x_min_m=float(x_axis[0]),
        z_min_m=float(z_axis[0]),
    )


def save_truth_object_maps(
    path: Path,
    cfg: dict[str, Any],
    object_grid: ObjectGrid,
    sample_grid: SampleGrid,
    positions: list[Position],
) -> dict[str, Any]:
    """Export the *simulated* ground-truth object maps (PtychoLab v10 extension).

    Output-only: nothing here feeds back into the physics. The maps are the real
    truth consumed by the forward model, i.e. they already include the edge blur
    and the correlated roughness fields, which the source npy in 10_objects does
    not. Cropped to the scanned area plus `sample.truth_crop_margin_um` so the
    stored region matches what rPIE can actually determine.
    """
    scfg = cfg["sample"]
    axes = object_grid.axes
    margin_m = float(scfg.get("truth_crop_margin_um", 6.0)) * 1e-6
    txs = np.asarray([p.tx_m for p in positions], dtype=np.float64)
    tzs = np.asarray([p.tz_m for p in positions], dtype=np.float64)
    x_lo, x_hi = float(np.min(txs)) - margin_m, float(np.max(txs)) + margin_m
    z_lo, z_hi = float(np.min(tzs)) - margin_m, float(np.max(tzs)) + margin_m

    ix0 = int(np.clip(np.searchsorted(axes.x_m, x_lo, side="left"), 0, axes.x_m.size - 1))
    ix1 = int(np.clip(np.searchsorted(axes.x_m, x_hi, side="right"), ix0 + 1, axes.x_m.size))
    iz0 = int(np.clip(np.searchsorted(axes.z_m, z_lo, side="left"), 0, axes.z_m.size - 1))
    iz1 = int(np.clip(np.searchsorted(axes.z_m, z_hi, side="right"), iz0 + 1, axes.z_m.size))

    sl = (slice(iz0, iz1), slice(ix0, ix1))
    gold = np.asarray(object_grid.gold_thickness_m[sl], dtype=np.float32)
    mask = np.asarray(object_grid.star_mask_soft[sl], dtype=np.float32)
    mem = np.asarray(object_grid.membrane_thickness_m[sl], dtype=np.float32)
    x_axis = np.asarray(axes.x_m[ix0:ix1], dtype=np.float64)
    z_axis = np.asarray(axes.z_m[iz0:iz1], dtype=np.float64)

    e0 = float(cfg["energy"]["center_eV"])
    delta_au, beta_au = material_delta_beta(scfg["gold"], e0)
    k0 = TWO_PI / wavelength_m(e0)

    info = {
        "pattern": str(scfg.get("pattern", "au_on_sinx_siemens_star")),
        "crop_ix0": ix0,
        "crop_ix1": ix1,
        "crop_iz0": iz0,
        "crop_iz1": iz1,
        "crop_shape": [int(gold.shape[0]), int(gold.shape[1])],
        "object_grid_shape": [int(axes.z_m.size), int(axes.x_m.size)],
        "pixel_size_m": float(axes.dx_m),
        "truth_crop_margin_um": float(margin_m * 1e6),
        "gold_thickness_max_nm": float(np.max(gold) * 1e9),
        "max_phase_shift_rad": float(k0 * delta_au * np.max(gold)),
    }

    with h5py.File(path, "w") as hf:
        hf.create_dataset("gold_thickness_m", data=gold, compression="gzip")
        hf.create_dataset("soft_mask", data=mask, compression="gzip")
        hf.create_dataset("membrane_thickness_m", data=mem, compression="gzip")
        hf.create_dataset("x_m", data=x_axis)
        hf.create_dataset("z_m", data=z_axis)
        hf.attrs["description"] = (
            "Ground-truth object maps as used by the forward model (edge blur and "
            "correlated roughness included), cropped to the scanned area."
        )
        hf.attrs["soft_mask_meaning"] = "Au areal occupancy in [0, 1] before roughness modulation."
        hf.attrs["energy_center_eV"] = e0
        hf.attrs["au_delta_at_center"] = float(delta_au)
        hf.attrs["au_beta_at_center"] = float(beta_au)
        hf.attrs["phase_rad_per_m_of_gold"] = float(k0 * delta_au)
        # Change 14 (C161): star geometry and scan/star placement, so a consumer never has
        # to assume n_star = 36 or that the star centre is the ROI centre.
        _sf = star_field_metadata(cfg)
        for _k, _v in _sf.items():
            # Change 17: an HDF5 attribute holds scalars and arrays, not nested containers.
            # Change 16's non-star record carries a dict, which raised
            # "Object dtype dtype('O') has no native HDF5 equivalent". Anything that is not a
            # scalar or a flat numeric sequence is stored as JSON so it survives readably
            # rather than crashing the run or being dropped.
            if isinstance(_v, (list, tuple)):
                try:
                    hf.attrs[f"star.{_k}"] = np.asarray(_v, dtype=float)
                except (TypeError, ValueError):
                    hf.attrs[f"star.{_k}"] = json.dumps(_v)
            elif isinstance(_v, dict):
                hf.attrs[f"star.{_k}"] = json.dumps(_v)
            elif _v is None:
                hf.attrs[f"star.{_k}"] = "null"
            else:
                hf.attrs[f"star.{_k}"] = _v
        hf.attrs["scan.center_um"] = np.asarray([0.0, 0.0], dtype=float)
        # Change 17: non-star metadata has no center_um; this used to be an unconditional
        # lookup and would have raised KeyError the moment the line above stopped crashing.
        _off = _sf.get("center_um")
        if _off is not None:
            hf.attrs["scan.center_offset_um"] = np.asarray([-_off[0], -_off[1]], dtype=float)
        hf.attrs["placement_sign_convention"] = (
            "star.center_um is the star centre in the SCAN frame (origin = scan centre); "
            "scan.center_offset_um is its negative, the scan centre in the STAR frame.")
        for key, value in info.items():
            hf.attrs[key] = value
    return info


def build_patch_map(obj_axes: Axes2D, patch_axes: Axes2D, tx_m: float, tz_m: float) -> PatchMap:
    x0_abs = float(patch_axes.x_m[0] + tx_m)
    z0_abs = float(patch_axes.z_m[0] + tz_m)
    x0 = (x0_abs - obj_axes.x_m[0]) / obj_axes.dx_m
    z0 = (z0_abs - obj_axes.z_m[0]) / obj_axes.dz_m
    ix = int(math.floor(x0))
    iz = int(math.floor(z0))
    fx = float(x0 - ix)
    fz = float(z0 - iz)
    w00 = (1.0 - fx) * (1.0 - fz)
    w01 = fx * (1.0 - fz)
    w10 = (1.0 - fx) * fz
    w11 = fx * fz
    return PatchMap(ix=ix, iz=iz, fx=fx, fz=fz, w00=w00, w01=w01, w10=w10, w11=w11)


def extract_patch_bilinear(arr: np.ndarray, pm: PatchMap, patch_shape: tuple[int, int]) -> np.ndarray:
    nz, nx = patch_shape
    ix = pm.ix
    iz = pm.iz
    if ix < 0 or iz < 0 or ix + nx + 1 > arr.shape[1] or iz + nz + 1 > arr.shape[0]:
        raise ValueError(
            f"patch out of bounds: arr={arr.shape}, start=({iz},{ix}), patch={patch_shape}"
        )
    s00 = arr[iz : iz + nz, ix : ix + nx]
    s01 = arr[iz : iz + nz, ix + 1 : ix + 1 + nx]
    s10 = arr[iz + 1 : iz + 1 + nz, ix : ix + nx]
    s11 = arr[iz + 1 : iz + 1 + nz, ix + 1 : ix + 1 + nx]
    return pm.w00 * s00 + pm.w01 * s01 + pm.w10 * s10 + pm.w11 * s11


def extract_sample_transmission(
    object_grid: ObjectGrid,
    patch_axes: Axes2D,
    tx_m: float,
    tz_m: float,
    energy_eV: float,
    sample_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    pm = build_patch_map(object_grid.axes, patch_axes, tx_m, tz_m)
    patch_shape = (patch_axes.z_m.size, patch_axes.x_m.size)
    gold_t = extract_patch_bilinear(object_grid.gold_thickness_m, pm, patch_shape)
    mem_t = extract_patch_bilinear(object_grid.membrane_thickness_m, pm, patch_shape)
    mask = extract_patch_bilinear(object_grid.star_mask_soft, pm, patch_shape)

    mem_T = transmission_from_thickness(mem_t, sample_cfg["membrane"], energy_eV)
    gold_T = transmission_from_thickness(gold_t, sample_cfg["gold"], energy_eV)
    total_T = mem_T * gold_T
    return total_T.astype(np.complex64), mask.astype(np.float32)


# -----------------------------------------------------------------------------
# Pinhole / probe models
# -----------------------------------------------------------------------------
def make_equivalent_incident_wave_at_pinhole(cfg: dict[str, Any], axes: Axes2D, energy_eV: float) -> np.ndarray:
    gcfg = cfg["geometry"]
    bcfg = cfg["beam_after_mirror"]
    wavelength = wavelength_m(energy_eV)
    remaining_focus = float(gcfg["mirror_focus_from_mirror_m"]) - float(gcfg["mirror_to_pinhole_m"])

    field = np.ones((axes.z_m.size, axes.x_m.size), dtype=np.complex128)
    field *= gaussian_envelope(axes, float(bcfg.get("incident_gaussian_fwhm_um", 0.0)) * 1e-6)
    field *= quadratic_converging_phase(axes, wavelength, remaining_focus)
    field *= low_order_aberration_phase(axes, bcfg.get("aberration", {}))
    field *= mirror_phase_screen(axes, bcfg.get("phase_screen", None), wavelength)
    return field


def mirror_phase_screen(axes: Axes2D, screen_cfg: dict[str, Any] | None,
                        wavelength_m_: float) -> np.ndarray | float:
    """High-spatial-frequency COHERENT wavefront error on the beam reaching the
    pinhole (PtychoLab v10, campaign c02, hypothesis H2 of unresolved item U1).

    Absent or disabled => returns the scalar 1.0, so the frozen path is untouched.

    U1: the paper computes a 1 mrad full angle "from the beam on the detector"
    (112.3 detector px), while this model's open beam is 20.27 px FWHM.  H2 is that
    a mirror figure error / multilayer roughness scatters a coherent halo around the
    beam, widening the detector footprint WITHOUT destroying the coherence -- the
    discriminator against H1 (a larger incoherent spread), which widens the
    footprint AND destroys the speckle visibility.

    The screen is a Gaussian random phase with rms `rms_rad` and Gaussian
    autocorrelation length `corr_len_um`.  A screen of correlation length L
    scatters into a characteristic angle theta ~ lambda / (pi L), so
    `corr_len_um` sets WHERE the halo lands and `rms_rad` sets HOW MUCH goes there
    (for small rms the scattered fraction is ~rms^2).

    Deterministic in `seed`, so a screen is reproducible and can be held fixed
    while its amplitude is varied.
    """
    if not screen_cfg or not bool(screen_cfg.get("enabled", False)):
        return 1.0
    rms_rad = float(screen_cfg.get("rms_rad", 0.0))
    corr_len_m = float(screen_cfg.get("corr_len_um", 1.0)) * 1e-6
    if rms_rad <= 0.0 or corr_len_m <= 0.0:
        return 1.0
    rng = np.random.default_rng(int(screen_cfg.get("seed", 20260908)))
    white = rng.standard_normal((axes.z_m.size, axes.x_m.size))
    # Gaussian autocorrelation of length corr_len_m: filter white noise with a
    # Gaussian of sigma = corr_len / sqrt(2) in each axis, then renormalise the rms.
    sig_px_x = (corr_len_m / math.sqrt(2.0)) / axes.dx_m
    sig_px_z = (corr_len_m / math.sqrt(2.0)) / axes.dz_m
    smooth = ndi.gaussian_filter(white, sigma=(sig_px_z, sig_px_x), mode="wrap")
    s = float(np.std(smooth))
    if s <= 0.0:
        return 1.0
    phase = rms_rad * (smooth / s)
    return np.exp(1j * phase)


def propagate_through_thick_pinhole(
    incident_field: np.ndarray,
    cfg: dict[str, Any],
    axes: Axes2D,
    energy_eV: float,
) -> np.ndarray:
    pcfg = cfg["pinhole"]
    thickness_m = float(pcfg.get("thickness_um", 0.0)) * 1e-6
    n_steps = max(1, int(pcfg.get("multislice_steps", 1)))
    lam = wavelength_m(energy_eV)
    edge_sigma = float(pcfg.get("edge_transition_nm", 0.0)) * 1e-9
    ellip = float(pcfg.get("ellipticity", 0.0))
    cx = float(pcfg.get("center_offset_x_nm", 0.0)) * 1e-9
    cz = float(pcfg.get("center_offset_z_nm", 0.0)) * 1e-9
    taper = float(pcfg.get("taper_half_angle_mrad", 0.0)) * 1e-3
    wall_cfg = pcfg["wall_material"]

    if thickness_m <= 0.0:
        open_frac = soft_circular_open_fraction(
            axes,
            float(pcfg["diameter_um"]) * 1e-6,
            edge_sigma,
            center_x_m=cx,
            center_z_m=cz,
            ellipticity=ellip,
        )
        return incident_field * open_frac

    dz = thickness_m / n_steps
    wall_slice_T = transmission_from_thickness(dz, wall_cfg, energy_eV)
    field = np.asarray(incident_field, dtype=np.complex128)
    base_radius = 0.5 * float(pcfg["diameter_um"]) * 1e-6

    for step in range(n_steps):
        z_local = (step - 0.5 * (n_steps - 1)) * dz
        radius_here = max(0.2e-6, base_radius + z_local * math.tan(taper))
        open_frac = soft_circular_open_fraction(
            axes,
            2.0 * radius_here,
            edge_sigma,
            center_x_m=cx,
            center_z_m=cz,
            ellipticity=ellip,
        )
        trans = open_frac + (1.0 - open_frac) * wall_slice_T
        field = field * trans
        if step != n_steps - 1:
            field = angular_spectrum_propagate(field, lam, axes.dx_m, axes.dz_m, dz)
    return field


def precompute_base_probes_by_energy(
    cfg: dict[str, Any],
    sample_grid: SampleGrid,
    energies_eV: np.ndarray,
    complex_dtype: np.dtype,
) -> list[np.ndarray]:
    axes = sample_grid.axes
    out: list[np.ndarray] = []
    for energy_eV in energies_eV:
        inc = make_equivalent_incident_wave_at_pinhole(cfg, axes, float(energy_eV))
        after_pin = propagate_through_thick_pinhole(inc, cfg, axes, float(energy_eV))
        probe_sample = angular_spectrum_propagate(
            after_pin,
            wavelength_m(float(energy_eV)),
            axes.dx_m,
            axes.dz_m,
            float(cfg["geometry"]["pinhole_to_sample_m"]),
        )
        out.append(np.asarray(probe_sample, dtype=complex_dtype))
    return out


def build_modes(cfg: dict[str, Any]) -> list[Mode]:
    mcfg = cfg["mixed_state"]
    enabled = bool(mcfg.get("enabled", True))
    if not enabled:
        return [Mode(mode_idx=0, weight=1.0, shift_x_m=0.0, shift_z_m=0.0, tilt_x_rad=0.0, tilt_z_rad=0.0)]

    n_modes = int(mcfg.get("n_modes", 1))
    shift_sigma_m = float(mcfg.get("mode_shift_sigma_nm", 0.0)) * 1e-9
    tilt_sigma_rad = float(mcfg.get("mode_tilt_sigma_urad", 0.0)) * 1e-6
    layout = str(mcfg.get("layout", "cross")).lower()

    modes: list[Mode] = []
    if n_modes == 1:
        return [Mode(mode_idx=0, weight=1.0, shift_x_m=0.0, shift_z_m=0.0, tilt_x_rad=0.0, tilt_z_rad=0.0)]

    if layout == "cross" and n_modes >= 5:
        center_w = float(mcfg.get("weights_center_fraction", 0.40))
        side_w = (1.0 - center_w) / 4.0
        raw = [
            (center_w, 0.0, 0.0, 0.0, 0.0),
            (side_w, +shift_sigma_m, 0.0, +tilt_sigma_rad, 0.0),
            (side_w, -shift_sigma_m, 0.0, -tilt_sigma_rad, 0.0),
            (side_w, 0.0, +shift_sigma_m, 0.0, +tilt_sigma_rad),
            (side_w, 0.0, -shift_sigma_m, 0.0, -tilt_sigma_rad),
        ]
        if n_modes > 5:
            # Additional diagonal modes with smaller weight.
            rem = n_modes - 5
            diag_w = 0.5 * side_w / max(rem, 1)
            extras = []
            signs = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
            for i in range(rem):
                sx, sz = signs[i % 4]
                extras.append((diag_w, 0.7 * sx * shift_sigma_m, 0.7 * sz * shift_sigma_m,
                               0.7 * sx * tilt_sigma_rad, 0.7 * sz * tilt_sigma_rad))
            raw.extend(extras)
        total = sum(v[0] for v in raw)
        for idx, (w, sx, sz, tx, tz) in enumerate(raw):
            modes.append(Mode(mode_idx=idx, weight=w / total, shift_x_m=sx, shift_z_m=sz, tilt_x_rad=tx, tilt_z_rad=tz))
        return modes

    # Generic fallback: random Gaussian modes around the central mode.
    rng = np.random.default_rng(int(mcfg.get("random_seed", 20240318)))
    raw = [(1.0, 0.0, 0.0, 0.0, 0.0)]
    for _ in range(n_modes - 1):
        sx = rng.normal(scale=shift_sigma_m)
        sz = rng.normal(scale=shift_sigma_m)
        tx = rng.normal(scale=tilt_sigma_rad)
        tz = rng.normal(scale=tilt_sigma_rad)
        w = math.exp(-0.5 * ((sx / max(shift_sigma_m, 1e-18)) ** 2 + (sz / max(shift_sigma_m, 1e-18)) ** 2))
        raw.append((w, sx, sz, tx, tz))
    total = sum(v[0] for v in raw)
    for idx, (w, sx, sz, tx, tz) in enumerate(raw):
        modes.append(Mode(mode_idx=idx, weight=w / total, shift_x_m=sx, shift_z_m=sz, tilt_x_rad=tx, tilt_z_rad=tz))
    return modes


def make_reconstruction_prior_probe(cfg: dict[str, Any], sample_grid: SampleGrid, energy_eV: float, complex_dtype: np.dtype) -> np.ndarray:
    rcfg = cfg["reconstruction_prior"]
    axes = sample_grid.axes
    lam = wavelength_m(energy_eV)
    model = str(rcfg.get("model", "simplified_truth_like_probe")).lower()

    # Generic paper-style Gaussian-convergent guess.
    full_angle_mrad = float(rcfg.get("full_angle_mrad", 1.0))
    defocus_mm = float(rcfg.get("defocus_mm", 10.0))
    fwhm_um = float(rcfg.get("gaussian_fwhm_um", 5.0))
    width_err = 1.0 + float(rcfg.get("width_error_fraction", 0.05))
    phase_err = 1.0 + float(rcfg.get("phase_error_fraction", 0.06))

    amp = gaussian_envelope(axes, fwhm_um * width_err * 1e-6)
    phase = quadratic_converging_phase(axes, lam, defocus_mm * phase_err * 1e-3)
    alpha_half = 0.5 * full_angle_mrad * 1e-3
    xx, zz = np.meshgrid(axes.x_m, axes.z_m, indexing="xy")
    r = np.hypot(xx, zz)
    extra = np.exp(1j * (r / max(1e-6, 4.0e-6)) ** 2 * alpha_half * 0.5)
    paper_guess = amp * phase * extra

    if model == "paper_convergent_beam_guess":
        return np.asarray(paper_guess, dtype=complex_dtype)

    if model != "simplified_truth_like_probe":
        raise ValueError("reconstruction_prior.model must be 'paper_convergent_beam_guess' or 'simplified_truth_like_probe'")

    # Compensated prior for the current lightweight reconstructor:
    # preserve the same pinhole geometry but simplify the aberration and wall
    # propagation so the prior is truth-like without becoming exact.
    tmp_cfg = copy.deepcopy(cfg)
    tmp_cfg["beam_after_mirror"]["aberration"]["astigmatism_rad"] *= float(rcfg.get("simplified_aberration_scale", 0.25))
    tmp_cfg["beam_after_mirror"]["aberration"]["coma_rad"] *= float(rcfg.get("simplified_aberration_scale", 0.25))
    tmp_cfg["pinhole"]["multislice_steps"] = max(1, int(rcfg.get("simplified_pinhole_multislice_steps", 1)))
    tmp_cfg["pinhole"]["edge_transition_nm"] = float(rcfg.get("simplified_soft_edge_sigma_nm", 12.0))
    tmp_cfg["pinhole"]["ellipticity"] = 0.0
    tmp_cfg["pinhole"]["center_offset_x_nm"] = 0.0
    tmp_cfg["pinhole"]["center_offset_z_nm"] = 0.0

    inc = make_equivalent_incident_wave_at_pinhole(tmp_cfg, axes, energy_eV)
    after_pin = propagate_through_thick_pinhole(inc, tmp_cfg, axes, energy_eV)
    truth_like = angular_spectrum_propagate(
        after_pin,
        lam,
        axes.dx_m,
        axes.dz_m,
        float(tmp_cfg["geometry"]["pinhole_to_sample_m"]),
    )

    blur_sigma = float(rcfg.get("simplified_blur_sigma_px", 0.9))
    if blur_sigma > 0.0:
        re = ndi.gaussian_filter(np.real(truth_like), sigma=blur_sigma)
        im = ndi.gaussian_filter(np.imag(truth_like), sigma=blur_sigma)
        truth_like = re + 1j * im

    blend = max(0.0, min(1.0, float(rcfg.get("simplified_truth_blend", 0.18))))
    probe = (1.0 - blend) * truth_like + blend * paper_guess

    # Small residual mismatch so this still is not an inverse crime.
    probe = probe * gaussian_envelope(axes, fwhm_um * (1.0 + 0.5 * (width_err - 1.0)) * 1e-6)
    probe = probe * quadratic_converging_phase(axes, lam, defocus_mm * (1.0 + 0.5 * (phase_err - 1.0)) * 1e-3)

    norm = float(np.sqrt(np.sum(np.abs(probe) ** 2, dtype=np.float64)))
    if norm > 0:
        probe = probe / norm
    return np.asarray(probe, dtype=complex_dtype)


# -----------------------------------------------------------------------------
# Timeline / stability
# -----------------------------------------------------------------------------
def ar1_standard_normal(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    rho = max(0.0, min(0.999999, float(rho)))
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    sigma = math.sqrt(max(1e-18, 1.0 - rho * rho))
    out[0] = rng.normal()
    for i in range(1, n):
        out[i] = rho * out[i - 1] + sigma * rng.normal()
    out -= float(np.mean(out))
    std = float(np.std(out))
    if std > 0:
        out /= std
    return out


BINOMIAL_HALF_SEED_TAG = 20260907


def binomial_half_rng(counts_rng_seed: int, file_idx: int) -> np.random.Generator:
    """Per-frame generator for the binomial (Poisson-thinning) half split.

    PtychoLab v10 / campaign c02, decision C28.  Seeded per frame so that the
    in-forward path and the post-hoc tool
    `campaigns/<cid>/20_forward/tools/thin_halves.py` produce bit-identical
    half datasets from the same full frames, independently of iteration order.
    """
    return np.random.default_rng([int(counts_rng_seed), BINOMIAL_HALF_SEED_TAG, int(file_idx)])


def choose_indices_from_weights(weights: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(np.arange(weights.size), size=size, replace=True, p=weights / np.sum(weights))


def build_timeline(
    cfg: dict[str, Any],
    positions: list[Position],
    energies_eV: np.ndarray,
    energy_weights: np.ndarray,
    modes: list[Mode],
    rng: np.random.Generator,
) -> list[TimelineState]:
    tcfg = cfg["temporal"]
    scfg = cfg["stability"]
    write_half = bool(cfg["photon_statistics"].get("write_half_datasets", True))
    half_mode = str(tcfg.get("half_split_mode", "odd_even_subframes")).lower()

    subframes_per_pos = int(tcfg.get("subframes_per_position", 1))
    if subframes_per_pos < 1:
        raise ValueError("temporal.subframes_per_position must be >= 1")
    if write_half and half_mode == "odd_even_subframes" and subframes_per_pos < 2:
        raise ValueError("Need at least 2 subframes per position to build odd/even half datasets")
    if half_mode not in {"odd_even_subframes", "binomial_thinning"}:
        raise ValueError("temporal.half_split_mode must be 'odd_even_subframes' or 'binomial_thinning'")

    n_total = len(positions) * subframes_per_pos

    mode_weights = np.asarray([m.weight for m in modes], dtype=np.float64)
    energy_pick = choose_indices_from_weights(np.asarray(energy_weights, dtype=np.float64), n_total, rng)
    mode_pick = choose_indices_from_weights(mode_weights, n_total, rng)

    if bool(scfg.get("enabled", True)):
        corr_len_pos = float(scfg.get("correlation_length_positions", 40.0))
        corr_len_sub = max(1.0, corr_len_pos * subframes_per_pos)
        rho = math.exp(-1.0 / corr_len_sub)

        g1 = ar1_standard_normal(n_total, rho, rng)
        g2 = ar1_standard_normal(n_total, rho, rng)
        g3 = ar1_standard_normal(n_total, rho, rng)
        g4 = ar1_standard_normal(n_total, rho, rng)
        g5 = ar1_standard_normal(n_total, rho, rng)

        shift_sigma = float(scfg.get("rms_shift_nm", 0.0)) * 1e-9
        tilt_sigma = float(scfg.get("rms_tilt_urad", 0.0)) * 1e-6
        int_sigma = float(scfg.get("rms_intensity_fraction", 0.0))
        c_st = max(0.0, min(1.0, float(scfg.get("shared_coupling_shift_tilt", 0.70))))
        c_si = max(0.0, min(1.0, float(scfg.get("shared_coupling_intensity", 0.65))))

        shift_x = shift_sigma * g1
        shift_z = shift_sigma * g2
        tilt_x = tilt_sigma * (c_st * g1 + math.sqrt(max(0.0, 1.0 - c_st * c_st)) * g3)
        tilt_z = tilt_sigma * (c_st * g2 + math.sqrt(max(0.0, 1.0 - c_st * c_st)) * g4)
        log_intensity = int_sigma * (c_si * 0.5 * (g1 + g2) + math.sqrt(max(0.0, 1.0 - c_si * c_si)) * g5)
        intensity = np.exp(log_intensity)
    else:
        shift_x = np.zeros(n_total, dtype=np.float64)
        shift_z = np.zeros(n_total, dtype=np.float64)
        tilt_x = np.zeros(n_total, dtype=np.float64)
        tilt_z = np.zeros(n_total, dtype=np.float64)
        intensity = np.ones(n_total, dtype=np.float64)

    outlier_flags = np.zeros(n_total, dtype=bool)
    events = scfg.get("outlier_events", []) or []
    for evt in events:
        pos_1b = int(evt["position_index_1based"])
        if pos_1b < 1 or pos_1b > len(positions):
            continue
        start = (pos_1b - 1) * subframes_per_pos
        stop = start + subframes_per_pos
        intensity[start:stop] *= float(evt.get("intensity_scale", 1.0))
        tilt_x[start:stop] += float(evt.get("extra_tilt_x_urad", 0.0)) * 1e-6
        tilt_z[start:stop] += float(evt.get("extra_tilt_z_urad", 0.0)) * 1e-6
        shift_x[start:stop] += float(evt.get("extra_shift_x_nm", 0.0)) * 1e-9
        shift_z[start:stop] += float(evt.get("extra_shift_z_nm", 0.0)) * 1e-9
        outlier_flags[start:stop] = True

    intensity /= float(np.mean(intensity))

    timeline: list[TimelineState] = []
    gidx = 0
    for pos in positions:
        for sidx in range(subframes_per_pos):
            is_half_A = (sidx % 2 == 0)
            state = TimelineState(
                global_subframe_idx=gidx,
                file_idx=pos.file_idx,
                row_idx=pos.row_idx,
                col_idx=pos.col_idx,
                subframe_idx=sidx,
                is_half_A=is_half_A if half_mode == "odd_even_subframes" else True,
                energy_idx=int(energy_pick[gidx]),
                mode_idx=int(mode_pick[gidx]),
                shift_x_m=float(shift_x[gidx]),
                shift_z_m=float(shift_z[gidx]),
                tilt_x_rad=float(tilt_x[gidx]),
                tilt_z_rad=float(tilt_z[gidx]),
                intensity_scale=float(intensity[gidx]),
                outlier_applied=bool(outlier_flags[gidx]),
            )
            timeline.append(state)
            gidx += 1
    return timeline


# -----------------------------------------------------------------------------
# Simulation core
# -----------------------------------------------------------------------------
def simulate(cfg: dict[str, Any]) -> Path:
    perf = cfg["performance"]
    float_dtype = as_float_dtype(perf.get("float_dtype", "float32"))
    complex_dtype = as_complex_dtype(perf.get("complex_dtype", "complex64"))

    out_root = Path(cfg["output"]["out_root"]).resolve()
    ensure_dir(out_root, overwrite=bool(cfg["output"].get("overwrite", False)))
    diag_dir = out_root / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    save_yaml(out_root / "used_config.yaml", cfg)

    det_grid = build_detector_grid(cfg["detector"])
    e0 = float(cfg["energy"]["center_eV"])
    lam0 = wavelength_m(e0)
    sample_grid = build_sample_grid(cfg, det_grid, e0)
    positions = build_scan_positions(cfg["scan"])

    spectrum_rng = np.random.default_rng(int(cfg["photon_statistics"].get("rng_seed", 5676561)))
    # Change 18 (c03 C03-046).  The object's correlated roughness gets its own optional seed so a
    # drift-realisation sensitivity can vary drift WITHOUT also redrawing the object.  Absent the
    # key the value is rng_seed + 11 exactly as before, so existing results stay byte-identical.
    _obj_seed = cfg["photon_statistics"].get("object_rng_seed", None)
    if _obj_seed is None:
        _obj_seed = int(cfg["photon_statistics"].get("rng_seed", 5676561)) + 11
    object_rng = np.random.default_rng(int(_obj_seed))

    energies_eV, energy_weights, spectrum_info = build_realistic_energy_axis(cfg)
    modes = build_modes(cfg)
    base_probes = precompute_base_probes_by_energy(cfg, sample_grid, energies_eV, complex_dtype=complex_dtype)
    object_grid = build_object_grid(cfg, sample_grid, positions, rng=object_rng)

    # Save object diagnostics.
    if bool(cfg["output"].get("save_png", True)):
        save_image(diag_dir / "object_star_mask_global.png", object_grid.star_mask_soft, object_grid.axes.x_m, object_grid.axes.z_m, "Global soft Siemens-star occupancy", unit="um", cmap="gray")
        save_image(diag_dir / "object_gold_thickness_global_nm.png", object_grid.gold_thickness_m * 1e9, object_grid.axes.x_m, object_grid.axes.z_m, "Gold thickness map [nm]", unit="um", cmap="magma")
        save_image(diag_dir / "object_membrane_thickness_global_nm.png", object_grid.membrane_thickness_m * 1e9, object_grid.axes.x_m, object_grid.axes.z_m, "Membrane thickness map [nm]", unit="um", cmap="viridis")

    # PtychoLab v10: output-only export of the true object maps.
    truth_maps_info: dict[str, Any] | None = None
    if bool(cfg["sample"].get("save_truth_maps", False)):
        truth_maps_info = save_truth_object_maps(
            out_root / "truth_object_maps.h5", cfg, object_grid, sample_grid, positions
        )

    prior_probe = make_reconstruction_prior_probe(cfg, sample_grid, e0, complex_dtype=complex_dtype)
    if bool(cfg["reconstruction_prior"].get("write_probe_init_h5", True)):
        save_probe_h5(
            out_root / str(cfg["reconstruction_prior"].get("filename", "probe_at_sample_plane.h5")),
            prior_probe,
            sample_grid.axes,
            attrs={
                "is_truth_probe": False,
                "description": "Approximate reconstruction prior; intentionally not the exact truth probe.",
                "model": cfg["reconstruction_prior"].get("model", "paper_convergent_beam_guess"),
            },
        )

    if bool(cfg["reconstruction_prior"].get("write_truth_probe_h5", False)):
        save_probe_h5(
            out_root / str(cfg["reconstruction_prior"].get("truth_filename", "truth_probe_debug.h5")),
            base_probes[int(np.argmin(np.abs(energies_eV - e0)))],
            sample_grid.axes,
            attrs={"is_truth_probe": True, "description": "Truth probe at the closest central-energy sample."},
        )

    if bool(cfg["output"].get("save_png", True)):
        save_complex_wave(diag_dir / "probe_prior_for_reconstruction", prior_probe, sample_grid.axes, "Approximate reconstruction prior probe")
        center_probe = base_probes[int(np.argmin(np.abs(energies_eV - e0)))]
        save_complex_wave(diag_dir / "truth_probe_center_energy", center_probe, sample_grid.axes, "Truth probe at center-energy sample")

    # Build timeline after probe/object creation so the same RNG usage is stable.
    timeline = build_timeline(cfg, positions, energies_eV, energy_weights, modes, spectrum_rng)

    # Open-beam normalization: exact expectation averaged over energy + mode, but
    # without temporal fluctuations so the scale refers to the nominal flux.
    z_det = float(cfg["geometry"]["sample_to_detector_m"])
    oversample = int(cfg["detector"]["oversample"])
    open_comp = np.zeros((det_grid.nz_comp, det_grid.nx_comp), dtype=np.float64)

    # PtychoLab v10 (c02): optional additive physics.  Both are inert when the
    # corresponding config keys are absent, so the legacy path is unchanged.
    blur_sigma_px, blur_info = source_blur_sigma_comp_px(cfg, det_grid)
    blur_truncate = float(blur_info.get("kernel_truncate_sigma", 4.0)) if blur_info else 4.0
    pc_mode = str((cfg.get("partial_coherence") or {}).get("mode", "convolution")).lower()
    if pc_mode not in {"convolution", "shifted_probes"}:
        raise ValueError("partial_coherence.mode must be 'convolution' or 'shifted_probes'")
    source_modes: list[dict[str, float]] = []
    if pc_mode == "shifted_probes" and blur_info:
        if bool(cfg["mixed_state"].get("enabled", True)):
            raise ValueError("partial_coherence.mode='shifted_probes' requires mixed_state.enabled: false "
                             "(the source-mode table already carries the spatial coherence)")
        source_modes = build_source_modes(cfg, det_grid)
        blur_sigma_px = None          # the mode sum replaces the convolution
    energy_integration = str(cfg["energy"].get("integration", "sampled")).lower()
    # Change 11 (audit G5): areal-density Jacobian on the per-energy far-field resample.
    # Default False keeps the frozen path byte-identical; see fraunhofer_intensity_resampled.
    resample_jacobian = bool(cfg["energy"].get("resample_jacobian", False))
    half_split_mode = str(cfg["temporal"].get("half_split_mode", "odd_even_subframes")).lower()
    if energy_integration not in {"sampled", "summed"}:
        raise ValueError("energy.integration must be 'sampled' or 'summed'")

    _open_tilts = ([(m.weight, m.tilt_x_rad, m.tilt_z_rad) for m in modes] if not source_modes
                   else [(sm["weight"], sm["tilt_x_rad"], sm["tilt_z_rad"]) for sm in source_modes])
    for e_idx, (energy_eV, w_e) in enumerate(zip(energies_eV, energy_weights)):
        probe = base_probes[e_idx]
        lam = wavelength_m(float(energy_eV))
        for _w, _tx, _tz in _open_tilts:
            phase = linear_tilt_phase(sample_grid.axes, lam, _tx, _tz)
            field = probe * phase
            open_comp += float(w_e * _w) * fraunhofer_intensity_resampled(
                field,
                lam,
                sample_grid.window_x_m,
                z_det,
                det_grid,
                apply_jacobian=resample_jacobian,
            )

    open_comp = apply_source_blur(open_comp, blur_sigma_px, blur_truncate)
    open_phys = bin_sum(open_comp, oversample, oversample)
    open_raw_total = float(np.sum(open_phys))
    if open_raw_total <= 0.0:
        raise RuntimeError("non-positive open-beam intensity")

    pstats = cfg["photon_statistics"]
    open_target_photons = float(pstats["pinhole_flux_photons_per_s"]) * float(pstats["exposure_s"]) * float(pstats.get("detector_qe", 1.0))
    count_scale = open_target_photons / open_raw_total
    open_expected = open_phys * count_scale
    bg_per_px = float(cfg["detector"].get("background_counts_per_pixel", 0.0))
    if bg_per_px > 0.0:
        open_expected = open_expected + bg_per_px

    if bool(cfg["output"].get("save_open_beam_h5", True)):
        with h5py.File(out_root / "open_beam_detector.h5", "w") as hf:
            hf.create_dataset("open_beam_raw", data=open_phys, compression="gzip")
            hf.create_dataset("open_beam_expected_counts", data=open_expected, compression="gzip")
            hf.attrs["count_scale"] = float(count_scale)
            hf.attrs["open_target_photons"] = float(open_target_photons)
            hf.attrs["note"] = "Open-beam expectation from nominal energy/mode mixture without temporal drift."
    if bool(cfg["output"].get("save_png", True)):
        save_image(diag_dir / "open_beam_detector_counts.png", open_expected, det_grid.x_phys_m, det_grid.z_phys_m, "Open-beam detector counts (nominal expectation)", unit="mm", cmap="magma")

    # Output folders.
    full_dir = out_root / "h5_full"
    ensure_dir(full_dir, overwrite=False)
    half_a_dir = out_root / "h5_half_A"
    half_b_dir = out_root / "h5_half_B"
    if bool(pstats.get("write_half_datasets", True)):
        ensure_dir(half_a_dir, overwrite=False)
        ensure_dir(half_b_dir, overwrite=False)

    compression = cfg["output"].get("compression", "gzip")
    if compression in {"", "none", None}:
        compression = None
    dataset_name = str(cfg["output"].get("h5_dataset", "/entry/instrument/eiger_3/data"))

    # Write nominal scan positions.
    with (out_root / "positions.tsv").open("w", encoding="utf-8") as f:
        f.write("file_idx\trow_idx\tcol_idx\ttx_m\ttz_m\n")
        for p in positions:
            f.write(f"{p.file_idx}\t{p.row_idx}\t{p.col_idx}\t{p.tx_m:.12e}\t{p.tz_m:.12e}\n")

    # Timeline and per-position summaries.
    tl_lines = [
        "global_subframe_idx\tfile_idx\trow_idx\tcol_idx\tsubframe_idx\thalf\tenergy_eV\tmode_idx\tshift_x_nm\tshift_z_nm\ttilt_x_urad\ttilt_z_urad\tintensity_scale\toutlier_applied"
    ]
    by_pos: dict[int, list[TimelineState]] = {}
    for st in timeline:
        half = "A" if st.is_half_A else "B"
        tl_lines.append(
            f"{st.global_subframe_idx}\t{st.file_idx}\t{st.row_idx}\t{st.col_idx}\t{st.subframe_idx}\t{half}\t"
            f"{energies_eV[st.energy_idx]:.3f}\t{st.mode_idx}\t{st.shift_x_m * 1e9:.6f}\t{st.shift_z_m * 1e9:.6f}\t"
            f"{st.tilt_x_rad * 1e6:.6f}\t{st.tilt_z_rad * 1e6:.6f}\t{st.intensity_scale:.8f}\t{int(st.outlier_applied)}"
        )
        by_pos.setdefault(st.file_idx, []).append(st)
    (out_root / "stability_timeline.tsv").write_text("\n".join(tl_lines) + "\n", encoding="utf-8")

    pos_lines = [
        "file_idx\trow_idx\tcol_idx\ttx_um\ttz_um\tmean_shift_x_nm\tmean_shift_z_nm\tmean_tilt_x_urad\tmean_tilt_z_urad\tmean_intensity_scale\tmin_intensity_scale\tmax_intensity_scale\tany_outlier_applied"
    ]
    recommended_bad_positions: list[int] = []
    remove_frac = float(cfg["stability"].get("suggest_remove_positions_below_fraction", 0.80))
    for pos in positions:
        states = by_pos[pos.file_idx]
        mx = float(np.mean([s.shift_x_m for s in states]) * 1e9)
        mz = float(np.mean([s.shift_z_m for s in states]) * 1e9)
        txu = float(np.mean([s.tilt_x_rad for s in states]) * 1e6)
        tzu = float(np.mean([s.tilt_z_rad for s in states]) * 1e6)
        mi = float(np.mean([s.intensity_scale for s in states]))
        i_min = float(np.min([s.intensity_scale for s in states]))
        i_max = float(np.max([s.intensity_scale for s in states]))
        any_out = any(s.outlier_applied for s in states)
        # Change 12 (campaign c02, audit item 2). The paper removed BOTH positions 131
        # and 132 ("Scan positions 131 and 132 were removed from the data prior to the
        # reconstruction", p.9), but an intensity threshold alone only catches the deep
        # one: the digitised depths are 0.733 at 131 and 0.957 at 132, and 0.957 is above
        # any threshold that does not also flag ordinary positions. So a position is
        # recommended if its mean intensity is below the threshold OR an outlier event was
        # applied to it -- the event is the paper's criterion, the threshold is a fallback
        # for drift excursions with no declared event.
        # INDEX CONVENTION: file_idx is ZERO-BASED. The paper's 1-based positions 131 and
        # 132 are file_idx 130 and 131. The summary key names this explicitly.
        if mi < remove_frac or any_out:
            recommended_bad_positions.append(pos.file_idx)
        pos_lines.append(
            f"{pos.file_idx}\t{pos.row_idx}\t{pos.col_idx}\t{pos.tx_m * 1e6:.6f}\t{pos.tz_m * 1e6:.6f}\t"
            f"{mx:.6f}\t{mz:.6f}\t{txu:.6f}\t{tzu:.6f}\t{mi:.8f}\t{i_min:.8f}\t{i_max:.8f}\t{int(any_out)}"
        )
    (out_root / "position_instability_summary.tsv").write_text("\n".join(pos_lines) + "\n", encoding="utf-8")

    if recommended_bad_positions:
        (out_root / "recommended_bad_positions.txt").write_text(
            "\n".join(str(v) for v in recommended_bad_positions) + "\n", encoding="utf-8"
        )

    # Forward loop.
    # PtychoLab v10 (c02): optional independent Poisson stream (default = legacy).
    counts_seed = pstats.get("counts_rng_seed", None)
    if counts_seed is None:
        counts_seed = int(pstats.get("rng_seed", 5676561)) + 1000
    counts_rng = np.random.default_rng(int(counts_seed))
    # PtychoLab v10 (c02, C79): noiseless output representation (default = legacy).
    noiseless_output = str(pstats.get("noiseless_output", "round_uint32")).lower()
    if noiseless_output not in {"round_uint32", "exact_float32"}:
        raise ValueError("photon_statistics.noiseless_output must be 'round_uint32' or 'exact_float32'")
    noiseless_exact = (noiseless_output == "exact_float32")
    if noiseless_exact and bool(pstats.get("poissonize", True)):
        raise ValueError("photon_statistics.noiseless_output='exact_float32' requires poissonize: false")
    count_lines = [
        "file_idx\trow_idx\tcol_idx\ttx_um\ttz_um\tn_subframes\traw_sum\texpected_sum_A\texpected_sum_B\texpected_sum_full\trealized_sum_A\trealized_sum_B\trealized_sum_full\trealized_mean_full\tmean_intensity_scale"
    ]

    first_mask_saved = False
    first_frame_saved = False

    timeline_by_pos_ordered = [by_pos[p.file_idx] for p in positions]

    for pos, states in zip(positions, timeline_by_pos_ordered):
        det_expected_A = np.zeros((det_grid.nz_phys, det_grid.nx_phys), dtype=np.float64)
        det_expected_B = np.zeros((det_grid.nz_phys, det_grid.nx_phys), dtype=np.float64)
        det_expected_full = np.zeros((det_grid.nz_phys, det_grid.nx_phys), dtype=np.float64)
        det_raw_full = np.zeros((det_grid.nz_phys, det_grid.nx_phys), dtype=np.float64)

        sample_mask_preview = None
        probe_preview = None
        exit_preview = None

        for st in states:
            energy_eV = float(energies_eV[st.energy_idx])
            lam = wavelength_m(energy_eV)
            mode = modes[st.mode_idx]
            probe = base_probes[st.energy_idx]

            # Global source shift + mode shift are treated as effective scan
            # position changes. This is equivalent to translating the beam
            # relative to the object in the sample plane.
            tx_eff = pos.tx_m - (st.shift_x_m + mode.shift_x_m)
            tz_eff = pos.tz_m - (st.shift_z_m + mode.shift_z_m)

            total_tilt_x = st.tilt_x_rad + mode.tilt_x_rad
            total_tilt_z = st.tilt_z_rad + mode.tilt_z_rad

            _src = source_modes if source_modes else [{"weight": 1.0, "tilt_x_rad": 0.0, "tilt_z_rad": 0.0,
                                                       "shift_x_m": 0.0, "shift_z_m": 0.0}]
            _det_acc = np.zeros((det_grid.nz_comp, det_grid.nx_comp), dtype=np.float64) if source_modes else None
            for _sm in _src:
              tx_eff_s = tx_eff - _sm["shift_x_m"]
              tz_eff_s = tz_eff - _sm["shift_z_m"]
              tilt_x_s = total_tilt_x + _sm["tilt_x_rad"]
              tilt_z_s = total_tilt_z + _sm["tilt_z_rad"]
              if energy_integration == "summed":
                # PtychoLab v10 (c02): incoherent sum over the whole sampled
                # spectrum inside every subframe (the physical situation: all
                # energies are present simultaneously during one exposure).
                det_comp = np.zeros((det_grid.nz_comp, det_grid.nx_comp), dtype=np.float64)
                sample_mask = None
                probe_tilted = None
                exit_wave = None
                for e_i in range(int(energies_eV.size)):
                    w_e = float(energy_weights[e_i])
                    if w_e <= 0.0:
                        continue
                    e_v = float(energies_eV[e_i])
                    lam_e = wavelength_m(e_v)
                    sample_T_e, sample_mask_e = extract_sample_transmission(
                        object_grid, sample_grid.axes, tx_eff_s, tz_eff_s, e_v, cfg["sample"]
                    )
                    probe_tilted_e = base_probes[e_i] * linear_tilt_phase(
                        sample_grid.axes, lam_e, tilt_x_s, tilt_z_s
                    )
                    exit_wave_e = probe_tilted_e * sample_T_e
                    det_comp += w_e * fraunhofer_intensity_resampled(
                        exit_wave_e, lam_e, sample_grid.window_x_m, z_det, det_grid,
                        apply_jacobian=resample_jacobian
                    )
                    if sample_mask is None:
                        sample_mask = sample_mask_e
                        probe_tilted = probe_tilted_e
                        exit_wave = exit_wave_e
              else:
                sample_T, sample_mask = extract_sample_transmission(
                    object_grid,
                    sample_grid.axes,
                    tx_eff_s,
                    tz_eff_s,
                    energy_eV,
                    cfg["sample"],
                )

                probe_tilted = probe * linear_tilt_phase(sample_grid.axes, lam, tilt_x_s, tilt_z_s)
                exit_wave = probe_tilted * sample_T

                det_comp = fraunhofer_intensity_resampled(
                    exit_wave,
                    lam,
                    sample_grid.window_x_m,
                    z_det,
                    det_grid,
                    apply_jacobian=resample_jacobian,
                )
              if _det_acc is not None:
                _det_acc += float(_sm["weight"]) * det_comp
            if _det_acc is not None:
                det_comp = _det_acc

            det_comp = apply_source_blur(det_comp, blur_sigma_px, blur_truncate)
            det_phys_raw = bin_sum(det_comp, oversample, oversample)

            # Each subframe contributes only a fraction of the full exposure.
            sub_scale = (
                count_scale
                * float(st.intensity_scale)
                / len(states)
            )
            det_expected_sub = det_phys_raw * sub_scale
            if bg_per_px > 0.0:
                det_expected_sub = det_expected_sub + bg_per_px / len(states)

            det_expected_full += det_expected_sub
            det_raw_full += det_phys_raw / len(states)
            if bool(pstats.get("write_half_datasets", True)):
                if st.is_half_A:
                    det_expected_A += det_expected_sub
                else:
                    det_expected_B += det_expected_sub

            if sample_mask_preview is None:
                sample_mask_preview = sample_mask
                probe_preview = probe_tilted
                exit_preview = exit_wave

        if noiseless_exact:
            # PtychoLab v10 / c02 decision C79 (validation ladder rung V0).
            # `poissonize: false` + `noiseless_output: exact_float32` stores the
            # EXPECTED counts verbatim as float32 instead of rounding them to
            # uint32.  Rounding is itself a noise source: outside the bright core
            # the expectation is < 1 count/px, so np.rint() would zero it and the
            # "noise-free" rung would silently carry a 100 % quantisation error at
            # exactly the spatial frequencies the resolution test lives at.
            # The halves are then EXACTLY half of the full frame (no thinning RNG).
            det_full = det_expected_full.astype(np.float32)
            if bool(pstats.get("write_half_datasets", True)):
                det_A = (0.5 * det_expected_full).astype(np.float32)
                det_B = det_full - det_A
            else:
                det_A = det_B = None
        elif bool(pstats.get("write_half_datasets", True)) and half_split_mode == "binomial_thinning":
            # PtychoLab v10 / c02 decision C28.  The paper's even/odd split is over
            # 56000 alternating 400 fps frames, so both halves share the same drift
            # and mode trajectory.  Splitting the exposure into an early and a late
            # epoch (the legacy odd/even-subframe mode) instead puts a flux-independent
            # systematic between the halves and biases the FRC pessimistically.
            # Poisson thinning is the correct model: N ~ Poisson(lambda) and
            # A ~ Binomial(N, 1/2) give A, B ~ Poisson(lambda/2) INDEPENDENT.
            if bool(pstats.get("poissonize", True)):
                det_full = counts_rng.poisson(det_expected_full).astype(np.uint32)
            else:
                det_full = np.rint(det_expected_full).astype(np.uint32)
            _rng_half = binomial_half_rng(counts_seed, pos.file_idx)
            det_A = _rng_half.binomial(det_full.astype(np.int64), 0.5).astype(np.uint32)
            det_B = (det_full.astype(np.int64) - det_A.astype(np.int64)).astype(np.uint32)
        elif bool(pstats.get("write_half_datasets", True)):
            if bool(pstats.get("poissonize", True)):
                det_A = counts_rng.poisson(det_expected_A).astype(np.uint32)
                det_B = counts_rng.poisson(det_expected_B).astype(np.uint32)
            else:
                det_A = np.rint(det_expected_A).astype(np.uint32)
                det_B = np.rint(det_expected_B).astype(np.uint32)
            det_full = det_A + det_B
        else:
            if bool(pstats.get("poissonize", True)):
                det_full = counts_rng.poisson(det_expected_full).astype(np.uint32)
            else:
                det_full = np.rint(det_expected_full).astype(np.uint32)
            det_A = det_B = None

        fname = f"frame_{pos.file_idx:04d}.h5"
        save_h5_frame(full_dir / fname, dataset_name, det_full, compression)
        if det_A is not None and det_B is not None:
            save_h5_frame(half_a_dir / fname, dataset_name, det_A, compression)
            save_h5_frame(half_b_dir / fname, dataset_name, det_B, compression)

        mean_intensity = float(np.mean([s.intensity_scale for s in states]))
        count_lines.append(
            f"{pos.file_idx}\t{pos.row_idx}\t{pos.col_idx}\t{pos.tx_m * 1e6:.6f}\t{pos.tz_m * 1e6:.6f}\t{len(states)}\t"
            f"{float(np.sum(det_raw_full)):.12e}\t"
            f"{float(np.sum(det_expected_A)):.12e}\t{float(np.sum(det_expected_B)):.12e}\t{float(np.sum(det_expected_full)):.12e}\t"
            f"{float(np.sum(det_A) if det_A is not None else 0.0):.12e}\t{float(np.sum(det_B) if det_B is not None else 0.0):.12e}\t"
            f"{float(np.sum(det_full)):.12e}\t{float(np.mean(det_full)):.12e}\t{mean_intensity:.8f}"
        )

        if bool(cfg["output"].get("save_png", True)) and not first_mask_saved and bool(cfg["sample"].get("save_first_position_mask_png", True)):
            save_image(
                diag_dir / "sample_mask_first_position.png",
                sample_mask_preview,
                sample_grid.axes.x_m,
                sample_grid.axes.z_m,
                f"Sample gold occupancy at first position (effective)",
                unit="um",
                cmap="gray",
            )
            first_mask_saved = True

        if bool(cfg["output"].get("save_png", True)) and not first_frame_saved:
            save_complex_wave(diag_dir / "probe_first_position_truth", probe_preview, sample_grid.axes, "Truth probe at first position")
            save_complex_wave(diag_dir / "exit_wave_first_position", exit_preview, sample_grid.axes, "Exit wave at first position")
            save_image(
                diag_dir / "detector_counts_first_position.png",
                det_full,
                det_grid.x_phys_m,
                det_grid.z_phys_m,
                "Detector counts, first position",
                unit="mm",
                cmap="magma",
            )
            first_frame_saved = True

    (out_root / "count_stats.tsv").write_text("\n".join(count_lines) + "\n", encoding="utf-8")

    # Summary
    center_probe = base_probes[int(np.argmin(np.abs(energies_eV - e0)))]
    probe_diam_um = second_moment_diameter_um(np.abs(center_probe) ** 2, sample_grid.axes)
    detector_half_angle = (det_grid.nx_phys * det_grid.px_phys_m * 0.5) / z_det
    coherent_half_period = lam0 / (2.0 * detector_half_angle)
    coherent_full_period = lam0 / detector_half_angle
    subframes_per_position = int(cfg["temporal"]["subframes_per_position"])
    raw_frames_total = float(cfg["temporal"].get("raw_frame_rate_hz", 400.0)) * float(cfg["photon_statistics"]["exposure_s"])
    raw_frames_per_subframe = raw_frames_total / subframes_per_position

    summary = {
        "paper_geometry": {
            "mirror_to_pinhole_m": float(cfg["geometry"]["mirror_to_pinhole_m"]),
            "mirror_focus_from_mirror_m": float(cfg["geometry"]["mirror_focus_from_mirror_m"]),
            "pinhole_to_sample_m": float(cfg["geometry"]["pinhole_to_sample_m"]),
            "sample_to_detector_m": float(cfg["geometry"]["sample_to_detector_m"]),
            "pinhole_diameter_um": float(cfg["pinhole"]["diameter_um"]),
            "pinhole_thickness_um": float(cfg["pinhole"]["thickness_um"]),
            "detector_pixels": [int(cfg["detector"]["pixels_x"]), int(cfg["detector"]["pixels_z"])],
            "detector_pixel_size_um": float(cfg["detector"]["pixel_size_um"]),
        },
        "energy": {
            "center_eV": e0,
            "samples_eV": [float(v) for v in energies_eV],
            "weights": [float(v) for v in energy_weights],
            "spectrum_model": spectrum_info,
        },
        "sample_pattern": {
            "model": cfg["sample"]["pattern"],
            "n_star": int(cfg["sample"]["n_star"]),
            "outer_sep_um": float(cfg["sample"]["outer_sep_um"]),
            "inner_sep_um": float(cfg["sample"]["inner_sep_um"]),
            "outer_radius_um_from_helper": star_radii_from_helper_semantics(
                int(cfg["sample"]["n_star"]),
                float(cfg["sample"]["outer_sep_um"]),
                float(cfg["sample"]["inner_sep_um"]),
            )[0],
            "inner_radius_um_from_helper": star_radii_from_helper_semantics(
                int(cfg["sample"]["n_star"]),
                float(cfg["sample"]["outer_sep_um"]),
                float(cfg["sample"]["inner_sep_um"]),
            )[1],
            "gold_thickness_nm_nominal": float(cfg["sample"]["gold"]["thickness_nm"]),
            "membrane_thickness_nm_nominal": float(cfg["sample"]["membrane"]["thickness_nm"]),
        },
        "mixed_state": {
            "enabled": bool(cfg["mixed_state"].get("enabled", True)),
            "n_modes": len(modes),
            "modes": [asdict(m) for m in modes],
        },
        "temporal": {
            "subframes_per_position": subframes_per_position,
            "half_split_mode": cfg["temporal"].get("half_split_mode", "odd_even_subframes"),
            "raw_frame_rate_hz": float(cfg["temporal"].get("raw_frame_rate_hz", 400.0)),
            "raw_frames_per_full_exposure": raw_frames_total,
            "raw_frames_represented_by_one_subframe": raw_frames_per_subframe,
        },
        "stability": {
            "enabled": bool(cfg["stability"].get("enabled", True)),
            "rms_shift_nm": float(cfg["stability"].get("rms_shift_nm", 0.0)),
            "rms_tilt_urad": float(cfg["stability"].get("rms_tilt_urad", 0.0)),
            "rms_intensity_fraction": float(cfg["stability"].get("rms_intensity_fraction", 0.0)),
            "recommended_bad_positions_zero_based_file_idx": recommended_bad_positions,
        },
        "sample_plane_sampling": {
            "window_um": sample_grid.window_x_m * 1e6,
            "pixel_um": sample_grid.pixel_size_m * 1e6,
            "pixel_nm": sample_grid.pixel_size_m * 1e9,
            "truth_probe_d4sigma_um": probe_diam_um,
        },
        "detector_limited_resolution": {
            "half_angle_mrad": detector_half_angle * 1e3,
            "coherent_half_period_nm": coherent_half_period * 1e9,
            "coherent_full_period_nm": coherent_full_period * 1e9,
        },
        "photon_statistics": {
            "open_target_photons_per_point": open_target_photons,
            "count_scale": count_scale,
        },
        "benchmark": cfg.get("benchmark", {}),
        "probe_export_policy": {
            "probe_at_sample_plane_is_truth": False,
            "probe_at_sample_plane_note": "This file is a deliberately mismatched reconstruction prior, not the exact truth probe.",
            "truth_probe_debug_written": bool(cfg["reconstruction_prior"].get("write_truth_probe_h5", False)),
        },
        "notes": [
            "This benchmark forward model keeps the realistic-v3 ingredients: correlated source drift/tilt/intensity, within-exposure coarse subframes, a mixed-state probe ensemble, a non-flat spectral distribution within the 1 keV detector bin, and complex sample/pinhole transmission.",
            "The default material delta/beta values are approximate placeholders chosen for realism without external dependencies. Replace them with CXRO/xraylib values for quantitative absorption/phase work.",
            "Half datasets A/B are formed by odd/even subframe accumulation so that they emulate time-split reconstructions more closely than a simple half-count Poisson split.",
            "probe_at_sample_plane.h5 is intentionally not the truth probe; use it only as a generic reconstruction prior.",
        ],
    }
    # PtychoLab v10: only present when the truth-map export ran, so that a star
    # run without it produces a byte-identical summary to the frozen upstream.
    if truth_maps_info is not None:
        summary["truth_object_maps"] = truth_maps_info
    # PtychoLab v10 (c02): only present when the additive options were used.
    if blur_info:
        summary["partial_coherence"] = dict(blur_info)
        summary["partial_coherence"]["applied"] = bool(blur_sigma_px is not None or source_modes)
        summary["partial_coherence"]["mode"] = pc_mode
        if source_modes:
            summary["partial_coherence"]["source_modes"] = {
                "n_modes": len(source_modes),
                "n_modes_1d": int((cfg.get("partial_coherence") or {}).get("n_modes_1d", 9)),
                "quadrature": str((cfg.get("partial_coherence") or {}).get("quadrature", "uniform")),
                "quad_half_sigma": float((cfg.get("partial_coherence") or {}).get("quad_half_sigma", 3.5)),
                "sigma_displacement_at_sample_nm": float(blur_info["angular_sigma_urad"] * 1e-6
                                                         * float(cfg["geometry"]["pinhole_to_sample_m"]) * 1e9),
                "shift_tilt_sign_convention": "shift = -theta * pinhole_to_sample (validated to 1.4% vs exact propagation)",
            }
    if energy_integration != "sampled":
        summary["energy"]["integration"] = energy_integration
    if pstats.get("counts_rng_seed", None) is not None:
        summary["photon_statistics"]["counts_rng_seed"] = int(counts_seed)
    if noiseless_exact:
        summary["photon_statistics"]["noiseless_output"] = {
            "mode": "exact_float32",
            "rule": "det_full = expected counts (float32, no rounding); A = 0.5*full; B = full - A",
            "detector_dtype": "float32",
            "note": ("validation-ladder rung V0: the stored frames are the noise-free expectation, "
                     "so the halves are exactly half and carry no shot noise and no rounding noise"),
        }
    if half_split_mode == "binomial_thinning" and not noiseless_exact:
        summary["temporal"]["half_split"] = {
            "mode": "binomial_thinning",
            "rule": "det_full ~ Poisson(expected_full); A ~ Binomial(det_full, 0.5); B = det_full - A",
            "per_frame_seed": f"np.random.default_rng([{int(counts_seed)}, {BINOMIAL_HALF_SEED_TAG}, file_idx])",
            "note": ("the 'half' column of stability_timeline.tsv is meaningless in this mode - "
                     "both halves share the full drift/mode trajectory, which is the point"),
        }

    # Change 14 (C161): star geometry and scan/star placement, so downstream consumers
    # never have to assume n_star = 36 or that the star centre is the ROI centre.
    _sf = star_field_metadata(cfg)
    summary["star"] = _sf
    # Change 17b: the SECOND unconditional center_um lookup. Change 17 guarded the one in the
    # truth-h5 attr writer but no search for others was made, so this one survived and killed the
    # run at the very last step, after all 400 frames were already written. A non-star object has
    # no star centre, so scan_placement is expressed relative to the object that is actually there.
    _off_sf = _sf.get("center_um")
    summary["scan_placement"] = {
        "center_um": [0.0, 0.0],
        "center_offset_um": ([-_off_sf[0], -_off_sf[1]] if _off_sf is not None else None),
        # Change 17c: emit the explanation ONLY when there is something to explain. The first
        # version set it to null on star cases, putting a key named "undefined_because" beside a
        # perfectly well-defined value -- and adding a key to the frozen path's summary, which
        # breaks the invariant that a metadata-only change leaves that summary untouched.
        **({} if _off_sf is not None else {"center_offset_undefined_because":
            "this case has no Siemens star, so there is no star centre to express the scan "
            "relative to. See star.has_siemens_star and star.pattern."}),
        "center_on_origin": bool((cfg.get("scan") or {}).get("center_on_origin", True)),
        "sign_convention": (
            "star.center_um is the star centre in the SCAN frame (origin = scan centre). "
            "scan_placement.center_offset_um is its negative: the scan centre in the STAR "
            "frame. Both are emitted so no consumer has to infer the sign."),
    }
    summary["engine"] = engine_self_id()
    save_json(out_root / "simulation_summary.json", summary)

    txt_lines = [
        "Batey-style LMJ forward simulation – anchored benchmark v4",
        "=" * 78,
        f"Mirror to pinhole                  : {cfg['geometry']['mirror_to_pinhole_m']} m",
        f"Mirror focus from mirror           : {cfg['geometry']['mirror_focus_from_mirror_m']} m",
        f"Pinhole                            : {cfg['pinhole']['diameter_um']} um diameter, {cfg['pinhole']['thickness_um']} um thick",
        f"Pinhole to sample                  : {cfg['geometry']['pinhole_to_sample_m']} m",
        f"Sample to detector                 : {cfg['geometry']['sample_to_detector_m']} m",
        f"Detector                           : {cfg['detector']['pixels_x']} x {cfg['detector']['pixels_z']} pixels",
        f"Detector pixel                     : {cfg['detector']['pixel_size_um']} um",
        f"Detector oversample                : {cfg['detector']['oversample']}",
        f"Energy samples [eV]               : {', '.join(f'{v:.1f}' for v in energies_eV)}",
        f"Sample window                      : {sample_grid.window_x_m * 1e6:.3f} um",
        f"Sample-plane pixel                 : {sample_grid.pixel_size_m * 1e9:.3f} nm",
        f"Truth probe D4sigma diameter       : {probe_diam_um:.3f} um",
        f"Detector coherent full-period      : {coherent_full_period * 1e9:.3f} nm",
        f"Mixed-state modes                  : {len(modes)}",
        f"Subframes per position             : {subframes_per_position}",
        f"Approx raw frames represented/sub  : {raw_frames_per_subframe:.1f}",
        f"Open-beam photons / point          : {open_target_photons:.6e}",
        f"Open-beam count scale              : {count_scale:.6e}",
        "",
        "Important:",
        "- probe_at_sample_plane.h5 is not the exact probe; it is an approximate reconstruction prior.",
        "- Half datasets A/B are formed from odd/even temporal subframes, not by simply halving counts.",
        "- The built-in material constants are approximate defaults; replace them for quantitative material contrast work.",
        "- If the simulated reconstructions are still too optimistic, the first knobs to increase are:",
        "    mixed_state.mode_shift_sigma_nm, mixed_state.mode_tilt_sigma_urad,",
        "    stability.rms_shift_nm, stability.rms_tilt_urad, stability.rms_intensity_fraction,",
        "    temporal.subframes_per_position, and energy.continuum_fraction_in_bin.",
    ]
    (out_root / "simulation_summary.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    return out_root



# -----------------------------------------------------------------------------
# Sweep controller (integrated, no external v4 dependency)
# -----------------------------------------------------------------------------
DEFAULT_SWEEP_CONFIG: dict[str, Any] = {
    "sweep": {
        "enabled": True,
        "output_root": "batey_lmj_forward_benchmark_v6_sweep",
        "overwrite_root": True,
        "overwrite_cases": True,
        "include_anchor_case": True,
        "anchor_case_name": "C00_anchor_v4",
        "anchor_description": "Current v4 anchored baseline. Use this as the reference case.",
        "write_top_level_used_config": True,
        "write_case_manifest_tsv": True,
        "write_case_manifest_json": True,
        "write_case_diff_json": True,
        "write_reconstruct_hints": True,
        "case_root_mode": "subdirs",
        "explicit_cases": [],
        "ofat": {"enabled": False, "prefix": "OFAT", "parameters": []},
        "grid": {"enabled": False, "prefix": "GRID", "parameters": {}, "max_cases": 128},
        "local_grid": {
            "enabled": False,
            "prefix": "LOCAL",
            "include_center_case": True,
            "center_case_name": "LOCAL_center",
            "center_description": "Center case for local fine sweep",
            "center_overrides": {},
            "parameters": {},
            "max_cases": 256,
        },
    }
}


def cfg_without_sweep(cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    out.pop("sweep", None)
    return out


def set_by_dotpath(cfg: dict[str, Any], path: str, value: Any) -> None:
    parts = str(path).split(".")
    node = cfg
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = copy.deepcopy(value)


def get_by_dotpath(cfg: dict[str, Any], path: str, default: Any = None) -> Any:
    node: Any = cfg
    for p in str(path).split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def flatten_leaves(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        path = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten_leaves(v, path))
        else:
            out[path] = v
    return out


def nested_from_dotpaths(dotmap: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path, value in dotmap.items():
        set_by_dotpath(out, path, value)
    return out


def sanitize_case_name(name: str) -> str:
    keep = []
    for ch in str(name):
        if ch.isalnum() or ch in {"-", "_"}:
            keep.append(ch)
        else:
            keep.append("_")
    out = "".join(keep).strip("_")
    return out or "case"


@dataclass(frozen=True)
class SweepCase:
    case_name: str
    description: str
    overrides: dict[str, Any]
    source: str


def _parameter_values_and_labels(item: Any) -> tuple[list[Any], list[str] | None]:
    if isinstance(item, dict) and "values" in item:
        vals = list(item.get("values", []))
        labels = item.get("labels", None)
        if isinstance(labels, list):
            labels = [str(v) for v in labels]
        else:
            labels = None
        return vals, labels
    vals = list(item if isinstance(item, (list, tuple)) else [item])
    return vals, None


def build_explicit_cases(sweep_cfg: dict[str, Any]) -> list[SweepCase]:
    out: list[SweepCase] = []
    for i, item in enumerate(sweep_cfg.get("explicit_cases", []) or []):
        name = sanitize_case_name(item.get("case_name", f"EXPL_{i:03d}"))
        desc = str(item.get("description", ""))
        ov = copy.deepcopy(item.get("overrides", {}) or {})
        out.append(SweepCase(case_name=name, description=desc, overrides=ov, source="explicit"))
    return out


def build_ofat_cases(sweep_cfg: dict[str, Any]) -> list[SweepCase]:
    ocfg = sweep_cfg.get("ofat", {}) or {}
    if not bool(ocfg.get("enabled", False)):
        return []
    prefix = sanitize_case_name(str(ocfg.get("prefix", "OFAT")))
    out: list[SweepCase] = []
    for pidx, item in enumerate(ocfg.get("parameters", []) or []):
        path = str(item["path"])
        values, labels = _parameter_values_and_labels(item)
        for vidx, val in enumerate(values):
            label = labels[vidx] if isinstance(labels, list) and vidx < len(labels) else f"v{vidx:02d}"
            name = sanitize_case_name(f"{prefix}_{pidx:02d}_{path.replace('.', '_')}_{label}")
            desc = f"OFAT sweep on {path} = {val}"
            ov = nested_from_dotpaths({path: val})
            out.append(SweepCase(case_name=name, description=desc, overrides=ov, source="ofat"))
    return out


def build_grid_cases(sweep_cfg: dict[str, Any]) -> list[SweepCase]:
    gcfg = sweep_cfg.get("grid", {}) or {}
    if not bool(gcfg.get("enabled", False)):
        return []
    params = dict(gcfg.get("parameters", {}) or {})
    if not params:
        return []
    keys = list(params.keys())
    value_lists = []
    label_lists = []
    for k in keys:
        vals, labels = _parameter_values_and_labels(params[k])
        value_lists.append(vals)
        label_lists.append(labels)
    combos = list(itertools.product(*value_lists))
    max_cases = int(gcfg.get("max_cases", 128))
    if len(combos) > max_cases:
        raise ValueError(f"Grid sweep would generate {len(combos)} cases, exceeding max_cases={max_cases}")
    prefix = sanitize_case_name(str(gcfg.get("prefix", "GRID")))
    out: list[SweepCase] = []
    for i, combo in enumerate(combos):
        dotmap = {k: v for k, v in zip(keys, combo)}
        ov = nested_from_dotpaths(dotmap)
        parts = []
        for j, (k, v) in enumerate(dotmap.items()):
            labels = label_lists[j]
            if labels is not None:
                try:
                    label = labels[value_lists[j].index(v)]
                except Exception:
                    label = f"{k.split('.')[-1]}{v}"
            else:
                label = f"{k.split('.')[-1]}{v}"
            parts.append(str(label))
        name = sanitize_case_name(f"{prefix}_{i:03d}_{'_'.join(parts)}")
        desc = ", ".join(f"{k}={v}" for k, v in dotmap.items())
        out.append(SweepCase(case_name=name, description=desc, overrides=ov, source="grid"))
    return out


def build_local_grid_cases(sweep_cfg: dict[str, Any]) -> list[SweepCase]:
    lcfg = sweep_cfg.get("local_grid", {}) or {}
    if not bool(lcfg.get("enabled", False)):
        return []
    center_overrides = copy.deepcopy(lcfg.get("center_overrides", {}) or {})
    params = dict(lcfg.get("parameters", {}) or {})
    out: list[SweepCase] = []
    if bool(lcfg.get("include_center_case", True)):
        out.append(
            SweepCase(
                case_name=sanitize_case_name(str(lcfg.get("center_case_name", "LOCAL_center"))),
                description=str(lcfg.get("center_description", "Center case for local grid sweep")),
                overrides=center_overrides,
                source="local_center",
            )
        )
    if not params:
        return out

    keys = list(params.keys())
    value_lists = []
    label_lists = []
    for k in keys:
        vals, labels = _parameter_values_and_labels(params[k])
        value_lists.append(vals)
        label_lists.append(labels)
    combos = list(itertools.product(*value_lists))
    max_cases = int(lcfg.get("max_cases", 256))
    if len(combos) > max_cases:
        raise ValueError(f"Local grid would generate {len(combos)} cases, exceeding max_cases={max_cases}")
    prefix = sanitize_case_name(str(lcfg.get("prefix", "LOCAL")))
    for i, combo in enumerate(combos):
        dotmap = {k: v for k, v in zip(keys, combo)}
        combo_overrides = deep_update(center_overrides, nested_from_dotpaths(dotmap))
        parts = []
        for j, (k, v) in enumerate(dotmap.items()):
            labels = label_lists[j]
            if labels is not None:
                try:
                    label = labels[value_lists[j].index(v)]
                except Exception:
                    label = f"{k.split('.')[-1]}{v}"
            else:
                label = f"{k.split('.')[-1]}{v}"
            parts.append(str(label))
        name = sanitize_case_name(f"{prefix}_{i:03d}_{'_'.join(parts)}")
        desc = "Local grid around center case: " + ", ".join(f"{k}={v}" for k, v in dotmap.items())
        out.append(SweepCase(case_name=name, description=desc, overrides=combo_overrides, source="local_grid"))
    return out


def deduplicate_cases(cases: list[SweepCase]) -> list[SweepCase]:
    seen: set[str] = set()
    out: list[SweepCase] = []
    for c in cases:
        if c.case_name in seen:
            raise ValueError(f"Duplicate case name generated: {c.case_name}")
        seen.add(c.case_name)
        out.append(c)
    return out


def approx_transverse_coherence_nm(cfg: dict[str, Any]) -> float:
    e = float(get_by_dotpath(cfg, "energy.center_eV", 9250.0))
    lam_m = float(wavelength_m(e))
    R_m = float(get_by_dotpath(cfg, "geometry.pinhole_to_sample_m", 0.01))
    D_m = float(get_by_dotpath(cfg, "pinhole.diameter_um", 5.0)) * 1e-6
    if D_m <= 0:
        return float("nan")
    return 1e9 * lam_m * R_m / D_m


def photon_budget_per_point(cfg: dict[str, Any]) -> float:
    flux = float(get_by_dotpath(cfg, "photon_statistics.pinhole_flux_photons_per_s", 5.0e3))
    exp_s = float(get_by_dotpath(cfg, "photon_statistics.exposure_s", 140.0))
    qe = float(get_by_dotpath(cfg, "photon_statistics.detector_qe", 1.0))
    return flux * exp_s * qe


def scan_time_total_s(cfg: dict[str, Any]) -> float:
    nx = int(get_by_dotpath(cfg, "scan.nx", 20))
    nz = int(get_by_dotpath(cfg, "scan.nz", 20))
    exp_s = float(get_by_dotpath(cfg, "photon_statistics.exposure_s", 140.0))
    return nx * nz * exp_s


def stability_index(cfg: dict[str, Any]) -> float:
    sx = float(get_by_dotpath(cfg, "stability.rms_shift_nm", 100.0)) / 100.0
    tx = float(get_by_dotpath(cfg, "stability.rms_tilt_urad", 0.25)) / 0.25
    ix = float(get_by_dotpath(cfg, "stability.rms_intensity_fraction", 0.03)) / 0.03
    return float(math.sqrt(sx * sx + tx * tx + ix * ix))


def partial_coherence_index(cfg: dict[str, Any]) -> float:
    if not bool(get_by_dotpath(cfg, "mixed_state.enabled", True)):
        return 0.0
    sx = float(get_by_dotpath(cfg, "mixed_state.mode_shift_sigma_nm", 70.0)) / 70.0
    tx = float(get_by_dotpath(cfg, "mixed_state.mode_tilt_sigma_urad", 0.12)) / 0.12
    cw = 1.0 - float(get_by_dotpath(cfg, "mixed_state.weights_center_fraction", 0.75))
    return float(math.sqrt(sx * sx + tx * tx) * (1.0 + cw))


def spectral_washout_index(cfg: dict[str, Any]) -> float:
    cont = float(get_by_dotpath(cfg, "energy.continuum_fraction_in_bin", 0.07)) / 0.07
    bw = float(get_by_dotpath(cfg, "energy.mirror_bandpass_sigma_eV", 140.0)) / 140.0
    ns = float(get_by_dotpath(cfg, "energy.n_samples", 5)) / 5.0
    return float(cont * bw * math.sqrt(max(ns, 1e-12)))


def case_metric_row(case_name: str, case_cfg: dict[str, Any], source: str, description: str, diff_dot: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_name": case_name,
        "source": source,
        "description": description,
        "pinhole_diameter_um": float(get_by_dotpath(case_cfg, "pinhole.diameter_um", 5.0)),
        "pinhole_to_sample_m": float(get_by_dotpath(case_cfg, "geometry.pinhole_to_sample_m", 0.01)),
        "exposure_s": float(get_by_dotpath(case_cfg, "photon_statistics.exposure_s", 140.0)),
        "continuum_fraction_in_bin": float(get_by_dotpath(case_cfg, "energy.continuum_fraction_in_bin", 0.07)),
        "mirror_bandpass_sigma_eV": float(get_by_dotpath(case_cfg, "energy.mirror_bandpass_sigma_eV", 140.0)),
        "mixed_state_enabled": bool(get_by_dotpath(case_cfg, "mixed_state.enabled", True)),
        "mode_shift_sigma_nm": float(get_by_dotpath(case_cfg, "mixed_state.mode_shift_sigma_nm", 70.0)),
        "mode_tilt_sigma_urad": float(get_by_dotpath(case_cfg, "mixed_state.mode_tilt_sigma_urad", 0.12)),
        "mode_center_fraction": float(get_by_dotpath(case_cfg, "mixed_state.weights_center_fraction", 0.75)),
        "subframes_per_position": int(get_by_dotpath(case_cfg, "temporal.subframes_per_position", 4)),
        "rms_shift_nm": float(get_by_dotpath(case_cfg, "stability.rms_shift_nm", 100.0)),
        "rms_tilt_urad": float(get_by_dotpath(case_cfg, "stability.rms_tilt_urad", 0.25)),
        "rms_intensity_fraction": float(get_by_dotpath(case_cfg, "stability.rms_intensity_fraction", 0.03)),
        "approx_transverse_coherence_nm": approx_transverse_coherence_nm(case_cfg),
        "photon_budget_per_point": photon_budget_per_point(case_cfg),
        "scan_time_total_s": scan_time_total_s(case_cfg),
        "stability_index": stability_index(case_cfg),
        "partial_coherence_index": partial_coherence_index(case_cfg),
        "spectral_washout_index": spectral_washout_index(case_cfg),
        "changed_parameters": diff_dot,
    }


def write_manifest_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fixed_cols = [
        "case_name", "source", "description",
        "pinhole_diameter_um", "pinhole_to_sample_m", "exposure_s",
        "continuum_fraction_in_bin", "mirror_bandpass_sigma_eV",
        "mixed_state_enabled", "mode_shift_sigma_nm", "mode_tilt_sigma_urad", "mode_center_fraction",
        "subframes_per_position", "rms_shift_nm", "rms_tilt_urad", "rms_intensity_fraction",
        "approx_transverse_coherence_nm", "photon_budget_per_point", "scan_time_total_s",
        "stability_index", "partial_coherence_index", "spectral_washout_index",
    ]
    lines = ["\t".join(fixed_cols + ["changed_parameters_json"])]
    for r in rows:
        vals = []
        for c in fixed_cols:
            v = r.get(c, "")
            if isinstance(v, bool):
                vals.append("1" if v else "0")
            else:
                vals.append(str(v))
        vals.append(json.dumps(r.get("changed_parameters", {}), sort_keys=True))
        lines.append("\t".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_cases(base_cfg: dict[str, Any], sweep_cfg: dict[str, Any]) -> list[SweepCase]:
    cases: list[SweepCase] = []
    if bool(sweep_cfg.get("include_anchor_case", True)):
        cases.append(
            SweepCase(
                case_name=sanitize_case_name(str(sweep_cfg.get("anchor_case_name", "C00_anchor_v4"))),
                description=str(sweep_cfg.get("anchor_description", "Anchor baseline case")),
                overrides={},
                source="anchor",
            )
        )
    cases.extend(build_explicit_cases(sweep_cfg))
    cases.extend(build_ofat_cases(sweep_cfg))
    cases.extend(build_grid_cases(sweep_cfg))
    cases.extend(build_local_grid_cases(sweep_cfg))
    return deduplicate_cases(cases)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Standalone sweep-enabled Batey forward benchmark simulator (v6)")
    ap.add_argument("config", nargs="?", default=None, help="YAML config for the integrated sweep controller")
    ap.add_argument("--write-default-config", action="store_true", help="Write the default v6 sweep YAML and exit")
    ap.add_argument("--list-cases", action="store_true", help="List generated case names and exit")
    ap.add_argument("--cases", nargs="+", default=None, help="Run only the named subset of cases")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.write_default_config:
        path = Path("batey_lmj_forward_benchmark_v6_sweep.yaml").resolve()
        default_cfg = copy.deepcopy(DEFAULT_CONFIG)
        default_cfg["sweep"] = copy.deepcopy(DEFAULT_SWEEP_CONFIG["sweep"])
        path.write_text(yaml.safe_dump(default_cfg, sort_keys=False), encoding="utf-8")
        print(f"Wrote default config to: {path}")
        return

    if args.config is None:
        user_cfg = {}
    else:
        user_cfg = expand_config_vars(load_yaml(Path(args.config).resolve()))

    merged_defaults = deep_update(DEFAULT_CONFIG, cfg_without_sweep(user_cfg))
    merged = deep_update(merged_defaults, cfg_without_sweep(user_cfg))
    sweep_cfg = deep_update(DEFAULT_SWEEP_CONFIG["sweep"], user_cfg.get("sweep", {}) or {})

    if not bool(sweep_cfg.get("enabled", True)):
        result = simulate(merged)
        print(f"Sweep disabled, single simulation finished: {result}")
        return

    top_root = Path(sweep_cfg.get("output_root", "batey_lmj_forward_benchmark_v6_sweep")).resolve()
    if bool(sweep_cfg.get("overwrite_root", True)) and top_root.exists():
        shutil.rmtree(top_root)
    top_root.mkdir(parents=True, exist_ok=True)

    if bool(sweep_cfg.get("write_top_level_used_config", True)):
        save_yaml(top_root / "used_sweep_config.yaml", user_cfg)

    cases = build_cases(merged, sweep_cfg)
    if args.cases:
        keep = set(args.cases)
        cases = [c for c in cases if c.case_name in keep]
        missing = keep - {c.case_name for c in cases}
        if missing:
            raise ValueError(f"Requested case names not found: {sorted(missing)}")

    if args.list_cases:
        for c in cases:
            print(f"{c.case_name}\t{c.source}\t{c.description}")
        return

    manifest_rows: list[dict[str, Any]] = []
    case_root_mode = str(sweep_cfg.get("case_root_mode", "subdirs")).lower()
    overwrite_cases = bool(sweep_cfg.get("overwrite_cases", True))

    for case in cases:
        case_cfg = deep_update(merged, case.overrides)
        if case_root_mode == "flat":
            case_root = top_root
            case_cfg["output"]["out_root"] = str((top_root / case.case_name).resolve())
        else:
            case_root = top_root / case.case_name
            case_cfg["output"]["out_root"] = str(case_root.resolve())
        case_cfg["output"]["overwrite"] = overwrite_cases

        diff_dot = diff_from_base(merged, case_cfg)
        row = case_metric_row(case.case_name, case_cfg, case.source, case.description, diff_dot)
        manifest_rows.append(row)

        if bool(sweep_cfg.get("write_case_diff_json", True)):
            case_root.mkdir(parents=True, exist_ok=True)
            save_json(case_root / "case_diff_from_anchor.json", {"case_name": case.case_name, "source": case.source, "description": case.description, "diff": diff_dot})

        if bool(sweep_cfg.get("write_reconstruct_hints", True)):
            case_root.mkdir(parents=True, exist_ok=True)
            reconstruct_hints = {
                "case_name": case.case_name,
                "intended_target_full_period_nm": get_by_dotpath(case_cfg, "benchmark.target_full_period_nm", None),
                "metrics_hint_priority": ["spoke_contrast", "star_aware_psd", "frc"],
                "suggested_reasoning": "Use spoke contrast as headline, star-aware PSD as secondary, FRC as supplementary.",
                "changed_parameters": diff_dot,
            }
            save_json(case_root / "reconstruction_hints.json", reconstruct_hints)

        print(f"[RUN] {case.case_name} :: {case.description}")
        result = simulate(case_cfg)
        print(f"[DONE] {case.case_name} -> {result}")

    if bool(sweep_cfg.get("write_case_manifest_tsv", True)):
        write_manifest_tsv(top_root / "sweep_manifest.tsv", manifest_rows)
    if bool(sweep_cfg.get("write_case_manifest_json", True)):
        save_json(top_root / "sweep_manifest.json", manifest_rows)

    top_summary = {
        "n_cases": len(manifest_rows),
        "case_names": [r["case_name"] for r in manifest_rows],
        "output_root": str(top_root),
    }
    save_json(top_root / "sweep_summary.json", top_summary)
    print(f"Sweep finished: {top_root}")


def expand_config_vars(cfg: dict[str, Any]) -> dict[str, Any]:
    """Expand ${PTYCHOLAB_SIM_ROOT}-style variables in every string value of a loaded config.

    Path values in released configuration files are written as ${PTYCHOLAB_SIM_ROOT}/...
    (or ${PTYCHOLAB_SIM_DATA_ROOT}/...).  Unset variables default to the simulation project
    root located relative to this file (the data root defaults to the project root).
    """
    import os
    os.environ.setdefault("PTYCHOLAB_SIM_ROOT", str(Path(__file__).resolve().parents[1]))
    os.environ.setdefault("PTYCHOLAB_SIM_DATA_ROOT", os.environ["PTYCHOLAB_SIM_ROOT"])

    def _expand(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: _expand(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_expand(x) for x in v]
        return os.path.expandvars(v) if isinstance(v, str) else v

    return _expand(cfg)


if __name__ == "__main__":
    main()
