"""Standalone, matplotlib-only PNG writer.

Runs inside a worker *process* so that figure rendering never blocks the GPU
iteration loop.  Deliberately does NOT import the reconstruction engine.

Phase products are written in three explicitly distinguished forms
(raw phase, the result after global phase correction, and the unwrapped result where needed):

  phase_raw.png        angle(O)                      -- as stored, may be wrapped
  phase.png            angle(O * exp(-i*phi0))       -- global phase removed
  phase_unwrap.png     unwrap(angle(O * exp(-i*phi0)))

phi0 is the amplitude-weighted circular mean of angle(O) over the crop, i.e. a
pure gauge removal that uses no ground truth.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def global_phase_offset(z: np.ndarray) -> float:
    """Amplitude-weighted circular mean of the phase (gauge, GT-free)."""
    w = np.abs(z)
    s = np.sum(w * np.exp(1j * np.angle(z)))
    return float(np.angle(s)) if np.abs(s) > 0 else 0.0


def _unwrap2d(p: np.ndarray) -> np.ndarray:
    try:
        from skimage.restoration import unwrap_phase
        return np.asarray(unwrap_phase(p), dtype=np.float64)
    except Exception:
        return np.unwrap(np.unwrap(p, axis=0), axis=1)


def _imshow(path: Path, arr, title, extent, cmap, vmin=None, vmax=None, cbar_label=""):
    fig, ax = plt.subplots(figsize=(6.0, 5.2), constrained_layout=True)
    im = ax.imshow(arr, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax,
                   aspect="equal", interpolation="nearest")
    ax.set_xlabel("x [um]")
    ax.set_ylabel("z [um]")
    ax.set_title(title, fontsize=10)
    cb = fig.colorbar(im, ax=ax, shrink=0.88)
    if cbar_label:
        cb.set_label(cbar_label)
    # 1 um scale bar, identical construction for every comparison PNG
    if extent is not None:
        x0, x1, z0, z1 = extent
        span = abs(x1 - x0)
        if span > 0:
            bar = 1.0 if span > 3.0 else span / 5.0
            xa = x0 + 0.06 * span
            za = z0 + 0.06 * abs(z1 - z0)
            ax.plot([xa, xa + bar], [za, za], "-", lw=3.0, color="w",
                    solid_capstyle="butt", zorder=5)
            ax.text(xa + bar / 2.0, za + 0.02 * abs(z1 - z0), f"{bar:g} um",
                    color="w", ha="center", va="bottom", fontsize=8, zorder=5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _convergence(path: Path, err, meta):
    err = np.asarray(err, dtype=np.float64)
    if err.size == 0:
        return
    it = np.arange(1, err.size + 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ax.plot(it, err, "-o", ms=3, label="relative detector error")
    k = int(np.argmin(err))
    ax.plot(it[k], err[k], "rv", ms=9, label=f"min @ iter {k+1} ({err[k]:.4g})")
    ax.plot(it[-1], err[-1], "ks", ms=8, label=f"saved @ iter {it[-1]} ({err[-1]:.4g})")
    sel = meta.get("selected_iter")
    if sel and 1 <= int(sel) <= err.size:
        ax.axvline(int(sel), color="g", ls="--", lw=1.2, label=f"convergence-rule pick {sel}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Relative detector error")
    ratio = float(err[-1] / err[k]) if err[k] > 0 else float("nan")
    ax.set_title(f"{meta.get('title','')}  final/min = {ratio:.4f}   "
                 f"tail slope = {meta.get('tail_slope_pct_per_iter', float('nan')):+.3f} %/iter",
                 fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_snapshot(payload: dict) -> str:
    """Render one checkpoint's PNG set.  Called in a worker process."""
    out = Path(payload["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    obj = payload["object_crop"]
    prb = payload["probe"]
    oext = payload["object_extent_um"]
    pext = payload["probe_extent_um"]
    tag = payload.get("title", "")

    phase_raw = np.angle(obj)
    phi0 = global_phase_offset(obj)
    phase = np.angle(obj * np.exp(-1j * phi0))
    amp = np.abs(obj)

    _imshow(out / "phase_raw.png", phase_raw, f"{tag} object phase (RAW, wrapped)",
            oext, "twilight", -np.pi, np.pi, "phase [rad]")
    _imshow(out / "phase.png", phase, f"{tag} object phase (global phase removed, phi0={phi0:+.4f} rad)",
            oext, "twilight", -np.pi, np.pi, "phase [rad]")
    if payload.get("unwrap", True):
        pu = _unwrap2d(phase)
        _imshow(out / "phase_unwrap.png", pu, f"{tag} object phase (unwrapped)",
                oext, "viridis", None, None, "phase [rad]")
    _imshow(out / "amplitude.png", amp, f"{tag} object amplitude",
            oext, "gray", payload.get("amp_vmin"), payload.get("amp_vmax"), "|O| [transmission]")

    _imshow(out / "probe_phase.png", np.angle(prb), f"{tag} probe phase",
            pext, "twilight", -np.pi, np.pi, "phase [rad]")
    _imshow(out / "probe_amplitude.png", np.abs(prb), f"{tag} probe amplitude",
            pext, "magma", None, None, "|P|")

    if payload.get("illumination") is not None:
        _imshow(out / "illumination.png", payload["illumination"], f"{tag} illumination",
                oext, "magma", None, None, "sum |P|^2")

    _convergence(out / "convergence.png", payload.get("error_curve", []),
                 payload.get("conv_meta", {"title": tag}))

    if payload.get("psd") is not None:
        f, P = payload["psd"]
        fig, ax = plt.subplots(figsize=(6.0, 4.2), constrained_layout=True)
        ax.loglog(np.asarray(f), np.asarray(P))
        ax.set_xlabel("spatial frequency [cycles/um]")
        ax.set_ylabel("radial PSD of phase [a.u.]")
        ax.set_title(f"{tag} radial PSD", fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
        fig.savefig(out / "psd.png", dpi=150)
        plt.close(fig)

    (out / "png_meta.json").write_text(json.dumps({
        "global_phase_offset_rad": phi0,
        "phase_products": {
            "phase_raw.png": "angle(O) as stored (wrapped)",
            "phase.png": "angle(O*exp(-i*phi0)); phi0 = amplitude-weighted circular mean (GT-free gauge)",
            "phase_unwrap.png": "skimage.restoration.unwrap_phase of phase.png data",
        },
        "title": tag,
    }, indent=2), encoding="utf-8")
    return str(out)


# ---------------------------------------------------------------------------
# Verbatim replicas of the frozen engine's plotting helpers, so that the
# per-iteration diagnostics keep the SAME filenames and appearance while being
# rendered off the critical path.  (Plot code only -- no numerics.)
# ---------------------------------------------------------------------------
def _save_plot_image(path, arr, title, extent=None, cmap="viridis", cbar=True):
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


def _complex_to_hsv_image(z, amp_gamma=1.0):
    import matplotlib.colors as mcolors
    amp = np.abs(z)
    maxv = float(np.max(amp))
    if maxv > 0:
        amp = amp / maxv
    amp = amp ** amp_gamma
    ph = (np.angle(z) + np.pi) / (2.0 * np.pi)
    return mcolors.hsv_to_rgb(np.stack([ph, np.ones_like(amp), amp], axis=-1))


def _save_complex_png(path, z, x_um, z_um, title):
    extent = [float(x_um[0]), float(x_um[-1]), float(z_um[0]), float(z_um[-1])]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    im0 = axes[0].imshow(np.abs(z), origin="lower", extent=extent, cmap="gray", aspect="equal")
    axes[0].set_title(title + " amplitude")
    axes[1].imshow(np.angle(z), origin="lower", extent=extent, cmap="twilight", aspect="equal")
    axes[1].set_title(title + " phase")
    axes[2].imshow(_complex_to_hsv_image(z), origin="lower", extent=extent, aspect="equal")
    axes[2].set_title(title + " complex HSV")
    for ax in axes:
        ax.set_xlabel("x [um]")
        ax.set_ylabel("z [um]")
    fig.colorbar(im0, ax=axes[0])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_engine_diagnostics(payload: dict) -> str:
    """Async replica of the engine's render_iteration_diagnostics()."""
    out = Path(payload["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    it = int(payload["iter"])
    x_um = np.asarray(payload["object_x_um"])
    z_um = np.asarray(payload["object_z_um"])
    _save_complex_png(out / f"object_iter_{it:04d}.png", payload["object_crop"], x_um, z_um, f"Object iter {it}")
    _save_complex_png(out / f"probe_iter_{it:04d}.png", payload["probe"],
                      np.asarray(payload["probe_x_um"]), np.asarray(payload["probe_z_um"]), f"Probe iter {it}")
    _save_plot_image(out / f"illumination_iter_{it:04d}.png", payload["illumination"],
                     f"Illumination map iter {it}",
                     extent=[float(x_um[0]), float(x_um[-1]), float(z_um[0]), float(z_um[-1])], cmap="magma")
    err_list = list(payload.get("error_curve", []))
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.plot(np.arange(1, len(err_list) + 1), err_list, "-o", ms=3)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Relative detector error")
    ax.set_title("Reconstruction error")
    ax.grid(True, alpha=0.3)
    fig.savefig(out / f"error_curve_iter_{it:04d}.png", dpi=150)
    plt.close(fig)
    if payload.get("predicted_detector") is not None:
        _save_plot_image(out / f"predicted_detector_iter_{it:04d}.png",
                         payload["predicted_detector"], f"Predicted detector iter {it}", cmap="magma")
    return str(out)


def write_named(payload: dict) -> str:
    """Single complex PNG under an explicit filename (initial/final snapshots)."""
    out = Path(payload["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    _save_complex_png(out / payload["filename"], payload["z"],
                      np.asarray(payload["x_um"]), np.asarray(payload["z_um"]), payload["title"])
    return str(out / payload["filename"])
