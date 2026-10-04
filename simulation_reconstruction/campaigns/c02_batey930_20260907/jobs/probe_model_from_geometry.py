#!/usr/bin/env python
"""Model the illumination at the sample from PAPER GEOMETRY CONSTANTS ONLY.

Reads no truth array and no forward output. Inputs are the published numbers:

    pinhole diameter        5 um (W, 50 um thick), 4 m from the source
    sample                  1 cm downstream of the pinhole
    photon energy           9.25 keV
    detector                9.4 m from the source -> 5.39 m from the sample
    detector pixel          48 um, 264 x 264, oversample 4

The sample-plane grid follows from the detector geometry alone,
dx = lambda z / (N_comp * p_comp), so it is not taken from any truth file.

Method: circular aperture illuminated by the source's spherical wave, then
angular-spectrum (Fresnel) propagation over the 1 cm pinhole-sample gap.  The
Fresnel number here is a^2/(lambda z) = 4.7, i.e. genuinely near field, so a
far-field Airy model would be wrong.

  python probe_model_from_geometry.py --out probe_model.h5 [--diameter-um 5.0]
                                      [--gap-mm 10.0] [--compare <truth probe h5>]

`--compare` is a DIAGNOSTIC only: it reports overlap with a truth probe so the
model's quality can be stated. Nothing in the construction uses it.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np

HC_EV_M = 1.23984193e-6


def model_probe(energy_eV=9250.0, pinhole_um=5.0, source_to_pinhole_m=4.0,
                gap_mm=10.0, sample_to_det_m=5.39, det_pixel_um=48.0,
                det_pixels=264, oversample=4):
    lam = HC_EV_M / float(energy_eV)
    n = int(det_pixels) * int(oversample)
    p_comp = float(det_pixel_um) * 1e-6 / int(oversample)
    dx = lam * float(sample_to_det_m) / (n * p_comp)          # from geometry alone
    x = (np.arange(n) - n // 2) * dx
    XX, ZZ = np.meshgrid(x, x, indexing="xy")
    r2 = XX ** 2 + ZZ ** 2
    k = 2.0 * math.pi / lam

    a = 0.5 * float(pinhole_um) * 1e-6
    aperture = (r2 <= a * a).astype(np.complex128)
    # soften the rim by one pixel: a hard binary edge rings under propagation
    from scipy.ndimage import gaussian_filter
    aperture = gaussian_filter(aperture.real, 1.0).astype(np.complex128)
    # illumination arriving from a point source at source_to_pinhole_m
    aperture *= np.exp(1j * k * r2 / (2.0 * float(source_to_pinhole_m)))

    z = float(gap_mm) * 1e-3
    fx = np.fft.fftfreq(n, d=dx)
    FX, FZ = np.meshgrid(fx, fx, indexing="xy")
    f2 = FX ** 2 + FZ ** 2
    evan = (lam ** 2) * f2 <= 1.0
    H = np.where(evan, np.exp(-1j * math.pi * lam * z * f2), 0.0)   # paraxial transfer fn
    probe = np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(aperture)) * H)
    probe = np.fft.fftshift(probe).astype(np.complex64)

    # sampling guard: the transfer-function phase must not alias between samples
    df = 1.0 / (n * dx)
    dphi = 2.0 * math.pi * lam * z * float(np.sqrt(f2).max()) * df
    return probe, x, {"wavelength_m": lam, "sample_pixel_nm": dx * 1e9,
                      "grid": n, "fresnel_number": a * a / (lam * z),
                      "transfer_fn_phase_step_rad": dphi,
                      "transfer_fn_adequately_sampled": bool(dphi < 2 * math.pi),
                      "pinhole_um": pinhole_um, "gap_mm": gap_mm,
                      "source_to_pinhole_m": source_to_pinhole_m,
                      "energy_eV": energy_eV}


def overlap(a, b):
    return float(abs(np.vdot(b, a)) / math.sqrt(abs(np.vdot(a, a)) * abs(np.vdot(b, b))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--energy-eV", type=float, default=9250.0)
    ap.add_argument("--diameter-um", type=float, default=5.0)
    ap.add_argument("--gap-mm", type=float, default=10.0)
    ap.add_argument("--sample-to-det-m", type=float, default=5.39)
    ap.add_argument("--compare", type=Path, default=None)
    ap.add_argument("--robustness", action="store_true",
                    help="also report diameter +-20%% and gap +-5 mm variants")
    a = ap.parse_args()
    probe, x, meta = model_probe(a.energy_eV, a.diameter_um, gap_mm=a.gap_mm,
                                 sample_to_det_m=a.sample_to_det_m)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(a.out, "w") as f:
        f.create_dataset("probe_real", data=np.real(probe))
        f.create_dataset("probe_imag", data=np.imag(probe))
        f.create_dataset("probe_intensity", data=np.abs(probe) ** 2)
        f.create_dataset("probe_phase", data=np.angle(probe))
        f.create_dataset("x_m", data=x); f.create_dataset("z_m", data=x)
        f.attrs["is_truth_probe"] = False
        f.attrs["model"] = "geometry_only_pinhole_fresnel"
        f.attrs["description"] = ("Illumination modelled from published geometry constants only; "
                                  "reads no truth array and no forward output.")
        for k, v in meta.items():
            f.attrs[k] = v
    print(json.dumps(meta, indent=1))
    if a.compare and a.compare.exists():
        with h5py.File(a.compare) as f:
            t = f["probe_real"][()] + 1j * f["probe_imag"][()]
        print(f"\nDIAGNOSTIC ONLY -- overlap with {a.compare.name}:")
        print(f"  model (D={a.diameter_um} um, gap={a.gap_mm} mm): {overlap(probe, t):.4f}")
        if a.robustness:
            for d in (a.diameter_um * 0.8, a.diameter_um * 1.2):
                p2, _, _ = model_probe(a.energy_eV, d, gap_mm=a.gap_mm,
                                       sample_to_det_m=a.sample_to_det_m)
                print(f"  diameter {d:.2f} um ({100*d/a.diameter_um:.0f}%): {overlap(p2, t):.4f}")
            for g in (a.gap_mm - 5.0, a.gap_mm + 5.0):
                p2, _, _ = model_probe(a.energy_eV, a.diameter_um, gap_mm=g,
                                       sample_to_det_m=a.sample_to_det_m)
                print(f"  gap {g:.1f} mm: {overlap(p2, t):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
