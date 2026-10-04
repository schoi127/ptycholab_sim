#!/usr/bin/env python
"""b30_make_objects.py — two NEW non-star validation objects for the B30 closure series, as Au-occupancy images in [0, 1]
for the forward engine's `sample.pattern: image_gold_thickness` (thickness = value x 500 nm Au on 200 nm SiNx; 48 um extent, 960 px, 50 nm/px,
so that the 30x30 um scan and the probe tails see structure rather than bare membrane).

Generation rules are fixed HERE, before any forward/reconstruction of these objects exists (seeds fixed; no dev/final split because no evaluation
rule is tuned on them). They are deliberately different from the development objects O1 (band-limited continuous random field) and O2 (tiles of
straight binary gratings + discs/bars):
  N1_cells  (seed 511): aperiodic polygonal cell structure — Voronoi tessellation with spatially varying cell size (mean cell diameter ~0.9-5 um),
             piecewise-constant multi-level occupancy per cell (0.05-0.75) and thick (occupancy 1) walls whose width varies smoothly 0.25-0.9 um.
  N2_curves (seed 733): curved, tapering, branching line network — smooth random-curvature paths, width tapering (0.5-1.6 um) -> 0.25 um along each branch,
             side branches at 25-60 deg, recursion depth 3, binary occupancy with a 1-px soft edge. (Rule revision r2, 2026-09-20, made from the GT image
             alone before any forward existed: the first draft (26 roots, branching rate 1/3 per um) filled 57 % of the area and merged into blobs;
             r2 = 18 roots, rate 1/7 per um, start width 0.9-2.0 um left a large empty part of the scanned field and few sub-um twigs; FINAL r3 = 34 roots, branching rate 1/5 per um, start width 0.5-1.6 um, length 12-24 um. No reconstruction of any new object existed at that time.)
Pre-forward GT check (no reconstruction involved): power fraction in 744-1116 nm and in 1116-3000 nm inside the +-15.8 um observed field, compared with
the development objects, plus the absolute correlation with O1/O2 (distinctness). Writes 10_objects/b30/<name>.npy/.png + objects_manifest.json.
Paths are taken under $PTYCHOLAB_SIM_ROOT (default: the simulation project root located relative to this file).
"""
import json, math, os, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.environ.setdefault("PTYCHOLAB_SIM_ROOT", str(Path(__file__).resolve().parents[4]))
C3 = Path(os.environ["PTYCHOLAB_SIM_ROOT"]) / "campaigns/c03_930nm_validation_20260910"; OUT = C3 / "10_objects/b30"; OLD = C3 / "10_objects/cal_center"
NPX, EXT_UM = 960, 48.0; PX = EXT_UM / NPX * 1e-6; FIELD_HALF_UM = 15.8


def cells(seed):
    rng = np.random.default_rng(seed); x = (np.arange(NPX) - NPX / 2 + 0.5) * PX * 1e6; X, Z = np.meshgrid(x, x)
    # spatially varying seed density: smooth random field -> local mean cell diameter 0.9..5 um
    g = ndi.gaussian_filter(rng.normal(size=(NPX, NPX)), 90); g = (g - g.min()) / (g.max() - g.min()); diam = 0.9 + 4.1 * g ** 1.5
    pts = []
    for _ in range(60000):                                   # thinning (dart throwing) with a position-dependent exclusion radius
        p = rng.uniform(-EXT_UM / 2, EXT_UM / 2, 2); i = int((p[1] + EXT_UM / 2) / (PX * 1e6)); j = int((p[0] + EXT_UM / 2) / (PX * 1e6)); d = diam[min(i, NPX - 1), min(j, NPX - 1)]
        if not pts or np.min(np.hypot(*(np.asarray(pts) - p).T)) > 0.75 * d:
            pts.append(p)
    pts = np.asarray(pts); tree = cKDTree(pts); dist, idx = tree.query(np.stack([X.ravel(), Z.ravel()], -1), k=2)
    level = rng.uniform(0.05, 0.75, len(pts)); img = level[idx[:, 0]].reshape(NPX, NPX)
    w = ndi.gaussian_filter(rng.normal(size=(NPX, NPX)), 120); w = 0.25 + 0.65 * (w - w.min()) / (w.max() - w.min())          # wall width [um], smooth
    wall = ((dist[:, 1] - dist[:, 0]).reshape(NPX, NPX) < w); img[wall] = 1.0
    return ndi.gaussian_filter(img, 0.5).clip(0, 1).astype(np.float32), {"n_cells": int(len(pts)), "wall_width_um": [0.25, 0.9], "cell_diameter_um": [0.9, 5.0]}


def curves(seed):
    rng = np.random.default_rng(seed); img = np.zeros((NPX, NPX), np.float32); x = (np.arange(NPX) - NPX / 2 + 0.5) * PX * 1e6
    def stamp(cx, cz, w):
        r = w / 2; j0, j1 = np.searchsorted(x, [cx - r - 0.1, cx + r + 0.1]); i0, i1 = np.searchsorted(x, [cz - r - 0.1, cz + r + 0.1])
        if j1 > j0 and i1 > i0:
            XX, ZZ = np.meshgrid(x[j0:j1], x[i0:i1]); img[i0:i1, j0:j1] = np.maximum(img[i0:i1, j0:j1], (np.hypot(XX - cx, ZZ - cz) <= r).astype(np.float32))
    n_br = [0]
    def branch(cx, cz, th, w0, length, depth):
        n_br[0] += 1; s = 0.0; k = 0.0; step = 0.04
        while s < length and abs(cx) < EXT_UM / 2 and abs(cz) < EXT_UM / 2:
            w = max(0.25, w0 * (1 - 0.8 * s / length)); stamp(cx, cz, w)
            k = 0.97 * k + rng.normal(0, 0.035); th += k * step * 4; cx += step * math.cos(th); cz += step * math.sin(th); s += step
            if depth < 3 and rng.random() < step / 5.0 and w > 0.40:
                branch(cx, cz, th + rng.choice([-1, 1]) * math.radians(rng.uniform(25, 60)), 0.65 * w, 0.5 * (length - s) + 2.0, depth + 1)
    for _ in range(34):
        branch(rng.uniform(-22, 22), rng.uniform(-22, 22), rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 1.6), rng.uniform(12, 24), 0)
    return ndi.gaussian_filter(img, 0.5).clip(0, 1).astype(np.float32), {"n_branches": int(n_br[0]), "width_um": [0.25, 1.6], "rule_revision": "r3 (GT-only, pre-forward; r1 too dense 57 %, r2 too sparse)"}


def band_fractions(img, px_m, half_um):
    n = img.shape[0]; xx = (np.arange(n) - n / 2 + 0.5) * px_m * 1e6; sel = np.abs(xx) <= half_um; sub = img[np.ix_(sel, sel)]; m = sub.shape[0]
    wdw = np.outer(np.hanning(m), np.hanning(m)); P = np.abs(np.fft.fft2((sub - sub.mean()) * wdw)) ** 2; f = np.fft.fftfreq(m, d=px_m); F = np.hypot(*np.meshgrid(f, f)); d = 1e9 / np.where(F > 0, F, np.nan)
    tot = P[(d >= 300) & (d <= 6000)].sum(); return {"frac_744_1116": float(P[(d >= 744) & (d <= 1116)].sum() / tot), "frac_1116_3000": float(P[(d > 1116) & (d <= 3000)].sum() / tot), "frac_300_744": float(P[(d >= 300) & (d < 744)].sum() / tot)}


def main():
    OUT.mkdir(parents=True, exist_ok=True); man = {"pixel_nm": PX * 1e9, "extent_um": EXT_UM, "n_px": NPX, "thickness_model": "occupancy x 500 nm Au on 200 nm SiNx (image_gold_thickness)", "field_half_um_for_gt_check": FIELD_HALF_UM, "objects": {}, "development_objects_reference": {}}
    old = {}
    for nm in ("O1_broadband_final", "O2_multiscale_final"):
        a = np.load(OLD / f"{nm}.npy"); old[nm] = a; man["development_objects_reference"][nm] = band_fractions(a, 40e-6 / a.shape[0], 10.0)
    for name, fn, seed in (("N1_cells", cells, 511), ("N2_curves", curves, 733)):
        img, info = fn(seed); np.save(OUT / f"{name}.npy", img); bf = band_fractions(img, PX, FIELD_HALF_UM)
        # distinctness vs development objects (central 40 um resampled by simple index mapping onto the old 800-px grid)
        c0 = (NPX - 800) // 2; sub = img[c0:c0 + 800, c0:c0 + 800]; corr = {k: float(abs(np.corrcoef(sub.ravel(), v.ravel())[0, 1])) for k, v in old.items()}
        man["objects"][name] = {"seed": seed, "file": str(OUT / f"{name}.npy"), "occupancy_mean": float(img.mean()), "occupancy_levels": "multi-level + walls" if name == "N1_cells" else "binary", **info, "gt_band_power_fractions_in_observed_field": bf, "abs_corr_with_development_objects": corr,
                                "has_structure_near_930nm": bool(bf["frac_744_1116"] > 0.02), "has_coarser_structure": bool(bf["frac_1116_3000"] > 0.05)}
        fig, ax = plt.subplots(1, 2, figsize=(12, 5.4)); ax[0].imshow(img, cmap="gray", extent=[-24, 24, -24, 24], origin="lower"); ax[0].add_patch(plt.Rectangle((-14.5, -14.5), 29, 29, fill=False, ls="--", color="cyan")); ax[0].plot([16, 21], [-22, -22], "y-", lw=3); ax[0].text(16, -21.3, "5 um", color="y", fontsize=8)
        ax[0].set_title(f"{name} (seed {seed}): Au occupancy, 48 um, 50 nm/px; dashed = 30x30 scan positions extent", fontsize=9); ax[0].set_xlabel("x [um]")
        m = img.shape[0]; P = np.abs(np.fft.fft2(img - img.mean())) ** 2; f = np.fft.fftfreq(m, d=PX); F = np.hypot(*np.meshgrid(f, f)); bins = np.linspace(0, F.max(), 240); ii = np.digitize(F.ravel(), bins); prof = np.array([P.ravel()[ii == q].mean() if np.any(ii == q) else np.nan for q in range(1, len(bins))])
        ax[1].loglog(1e9 / np.where(bins[1:] > 0, bins[1:], np.nan), prof); ax[1].set_xlim(6000, 100); ax[1].axvspan(744, 1116, color="orange", alpha=0.2); ax[1].set_xlabel("full period [nm]"); ax[1].set_ylabel("radial power"); ax[1].set_title(f"744-1116 nm fraction {bf['frac_744_1116']:.3f}; 1116-3000 nm {bf['frac_1116_3000']:.3f} (field +-{FIELD_HALF_UM} um)", fontsize=9)
        fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=110); plt.close(fig); print(name, json.dumps(man["objects"][name], default=str)[:600])
    (OUT / "objects_manifest.json").write_text(json.dumps(man, indent=1)); print("development reference:", man["development_objects_reference"]); return 0


if __name__ == "__main__":
    sys.exit(main())
