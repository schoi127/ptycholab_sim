#!/usr/bin/env python
"""Technical acceptance check of one finished reconstruction job.

Called by run_queue.py for the full/even/odd output folders of a job.  Checks that all iterations were
done, that the arrays are finite, the engine attributes and the half-data exposure handling, and, for
the one-off reconstruction experiments (true positions, kernel off, 2000 iterations), that the setting
was really applied.  No image quality measure is computed.  Prints one JSON line with ok and reasons.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import h5py

ap = argparse.ArgumentParser()
ap.add_argument("--engine", required=True)
ap.add_argument("--n-iter", type=int, required=True)
ap.add_argument("--job", default="")
ap.add_argument("--stop-rule", default="")
ap.add_argument("--config", default="")
ap.add_argument("dirs", nargs="+")
a = ap.parse_args()
res = {"ok": True, "reasons": [], "datasets": {}}


def fail(msg):
    res["ok"] = False
    res["reasons"].append(msg)


def tsv(p):
    rows = [l.split("\t") for l in Path(p).read_text().strip().splitlines()]
    return rows[0], rows[1:]


cfg_text = Path(a.config).read_text() if a.config and Path(a.config).exists() else ""
is_t2 = bool(re.search(r"^  initialize_from_position_instability_summary: true", cfg_text, re.M)) and \
    bool(re.search(r"^  position_refinement:\n    enabled: false", cfg_text, re.M))
is_kernel_off = bool(re.search(r"^partial_coherence:\n  mode: none", cfg_text, re.M))
sidecar = re.search(r"^  position_instability_summary_tsv: (/\S+)", cfg_text, re.M)

for d in map(Path, a.dirs):
    rec = {}
    res["datasets"][d.name] = rec
    latest = d / "checkpoints/LATEST"
    it = int(latest.read_text().strip().split("_")[-1]) if latest.exists() else 0
    rec["latest_checkpoint_iter"] = it
    if a.stop_rule:                       # interrupted or resumed test run: only checkpoints exist
        ck = d / "checkpoints" / f"iter_{it:04d}"
        if not (ck / "state.npz").exists():
            fail(f"{d.name}: no checkpoint state"); continue
        z = np.load(ck / "state.npz")
        meta = json.loads((ck / "meta.json").read_text())
        rec.update({"checkpoint_n_iterations": meta.get("n_iterations"), "error_curve_len": int(len(z["error_curve"])),
                    "tag": meta.get("tag")})
        if int(meta.get("n_iterations", -1)) != a.n_iter:
            fail(f"{d.name}: checkpoint meta n_iterations {meta.get('n_iterations')} != {a.n_iter}")
        if len(z["error_curve"]) != it:
            fail(f"{d.name}: error curve length {len(z['error_curve'])} != checkpoint iteration {it}")
        for k in ("object_real", "object_imag", "probe_real", "probe_imag", "error_curve"):
            if not np.isfinite(z[k]).all():
                fail(f"{d.name}: non-finite {k} in checkpoint")
        if a.stop_rule.startswith("latest>=") and it < int(a.stop_rule.split(">=")[1]):
            fail(f"{d.name}: stopped at {it}, before the stop rule")
        m = re.search(r"iteration (\d+)/(\d+)", a.stop_rule)
        if m:                              # resume test: must have advanced past the resume point
            if it < int(m.group(1)):
                fail(f"{d.name}: resume did not advance (latest {it})")
            prev = d / "checkpoints" / f"iter_{int(m.group(1)) - 1:04d}" / "state.npz"
            if prev.exists():
                e0 = np.load(prev)["error_curve"]
                same = bool(np.array_equal(e0, z["error_curve"][:len(e0)]))
                rec["error_curve_prefix_identical_to_seed_checkpoint"] = same
                if not same:
                    fail(f"{d.name}: error curve before the resume point was not carried over")
        used = (d / "used_reconstruction_config.yaml")
        if used.exists():
            u = used.read_text()
            for key in ("n_iterations", "update_probe_stop_iter"):
                v = re.findall(rf"^\s+{key}:\s*(\d+)", u, re.M)
                rec[f"used_{key}"] = int(v[0]) if v else None
        continue
    h5 = d / "reconstruction.h5"
    if not h5.exists():
        fail(f"{d.name}: reconstruction.h5 missing"); continue
    with h5py.File(h5, "r") as f:
        at = {k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in f.attrs.items()}
        ec = np.asarray(f["error_curve"][()])
        rec.update({"n_error_curve": int(ec.size), "final_error": float(ec[-1]) if ec.size else None,
                    "cupy_version": at.get("cupy_version"), "gpu_name": at.get("gpu_name"),
                    "n_frames": at.get("n_frames"), "blur_aware_form": at.get("blur_aware_form"),
                    "position_refinement_enabled": at.get("position_refinement_enabled"),
                    "n_modes": at.get("n_modes")})
        if ec.size != a.n_iter:
            fail(f"{d.name}: error curve has {ec.size} iterations, configured {a.n_iter}")
        # half-data handling as in the first analysis: exposure fraction from the forward count statistics,
        # about 0.5 for a half and exactly 1 for the full data, half_dataset_independence not applied
        rec.update({"exposure_fraction": at.get("exposure_fraction"),
                    "exposure_fraction_source": at.get("exposure_fraction_source"),
                    "half_dataset_independence_applied": at.get("half_dataset_independence_applied")})
        try:
            xf = float(at.get("exposure_fraction", "nan"))
        except ValueError:
            xf = float("nan")
        if d.name in ("even", "odd"):
            if not abs(xf - 0.5) <= 0.05:
                fail(f"{d.name}: half-data exposure_fraction {at.get('exposure_fraction')} is not about 0.5")
            if not str(at.get("exposure_fraction_source", "")).startswith("count_stats.tsv"):
                fail(f"{d.name}: exposure_fraction_source {at.get('exposure_fraction_source')!r} differs from "
                     "the first analysis (count_stats.tsv)")
        elif d.name == "full" and xf != 1.0:
            fail(f"{d.name}: full-data exposure_fraction {at.get('exposure_fraction')} != 1")
        if at.get("half_dataset_independence_applied") != "False":
            fail(f"{d.name}: half_dataset_independence_applied={at.get('half_dataset_independence_applied')} "
                 "(expected False, as in the first analysis)")
        for k in f:
            if f[k].dtype.kind in "fc" and not np.isfinite(f[k][()]).all():
                fail(f"{d.name}: non-finite values in {k}")
        shim = at.get("cupy_version", "").startswith("numpy-shim")
        if a.engine == "A100-cupy" and shim:
            fail(f"{d.name}: cupy_version does not match the A100 engine of the job")
        if is_kernel_off and at.get("blur_aware_projection") != "False":
            fail(f"{d.name}: kernel-off config but blur_aware_projection={at.get('blur_aware_projection')}")
        if is_kernel_off and at.get("n_modes") != "1":
            fail(f"{d.name}: kernel-off single mode expected, n_modes={at.get('n_modes')}")
        if is_t2:                          # true-position run: positions start at the truth and stay fixed
            if at.get("position_refinement_enabled") != "False":
                fail(f"{d.name}: true-position run but position_refinement_enabled="
                     f"{at.get('position_refinement_enabled')}")
            hi, ri = tsv(d / "frame_corrections_initial.tsv")
            hf, rf = tsv(d / "frame_corrections_final.tsv")
            ix, iz, ii = hi.index("pos_corr_x_nm"), hi.index("pos_corr_z_nm"), hi.index("file_idx")
            src = {r[hi.index("init_pos_source")] for r in ri}
            rec["init_pos_source"] = sorted(src)
            pi = np.array([[float(r[ix]), float(r[iz])] for r in ri])
            pf = np.array([[float(r[ix]), float(r[iz])] for r in rf])
            rec["max_abs_final_minus_initial_position_nm"] = float(np.abs(pf - pi).max())
            if np.abs(pf - pi).max() > 1e-6:
                fail(f"{d.name}: positions moved during a true-position run")
            if sidecar and Path(sidecar.group(1)).exists():
                hs, rs = tsv(sidecar.group(1))
                truth = {int(r[0]): (float(r[1]), float(r[2])) for r in rs}
                dev = max(max(abs(float(r[ix]) + truth[int(r[ii])][0]), abs(float(r[iz]) + truth[int(r[ii])][1]))
                          for r in ri)
                rec["max_abs_initial_plus_truth_shift_nm"] = float(dev)
                rec["rms_initial_position_correction_nm"] = float(np.sqrt((pi ** 2).mean()))
                if dev > 1e-3:
                    fail(f"{d.name}: initial positions are not the true positions (max dev {dev} nm)")
print(json.dumps(res))
