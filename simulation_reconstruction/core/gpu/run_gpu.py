#!/usr/bin/env python
"""CLI for the GPU rPIE port.

Usage
-----
  python core/gpu/run_gpu.py <config.yaml> [--datasets h5_full ...] [--device 0]
                             [--no-resume] [--nvsmi-log <path>] [--quiet-progress]

Semantics are identical to the frozen CPU engine's CLI; the only difference is
that reconstruct_dataset runs on the GPU.  Nothing is written outside
``output.out_root``.

NOTE ON DEVICE INDICES
----------------------
CUDA's default ordering is FASTEST_FIRST, so CUDA device 0 is the A100 80GB
while ``nvidia-smi`` lists it as index 1 (nvidia-smi uses PCI_BUS_ID order).
Do NOT set CUDA_DEVICE_ORDER=PCI_BUS_ID: that would make device 0 the GTX 1650.
The safest form is CUDA_VISIBLE_DEVICES=<A100 UUID>.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rpie_gpu  # noqa: E402


class NvSmiSampler(threading.Thread):
    """Samples nvidia-smi so the run log carries real utilisation/memory."""

    def __init__(self, out_path: Path, period_s: float = 5.0, pid: int | None = None):
        super().__init__(daemon=True)
        self.out_path = Path(out_path)
        self.period = float(period_s)
        self.pid = pid or os.getpid()
        # NB: NOT `self._stop` -- that shadows threading.Thread._stop(),
        # which Thread.join() calls internally ("Event object is not callable").
        self._stop_evt = threading.Event()
        self.samples: list[dict] = []

    def run(self):
        q = ("--query-gpu=index,name,utilization.gpu,utilization.memory,"
             "memory.used,memory.total,temperature.gpu,power.draw")
        while not self._stop_evt.is_set():
            rec = {"t": time.time()}
            try:
                out = subprocess.run(["nvidia-smi", q, "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout.strip()
                rec["gpus"] = [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]
            except Exception as exc:
                rec["error"] = str(exc)
            try:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout.strip()
                procs = [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]
                rec["procs"] = procs
                rec["this_pid_mib"] = next((int(p[1]) for p in procs if int(p[0]) == self.pid), 0)
            except Exception:
                pass
            self.samples.append(rec)
            self._stop_evt.wait(self.period)

    def stop_and_save(self):
        self._stop_evt.set()
        self.join(timeout=15)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        util, mem = [], []
        for s in self.samples:
            for g in s.get("gpus", []):
                if len(g) >= 6:
                    try:
                        util.append(float(g[2])); mem.append(float(g[4]))
                    except ValueError:
                        pass
        summary = {"pid": self.pid, "n_samples": len(self.samples), "period_s": self.period}
        if util:
            import statistics
            summary.update({"gpu_util_pct_median": statistics.median(util),
                            "gpu_util_pct_max": max(util),
                            "gpu_mem_used_mib_median": statistics.median(mem),
                            "gpu_mem_used_mib_max": max(mem)})
        self.out_path.write_text(json.dumps({"summary": summary, "samples": self.samples},
                                            indent=1), encoding="utf-8")
        return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="GPU rPIE reconstruction (CuPy port of the frozen v6_4 engine)")
    ap.add_argument("config", type=Path)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--device", type=int, default=int(os.environ.get("RPIE_GPU_DEVICE", "0")))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--checkpoint-every", type=int, default=None)
    ap.add_argument("--png-every", type=int, default=None)
    ap.add_argument("--png-workers", type=int, default=None)
    ap.add_argument("--quiet-progress", action="store_true")
    ap.add_argument("--nvsmi-log", type=Path, default=None)
    ap.add_argument("--nvsmi-period", type=float, default=5.0)
    args = ap.parse_args()

    E = rpie_gpu.E
    cfg_path = args.config.resolve()

    # inject the gpu:: block by wrapping load_yaml for this config only
    _orig_load_yaml = E.load_yaml
    overrides = {"device": args.device, "resume": not args.no_resume,
                 "quiet_progress": bool(args.quiet_progress)}
    if args.checkpoint_every is not None:
        overrides["checkpoint_every"] = args.checkpoint_every
    if args.png_every is not None:
        overrides["png_every"] = args.png_every
    if args.png_workers is not None:
        overrides["png_workers"] = args.png_workers

    def _patched_load_yaml(path):
        d = _orig_load_yaml(path)
        if Path(path).resolve() == cfg_path:
            g = dict(d.get("gpu", {}) or {})
            g.update({k: v for k, v in overrides.items() if v is not None})
            d["gpu"] = g
        return d

    E.load_yaml = _patched_load_yaml
    rpie_gpu.install(device=args.device)

    sampler = None
    if args.nvsmi_log is not None:
        sampler = NvSmiSampler(args.nvsmi_log, args.nvsmi_period)
        sampler.start()

    t0 = time.time()
    rc = 0
    try:
        paths = E.run(cfg_path, datasets_override=args.datasets)
        print(f"[GPU-rPIE] finished {len(paths)} dataset(s) in {time.time()-t0:.1f}s")
        for p in paths:
            print(f"   -> {p}")
        # The frozen run() triggers the half-dataset FRC by looking for output
        # directories literally named h5_half_A / h5_half_B.  We rename outputs to
        # even/odd (campaign contract), so run() cannot find them -- do it here,
        # for every half pair present, with the alignment audit installed.
        import shutil
        by = {p.parent.name: p for p in paths}
        cfg_all = E.deep_update(E.DEFAULT_CONFIG, E.load_yaml(cfg_path))
        if bool(cfg_all["analysis"].get("compute_half_frc", True)):
            for a_name, b_name, out_name in (("even", "odd", "frc_half_AB"),
                                             ("even_epoch", "odd_epoch", "frc_half_AB_epoch")):
                if a_name not in by or b_name not in by:
                    continue
                out_root = by[a_name].parent.parent
                dest = out_root / out_name
                if (dest / "frc_summary.json").exists():
                    continue
                audit = rpie_gpu.install_alignment_audit()
                tmp = out_root / "_frc_tmp"
                try:
                    E.compute_half_dataset_frc(cfg_all, by[a_name], by[b_name], tmp)
                    src = tmp / "frc_half_AB"
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.move(str(src), str(dest))
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
                    E.align_complex_objects = rpie_gpu.E.align_complex_objects
                (dest / "alignment_diagnostics.json").write_text(
                    json.dumps({"pair": [a_name, b_name], "records": audit}, indent=2),
                    encoding="utf-8")
                bad = [r for r in audit if r.get("verdict", "").startswith("ILL")]
                flag = "  *** ALIGNMENT ILL-CONDITIONED ***" if bad else ""
                print(f"[FRC] {a_name}/{b_name} -> {dest}{flag}")
                for r in audit:
                    if "applied_shift_magnitude_px" in r:
                        print(f"       aligned by {r['applied_shift_magnitude_px']:.2f} px, "
                              f"amp-vs-phase {r['amp_vs_phase_disagreement_px']:.2f} px, "
                              f"corr peak {r['corr_peak']:.3f}, "
                              f"peak/rival {r['peak_over_best_rival_beyond_3px']:.2f} "
                              f"-> {r['verdict'].split(':')[0]}")
    except SystemExit as e:
        rc = int(e.code or 0)
        print(f"[GPU-rPIE] interrupted after {time.time()-t0:.1f}s (rc={rc})")
    finally:
        if sampler is not None:
            s = sampler.stop_and_save()
            print(f"[GPU-rPIE] nvidia-smi summary: {json.dumps(s)}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
