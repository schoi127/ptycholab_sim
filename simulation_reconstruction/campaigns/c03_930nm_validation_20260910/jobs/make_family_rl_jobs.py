#!/usr/bin/env python
"""make_family_rl_jobs.py — C03-082 §4: frozen c03-v1 reconstructions for a FAMILY of forward
cases (confirmation seeds, drift-sensitivity seeds, photon-sweep levels).

Same logic as the frozen generator make_cal_paperfov_rl_jobs.py (C03-055 / C03-069):
baseline config T1_L4rl_posrefine.yaml untouched, only BOOKKEEPING keys may differ (sibling-diff
assert), A arm = h5_full + h5_half_A + h5_half_B, B arm = h5_full of <case>_pseedB with the
frame pin taken from A's reconstruction.h5 when it already exists, checkpoint grid 25, output
aliases from the engine table, enqueue through campaign_runner (idempotent).

Differences from the frozen generator are LAYOUT ONLY:
  FROOT   = 20_forward/<family>/<case>[_pseedB]      (cases: seed1..5, x02..x32, ...)
  OUTROOT = 30_recon/<family>/<case>[_pseedB]/{full,even,odd}
  names   = <family>_<case>[_pseedB]; forward dependency = queue job named <family>-<case>[_pseedB]
  --cases filter so a case is emitted exactly once (A and B together, before A runs).

Paths are taken under $PTYCHOLAB_SIM_ROOT (default: the simulation project root located relative to
this file); ${PTYCHOLAB_SIM_ROOT}-style variables in the baseline config are expanded; the job commands
use $PTYCHOLAB_SIM_PYTHON (default: the interpreter running this script).
"""
import argparse, copy, hashlib, json, os, sys
from pathlib import Path
import yaml, h5py, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _recon_paths import recon_outputs, alias

os.environ.setdefault("PTYCHOLAB_SIM_ROOT", str(Path(__file__).resolve().parents[3]))
os.environ.setdefault("PTYCHOLAB_SIM_DATA_ROOT", os.environ["PTYCHOLAB_SIM_ROOT"])
SIM_ROOT = Path(os.environ["PTYCHOLAB_SIM_ROOT"])
C3 = SIM_ROOT / "campaigns/c03_930nm_validation_20260910"
BASE = C3 / "configs/recon/T1_L4rl_posrefine.yaml"
PY = os.environ.get("PTYCHOLAB_SIM_PYTHON") or sys.executable
RUN_GPU = str(SIM_ROOT / "core/gpu/run_gpu.py")
REVISION = "family-posrefine-rev1"
CKPT_EVERY = 25
DATASETS_A = ["h5_full", "h5_half_A", "h5_half_B"]
BOOKKEEPING = {"input.data_root", "input.datasets", "input.probe_h5", "input.open_beam_h5",
               "input.recommended_bad_positions_txt", "input.stability_timeline_tsv",
               "input.position_instability_summary_tsv",
               "filtering.manual_exclude_file_idx",
               "filtering.auto_exclude_recommended_bad_positions",
               "gpu.checkpoint_every", "output.out_root"}


def expand_config_vars(obj):
    """os.path.expandvars on every string of a loaded configuration (${PTYCHOLAB_SIM_ROOT}/...)."""
    if isinstance(obj, dict):
        return {k: expand_config_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_config_vars(v) for v in obj]
    return os.path.expandvars(obj) if isinstance(obj, str) else obj


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) \
            else copy.deepcopy(v)
    return out


def flat(d, p=""):
    r = {}
    for k, v in (d or {}).items():
        key = f"{p}{k}"
        r.update(flat(v, key + ".")) if isinstance(v, dict) else r.update({key: v})
    return r


def diff_keys(a, b):
    fa, fb = flat(a), flat(b)
    return {k for k in set(fa) | set(fb) if fa.get(k, "<absent>") != fb.get(k, "<absent>")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", required=True, help="e.g. confirm_halo_d182, drift_sens_halo_d182, sweep_halo_d182")
    ap.add_argument("--cases", nargs="*", default=None, help="case dir names to emit (e.g. seed1 seed2); default all landed")
    ap.add_argument("--emit", choices=["a", "b", "both"], default="both")
    ap.add_argument("--priority", type=int, default=0)
    ap.add_argument("--config-prefix", default="T8")
    ap.add_argument("--enqueue", action="store_true")
    args = ap.parse_args(argv)
    fam = args.family
    FROOT, OUTROOT = C3 / "20_forward" / fam, C3 / "30_recon" / fam
    base = expand_config_vars(yaml.safe_load(BASE.read_text()))
    fwd_ids = {}
    for l in (C3 / "jobs/queue.jsonl").read_text().splitlines():
        if l.strip():
            d = json.loads(l)
            if d.get("stage") == "forward" and d.get("name", "").startswith(fam + "-"):
                fwd_ids[d["name"][len(fam) + 1:]] = d["job_id"]
    cases = []
    for d in sorted(FROOT.glob("*")) if FROOT.is_dir() else []:
        if not d.is_dir() or d.name.endswith("_pseedB"):
            continue
        if args.cases is not None and d.name not in set(args.cases):
            continue
        n = len(list((d / "h5_full").glob("*.h5"))) if (d / "h5_full").is_dir() else 0
        cases.append((d.name, d, n))
    print(f"family {fam}: discovered {len(cases)} cases under {FROOT}" + (f" (filtered to {args.cases})" if args.cases is not None else ""))
    jobs, asserts_ok = [], 0
    for case, cdir, nfr in cases:
        todo = []
        if args.emit in ("a", "both"):
            todo.append(("a", cdir, DATASETS_A, OUTROOT / case, None))
        if args.emit in ("b", "both"):
            bdir = cdir.parent / f"{case}_pseedB"
            a_h5 = OUTROOT / case / alias({}, "h5_full") / "reconstruction.h5"
            excl = None
            if a_h5.exists():
                with h5py.File(a_h5, "r") as h:
                    used = set(int(v) for v in np.asarray(h["frame_indices"][()]))
                allf = sorted(int(q.stem.split("_")[-1]) for q in (bdir / "h5_full").glob("*.h5"))
                excl = sorted(set(allf) - used)
            todo.append(("b", bdir, ["h5_full"], OUTROOT / f"{case}_pseedB", excl))
        for kind, src, datasets, out, excl in todo:
            if not (src / "simulation_summary.json").exists():
                print(f"    SKIP {kind} {fam}/{case}: {src.name} not landed"); continue
            over = {"input": {"data_root": str(src), "datasets": datasets,
                              "probe_h5": base["input"]["probe_h5"], "open_beam_h5": "open_beam_detector.h5"},
                    "gpu": {"checkpoint_every": CKPT_EVERY}, "output": {"out_root": str(out)}}
            if excl is not None:
                over["filtering"] = {"manual_exclude_file_idx": excl}
            cfg = deep_merge(base, over)
            extra = diff_keys(base, cfg) - BOOKKEEPING
            if extra:
                sys.exit(f"SIBLING DIFF FAILED {fam}/{case} {kind}: non-bookkeeping keys {sorted(extra)}")
            asserts_ok += 1
            name = f"{fam}_{case}" + ("_pseedB" if kind == "b" else "")
            p = C3 / f"configs/recon/{args.config_prefix}_{name}.yaml"
            body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
            if args.enqueue:
                p.write_text(f"# {name} ({REVISION}); jobs/make_family_rl_jobs.py --family {fam}\n"
                             f"# baseline = {BASE.name} (frozen c03-v1: RL + position refinement, params untouched)\n" + body)
            h = hashlib.sha1(f"{REVISION}|recon_gpu|{name}|{CKPT_EVERY}|{body}".encode()).hexdigest()[:10]
            dep = fwd_ids.get(case + ("_pseedB" if kind == "b" else ""))
            jobs.append({
                "name": name, "stage": "recon_gpu",
                "note": (f"C03-082 §4 family {fam}: frozen c03-v1 estimator on {fam}/{case}{'_pseedB' if kind=='b' else ''}. "
                         + (f"A arm: {'+'.join(DATASETS_A)}." if kind == "a"
                            else f"B arm: full only, frames pinned to A{f' ({len(excl)} excluded)' if excl else ' (A not yet run -- auto exclusion, same as calpf)'}.")
                         + f" checkpoint_every={CKPT_EVERY}."),
                "cmd": [PY, RUN_GPU, str(p), "--datasets", *datasets, "--device", "0",
                        "--quiet-progress", "--nvsmi-log", str(out / "nvsmi.json")],
                "cwd": str(SIM_ROOT),
                "env": {"CUDA_VISIBLE_DEVICES": "0"}, "threads": 8, "gpu": True, "priority": args.priority,
                "config": str(p), "inputs": [str(p), str(src / "simulation_summary.json")],
                "outputs": recon_outputs(out, cfg, datasets),
                "job_id": f"recon_gpu-{name}-{h}", "revision": REVISION,
                "depends_on": [dep] if dep else [],
            })
    nds = sum(len(j["outputs"]) for j in jobs)
    print(f"built {len(jobs)} jobs covering {nds} dataset-reconstructions; sibling diff assert PASSED {asserts_ok}/{asserts_ok}")
    for j in jobs:
        print(f"   P{j['priority']} {j['name']:34s} ds={len(j['outputs'])} dep={'yes' if j['depends_on'] else 'NONE'}")
    if not args.enqueue:
        print("(dry run -- no configs written, nothing queued)")
        return 0
    from _enqueue import enqueue_via_runner
    enqueue_via_runner(jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
