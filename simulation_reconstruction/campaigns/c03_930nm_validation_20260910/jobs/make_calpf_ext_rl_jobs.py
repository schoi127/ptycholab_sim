#!/usr/bin/env python
"""C03-082: cal_paperfov Delta-theta EXTENSION rungs with the FROZEN c03-v1 estimator.

VERBATIM COPY of make_cal_paperfov_rl_jobs.py (frozen generator, C03-069) with exactly two
additions: a --rungs filter (so the 10 already-reconstructed rungs are never re-emitted) and a
per-rung priority map.  Baseline config, BOOKKEEPING set, sibling-diff assert, job naming,
REVISION and the runner routing are unchanged.

Original header follows.

C03-055: cal_paperfov reconstructions with the candidate estimator.

Baseline is the `T1_posfactor/posrefine` arm's own config -- RL (`blur_aware_rl`) plus
first-order LS position refinement, parameters untouched -- so every rung is scored with
the estimator under freeze test.  Each config differs from that baseline ONLY in
data_root / out_root plus bookkeeping (datasets, checkpoint grid, B's frame pin).

  A arm : h5_full + h5_half_A + h5_half_B  -> 30_recon/cal_paperfov/<variant>/<rung>/{full,even,odd}
  B arm : h5_full of <rung>_pseedB          -> .../<rung>_pseedB/full, frames pinned to A

PREPARE ONLY.  Enqueueing is gated on approval after the freeze test.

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
FROOT = C3 / "20_forward/cal_paperfov"
OUTROOT = C3 / "30_recon/cal_paperfov"
PY = os.environ.get("PTYCHOLAB_SIM_PYTHON") or sys.executable
RUN_GPU = str(SIM_ROOT / "core/gpu/run_gpu.py")
REVISION = "calpf-posrefine-rev1"
CKPT_EVERY = 25
DATASETS_A = ["h5_full", "h5_half_A", "h5_half_B"]
STATE_MB = 28.8            # measured: L4-scale (1632^2) state.npz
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


ap = argparse.ArgumentParser()
ap.add_argument("--emit", choices=["a", "b", "both"], default="both")
ap.add_argument("--enqueue", action="store_true")
ap.add_argument("--rungs", nargs="*", default=None, help="only these rung labels, e.g. d120 d150 d182 d220")
args = ap.parse_args()
PRIO = {"d182": -4, "d150": -3, "d120": -2, "d220": -1}   # C03-082: derived value first
PRIO.update({"d105": -3, "d135": -3, "d165": -3, "d200": -3})   # C03-086 grid
def _prio(rung):
    if rung.endswith("i"):
        return -6      # C03-086 interpolation rung first
    if rung.endswith("lo"):
        return 3       # PB-LO diagnostic last
    return PRIO.get(rung, 0)

base = expand_config_vars(yaml.safe_load(BASE.read_text()))
fwd_state = json.loads((C3 / "jobs/state.json").read_text())
fwd_ids = {}
for l in (C3 / "jobs/queue.jsonl").read_text().splitlines():
    if l.strip():
        d = json.loads(l)
        if d.get("stage") == "forward" and d.get("name", "").startswith("calpf-"):
            fwd_ids[d["name"][len("calpf-"):]] = d["job_id"]

rungs = []
for variant in ("halo", "nohalo"):
    for d in sorted((FROOT / variant).glob("d*")) if (FROOT / variant).is_dir() else []:
        if d.name.endswith("_pseedB"):
            continue
        n = len(list((d / "h5_full").glob("*.h5"))) if (d / "h5_full").is_dir() else 0
        rungs.append((f"{variant}/{d.name}", d, n))
if args.rungs is not None:
    rungs = [r for r in rungs if r[0] in set(args.rungs) or r[0].split("/")[1] in set(args.rungs)]  # "d182" or "halo/d182"
print(f"discovered {len(rungs)} rungs under {FROOT}" + (f" (filtered to {args.rungs})" if args.rungs is not None else ""))

jobs, asserts_ok = [], 0
for rel, cdir, nfr in rungs:
    variant, rung = rel.split("/")
    todo = []
    if args.emit in ("a", "both"):
        todo.append(("a", cdir, DATASETS_A, OUTROOT / rel, None))
    if args.emit in ("b", "both"):
        bdir = cdir.parent / f"{rung}_pseedB"
        a_h5 = OUTROOT / rel / alias({}, "h5_full") / "reconstruction.h5"
        excl = None
        if a_h5.exists():
            with h5py.File(a_h5, "r") as h:
                used = set(int(v) for v in np.asarray(h["frame_indices"][()]))
            allf = sorted(int(q.stem.split("_")[-1]) for q in (bdir / "h5_full").glob("*.h5"))
            excl = sorted(set(allf) - used)
        todo.append(("b", bdir, ["h5_full"], OUTROOT / f"{rel}_pseedB", excl))

    for kind, src, datasets, out, excl in todo:
        if not (src / "simulation_summary.json").exists():
            print(f"    SKIP {kind} {rel}: {src.name} not landed"); continue
        over = {
            "input": {"data_root": str(src), "datasets": datasets,
                      "probe_h5": base["input"]["probe_h5"],
                      "open_beam_h5": "open_beam_detector.h5"},
            "gpu": {"checkpoint_every": CKPT_EVERY},
            "output": {"out_root": str(out)},
        }
        if excl is not None:
            over["filtering"] = {"manual_exclude_file_idx": excl}
        cfg = deep_merge(base, over)
        extra = diff_keys(base, cfg) - BOOKKEEPING
        if extra:
            sys.exit(f"SIBLING DIFF FAILED {rel} {kind}: non-bookkeeping keys {sorted(extra)}")
        asserts_ok += 1
        name = f"calpf_{variant}_{rung}" + ("_pseedB" if kind == "b" else "")
        p = C3 / f"configs/recon/T5_{name}.yaml"
        if args.enqueue:
            p.write_text(f"# {name} ({REVISION}); jobs/make_cal_paperfov_rl_jobs.py\n"
                         f"# baseline = {BASE.name} (RL + position refinement, params untouched)\n"
                         + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        h = hashlib.sha1(f"{REVISION}|recon_gpu|{name}|{CKPT_EVERY}|{body}".encode()).hexdigest()[:10]
        dep = fwd_ids.get(f"{variant}_{rung}" + ("_pseedB" if kind == "b" else ""))
        jobs.append({
            "name": name, "stage": "recon_gpu",
            "note": (f"C03-082 ext ladder / C03-055 generator: frozen c03-v1 estimator (RL + position refinement) on "
                     f"cal_paperfov/{rel}{'_pseedB' if kind=='b' else ''}. "
                     + (f"A arm: {'+'.join(DATASETS_A)}." if kind == "a"
                        else f"B arm: full only, frames pinned to A"
                             f"{f' ({len(excl)} excluded)' if excl else ' (A not yet run -- pin at emit time)'}.")
                     + f" checkpoint_every={CKPT_EVERY} (ladder convention)."),
            "cmd": [PY, RUN_GPU, str(p), "--datasets", *datasets, "--device", "0",
                    "--quiet-progress", "--nvsmi-log", str(out / "nvsmi.json")],
            "cwd": str(SIM_ROOT),
            "env": {"CUDA_VISIBLE_DEVICES": "0"}, "threads": 8, "gpu": True, "priority": _prio(rung),
            "config": str(p), "inputs": [str(p), str(src / "simulation_summary.json")],
            "outputs": recon_outputs(out, cfg, datasets),
            "job_id": f"recon_gpu-{name}-{h}", "revision": REVISION,
            "depends_on": [dep] if dep else [],
        })

nds = sum(len(j["outputs"]) for j in jobs)
print(f"\nbuilt {len(jobs)} jobs covering {nds} dataset-reconstructions; "
      f"sibling diff assert PASSED {asserts_ok}/{asserts_ok}")
for j in jobs:
    print(f"   P{j['priority']} {j['name']:26s} ds={len(j['outputs'])} dep={'yes' if j['depends_on'] else 'NONE'}")

ck = 500 // CKPT_EVERY + 1
print(f"\nDISK (measured state.npz = {STATE_MB} MB at this canvas size)")
print(f"  per dataset during a run : {ck} ckpts x {STATE_MB} MB = {ck*STATE_MB/1024:.2f} GB")
print(f"  peak in flight (2 slots, A jobs hold 3 datasets before prune)"
      f" : {2*3*ck*STATE_MB/1024:.2f} GB")
print(f"  retained, keep=standard  ({{0,25,selection,argmin,last}} = 5/ds) : {5*STATE_MB*nds/1024:.2f} GB")
print(f"  retained, keep=minimal   ({{selection,last}}          = 2/ds) : {2*STATE_MB*nds/1024:.2f} GB")
if not args.enqueue:
    print("\n(dry run -- no configs written, nothing queued; enqueue is gated on approval)")
    sys.exit(0)
from _enqueue import enqueue_via_runner
enqueue_via_runner(jobs)
