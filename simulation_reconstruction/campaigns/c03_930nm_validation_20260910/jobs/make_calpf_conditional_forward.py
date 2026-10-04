#!/usr/bin/env python
"""make_calpf_conditional_forward.py — C03-086: pre-registered CONDITIONAL rungs when the 18-rung
Δθ ladder (C03-082) yields no §5b candidate. All cases live in the cal_paperfov tree so the existing
watcher / audit / generator machinery applies unchanged; PB-LO cases are DIAGNOSTIC (diagnostic_only=true
in index_cond.json, excluded from §5b selection — Δθ is the only calibrated term).

kinds
  grid    : Δθ 105 / 135 / 165 / 200 urad x halo/nohalo (characterisation, §5b applies to the union)
            template <arm>__d090.yaml; seeds = calpf rule continued, rung_index 9..12
  interp  : ONE log-interpolated rung (§5b "one additional rung") at --dtheta for --arm (both arms if --both)
            label d<round>i ; seeds = 230280991 + 10*round(Δθ) + (0 halo | 1 nohalo)
  pblo    : photon-budget cross-check at an existing rung: detector_qe 0.746298 (PB-MID) -> 0.23887 (PB-LO,
            c02 PHOTON_BUDGET_v2 / dtheta_v2_lo value); label <rung>lo ; seeds = 230270991 + 10*N + (0|1)
Every config differs from its template ONLY in the registered keys (asserted); B arm = A + 5e8; every minted
seed is collision-checked against all c02/c03 configs. Dry run by default; --enqueue writes + queues.
Paths are taken under $PTYCHOLAB_SIM_ROOT (default: the simulation project root located relative to this file);
${PTYCHOLAB_SIM_ROOT}-style variables in the templates and in index_cond.json are expanded; the job commands use
$PTYCHOLAB_SIM_PYTHON (default: the interpreter running this script).
"""
import argparse, copy, hashlib, json, os, sys
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _enqueue import enqueue_via_runner

os.environ.setdefault("PTYCHOLAB_SIM_ROOT", str(Path(__file__).resolve().parents[3]))
os.environ.setdefault("PTYCHOLAB_SIM_DATA_ROOT", os.environ["PTYCHOLAB_SIM_ROOT"])
ROOT = Path(os.environ["PTYCHOLAB_SIM_ROOT"])
C2 = ROOT / "campaigns/c02_batey930_20260907"
C3 = ROOT / "campaigns/c03_930nm_validation_20260910"
CFG = C3 / "configs/forward/cal_paperfov"
FROOT = C3 / "20_forward/cal_paperfov"
ENGINE = ROOT / "core/batey_lmj_ptycho_forward_benchmark_v6_sweep.py"
PY = os.environ.get("PTYCHOLAB_SIM_PYTHON") or sys.executable
DECISION = "C03-086"
REVISION = "calpf-cond-rev1"
PSEEDB = 500_000_000
GRID = [("d105", 105.0, 9), ("d135", 135.0, 10), ("d165", 165.0, 11), ("d200", 200.0, 12)]
PBLO_QE = 0.23887
ALLOWED_DT = {"partial_coherence.angular_fwhm_urad", "photon_statistics.counts_rng_seed", "output.out_root", "notes"}
ALLOWED_QE = {"photon_statistics.detector_qe", "photon_statistics.counts_rng_seed", "output.out_root", "notes"}


def expand_config_vars(obj):
    """os.path.expandvars on every string of a loaded configuration (${PTYCHOLAB_SIM_ROOT}/...)."""
    if isinstance(obj, dict):
        return {k: expand_config_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_config_vars(v) for v in obj]
    return os.path.expandvars(obj) if isinstance(obj, str) else obj


def flat(d, p=""):
    r = {}
    for k, v in (d or {}).items():
        key = f"{p}{k}"
        if isinstance(v, dict):
            r.update(flat(v, key + "."))
        else:
            r[key] = v
    return r


def diff_keys(a, b):
    fa, fb = flat(a), flat(b)
    return {k for k in set(fa) | set(fb) if fa.get(k, "<absent>") != fb.get(k, "<absent>")}


def existing_seeds(skip_names):
    seen = {}
    for camp in (C2, C3):
        for f in (camp / "configs").rglob("*.yaml"):
            if f.name in skip_names:
                continue
            try:
                c = yaml.safe_load(f.read_text()) or {}
            except Exception:
                continue
            ps = c.get("photon_statistics") or {}
            for key in ("rng_seed", "counts_rng_seed", "object_rng_seed"):
                v = ps.get(key)
                if isinstance(v, int):
                    seen.setdefault(v, []).append(f"{f.relative_to(ROOT)}:{key}")
    return seen


def build(arm, label, template, seedA, mutate, allowed, tag, diagnostic):
    base = expand_config_vars(yaml.safe_load(template.read_text()))
    out = []
    for suf, off in (("", 0), ("_pseedB", PSEEDB)):
        c = copy.deepcopy(base)
        mutate(c)
        seed = seedA + off
        c["photon_statistics"]["counts_rng_seed"] = int(seed)
        o = FROOT / arm / f"{label}{suf}"
        c["output"]["out_root"] = str(o)
        notes = [n for n in (c.get("notes") or []) if not str(n).startswith("arm ")]
        notes.insert(1, f"arm {arm}, rung {label} (angular_fwhm_urad {c['partial_coherence']['angular_fwhm_urad']}), counts_rng_seed {seed}.")
        notes.append(f"{DECISION} conditional rung ({tag}); template {template.name}; only {sorted(allowed)} differ (asserted).")
        if diagnostic:
            notes.append("DIAGNOSTIC ONLY (photon-budget cross-check): excluded from §5b candidate selection.")
        c["notes"] = notes
        extra = diff_keys(base, c) - allowed
        if extra:
            sys.exit(f"SIBLING DIFF FAILED {arm}/{label}{suf}: {sorted(extra)}")
        out.append({"arm": arm, "rung": label, "fwhm_urad": float(c["partial_coherence"]["angular_fwhm_urad"]), "seed": int(seed),
                    "detector_qe": float(c["photon_statistics"]["detector_qe"]), "suffix": suf, "cfg": c,
                    "path": CFG / f"{arm}__{label}{suf}.yaml", "out": o, "diagnostic_only": diagnostic, "kind": tag})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", required=True, choices=["grid", "interp", "pblo"])
    ap.add_argument("--arm", choices=["halo", "nohalo"])
    ap.add_argument("--both", action="store_true", help="interp/pblo: emit both arms")
    ap.add_argument("--dtheta", type=float, help="interp: Δθ FWHM urad")
    ap.add_argument("--rung", help="pblo: existing rung label, e.g. d182")
    ap.add_argument("--enqueue", action="store_true")
    a = ap.parse_args(argv)
    arms = ["halo", "nohalo"] if (a.kind == "grid" or a.both) else [a.arm]
    if a.kind != "grid" and not arms[0]:
        ap.error("--arm (or --both) required")
    plan = []
    for arm in arms:
        if a.kind == "grid":
            for label, fwhm, idx in GRID:
                seedA = 230260991 + 10 * idx + (0 if arm == "halo" else 1)
                def mut(c, fwhm=fwhm):
                    c["partial_coherence"]["angular_fwhm_urad"] = float(fwhm)
                plan += build(arm, label, CFG / f"{arm}__d090.yaml", seedA, mut, ALLOWED_DT, f"grid Δθ {fwhm}", False)
        elif a.kind == "interp":
            if a.dtheta is None:
                ap.error("--dtheta required")
            r = int(round(a.dtheta)); label = f"d{r:03d}i"
            seedA = 230280991 + 10 * r + (0 if arm == "halo" else 1)
            def mut(c, v=a.dtheta):
                c["partial_coherence"]["angular_fwhm_urad"] = float(v)
            plan += build(arm, label, CFG / f"{arm}__d090.yaml", seedA, mut, ALLOWED_DT, f"§5b interpolation Δθ {a.dtheta:.3f}", False)
        else:
            if not a.rung:
                ap.error("--rung required")
            tpl = CFG / f"{arm}__{a.rung}.yaml"
            if not tpl.exists():
                print(f"REFUSING: no template {tpl}"); return 2
            n = int("".join(ch for ch in a.rung if ch.isdigit()))
            seedA = 230270991 + 10 * n + (0 if arm == "halo" else 1)
            def mut(c):
                c["photon_statistics"]["detector_qe"] = PBLO_QE
            plan += build(arm, f"{a.rung}lo", tpl, seedA, mut, ALLOWED_QE, f"PB-LO cross-check at {a.rung} (η_det {PBLO_QE})", True)
    own = {p["path"].name for p in plan}
    used = existing_seeds(own)
    clashes = [(p["arm"], p["rung"], p["suffix"], p["seed"], used[p["seed"]][:2]) for p in plan if p["seed"] in used]
    landed = [p for p in plan if (p["out"] / "simulation_summary.json").exists()]
    print(f"{a.kind}: {len(plan)} cases; seeds scanned {len(used)}; collisions {len(clashes)}; already landed {len(landed)}")
    for p in plan:
        print(f"  {p['arm']:6s} {p['rung']:8s}{p['suffix']:8s} fwhm={p['fwhm_urad']:<9.3f} qe={p['detector_qe']} seed={p['seed']} diag={p['diagnostic_only']}")
    if clashes:
        print("REFUSING (seed collision):", clashes); return 3
    if not a.enqueue:
        print("dry run: nothing written, nothing queued."); return 0
    idx_path = CFG / "index_cond.json"
    index = expand_config_vars(json.loads(idx_path.read_text())) if idx_path.exists() else {"artefact": "CAL_PAPERFOV_COND_INDEX", "decision": DECISION,
        "seed_rules": {"grid": "230260991 + 10*rung_index(9..12) + (0|1)", "interp": "230280991 + 10*round(Δθ) + (0|1)",
                       "pblo": "230270991 + 10*N(rung) + (0|1)", "B": "A + 5e8"},
        "pblo_detector_qe": PBLO_QE, "cases": []}
    known = {(c["arm"], c["rung"], c["out_root"]) for c in index["cases"]}
    specs = []
    for p in plan:
        body = (f"# {p['arm']} {p['rung']}{p['suffix']} ({DECISION} conditional, {p['kind']}); jobs/make_calpf_conditional_forward.py\n"
                + yaml.safe_dump(p["cfg"], sort_keys=False, allow_unicode=True))
        if p["path"].exists() and os.path.expandvars(p["path"].read_text()) != body and (p["out"] / "simulation_summary.json").exists():
            print(f"REFUSING to overwrite a landed case's config: {p['path']}"); return 4
        p["path"].write_text(body)
        md5 = hashlib.md5(p["path"].read_bytes()).hexdigest()
        if (p["arm"], p["rung"], str(p["out"])) not in known:
            index["cases"].append({"arm": p["arm"], "rung": p["rung"], "fwhm_urad": p["fwhm_urad"], "detector_qe": p["detector_qe"],
                                   "seed": p["seed"], "kind": p["kind"], "diagnostic_only": p["diagnostic_only"],
                                   "config": str(p["path"]), "config_md5": md5, "out_root": str(p["out"])})
        name = f"calpf-{p['arm']}_{p['rung']}{p['suffix']}"
        h = hashlib.sha1(f"{REVISION}|forward|{name}|{md5}".encode()).hexdigest()[:10]
        specs.append({"name": name, "stage": "forward", "note": f"{DECISION} conditional forward {p['kind']} {p['arm']}/{p['rung']}{p['suffix']} seed {p['seed']}",
                      "cmd": [PY, str(ENGINE), str(p["path"])], "cwd": str(ROOT), "threads": 8, "gpu": False, "priority": 40,
                      "config": str(p["path"]), "inputs": [str(p["path"])], "outputs": [str(p["out"] / "simulation_summary.json")],
                      "job_id": f"forward-{name}-{h}", "revision": REVISION})
    idx_path.write_text(json.dumps(index, indent=1, ensure_ascii=False))
    print(f"wrote {len(plan)} configs; index_cond.json now {len(index['cases'])} cases")
    enqueue_via_runner(specs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
