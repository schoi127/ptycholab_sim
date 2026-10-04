#!/usr/bin/env python
"""b30_make_manifest.py — cal_center_B30_closure: execution manifest + forward configs.

Arms (every A/B repeat = two INDEPENDENT full-dose Poisson realisations A and B; halves = per-frame binomial thinning of A by the engine;
4 reconstructions per repeat: A full/even/odd + B full):
  b30_star_d120_mid      centred Siemens star (n72), 30x30 scan, 1 um step     3 repeats (seed1 = pilot)
  b30_N1_cells_d120_mid  new non-star object N1 (polygonal cells), same scan      2 repeats
  b30_N2_curves_d120_mid new non-star object N2 (curved branching network)        2 repeats
Every config = the frozen working-anchor forward config (configs/forward/cal_paperfov/nohalo__d120.yaml) with ONLY these keys changed (asserted):
  sample.center_offset_um -> [0, 0]; scan.nx, scan.nz -> 30; photon_statistics.counts_rng_seed; [sample.pattern, sample.image_path,
  sample.image_extent_um for N1/N2]; output.out_root; notes.   Delta-theta 120 urad, eta_det 0.746298 (PB-MID), spectrum, distances, detector,
  probe physics, per-position exposure, step, star, drift statistics are untouched.
rng_seed 20260991 is kept: object roughness uses rng_seed+11 on an unchanged 1684^2 object grid -> the star (incl. roughness) is IDENTICAL to the
20x20 runs (verified by the CPU pre-check); the drift/fluence timeline is a NEW 900-frame realisation of the same statistical model (it is not
claimed to equal the 400-frame timeline) and is SHARED by all B30 runs. Only the photon seed differs between repeats and between A and B:
counts_rng_seed = base(arm) + 1000*k (A), + 5e8 (B); collision-checked against every existing c02/c03 config.
Stages: pilot (star seed1 A/B) | star_rest (star seed2, seed3) | objects (N1, N2 all) | all.   --write / --enqueue as in cc_make_manifest.
Paths are taken under $PTYCHOLAB_SIM_ROOT (default: the simulation project root located relative to this file); new forward outputs are
placed under $PTYCHOLAB_SIM_DATA_ROOT/c03/20_forward (default data root: $PTYCHOLAB_SIM_ROOT); ${PTYCHOLAB_SIM_ROOT}-style variables in the
template are expanded; the job commands use $PTYCHOLAB_SIM_PYTHON (default: the interpreter running this script).
"""
import argparse, copy, hashlib, json, os, sys, datetime
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _enqueue import enqueue_via_runner
os.environ.setdefault("PTYCHOLAB_SIM_ROOT", str(Path(__file__).resolve().parents[4]))
os.environ.setdefault("PTYCHOLAB_SIM_DATA_ROOT", os.environ["PTYCHOLAB_SIM_ROOT"])
ROOT = Path(os.environ["PTYCHOLAB_SIM_ROOT"]); C3 = ROOT / "campaigns/c03_930nm_validation_20260910"; C2 = ROOT / "campaigns/c02_batey930_20260907"
TEMPLATE = C3 / "configs/forward/cal_paperfov/nohalo__d120.yaml"; ENGINE = ROOT / "core/batey_lmj_ptycho_forward_benchmark_v6_sweep.py"
PY = os.environ.get("PTYCHOLAB_SIM_PYTHON") or sys.executable; PSEEDB = 500_000_000; OBJ = C3 / "10_objects/b30"; DISK3 = Path(os.environ["PTYCHOLAB_SIM_DATA_ROOT"]) / "c03/20_forward"
MAN = C3 / "qa/b30/B30_EXPERIMENT_MANIFEST.json"
ARMS = [  # id, n_repeats, object, image_extent_um, seed base, stage of repeat k (1-based), description
    ("b30_star_d120_mid", 3, None, None, 251260991, {1: "pilot", 2: "star_rest", 3: "star_rest"}, "B30 centred star n72, 30x30 @ 1 um, dtheta 120, PB-MID"),
    ("b30_N1_cells_d120_mid", 2, "N1_cells", 48.0, 252260991, {1: "objects", 2: "objects"}, "B30 new object N1 (polygonal cells), 30x30 @ 1 um, dtheta 120, PB-MID"),
    ("b30_N2_curves_d120_mid", 2, "N2_curves", 48.0, 253260991, {1: "objects", 2: "objects"}, "B30 new object N2 (curved branching network), 30x30 @ 1 um, dtheta 120, PB-MID"),
]
ALLOWED = {"sample.center_offset_um", "scan.nx", "scan.nz", "photon_statistics.counts_rng_seed", "sample.pattern", "sample.image_path", "sample.image_extent_um", "output.out_root", "notes"}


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
        r.update(flat(v, f"{p}{k}.")) if isinstance(v, dict) else r.update({f"{p}{k}": v})
    return r


def diff_keys(a, b):
    fa, fb = flat(a), flat(b); return {k for k in set(fa) | set(fb) if fa.get(k, "<absent>") != fb.get(k, "<absent>")}


def existing_seeds():
    seen = {}
    for camp in (C2, C3):
        for f in (camp / "configs").rglob("*.yaml"):
            if f.parent.name.startswith("b30_") or f.parent.name == "impl_validation":
                continue
            try:
                c = yaml.safe_load(f.read_text()) or {}
            except Exception:  # noqa: BLE001
                continue
            v = (c.get("photon_statistics") or {}).get("counts_rng_seed")
            if isinstance(v, int):
                seen.setdefault(v, []).append(str(f.relative_to(ROOT)))
    return seen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true"); ap.add_argument("--rewrite", action="store_true", help="(re)create manifest and configs; never passed by the driver; refused once the prereg is frozen"); ap.add_argument("--enqueue", action="store_true"); ap.add_argument("--stage", choices=["pilot", "star_rest", "objects", "all"], default="pilot")
    a = ap.parse_args(argv); base = expand_config_vars(yaml.safe_load(TEMPLATE.read_text()))
    assert base["sample"]["center_offset_um"] == [18.17, 24.16] and base["partial_coherence"]["angular_fwhm_urad"] == 120.0 and base["photon_statistics"]["detector_qe"] == 0.746298 and base["scan"]["nx"] == 20 and base["scan"]["step_um"] == 1.0
    used = existing_seeds(); runs, clashes, bad = [], [], 0
    for arm, nrep, obj, ext, sb, stages, desc in ARMS:
        for k in range(1, nrep + 1):
            for suf, off in (("", 0), ("_pseedB", PSEEDB)):
                seed = sb + 1000 * k + off; c = copy.deepcopy(base)
                c["sample"]["center_offset_um"] = [0.0, 0.0]; c["scan"]["nx"] = 30; c["scan"]["nz"] = 30; c["photon_statistics"]["counts_rng_seed"] = int(seed)
                if obj:
                    c["sample"]["pattern"] = "image_gold_thickness"; c["sample"]["image_path"] = str(OBJ / f"{obj}.npy"); c["sample"]["image_extent_um"] = float(ext)
                out = C3 / "20_forward" / arm / f"seed{k}{suf}"; c["output"]["out_root"] = str(out)
                notes = [n for n in (c.get("notes") or []) if not str(n).startswith("arm ")]
                notes.insert(1, f"{arm} seed{k}{suf}: {desc}; counts_rng_seed {seed}; rng_seed {c['photon_statistics']['rng_seed']} (star roughness identical to the 20x20 runs; NEW 900-frame drift timeline shared by all B30 runs).")
                notes.append("cal_center_B30_closure (qa/B30_CLOSURE_PREREG.md); template = cal_paperfov/nohalo__d120.yaml (working anchor); only center_offset_um / scan.nx / scan.nz / counts_rng_seed [/ image object keys] / out_root / notes differ (asserted).")
                c["notes"] = notes; extra = diff_keys(base, c) - ALLOWED
                if extra:
                    bad += 1; print("SIBLING DIFF FAILED", arm, k, suf, sorted(extra))
                if seed in used:
                    clashes.append((arm, k, suf, seed, used[seed][:2]))
                runs.append({"arm": arm, "repeat": k, "suffix": suf, "stage": stages[k], "seed": seed, "cfg": c, "path": C3 / "configs/forward" / arm / f"seed{k}{suf}.yaml", "out": out, "desc": desc, "object": obj})
    seeds_all = [r["seed"] for r in runs]
    print(f"{len(runs)} forward cases ({len(runs)//2} A/B repeats); existing seeds scanned {len(used)}; sibling-diff {'PASS' if not bad else 'FAIL'}; collisions {len(clashes)}; internal duplicates {len(seeds_all) - len(set(seeds_all))}")
    if bad or clashes or len(seeds_all) != len(set(seeds_all)):
        print("REFUSING:", clashes[:5]); return 3
    if not (a.write or a.enqueue):
        for r in runs:
            print("  ", r["arm"], r["repeat"], r["suffix"] or "A", r["seed"], r["stage"])
        print("dry run"); return 0
    frozen = MAN.exists() and not a.rewrite
    if frozen:
        # VERIFY-ONLY path (pre-freeze review finding): an existing manifest and its configs are never rewritten. Every identity is re-checked instead.
        man = json.loads(MAN.read_text()); errs = []
        if hashlib.md5(TEMPLATE.read_bytes()).hexdigest() != man["template_md5"]:
            errs.append("template md5 differs from the manifest")
        if hashlib.md5(ENGINE.read_bytes()).hexdigest() != man["engine_md5"]:
            errs.append("forward engine md5 differs from the manifest")
        for k_, v_ in (man.get("object_sha256") or {}).items():
            if hashlib.sha256((C3 / "10_objects/b30" / f"{k_}.npy").read_bytes()).hexdigest() != v_:
                errs.append(f"object {k_} sha256 differs from the manifest")
    else:
        man = {"series": "cal_center_B30_closure", "created": datetime.datetime.now(datetime.timezone.utc).isoformat(), "template": str(TEMPLATE), "template_md5": hashlib.md5(TEMPLATE.read_bytes()).hexdigest(),
               "engine_md5": hashlib.md5(ENGINE.read_bytes()).hexdigest(), "allowed_diff_keys": sorted(ALLOWED), "seed_rule": "counts = base(arm) + 1000*k; B = A + 5e8; rng_seed 20260991 shared (identical star roughness; one new 900-frame drift timeline shared by all B30 runs)", "runs": {}}
    specs = []
    for r in runs:
        rid = f"{r['arm']}/seed{r['repeat']}{r['suffix']}"; txt = f"# {r['arm']}/seed{r['repeat']}{r['suffix']} - cal_center_B30_closure; jobs/b30/b30_make_manifest.py\n" + yaml.safe_dump(r["cfg"], sort_keys=False, allow_unicode=True)
        if frozen:
            md5 = man["runs"][rid]["forward_config_md5"]
            if hashlib.md5(txt.encode()).hexdigest() != md5 or not r["path"].exists() or hashlib.md5(r["path"].read_bytes()).hexdigest() != md5:
                errs.append(f"{rid}: regenerated / on-disk config md5 differs from the frozen manifest md5 {md5}")
        else:
            # forwards live on the data disk ($PTYCHOLAB_SIM_DATA_ROOT, symlink per arm) so the root disk is not loaded
            arm_dir = C3 / "20_forward" / r["arm"]
            if not arm_dir.exists() and not arm_dir.is_symlink():
                tgt = DISK3 / r["arm"]; tgt.mkdir(parents=True, exist_ok=True); arm_dir.symlink_to(tgt)
            r["path"].parent.mkdir(parents=True, exist_ok=True); r["path"].write_text(txt); md5 = hashlib.md5(r["path"].read_bytes()).hexdigest()
            man["runs"][rid] = {"arm": r["arm"], "repeat": r["repeat"], "arm_B": r["suffix"] == "_pseedB", "stage": r["stage"], "counts_rng_seed": r["seed"], "rng_seed": r["cfg"]["photon_statistics"]["rng_seed"], "object": r["object"] or "siemens_star_n72",
                                "scan": "30x30 @ 1.0 um, centred, snake", "dtheta_fwhm_urad": 120.0, "detector_qe": 0.746298, "forward_config": str(r["path"]), "forward_config_md5": md5, "forward_out": str(r["out"]),
                                "recon_out": str(C3 / "30_recon" / r["arm"] / f"seed{r['repeat']}{r['suffix']}"), "status": "planned"}
        if a.stage == "all" or r["stage"] == a.stage:
            name = f"{r['arm']}-seed{r['repeat']}{r['suffix']}"; h = hashlib.sha1(f"b30-rev1|forward|{name}|{md5}".encode()).hexdigest()[:10]
            specs.append({"name": name, "stage": "forward", "note": f"B30 closure {rid}: {r['desc']} (counts seed {r['seed']})", "cmd": [PY, str(ENGINE), str(r["path"])], "cwd": str(ROOT), "threads": 8, "gpu": False,
                          "priority": 20 if r["stage"] == "pilot" else 35, "config": str(r["path"]), "inputs": [str(r["path"])], "outputs": [str(r["out"] / "simulation_summary.json")], "job_id": f"forward-{name}-{h}", "revision": "b30-rev1"})
    if frozen:
        if errs:
            print("REFUSING (frozen manifest verification failed):"); [print("  -", e) for e in errs]; return 3
        print(f"frozen manifest verified: {len(man['runs'])} forward runs, template/engine/object hashes and all config md5s identical; nothing rewritten; {len(specs)} specs for stage '{a.stage}'")
    else:
        man["updated"] = datetime.datetime.now(datetime.timezone.utc).isoformat(); MAN.parent.mkdir(parents=True, exist_ok=True); MAN.write_text(json.dumps(man, indent=1, ensure_ascii=False))
        print(f"manifest: {len(man['runs'])} forward runs; configs written; {len(specs)} specs for stage '{a.stage}'")
    if a.enqueue and specs:
        enqueue_via_runner(specs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
