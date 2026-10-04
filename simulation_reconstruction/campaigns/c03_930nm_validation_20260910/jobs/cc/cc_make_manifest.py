#!/usr/bin/env python
"""cc_make_manifest.py — cal_center phase-fidelity study: experiment manifest + forward configs.

Arms (every A/B repeat = independent full-dose Poisson pair; halves = binomial thinning of A; 4 reconstructions):
  S1  cc_S1_center_d120_mid   centred star, Δθ 120, PB-MID        5 repeats
  S2  cc_S2_offset_d120_mid   offset star (as the anchor), Δθ 120, PB-MID   3 repeats (direct repeats of the anchor)
  S3  cc_S3_offset_d182_lo    offset star, Δθ 181.818, PB-LO      5 repeats
  S4  cc_S4_center_d182_lo    centred star, Δθ 181.818, PB-LO     3 repeats
  S5  cc_S5_center_d182_mid   centred star, Δθ 181.818, PB-MID    3 repeats
  O1  cc_O1_bb_d120_mid / cc_O1_bb_d182_lo      broadband object (final seed), 3 repeats each
  O2  cc_O2_ms_d120_mid / cc_O2_ms_d182_lo      multiscale object (final seed), 3 repeats each
Every config is the working-anchor forward config (cal_paperfov/nohalo__d120.yaml) with ONLY these keys changed
(asserted): sample.center_offset_um, partial_coherence.angular_fwhm_urad, photon_statistics.detector_qe,
photon_statistics.counts_rng_seed, [sample.pattern, sample.image_path, sample.image_extent_um for O1/O2], output.out_root,
notes. rng_seed (object roughness + drift timeline) stays 20260991 for all star arms -> center/offset are PAIRED on drift.
Counts seeds: base(arm) + 1000*k, B = A + 5e8 (collision-checked against every c02/c03 config).
Writes configs/forward/<arm>/seed<k>[_pseedB].yaml, qa/CAL_CENTER_EXPERIMENT_MANIFEST.json and, with --enqueue,
routes forward specs through campaign_runner (pilot repeats first: --stage pilot|rest).
Paths are taken under $PTYCHOLAB_SIM_ROOT (default: the simulation project root located relative to this file);
${PTYCHOLAB_SIM_ROOT}-style variables in the template and the manifest are expanded; the job commands use
$PTYCHOLAB_SIM_PYTHON (default: the interpreter running this script).
"""
import argparse, copy, hashlib, json, os, sys, datetime
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _enqueue import enqueue_via_runner
os.environ.setdefault("PTYCHOLAB_SIM_ROOT", str(Path(__file__).resolve().parents[4]))
os.environ.setdefault("PTYCHOLAB_SIM_DATA_ROOT", os.environ["PTYCHOLAB_SIM_ROOT"])
ROOT = Path(os.environ["PTYCHOLAB_SIM_ROOT"]); C3 = ROOT / "campaigns/c03_930nm_validation_20260910"
C2 = ROOT / "campaigns/c02_batey930_20260907"
TEMPLATE = C3 / "configs/forward/cal_paperfov/nohalo__d120.yaml"
ENGINE = ROOT / "core/batey_lmj_ptycho_forward_benchmark_v6_sweep.py"
PY = os.environ.get("PTYCHOLAB_SIM_PYTHON") or sys.executable
PSEEDB = 500_000_000; QE_MID, QE_LO = 0.746298, 0.23887; D182 = 181.8180769230769
OBJ = C3 / "10_objects/cal_center"
ARMS = [  # id, star centred?, dtheta, qe, n_repeats, object, seed base, description
    ("cc_S1_center_d120_mid", True, 120.0, QE_MID, 5, None, 236260991, "S1 centred star, Δθ120, PB-MID"),
    ("cc_S2_offset_d120_mid", False, 120.0, QE_MID, 3, None, 237260991, "S2 offset star (anchor), Δθ120, PB-MID"),
    ("cc_S3_offset_d182_lo", False, D182, QE_LO, 5, None, 238260991, "S3 offset star, Δθ181.8, PB-LO"),
    ("cc_S4_center_d182_lo", True, D182, QE_LO, 3, None, 239260991, "S4 centred star, Δθ181.8, PB-LO"),
    ("cc_S5_center_d182_mid", True, D182, QE_MID, 3, None, 241260991, "S5 centred star, Δθ181.8, PB-MID"),
    ("cc_O1_bb_d120_mid", None, 120.0, QE_MID, 3, "O1_broadband_final", 242260991, "O1 broadband object, Δθ120, PB-MID"),
    ("cc_O1_bb_d182_lo", None, D182, QE_LO, 3, "O1_broadband_final", 243260991, "O1 broadband object, Δθ181.8, PB-LO"),
    ("cc_O2_ms_d120_mid", None, 120.0, QE_MID, 3, "O2_multiscale_final", 244260991, "O2 multiscale object, Δθ120, PB-MID"),
    ("cc_O2_ms_d182_lo", None, D182, QE_LO, 3, "O2_multiscale_final", 245260991, "O2 multiscale object, Δθ181.8, PB-LO"),
]
ALLOWED = {"sample.center_offset_um", "partial_coherence.angular_fwhm_urad", "photon_statistics.detector_qe", "photon_statistics.counts_rng_seed",
           "sample.pattern", "sample.image_path", "sample.image_extent_um", "output.out_root", "notes"}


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


def existing_seeds(skip_prefix):
    seen = {}
    for camp in (C2, C3):
        for f in (camp / "configs").rglob("*.yaml"):
            if f.parent.name.startswith(skip_prefix) or f.parent.name == "impl_validation":  # impl_validation = diagnostic benchmarks derived from the study template (same seeds by construction)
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true"); ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--stage", choices=["pilot", "rest", "all"], default="pilot", help="pilot = repeat 1 of every arm")
    ap.add_argument("--arms", nargs="*", default=None)
    a = ap.parse_args(argv)
    base = expand_config_vars(yaml.safe_load(TEMPLATE.read_text()))
    assert base["sample"]["center_offset_um"] == [18.17, 24.16] and base["partial_coherence"]["angular_fwhm_urad"] == 120.0 and base["photon_statistics"]["detector_qe"] == QE_MID
    used = existing_seeds("cc_")
    runs, clashes, bad = [], [], 0
    for arm, centred, dth, qe, nrep, obj, sb, desc in ARMS:
        if a.arms and arm not in a.arms:
            continue
        for k in range(1, nrep + 1):
            for suf, off in (("", 0), ("_pseedB", PSEEDB)):
                seed = sb + 1000 * k + off
                c = copy.deepcopy(base)
                if centred is True:
                    c["sample"]["center_offset_um"] = [0.0, 0.0]
                c["partial_coherence"]["angular_fwhm_urad"] = float(dth)
                c["photon_statistics"]["detector_qe"] = float(qe)
                c["photon_statistics"]["counts_rng_seed"] = int(seed)
                if obj:
                    c["sample"]["pattern"] = "image_gold_thickness"; c["sample"]["image_path"] = str(OBJ / f"{obj}.npy"); c["sample"]["image_extent_um"] = 40.0
                    c["sample"]["center_offset_um"] = [0.0, 0.0]
                out = C3 / "20_forward" / arm / f"seed{k}{suf}"
                c["output"]["out_root"] = str(out)
                notes = [n for n in (c.get("notes") or []) if not str(n).startswith("arm ")]
                notes.insert(1, f"{arm} seed{k}{suf}: {desc}; counts_rng_seed {seed}; rng_seed {c['photon_statistics']['rng_seed']} (drift/object roughness PAIRED with the anchor).")
                notes.append("cal_center phase-fidelity study (qa/CAL_CENTER_STUDY_PREREG.md); template = cal_paperfov/nohalo__d120.yaml (working anchor); only "
                             "center_offset_um / angular_fwhm_urad / detector_qe / counts_rng_seed [/ image object keys] / out_root / notes differ (asserted).")
                c["notes"] = notes
                extra = diff_keys(base, c) - ALLOWED
                if extra:
                    bad += 1; print("SIBLING DIFF FAILED", arm, k, suf, sorted(extra))
                if seed in used:
                    clashes.append((arm, k, suf, seed, used[seed][:2]))
                runs.append({"arm": arm, "repeat": k, "suffix": suf, "role": "pilot" if k == 1 else "rest", "seed": seed, "cfg": c,
                             "path": C3 / "configs/forward" / arm / f"seed{k}{suf}.yaml", "out": out, "desc": desc, "centred": centred, "dtheta": dth, "qe": qe, "object": obj})
    print(f"{len(runs)} forward cases ({len(runs)//2} A/B repeats); seeds scanned {len(used)}; sibling-diff {'PASS' if not bad else 'FAIL'}; collisions {len(clashes)}")
    if bad or clashes:
        print("REFUSING:", clashes[:5]); return 3
    if not (a.write or a.enqueue):
        for r in runs[:6]:
            print("  ", r["arm"], r["repeat"], r["suffix"], r["seed"], r["out"].relative_to(C3))
        print("dry run"); return 0
    man_p = C3 / "qa/CAL_CENTER_EXPERIMENT_MANIFEST.json"
    man = expand_config_vars(json.loads(man_p.read_text())) if man_p.exists() else {"created": datetime.datetime.now(datetime.timezone.utc).isoformat(), "template": str(TEMPLATE), "template_md5": hashlib.md5(TEMPLATE.read_bytes()).hexdigest(),
                                                                   "seed_rule": "counts = base(arm) + 1000*k; B = A + 5e8; rng_seed 20260991 shared (paired drift/object roughness)", "runs": {}}
    specs = []
    for r in runs:
        r["path"].parent.mkdir(parents=True, exist_ok=True)
        r["path"].write_text(f"# {r['arm']}/seed{r['repeat']}{r['suffix']} — cal_center study; jobs/cc/cc_make_manifest.py\n" + yaml.safe_dump(r["cfg"], sort_keys=False, allow_unicode=True))
        md5 = hashlib.md5(r["path"].read_bytes()).hexdigest()
        rid = f"{r['arm']}/seed{r['repeat']}{r['suffix']}"
        man["runs"][rid] = {"arm": r["arm"], "repeat": r["repeat"], "arm_B": r["suffix"] == "_pseedB", "role": r["role"], "counts_rng_seed": r["seed"], "rng_seed": r["cfg"]["photon_statistics"]["rng_seed"],
                            "centred": r["centred"], "dtheta_fwhm_urad": r["dtheta"], "detector_qe": r["qe"], "object": r["object"] or "siemens_star_n72", "forward_config": str(r["path"]), "forward_config_md5": md5,
                            "forward_out": str(r["out"]), "recon_out": str(C3 / "30_recon" / r["arm"] / f"seed{r['repeat']}{r['suffix']}"), "status": man["runs"].get(rid, {}).get("status", "planned")}
        if a.stage == "all" or r["role"] == a.stage:
            name = f"{r['arm']}-seed{r['repeat']}{r['suffix']}"
            h = hashlib.sha1(f"cc-rev1|forward|{name}|{md5}".encode()).hexdigest()[:10]
            specs.append({"name": name, "stage": "forward", "note": f"cal_center study {rid}: {r['desc']} (counts seed {r['seed']})", "cmd": [PY, str(ENGINE), str(r["path"])],
                          "cwd": str(ROOT), "threads": 8, "gpu": False, "priority": 20 if r["role"] == "pilot" else 35, "config": str(r["path"]), "inputs": [str(r["path"])],
                          "outputs": [str(r["out"] / "simulation_summary.json")], "job_id": f"forward-{name}-{h}", "revision": "cc-rev1"})
    man["updated"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    man_p.write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print(f"manifest: {len(man['runs'])} forward runs; configs written; {len(specs)} specs for stage '{a.stage}'")
    if a.enqueue and specs:
        enqueue_via_runner(specs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
