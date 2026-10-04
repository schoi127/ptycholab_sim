#!/usr/bin/env python
"""C03-082: cal_paperfov Delta-theta EXTENSION ladder forwards (qa/C03_EXT_LADDER_PREREG.md).

Rungs d120 / d150 / d182 (181.818 urad = value DERIVED from the paper geometry) / d220 (assumed
upper bracket), both arms (halo / nohalo), A + B photon-seed pair each = 16 forward cases.

Each config is the arm's existing cal_paperfov `<arm>__d090.yaml` transformed; the ONLY keys that
may differ are  partial_coherence.angular_fwhm_urad, photon_statistics.counts_rng_seed,
output.out_root and notes  (sibling-diff assert aborts otherwise).  Seed rule is the calpf rule
continued: A = 230260991 + 10*rung_index + (0 halo | 1 nohalo), rung_index d120=5 .. d220=8,
B = A + 5e8.  Every minted seed is checked against every c02/c03 config (refuses on collision).

Dry run by default.  --write writes configs + index_ext.json; --enqueue additionally routes the
forward specs through campaign_runner --enqueue (idempotent on job_id, audit line in daemon.out).
Never overwrites a landed forward (refuses if simulation_summary.json already exists).

Paths are taken under $PTYCHOLAB_SIM_ROOT (default: the simulation project root located relative to
this file); ${PTYCHOLAB_SIM_ROOT}-style variables in the templates are expanded; the job commands use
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
DECISION = "C03-082"
REVISION = "calpf-ext-rev1"
RUNGS = [("d120", 120.0, 5, "calibration rung"),
         ("d150", 150.0, 6, "calibration rung"),
         ("d182", 181.8180769230769, 7, "DERIVED value: 5 um source x M 47.3 = 236 um image at 1.30 m"),
         ("d220", 220.0, 8, "ASSUMED upper bracket (~6 um source equivalent)")]
SEED_BASE, PSEEDB = 230260991, 500_000_000
ALLOWED = {"partial_coherence.angular_fwhm_urad", "photon_statistics.counts_rng_seed",
           "output.out_root", "notes"}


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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="write configs + index_ext.json")
    ap.add_argument("--enqueue", action="store_true", help="write AND enqueue via campaign_runner")
    ap.add_argument("--rungs", nargs="*", default=None, help="subset of d120 d150 d182 d220")
    a = ap.parse_args(argv)
    rungs = [r for r in RUNGS if a.rungs is None or r[0] in a.rungs]
    own = {f"{arm}__{r[0]}{suf}.yaml" for arm in ("halo", "nohalo") for r in rungs for suf in ("", "_pseedB")}
    used = existing_seeds(own)
    plan, clashes, bad = [], [], 0
    for arm in ("halo", "nohalo"):
        tpl = CFG / f"{arm}__d090.yaml"
        base = expand_config_vars(yaml.safe_load(tpl.read_text()))
        assert float(base["partial_coherence"]["angular_fwhm_urad"]) == 90.0, tpl
        for rung, fwhm, idx, tag in rungs:
            for suf, off in (("", 0), ("_pseedB", PSEEDB)):
                seed = SEED_BASE + 10 * idx + (0 if arm == "halo" else 1) + off
                c = copy.deepcopy(base)
                c["partial_coherence"]["angular_fwhm_urad"] = float(fwhm)
                c["photon_statistics"]["counts_rng_seed"] = int(seed)
                out = FROOT / arm / f"{rung}{suf}"
                c["output"]["out_root"] = str(out)
                notes = [n for n in (c.get("notes") or []) if not str(n).startswith("- arm ") and not str(n).startswith("arm ")]
                notes.insert(1, f"arm {arm}, rung {rung} (angular_fwhm_urad {fwhm}), counts_rng_seed {seed}.")
                notes.append(f"{DECISION} Delta-theta EXTENSION ladder (qa/C03_EXT_LADDER_PREREG.md): "
                             f"{rung} = {fwhm} urad FWHM, {tag}.")
                notes.append(f"Template: c03 cal_paperfov {arm}__d090.yaml (C03-037) transformed; only "
                             f"angular_fwhm_urad / counts_rng_seed / out_root / notes differ (asserted).")
                c["notes"] = notes
                extra = diff_keys(base, c) - ALLOWED
                need = {"partial_coherence.angular_fwhm_urad", "photon_statistics.counts_rng_seed", "output.out_root"}
                if extra or not need <= diff_keys(base, c):
                    bad += 1
                    print(f"SIBLING DIFF FAILED {arm}/{rung}{suf}: extra={sorted(extra)}")
                if seed in used:
                    clashes.append((arm, rung, suf, seed, used[seed][:2]))
                if (out / "simulation_summary.json").exists():
                    print(f"REFUSING {arm}/{rung}{suf}: forward already landed at {out}")
                    bad += 1
                plan.append({"arm": arm, "rung": rung, "fwhm_urad": float(fwhm), "seed": int(seed),
                             "suffix": suf, "cfg": c, "path": CFG / f"{arm}__{rung}{suf}.yaml", "out": out})
    print(f"{len(plan)} forward cases planned; existing seeds scanned {len(used)}; "
          f"sibling-diff {'PASS' if not bad else 'FAIL'}; seed collisions {len(clashes)}")
    for p in plan:
        print(f"  {p['arm']:6s} {p['rung']}{p['suffix']:8s} fwhm={p['fwhm_urad']:<9.4f} seed={p['seed']}  -> {p['out'].relative_to(C3)}")
    if bad or clashes:
        print("REFUSING to write/enqueue:", clashes)
        return 3
    if not (a.write or a.enqueue):
        print("dry run: nothing written, nothing queued.")
        return 0
    idx_path = CFG / "index_ext.json"
    index = {"artefact": "CAL_PAPERFOV_EXT_INDEX", "decision": DECISION, "parent_index": "index.json",
             "seed_rule": "230260991 + 10*rung_index + (0 halo | 1 nohalo); rung_index d120=5,d150=6,d182=7,d220=8; B arm = A + 5e8",
             "halves": "c03 binomial_thinning", "engine": "Change 17 (unchanged)",
             "provenance_tags": {
                 "angular_fwhm_urad 120/150/220": "calibration - swept to match the resolution; no corresponding value in the original paper",
                 "angular_fwhm_urad 181.818 (d182)": "derived - nominal 5 um source x mirror magnification 5.2/0.11 = 236 um image, 1.30 m from the sample (c02 PARAMETER_PROVENANCE)",
                 "everything else": "inherited unchanged from cal_paperfov <arm>__d090.yaml (C03-037)"},
             "cases": []}
    specs = []
    for p in plan:
        body = (f"# {p['arm']} {p['rung']}{p['suffix']} ({DECISION} ext ladder); jobs/make_calpf_ext_forward.py\n"
                f"# template = cal_paperfov/{p['arm']}__d090.yaml; only angular_fwhm_urad/counts_rng_seed/out_root/notes differ\n"
                + yaml.safe_dump(p["cfg"], sort_keys=False, allow_unicode=True))
        p["path"].write_text(body)
        md5 = hashlib.md5(p["path"].read_bytes()).hexdigest()
        index["cases"].append({"arm": p["arm"], "rung": p["rung"], "fwhm_urad": p["fwhm_urad"], "seed": p["seed"],
                               "config": str(p["path"]), "config_md5": md5, "out_root": str(p["out"])})
        name = f"calpf-{p['arm']}_{p['rung']}{p['suffix']}"
        h = hashlib.sha1(f"{REVISION}|forward|{name}|{md5}".encode()).hexdigest()[:10]
        specs.append({"name": name, "stage": "forward",
                      "note": f"{DECISION}: Delta-theta extension ladder forward, {p['arm']}/{p['rung']}{p['suffix']} "
                              f"({p['fwhm_urad']} urad FWHM), counts_rng_seed {p['seed']}.",
                      "cmd": [PY, str(ENGINE), str(p["path"])], "cwd": str(ROOT), "threads": 8, "gpu": False,
                      "priority": 40, "config": str(p["path"]), "inputs": [str(p["path"])],
                      "outputs": [str(p["out"] / "simulation_summary.json")],
                      "job_id": f"forward-{name}-{h}", "revision": REVISION})
    idx_path.write_text(json.dumps(index, indent=1, ensure_ascii=False))
    print(f"wrote {len(plan)} configs + {idx_path.relative_to(C3)}")
    enqueue_via_runner(specs, dry=not a.enqueue)
    return 0


if __name__ == "__main__":
    sys.exit(main())
