#!/usr/bin/env python
"""Submit forward job specs to the campaign runner with a pre-flight path gate.

Reason this exists (2026-09-09): two batches -- the C157 G4 paper-FOV controls and the
C159 paperfov_n72 ladder -- were enqueued with config paths relative to the REPO ROOT
while the configs live under campaigns/<cid>/configs/.  Every job died in <1 s with
FileNotFoundError, the runner burned its 4 retries, and both batches were reported as
"running" when nothing was running.  The runner cannot catch this: a spec whose command
fails instantly is indistinguishable to it from a job that legitimately failed.

The gate below refuses to enqueue unless every config referenced by a spec -- in
`config`, in `inputs`, and as the .yaml argument of `cmd` -- is an ABSOLUTE path that
exists on disk.  Rewrites relative paths against --config-root when one is given.

Path fields of a spec (`config`, `cwd`, `inputs`, `outputs`, `cmd`) may be written as
${PTYCHOLAB_SIM_ROOT}/... (or ${PTYCHOLAB_SIM_DATA_ROOT}/..., ${PTYCHOLAB_SIM_PYTHON}); they
are expanded before the gate.  Unset variables default to the simulation project root located
relative to this file (the data root defaults to the project root, the interpreter to the one
running this script).  The runner is started with the interpreter that runs this script.
"""
import argparse, json, os, pathlib, subprocess, sys

_HERE = pathlib.Path(__file__).resolve().parent
os.environ.setdefault("PTYCHOLAB_SIM_ROOT", str(_HERE.parents[2]))
os.environ.setdefault("PTYCHOLAB_SIM_DATA_ROOT", os.environ["PTYCHOLAB_SIM_ROOT"])
os.environ.setdefault("PTYCHOLAB_SIM_PYTHON", sys.executable)


def expand_spec_paths(r):
    """Apply os.path.expandvars to the path fields of one job spec (in place)."""
    for k in ("config", "cwd"):
        if isinstance(r.get(k), str):
            r[k] = os.path.expandvars(r[k])
    for k in ("inputs", "outputs", "cmd"):
        if isinstance(r.get(k), list):
            r[k] = [os.path.expandvars(c) if isinstance(c, str) else c for c in r[k]]
    return r


ap = argparse.ArgumentParser()
ap.add_argument("pending", type=pathlib.Path)
ap.add_argument("--config-root", type=pathlib.Path, default=None,
                help="directory the basenames should resolve against")
ap.add_argument("--campaign", default="c02_batey930_20260907")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--force-rerun", action="store_true",
                help="enqueue even when a declared output already exists")
a = ap.parse_args()

rows = [expand_spec_paths(json.loads(l)) for l in a.pending.read_text().splitlines() if l.strip()]
bad = []
for r in rows:
    if a.config_root is not None and r.get("config"):
        absc = a.config_root / pathlib.Path(r["config"]).name
        r["config"] = str(absc)
        r["inputs"] = [str(absc)]
        r["cmd"] = [c if not c.endswith(".yaml") else str(absc) for c in r["cmd"]]
    ys = [c for c in r["cmd"] if c.endswith(".yaml")]
    for p in [r.get("config")] + list(r.get("inputs", [])) + ys:
        if p is None:
            continue
        if not str(p).startswith("/"):
            bad.append((r["name"], "RELATIVE", p))
        elif not pathlib.Path(p).is_file():
            bad.append((r["name"], "MISSING", p))
    if len(ys) != 1:
        bad.append((r["name"], f"EXPECTED 1 yaml arg, got {len(ys)}", ys))

# OUTPUT-CLAIM GUARD (added 2026-09-09 after this happened twice in two hours, C251/C253).
# job_id is a hash of the spec, so ANY change to a config, a name or an out_root mints a new id for
# the same output. Re-enqueueing then re-runs work that is already on disk, under a fresh id, and
# nothing complains. "The config content is equivalent" does not imply "the job_id is stable".
done = []
for r in rows:
    for o in r.get("outputs", []):
        if pathlib.Path(o).is_file():
            done.append((r["name"], o))
if done and not a.force_rerun:
    print(f"REFUSING to enqueue: {len(done)} spec(s) declare an output that ALREADY EXISTS.")
    print("  Re-running would overwrite a completed case under a new job_id.")
    for n, o in done[:10]:
        print(f"   {n}: {o}")
    print("  If the re-run is intended, pass --force-rerun.")
    sys.exit(3)

if bad:
    print(f"REFUSING to enqueue: {len(bad)} path problem(s)")
    for n, k, p in bad[:20]:
        print(f"   {k:<9} {n}: {p}")
    sys.exit(2)

fixed = a.pending.with_name(a.pending.stem + "_checked.jsonl")
fixed.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"gate PASS: {len(rows)} specs, all configs absolute and present -> {fixed}")
if a.dry_run:
    sys.exit(0)
runner = pathlib.Path(os.environ["PTYCHOLAB_SIM_ROOT"]) / "campaigns" / _HERE.parent.name / "jobs" / "campaign_runner.py"
sys.exit(subprocess.call([sys.executable, str(runner),
                          "--campaign", a.campaign, "--enqueue", str(fixed)]))
