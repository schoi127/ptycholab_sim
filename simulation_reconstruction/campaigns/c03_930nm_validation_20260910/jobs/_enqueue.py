"""Enqueue job specs THROUGH the runner so `daemon.out` carries an audit line.

Generators used to append to queue.jsonl directly, which works but leaves no
enqueue record (C03-060).  The runner's own --enqueue is idempotent on job_id
and logs each accepted id, so route every enqueue through it.

The jobs folder is taken under the simulation project root, $PTYCHOLAB_SIM_ROOT (default: the
folder that contains campaigns/ and core/, located relative to this file); the runner is
started with the interpreter that runs this script.
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
os.environ.setdefault("PTYCHOLAB_SIM_ROOT", str(_HERE.parents[2]))
JOBS = Path(os.environ["PTYCHOLAB_SIM_ROOT"]) / "campaigns" / _HERE.parent.name / "jobs"
RUNNER = JOBS / "campaign_runner.py"
CAMPAIGN = JOBS.parent.name
PY = sys.executable


def enqueue_via_runner(jobs, *, dry=False):
    """Append only specs whose CONTENT differs from the last one for that job_id."""
    qp = JOBS / "queue.jsonl"
    last = {}
    if qp.exists():
        for line in qp.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                last[d.get("job_id")] = d
    new = [j for j in jobs if last.get(j["job_id"]) != j]
    if dry or not new:
        print(f"  enqueue_via_runner: {len(new)} new / {len(jobs)} built"
              + (" (dry)" if dry else " -- nothing to do" if not new else ""))
        return new
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, dir=str(JOBS)) as fh:
        for j in new:
            fh.write(json.dumps(j) + "\n")
        tmp = fh.name
    try:
        p = subprocess.run([PY, str(RUNNER), "--campaign", CAMPAIGN, "--enqueue", tmp],
                           capture_output=True, text=True)
        sys.stdout.write(p.stdout)
        if p.returncode != 0:
            sys.stderr.write(p.stderr)
            raise SystemExit(f"runner --enqueue failed rc={p.returncode}")
    finally:
        Path(tmp).unlink(missing_ok=True)
    print(f"  enqueued {len(new)} via campaign_runner (audit line in daemon.out)")
    return new
