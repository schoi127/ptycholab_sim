#!/usr/bin/env python
"""Persistent execution manager for PtychoLab campaigns.

Jobs are enqueued and their status is read through the commands below; this daemon
owns execution.  It keeps running independently of the process that submitted the
jobs, resumes from checkpoints, never double-runs a job, and records real resource usage.

Path fields of a job spec (`cwd`, `config`, `inputs`, `outputs` and the elements of a
list `cmd`) may be written as ${PTYCHOLAB_SIM_ROOT}/... (or ${PTYCHOLAB_SIM_DATA_ROOT}/...,
${PTYCHOLAB_SIM_PYTHON}); they are expanded when a spec is read.  Unset variables default
to the simulation project root located relative to this file, the data root to the
project root and the interpreter to the one running this script.

Layout (per campaign)
---------------------
  jobs/queue.jsonl     append-only job specs
  jobs/state.json      job_id -> {status, pid, ...}   (atomic writes)
  jobs/runner.log      daemon events
  jobs/runner.lock     flock, single instance
  jobs/runner.pid      daemon pid (terminate by PID, never `pkill -f`)
  jobs/<job_id>/       stdout, stderr, env dump, spec copy, nvidia-smi samples

Commands
--------
  --enqueue FILE.jsonl [--stage S]     append job specs (deterministic job_id)
  --cancel [--job-id J | --stage S | --name-match SUB] --reason R
                                       never run these (no re-enqueue)
  --invalidate [--job-id J | --stage S] --reason R
                                       output is wrong: set aside + queue a new revision
  --daemon [--gpu-slots N] [--cpu-threads T] [--poll S] [--max-attempts K]
       resources can also be retuned live, with no restart, by writing
       jobs/limits.json  ->  {"gpu_slots": 6, "cpu_threads": 96}
  --status [--json]                    status table
  --stop                               SIGTERM the daemon by PID
  --invalidate --stage S [--job-id J] --reason R
  --reset-failed                       failed/invalid -> pending (new attempt)

Statuses: pending running done failed invalid interrupted
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("PTYCHOLAB_SIM_ROOT", str(Path(__file__).resolve().parents[3]))
os.environ.setdefault("PTYCHOLAB_SIM_DATA_ROOT", os.environ["PTYCHOLAB_SIM_ROOT"])
os.environ.setdefault("PTYCHOLAB_SIM_PYTHON", sys.executable)

# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------


def expand_spec_paths(spec: Any) -> Any:
    """Apply os.path.expandvars to the path fields of a job spec (in place)."""
    if not isinstance(spec, dict):
        return spec
    for k in ("cwd", "config"):
        if isinstance(spec.get(k), str):
            spec[k] = os.path.expandvars(spec[k])
    for k in ("inputs", "outputs", "cmd"):
        if isinstance(spec.get(k), list):
            spec[k] = [os.path.expandvars(x) if isinstance(x, str) else x for x in spec[k]]
    return spec


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha(obj: Any, n: int = 12) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


def file_digest(path: Path, n: int = 12) -> str:
    """Cheap, stable content id: size+mtime for dirs/large files, sha256 for small ones."""
    p = Path(path)
    if not p.exists():
        return "missing"
    if p.is_dir():
        parts = []
        for q in sorted(p.rglob("*"))[:4000]:
            try:
                st = q.stat()
                parts.append((str(q.relative_to(p)), st.st_size))
            except OSError:
                pass
        return sha(parts, n)
    st = p.stat()
    if st.st_size <= 4 * 1024 * 1024:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:n]
    return sha([p.name, st.st_size, int(st.st_mtime)], n)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def pid_start_ticks(pid: int) -> int | None:
    """Field 22 of /proc/<pid>/stat -- guards against PID reuse."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        return int(raw[raw.rindex(")") + 2:].split()[19])
    except Exception:
        return None


def pid_alive(pid: int | None, start_ticks: int | None = None) -> bool:
    if not pid:
        return False
    if not Path(f"/proc/{pid}").exists():
        return False
    if start_ticks is None:
        return True
    return pid_start_ticks(pid) == start_ticks


# --------------------------------------------------------------------------
# job identity
# --------------------------------------------------------------------------


def make_job_id(spec: dict) -> str:
    """Deterministic id from (stage, input digests, config digest, seed, revision)."""
    stage = str(spec.get("stage", "generic"))
    inputs = sorted(str(x) for x in spec.get("inputs", []))
    in_dig = [file_digest(Path(x)) for x in inputs]
    cfg = spec.get("config")
    cfg_dig = file_digest(Path(cfg)) if cfg else sha(spec.get("config_inline", {}))
    key = {"stage": stage, "inputs": inputs, "input_digests": in_dig,
           "config_digest": cfg_dig, "seed": spec.get("seed"),
           "revision": spec.get("revision", 0), "name": spec.get("name")}
    return f"{stage}-{spec.get('name', 'job')}-{sha(key, 10)}"


# --------------------------------------------------------------------------
# stage output validators (plugins; each stage defines its own rule)
# --------------------------------------------------------------------------


# Kept identical to core/gpu/rpie_gpu.convergence_window(); duplicated rather than
# imported so that the runner never pulls in CuPy / CUDA.
def convergence_window(n_iter: int) -> int:
    """Tail-slope window, long enough to average out the plateau ripple.

    A converged plateau ripples with the period of
    `correction.correction_field_smoothing.every` (measured 6.1 iterations for
    every=6, amplitude 2.1 % of the mean).  With a 10-iteration window, 49 % of
    stopping points on a *flat* plateau are judged "diverging"; at w=50 that drops
    to 1 %.  See core/gpu/EQUIVALENCE.md and qa decision C12.
    """
    return int(max(10, min(int(n_iter) // 4, 60)))


def _error_curve_checks(h5_path: Path) -> dict:
    import h5py
    import numpy as np
    with h5py.File(h5_path, "r") as f:
        e = np.asarray(f["error_curve"], dtype=np.float64)
    if e.size < 3:
        return {"ok": False, "reason": "error_curve too short"}
    win = convergence_window(e.size)
    w = e[-min(win, e.size):]
    x = np.arange(w.size, dtype=np.float64)
    tail = 100.0 * float(np.polyfit(x, w, 1)[0]) / float(np.mean(w))
    w10 = e[-min(10, e.size):]
    tail10 = 100.0 * float(np.polyfit(np.arange(w10.size, dtype=np.float64), w10, 1)[0]) / float(np.mean(w10))
    argmin = int(np.argmin(e)) + 1
    fom = float(e[-1] / np.min(e))
    fpm = float(e[-1] / np.median(w))          # ripple-aware secondary criterion
    degraded = bool(e[-1] >= e[0])
    # The final/plateau-median bound must scale with the run's own plateau ripple.
    # A fixed 1.05 is meaningless when the residual has converged to near zero:
    # V1/mixed/blur reaches err 0.0111 with a 57.7% ripple, so its fpm of 1.1038 is
    # deep inside its own noise while its tail slope is -0.223 %/iter (falling
    # fast).  The old rule called that "failed", and because output validation runs
    # before the retry decision it re-ran the job 4 times, all with the same curve.
    # (C117; the same scale-blindness was fixed in jobs/v0_stability.py.)
    ripple = float(np.ptp(w) / np.mean(w)) if np.mean(w) > 0 else 0.0
    fpm_bound = 1.0 + max(0.05, ripple)
    converged = (not degraded) and bool(tail <= 0.0) and bool(fpm <= fpm_bound)
    # `creeping`: the tail rises, but slowly and without runaway.  This is JOB
    # BOOKKEEPING ONLY -- it lets the runner hand the outputs to the evaluator
    # instead of burning GPU on retries that would reproduce the same curve.
    # It does NOT relax the anchor gate: ANCHOR_GATE criterion C1 still demands
    # tail slope <= 0, and a `creeping` run fails C1.
    creeping = (not degraded) and (not converged) and \
               bool(0.0 < tail <= 0.2) and bool(fpm <= 1.10)
    ok = bool(converged or creeping)
    klass = ("degraded" if degraded else
             "converged" if converged else
             "creeping" if creeping else
             "still_improving" if (tail <= 0.0 and argmin >= e.size - 1) else
             "diverging")
    # A run that reached its full iteration count and wrote valid outputs has not
    # "failed" in any sense a retry can fix -- the solver is deterministic, so the
    # retry reproduces the curve exactly.  Classify it by quality instead.
    completed = bool(e.size >= 2)
    return {"ok": ok, "success_status": ("done" if converged else
                                         "done_creeping" if creeping else
                                         "done_diverged" if completed else "failed"),
            "n_iter": int(e.size), "first": float(e[0]), "final": float(e[-1]),
            "min": float(np.min(e)), "argmin": argmin, "final_over_min": fom,
            "final_over_plateau_median": fpm, "window": int(win),
            "tail_slope_pct_per_iter": tail, "tail_slope_pct_per_iter_w10": tail10,
            "plateau_ripple_ptp_pct": float(100.0 * np.ptp(w) / np.mean(w)),
            "final_over_plateau_median_bound": fpm_bound,
            "class": klass,
            "gate_C1_tail_le_0": bool(tail <= 0.0),
            "reason": "" if ok else
                      ("final>=first" if degraded else
                       f"tail slope {tail:+.3f} %/iter (w={win}) beyond the creep band, "
                       f"final/plateau-median {fpm:.4f} > {fpm_bound:.4f} "
                       f"(bound = 1 + max(0.05, ripple {ripple:.4f}))")}


def validate_recon_gpu(spec: dict) -> dict:
    """rPIE success: reconstruction.h5 present, error decreased, tail slope <= 0
    (or inside the `creeping` band -- see _error_curve_checks)."""
    outs = [Path(o) for o in spec.get("outputs", [])]
    missing = [str(o) for o in outs if not o.exists()]
    if missing:
        return {"ok": False, "reason": f"missing outputs: {missing[:3]}"}
    checks = {}
    allok = True
    any_creep = False
    for o in outs:
        if o.name == "reconstruction.h5":
            c = _error_curve_checks(o)
            checks[str(o)] = c
            allok = allok and c["ok"]
            any_creep = any_creep or (c.get("success_status") == "done_creeping")
    # `_error_curve_checks` already classifies a COMPLETED run as `done_diverged`
    # and the comment above it states the policy: a run that finished and wrote
    # valid outputs cannot be repaired by a retry, because the solver is
    # deterministic and the retry reproduces the curve exactly.  This aggregator
    # was throwing that away and collapsing everything to `failed`, which is what
    # made T1_rl_L3n burn a second GPU slot reproducing its own curve.
    # A run is only `failed` here if a check could not complete at all.
    completed = [c for c in checks.values() if c.get("success_status") != "failed"]
    all_completed = bool(checks) and len(completed) == len(checks)
    any_diverged = any(c.get("success_status") == "done_diverged" for c in checks.values())
    diagnostic = bool(spec.get("diagnostic"))
    status = ("done_creeping" if (allok and any_creep) else
              "done" if allok else
              "done_diverged" if all_completed else "failed")
    return {"ok": bool(allok or all_completed), "checks": checks,
            "success_status": status,
            "diverged": any_diverged, "diagnostic_arm": diagnostic,
            "gate_C1_all_pass": all(c.get("gate_C1_tail_le_0", False) for c in checks.values()),
            "reason": ("" if allok else
                       ("completed but diverging; recorded, not retried"
                        + (" (diagnostic arm)" if diagnostic else "") + ": ")) + "; ".join(
                f"{Path(k).parent.name}: {v.get('reason')}"
                for k, v in checks.items() if not v["ok"])}


def validate_outputs_exist(spec: dict) -> dict:
    outs = [Path(o) for o in spec.get("outputs", [])]
    missing = [str(o) for o in outs if not o.exists()]
    return {"ok": not missing, "reason": f"missing: {missing[:3]}" if missing else ""}


_LAST_POPEN: list[Any] = [None]

# A job in either state is finished and must never be re-run.  `done_creeping`
# means the outputs are valid and released, with a recorded convergence caveat.
# `done_diverged` is a COMPLETED run that misses the quality bar.  It is in the
# success set only so the runner stops retrying it: re-running a deterministic
# solver reproduces the same curve, so a quality failure is not a transient.  The
# outputs are kept for inspection and the status is loud.  It does NOT pass the
# anchor gate -- ANCHOR_GATE C1 still requires tail slope <= 0 (C127).
SUCCESS_STATUSES = {"done", "done_creeping", "done_diverged"}

# Refuse to start new work below this much free space.  Chosen against the measured
# footprint: a 500-iteration reconstruction writes ~0.9 GB (of which ~0.65 GB is
# checkpoints), so 25 GB leaves room for the two concurrent slots to finish and for
# a human to intervene, without stopping so early that the disk sits idle.
DISK_FLOOR_GB = float(os.environ.get("CAMPAIGN_DISK_FLOOR_GB", "25"))

# Stages whose jobs write checkpoints and can therefore resume after a SIGTERM.
# Everything else is CASE-ATOMIC: killing it throws the whole case away, so the
# drain path must leave it running instead.  A forward case has no checkpoint --
# stopping the daemon once discarded four in-flight cases at 179-263 of 400 frames.
CHECKPOINTING_STAGES = {"recon_gpu", "recon", "train"}


def is_checkpointing(spec: dict) -> bool:
    if "checkpointed" in (spec or {}):
        return bool(spec["checkpointed"])
    return str((spec or {}).get("stage", "generic")) in CHECKPOINTING_STAGES

VALIDATORS = {
    "recon_gpu": validate_recon_gpu,
    "recon": validate_recon_gpu,
    "forward": validate_outputs_exist,
    "train": validate_outputs_exist,
    "eval": validate_outputs_exist,
    "generic": validate_outputs_exist,
}


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
class Runner:
    def __init__(self, jobs_dir: Path):
        self.dir = Path(jobs_dir).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.queue = self.dir / "queue.jsonl"
        self.state_path = self.dir / "state.json"
        self.log_path = self.dir / "runner.log"
        self.lock_path = self.dir / "runner.lock"
        self.pid_path = self.dir / "runner.pid"
        self.state_lock_path = self.dir / "state.json.lock"
        self._lock_fh = None

    # -- logging / state ---------------------------------------------------
    def log(self, msg: str) -> None:
        line = f"{now_iso()} [{os.getpid()}] {msg}"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, file=sys.stderr, flush=True)

    @contextlib.contextmanager
    def state_transaction(self):
        """Exclusive read-modify-write of state.json across PROCESSES.

        Atomic writes alone are not enough: the daemon and a concurrent
        `--invalidate` / `--enqueue` CLI each did load -> modify -> save, and two
        interleaved transactions lost one side's edit.  That is how the same
        job_id was launched twice into one output directory.  Yields the state
        dict; whatever it contains on exit is written back under the lock.
        """
        self.state_lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.state_lock_path, "a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                st = self.load_state()
                yield st
                self.save_state(st)
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def load_state(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text())
            except json.JSONDecodeError:
                bad = self.state_path.with_suffix(f".corrupt.{int(time.time())}")
                shutil.copy2(self.state_path, bad)
                self.log(f"WARNING state.json unreadable, copied to {bad}")
        return {}

    # Statuses an external command (--cancel / --invalidate) sets deliberately.
    # The daemon must never write over them: it holds a state snapshot read at the
    # top of its loop, so a blind save_state() at the bottom silently undoes any
    # decision made in between.  That race actually happened -- two cancelled jobs
    # were relaunched 6 minutes later and resumed pre-correction checkpoints,
    # producing a result that mixed two different mode bases (C125).
    TERMINAL_EXTERNAL = {"cancelled", "invalid"}

    def commit_state(self, updates: dict) -> dict:
        """Merge `updates` into state under the file lock, re-reading first.

        Entries an external command marked cancelled/invalid are left alone, so a
        cancel issued at any point in the daemon's cycle is authoritative.
        """
        with self.state_transaction() as st:
            for jid, rec in updates.items():
                if st.get(jid, {}).get("status") in self.TERMINAL_EXTERNAL:
                    self.log(f"commit_state: {jid} is "
                             f"{st[jid]['status']} externally -> daemon update dropped")
                    continue
                st[jid] = rec
            return dict(st)

    def save_state(self, st: dict) -> None:
        atomic_write_json(self.state_path, st)

    def load_queue(self) -> dict:
        """Last spec wins for a repeated job_id; the file itself stays append-only."""
        specs: dict[str, dict] = {}
        if not self.queue.exists():
            return specs
        for line in self.queue.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                s = expand_spec_paths(json.loads(line))
            except json.JSONDecodeError:
                self.log(f"WARNING skipping malformed queue line: {line[:120]}")
                continue
            s.setdefault("job_id", make_job_id(s))
            specs[s["job_id"]] = s
        return specs

    # -- locking -----------------------------------------------------------
    def acquire_lock(self) -> bool:
        # "a+" (never "w"): opening for write would truncate the incumbent's
        # PID record before we know whether we can take the lock, so a losing
        # second daemon would erase the running daemon's identity.
        self._lock_fh = open(self.lock_path, "a+")
        try:
            fcntl.flock(self._lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock_fh.close()
            self._lock_fh = None
            return False
        self._lock_fh.seek(0)
        self._lock_fh.truncate(0)          # only now that the lock is ours
        self._lock_fh.write(f"{os.getpid()}\n{socket.gethostname()}\n{now_iso()}\n")
        self._lock_fh.flush()
        self.pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
        return True

    def release_lock(self) -> None:
        if self._lock_fh is not None:
            try:
                fcntl.flock(self._lock_fh, fcntl.LOCK_UN)
                self._lock_fh.close()
            except OSError:
                pass
            self._lock_fh = None
        try:
            if self.pid_path.exists() and self.pid_path.read_text().strip() == str(os.getpid()):
                self.pid_path.unlink()
        except OSError:
            pass

    # -- enqueue -----------------------------------------------------------
    def enqueue(self, specs: list[dict]) -> list[str]:
        ids = []
        existing = self.load_queue()
        with self.queue.open("a", encoding="utf-8") as f:
            for s in specs:
                s.setdefault("stage", "generic")
                s["job_id"] = s.get("job_id") or make_job_id(s)
                s.setdefault("enqueued", now_iso())
                if s["job_id"] in existing:
                    self.log(f"enqueue: {s['job_id']} already queued -> skip (idempotent)")
                    ids.append(s["job_id"])
                    continue
                f.write(json.dumps(s, default=str) + "\n")
                ids.append(s["job_id"])
                self.log(f"enqueue: {s['job_id']} stage={s['stage']} gpu={bool(s.get('gpu'))}")
        return ids

    # -- launching ---------------------------------------------------------
    def _job_dir(self, jid: str) -> Path:
        d = self.dir / jid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def launch(self, spec: dict, st: dict, attempt: int) -> dict:
        jid = spec["job_id"]
        jd = self._job_dir(jid)
        atomic_write_json(jd / "spec.json", spec)
        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in (spec.get("env") or {}).items()})
        thr = int(spec.get("threads", 8))
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env.setdefault(k, str(thr))
        if spec.get("gpu"):
            env.setdefault("CUDA_VISIBLE_DEVICES", str(spec.get("cuda_visible_devices", "0")))
        (jd / "env.json").write_text(json.dumps(
            {k: env[k] for k in sorted(env) if k.startswith(("CUDA", "OMP", "OPENBLAS", "MKL",
                                                             "RPIE", "PYTHON", "NUMEXPR"))},
            indent=1), encoding="utf-8")
        cmd = spec["cmd"]
        if isinstance(cmd, str):
            cmd = ["bash", "-lc", cmd]
        if attempt > 1 and spec.get("resume_flag"):
            cmd = list(cmd) + [str(spec["resume_flag"])]
        out = (jd / f"stdout.{attempt}.log").open("ab")
        err = (jd / f"stderr.{attempt}.log").open("ab")
        cwd = spec.get("cwd") or str(self.dir.parent)
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=out, stderr=err,
                             start_new_session=True)   # survives daemon death
        _LAST_POPEN[0] = p
        rec = dict(st.get(jid, {}))
        rec.update({"status": "running", "pid": p.pid,
                    "pid_start_ticks": pid_start_ticks(p.pid),
                    "host": socket.gethostname(), "started": now_iso(), "ended": None,
                    "attempts": attempt, "last_error": None, "stage": spec.get("stage"),
                    "gpu": bool(spec.get("gpu")), "threads": thr,
                    "cmd": cmd if isinstance(cmd, list) else [cmd], "cwd": cwd})
        self.log(f"launch {jid} attempt={attempt} pid={p.pid} gpu={bool(spec.get('gpu'))}")
        return rec

    def sample_gpu(self, jid: str, pid: int) -> None:
        jd = self._job_dir(jid)
        try:
            q = ("--query-gpu=index,utilization.gpu,memory.used,memory.total")
            g = subprocess.run(["nvidia-smi", q, "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
            a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
            mine = 0
            for line in a.splitlines():
                parts = [c.strip() for c in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                    mine = int(parts[1])
            with (jd / "gpu_samples.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"t": now_iso(), "gpus": g.splitlines(),
                                    "this_pid_mib": mine}) + "\n")
        except Exception:
            pass

    def finish(self, spec: dict, rec: dict, rc: int) -> dict:
        jid = spec["job_id"]
        rec["ended"] = now_iso()
        rec["returncode"] = rc
        validator = VALIDATORS.get(str(spec.get("stage", "generic")), validate_outputs_exist)
        try:
            v = validator(spec) if rc == 0 else {"ok": False, "reason": f"exit code {rc}"}
        except Exception as exc:
            v = {"ok": False, "reason": f"validator error: {exc}"}
        rec["validation"] = v
        rec["output_hash"] = {str(o): file_digest(Path(o)) for o in spec.get("outputs", [])}
        if v.get("ok"):
            rec["status"] = v.get("success_status", "done")
            rec["last_error"] = None
            if rec["status"] == "done_creeping":
                rec["note"] = ("error tail creeps upward but does not run away; outputs "
                               "released to the evaluator. ANCHOR_GATE C1 still FAILS.")
            self.log(f"{rec['status']} {jid} rc={rc}")
        else:
            rec["status"] = "failed"
            rec["last_error"] = v.get("reason", "validation failed")
            self.log(f"FAILED {jid} rc={rc}: {rec['last_error']}")
        atomic_write_json(self._job_dir(jid) / "result.json", {"spec": spec, "record": rec})
        return rec

    # -- daemon ------------------------------------------------------------
    def daemon(self, gpu_slots: int = 2, cpu_threads: int = 96, poll: float = 5.0,
               max_attempts: int = 2, once: bool = False, idle_exit: float = 0.0) -> int:
        if not self.acquire_lock():
            held = self.lock_path.read_text().splitlines()[:1]
            print(f"another runner holds {self.lock_path} (pid {held}); refusing to start")
            return 3
        stop = {"flag": False}

        def _sig(signum, frame):
            stop["flag"] = True
            self.log(f"signal {signum}: draining -- children get SIGTERM so they checkpoint")
        signal.signal(signal.SIGTERM, _sig)
        signal.signal(signal.SIGINT, _sig)

        self.log(f"daemon start gpu_slots={gpu_slots} cpu_threads={cpu_threads} poll={poll}")
        running: dict[str, dict] = {}          # job_id -> {"proc": Popen|None, "rec": rec}
        idle_since = None
        try:
            while True:
                specs = self.load_queue()
                st = self.load_state()

                # 1. reclaim jobs marked running from a previous daemon life
                _reclaimed: dict = {}
                for jid, rec in list(st.items()):
                    if rec.get("status") != "running" or jid in running:
                        continue
                    if pid_alive(rec.get("pid"), rec.get("pid_start_ticks")):
                        self.log(f"reclaim {jid}: pid {rec['pid']} still alive -> adopting "
                                 f"(no restart, no duplicate)")
                        running[jid] = {"proc": None, "rec": rec}
                    else:
                        rec["status"] = "interrupted"
                        rec["ended"] = now_iso()
                        rec["last_error"] = "daemon or job died while running"
                        self.log(f"reclaim {jid}: pid {rec.get('pid')} gone -> interrupted "
                                 f"(will retry with --resume)")
                        st[jid] = rec
                        _reclaimed[jid] = rec
                if _reclaimed:
                    st = self.commit_state(_reclaimed)

                # 2. harvest finished
                for jid in list(running):
                    ent = running[jid]
                    proc, rec = ent["proc"], ent["rec"]
                    if proc is not None:
                        rc = proc.poll()
                        alive = rc is None
                    else:
                        alive = pid_alive(rec.get("pid"), rec.get("pid_start_ticks"))
                        rc = None if alive else 0     # adopted: infer from validation
                    if alive:
                        if rec.get("gpu"):
                            self.sample_gpu(jid, rec["pid"])
                        continue
                    spec = specs.get(jid, {"job_id": jid, "stage": rec.get("stage", "generic"),
                                           "outputs": []})
                    _fin = self.finish(spec, rec, int(rc if rc is not None else 0))
                    self.commit_state({jid: _fin})
                    # PRUNE ON COMPLETION (C204).  Post-hoc pruning only helps when
                    # someone invokes it; the write rate is unchanged, so recovered space
                    # is re-consumed by the next runs.  Holding ~4 checkpoints per run
                    # instead of 22 is roughly a 5x cut in resident cost.  Safe because
                    # error_curve is cumulative and complete in the final checkpoint, so
                    # the terminal-divergence diagnostic survives; PNGs are never touched.
                    if _fin.get("status") in SUCCESS_STATUSES:
                        self._prune_outputs(spec)
                    running.pop(jid)

                # 3. schedule
                gpu_slots, cpu_threads = self._live_limits(gpu_slots, cpu_threads)
                st = self.load_state()
                used_gpu = sum(1 for j in running if st.get(j, {}).get("gpu"))
                used_thr = sum(int(st.get(j, {}).get("threads", 0)) for j in running)
                ready = []
                for jid, spec in specs.items():
                    rec = st.get(jid, {})
                    status = rec.get("status", "pending")
                    if status in SUCCESS_STATUSES or status in {"running", "invalid", "cancelled"}:
                        continue
                    if status in {"failed", "interrupted"} and int(rec.get("attempts", 0)) >= max_attempts:
                        continue
                    deps = spec.get("depends_on") or []
                    if any(st.get(d, {}).get("status") not in SUCCESS_STATUSES for d in deps):
                        continue
                    ready.append((int(spec.get("priority", 100)), jid, spec))
                ready.sort(key=lambda t: (t[0], t[1]))

                _sched_updates: dict = {}   # launched AND adopted-as-done
                _disk_warned = False
                for _, jid, spec in ready:
                    if stop["flag"]:
                        break
                    # re-read this one job's status right before launching: `ready`
                    # was built from a snapshot and a cancel may have landed since
                    fresh = self.load_state().get(jid, {}).get("status")
                    if fresh in self.TERMINAL_EXTERNAL:
                        self.log(f"skip {jid}: {fresh} since the scheduling snapshot")
                        continue
                    # OUTPUT-DIRECTORY EXCLUSION.  Two different job_ids can name the
                    # same out_root -- e.g. a config edited in place gives a new digest
                    # and therefore a new id, while the old id still points at the same
                    # directory.  Both then run and interleave checkpoints into one
                    # tree, which is exactly what happened to V1/star/mm130: two ids
                    # ran 1.7 h each into one directory and the output was a mixture of
                    # two solver states (C151).  A job_id lock is not enough; the
                    # OUTPUT is the resource that must be exclusive.
                    # DISK GUARD.  A forward job that runs out of disk fails cleanly,
                    # but a reconstruction that fills the disk mid-checkpoint can leave
                    # a reconstruction.h5 that still OPENS and is silently truncated --
                    # a far worse failure than not starting.  Refuse to launch below
                    # the floor and say so once per pass (C169).
                    free_gb = shutil.disk_usage(str(self.dir)).free / 1e9
                    if free_gb < DISK_FLOOR_GB:
                        if not _disk_warned:
                            self.log(f"HOLDING all launches: {free_gb:.1f} GB free "
                                     f"< {DISK_FLOOR_GB} GB floor. Free space or lower "
                                     f"DISK_FLOOR_GB; running jobs are left alone.")
                            _disk_warned = True
                        break
                    # Compare exact output PATHS, not their parent directories: several
                    # unrelated jobs may legitimately write different files into one
                    # directory, and clashing on the parent deadlocks them.  The real
                    # hazard is two ids naming the SAME artefact, which is what the two
                    # mm130 identities did.
                    my_out = {str(Path(o)) for o in spec.get("outputs", [])}
                    clash = None
                    for ojid in running:
                        if my_out & {str(Path(o)) for o in specs.get(ojid, {}).get("outputs", [])}:
                            clash = ojid
                            break
                    if clash:
                        self.log(f"defer {jid}: output directory already held by {clash}")
                        continue
                    need_gpu = bool(spec.get("gpu"))
                    thr = int(spec.get("threads", 8))
                    if need_gpu and used_gpu >= gpu_slots:
                        continue
                    if used_thr + thr > cpu_threads:
                        continue
                    prev = st.get(jid, {})
                    # Skip-completed guard.  Protocol item 5 -- success is decided by
                    # OUTPUT VALIDATION -- outranks the dead-PID retry rule, so this
                    # check runs for every status, `interrupted` and `failed` included.
                    # A job that finished but whose completion was never recorded
                    # (daemon killed between the child's exit and the state write)
                    # must be adopted as done, not re-executed.
                    validator = VALIDATORS.get(str(spec.get("stage", "generic")), validate_outputs_exist)
                    if spec.get("outputs"):
                        try:
                            v = validator(spec)
                        except Exception:
                            v = {"ok": False}
                        if v.get("ok"):
                            note = {"interrupted": "completed before the crash; "
                                                   "recovered by output validation",
                                    "failed": "declared outputs valid despite the recorded "
                                              "failure; adopted per protocol item 5"
                                    }.get(prev.get("status"), "pre-existing valid outputs")
                            st[jid] = {**prev, "status": v.get("success_status", "done"),
                                       "validation": v,
                                       "ended": prev.get("ended") or now_iso(), "note": note,
                                       "last_error": None,
                                       "output_hash": {str(o): file_digest(Path(o))
                                                       for o in spec.get("outputs", [])},
                                       "attempts": int(prev.get("attempts", 0)),
                                       "stage": spec.get("stage"), "gpu": need_gpu, "threads": thr}
                            self.log(f"skip {jid}: outputs already valid ({note})")
                            _sched_updates[jid] = st[jid]   # commit the adopted status
                            continue
                    attempt = int(prev.get("attempts", 0)) + 1
                    rec = self.launch(spec, st, attempt)
                    st[jid] = rec
                    running[jid] = {"proc": None, "rec": rec}
                    # keep the Popen so we can poll it precisely
                    running[jid]["proc"] = _LAST_POPEN[0]
                    _sched_updates[jid] = st[jid]
                    used_gpu += 1 if need_gpu else 0
                    used_thr += thr
                if _sched_updates:
                    self.commit_state(_sched_updates)

                if stop["flag"]:
                    for jid, ent in running.items():
                        pid = ent["rec"].get("pid")
                        if not pid_alive(pid, ent["rec"].get("pid_start_ticks")):
                            continue
                        if is_checkpointing(specs.get(jid, {})):
                            self.log(f"SIGTERM -> {jid} pid {pid} (checkpoint then exit)")
                            try:
                                os.kill(pid, signal.SIGTERM)
                            except OSError:
                                pass
                        else:
                            # case-atomic: leave it running.  It stays `running` in
                            # state.json and the next daemon adopts it by PID +
                            # /proc start-ticks, exactly as after a crash.
                            self.log(f"LEAVE RUNNING -> {jid} pid {pid} (stage "
                                     f"{specs.get(jid, {}).get('stage')} has no checkpoint; "
                                     f"killing it would discard the whole case)")
                    break

                if once:
                    break
                if not running and not ready:
                    idle_since = idle_since or time.time()
                    if idle_exit > 0 and (time.time() - idle_since) > idle_exit:
                        self.log("idle timeout -> exiting")
                        break
                else:
                    idle_since = None
                time.sleep(poll)
        finally:
            self.log("daemon stop")
            self.release_lock()
        return 0

    # -- maintenance -------------------------------------------------------
    def invalidate(self, stage: str | None, job_id: str | None, reason: str) -> int:
        specs = self.load_queue()
        with self.state_transaction() as st:
            return self._invalidate_locked(st, specs, stage, job_id, reason)

    def _live_limits(self, gpu_slots: int, cpu_threads: int) -> tuple[int, int]:
        """Re-read jobs/limits.json each poll so resources can be retuned WITHOUT a
        restart.  Restarting to change slots costs every checkpointing job its
        progress since its last checkpoint, which is a bad reason to lose work.
        Missing or malformed file -> keep the current values."""
        f = self.dir / "limits.json"
        try:
            mtime = f.stat().st_mtime
        except OSError:
            return gpu_slots, cpu_threads
        if getattr(self, "_limits_mtime", None) == mtime:
            return getattr(self, "_limits_gpu", gpu_slots), getattr(self, "_limits_thr", cpu_threads)
        try:
            d = json.loads(f.read_text())
            g = int(d.get("gpu_slots", gpu_slots))
            t = int(d.get("cpu_threads", cpu_threads))
            if not (1 <= g <= 64 and 1 <= t <= 1024):
                raise ValueError(f"out of range: gpu_slots={g} cpu_threads={t}")
        except Exception as exc:
            self.log(f"limits.json ignored ({exc})")
            self._limits_mtime = mtime
            return gpu_slots, cpu_threads
        if (g, t) != (getattr(self, "_limits_gpu", None), getattr(self, "_limits_thr", None)):
            self.log(f"limits.json applied: gpu_slots={g} cpu_threads={t}")
        self._limits_mtime, self._limits_gpu, self._limits_thr = mtime, g, t
        return g, t

    def _prune_outputs(self, spec: dict) -> None:
        """Drop non-essential state.npz from a finished job's outputs.

        Keeps every PNG, and keeps state at iter 0, iter 25, the run's own selection
        checkpoint, the residual argmin (nearest checkpoint) and the last iteration.
        Runs the same tool used manually so there is one implementation of the rule.
        """
        import subprocess
        roots = sorted({str(Path(o).parent.parent) for o in spec.get("outputs", [])})
        if not roots:
            return
        tool = self.dir / "prune_checkpoints.py"
        if not tool.exists():
            return
        # Score first, or the pruner correctly refuses every run: it requires
        # transmission_curve.json as proof the numbers were extracted before the
        # intermediate states go.  make_transmission_curve.py is POST HOC by
        # construction -- it reads saved checkpoints from outside the solver, which
        # never has access to truth.  Calling it from the scheduler AFTER a run has
        # finished keeps that boundary: ground truth still cannot reach any
        # reconstruction, checkpoint selection or hyperparameter.
        scorer = self.dir / "make_transmission_curve.py"
        if scorer.exists():
            for o in spec.get("outputs", []):
                d = str(Path(o).parent)
                if Path(d, "reconstruction.h5").exists() and \
                        not Path(d, "transmission_curve.json").exists():
                    try:
                        subprocess.run([sys.executable, str(scorer), d],
                                       capture_output=True, text=True, timeout=1800)
                    except Exception:
                        pass
        try:
            r = subprocess.run([sys.executable, str(tool), "--roots", *roots, "--apply"],
                               capture_output=True, text=True, timeout=1800)
            first = (r.stdout or "").strip().splitlines()
            if first:
                self.log(f"prune {spec.get('name','?')}: {first[0]}")
        except Exception as exc:
            self.log(f"prune {spec.get('name','?')} skipped: {str(exc)[:80]}")

    def cancel(self, stage: str | None, job_id: str | None,
               name_match: str | None, reason: str) -> int:
        """Mark matching jobs `cancelled` so the daemon never schedules them.

        Unlike --invalidate this does NOT enqueue a new revision and does NOT move
        any output aside.  Already-successful jobs are left alone; a RUNNING job is
        refused (stop it first) so we never orphan a live process.
        """
        with self.state_transaction() as st:
            specs = self.load_queue()
            n = 0
            for jid, spec in specs.items():
                if job_id and jid != job_id:
                    continue
                if stage and spec.get("stage") != stage:
                    continue
                if name_match and name_match not in jid:
                    continue
                rec = st.get(jid, {})
                status = rec.get("status", "pending")
                if status in SUCCESS_STATUSES or status == "cancelled":
                    continue
                if status == "running":
                    self.log(f"cancel {jid}: SKIPPED (running; stop it first)")
                    continue
                rec.update({"status": "cancelled", "last_error": reason,
                            "cancelled_at": now_iso()})
                st[jid] = rec
                n += 1
            self.log(f"cancelled {n} job(s): {reason}")
            return n

    def _invalidate_locked(self, st, specs, stage, job_id, reason) -> int:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        n = 0
        for jid, spec in specs.items():
            if job_id and jid != job_id:
                continue
            if stage and spec.get("stage") != stage:
                continue
            rec = st.get(jid, {})
            for o in spec.get("outputs", []):
                p = Path(o)
                root = p if p.is_dir() else p.parent
                if root.exists():
                    dest = root.parent / f"_invalid_{ts}" / root.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        shutil.move(str(root), str(dest))
                        self.log(f"invalidate {jid}: moved {root} -> {dest}")
            rec.update({"status": "invalid", "last_error": reason,
                        "invalidated_at": now_iso(), "invalid_dir": f"_invalid_{ts}"})
            st[jid] = rec
            new = dict(spec)
            new["revision"] = int(spec.get("revision", 0)) + 1
            new.pop("job_id", None)
            new["job_id"] = make_job_id(new)
            new["invalidates"] = jid
            new["reason"] = reason
            self.enqueue([new])
            n += 1
        self.log(f"invalidated {n} job(s): {reason}")
        return n

    def reset_failed(self) -> int:
        n = 0
        with self.state_transaction() as st:
            for jid, rec in st.items():
                if rec.get("status") in {"failed", "interrupted"}:
                    rec["status"] = "pending"
                    rec["attempts"] = 0
                    n += 1
        return n

    def stop_daemon(self) -> int:
        if not self.pid_path.exists():
            print("no runner.pid; daemon not running")
            return 1
        pid = int(self.pid_path.read_text().strip())
        if not pid_alive(pid):
            print(f"runner pid {pid} not alive; clearing pid file")
            self.pid_path.unlink(missing_ok=True)
            return 1
        os.kill(pid, signal.SIGTERM)      # by PID -- never `pkill -f` (c01 self-kill incident)
        print(f"SIGTERM sent to runner pid {pid}")
        return 0

    def wait_for_atomic_jobs(self, poll: float = 10.0, timeout: float = 7200.0) -> int:
        """Block until every running case-atomic job has finished.

        A forward case cannot resume, so abandoning one at frame 250 of 400 throws
        the case away.  After --stop the daemon leaves such jobs running (they are
        adopted by the next daemon); --drain simply waits for them here so the
        caller knows when it is safe to change inputs or restart.
        """
        import time as _t
        t0 = _t.time()
        while _t.time() - t0 < timeout:
            specs, st = self.load_queue(), self.load_state()
            live = [j for j, rec in st.items()
                    if rec.get("status") == "running"
                    and not is_checkpointing(specs.get(j, {}))
                    and pid_alive(rec.get("pid"), rec.get("pid_start_ticks"))]
            if not live:
                print("drain: no case-atomic jobs left running")
                return 0
            print(f"drain: waiting on {len(live)} case-atomic job(s): "
                  f"{', '.join(specs.get(j, {}).get('name', j) for j in live[:4])}"
                  f"{' ...' if len(live) > 4 else ''}", flush=True)
            _t.sleep(poll)
        print("drain: timed out; jobs still running")
        return 1

    def status(self, as_json: bool = False) -> int:
        specs = self.load_queue()
        st = self.load_state()
        rows = []
        for jid, spec in specs.items():
            r = st.get(jid, {})
            rows.append({
                "job_id": jid, "stage": spec.get("stage"),
                "status": r.get("status", "pending"), "att": r.get("attempts", 0),
                "pid": r.get("pid") if r.get("status") == "running" else "",
                "alive": ("Y" if pid_alive(r.get("pid"), r.get("pid_start_ticks")) else "n")
                         if r.get("status") == "running" else "",
                "gpu": "Y" if spec.get("gpu") else "",
                "started": (r.get("started") or "")[:19],
                "ended": (r.get("ended") or "")[:19],
                "note": (r.get("last_error") or r.get("note") or "")[:52],
            })
        if as_json:
            print(json.dumps({"jobs": rows, "runner_pid":
                              int(self.pid_path.read_text()) if self.pid_path.exists() else None},
                             indent=1))
            return 0
        w = [46, 10, 11, 4, 8, 5, 3, 19, 19, 52]
        hdr = ["job_id", "stage", "status", "att", "pid", "alive", "gpu", "started", "ended", "note"]
        print(" ".join(h.ljust(x) for h, x in zip(hdr, w)))
        print("-" * (sum(w) + len(w)))
        for r in sorted(rows, key=lambda d: (d["status"], d["job_id"])):
            print(" ".join(str(r[h]).ljust(x)[:x] for h, x in zip(hdr, w)))
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        rp = int(self.pid_path.read_text()) if self.pid_path.exists() else None
        print("-" * (sum(w) + len(w)))
        print(f"total {len(rows)}   " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())) +
              f"   runner_pid={rp} ({'alive' if pid_alive(rp) else 'not running'})")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="PtychoLab campaign execution manager")
    ap.add_argument("--campaign", default=None,
                    help="campaign id (resolved under campaigns/<cid>/jobs); "
                         "defaults to the directory containing this script")
    ap.add_argument("--jobs-dir", type=Path, default=None)
    ap.add_argument("--enqueue", type=Path, default=None, help="jsonl file of job specs")
    ap.add_argument("--daemon", action="store_true")
    ap.add_argument("--once", action="store_true", help="one scheduling pass, then exit")
    ap.add_argument("--gpu-slots", type=int, default=2)
    ap.add_argument("--cpu-threads", type=int, default=96)
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--idle-exit", type=float, default=0.0,
                    help="exit after N idle seconds (0 = run forever)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--drain", action="store_true",
                    help="with --stop: wait for case-atomic jobs (forward) to finish before "
                         "the daemon exits, instead of leaving them orphaned")
    ap.add_argument("--invalidate", action="store_true",
                    help="output is wrong: mark invalid, move it aside, queue a new revision")
    ap.add_argument("--cancel", action="store_true",
                    help="do not run these jobs at all: mark cancelled, no re-enqueue")
    ap.add_argument("--name-match", default=None,
                    help="with --cancel: substring match against the job id")
    ap.add_argument("--stage", default=None)
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--reason", default="unspecified")
    ap.add_argument("--reset-failed", action="store_true")
    a = ap.parse_args()

    if a.jobs_dir is not None:
        jobs_dir = a.jobs_dir
    elif a.campaign:
        here = Path(__file__).resolve()
        root = here.parents[2]                      # .../campaigns
        jobs_dir = root / a.campaign / "jobs"
    else:
        jobs_dir = Path(__file__).resolve().parent
    r = Runner(jobs_dir)

    if a.enqueue:
        specs = [expand_spec_paths(json.loads(l)) for l in Path(a.enqueue).read_text().splitlines()
                 if l.strip() and not l.strip().startswith("#")]
        ids = r.enqueue(specs)
        print("\n".join(ids))
        return 0
    if a.stop:
        rc = r.stop_daemon()
        if a.drain:
            rc = r.wait_for_atomic_jobs()
        return rc
    if a.reset_failed:
        print(f"reset {r.reset_failed()} job(s) to pending")
        return 0
    if a.cancel:
        return 0 if r.cancel(a.stage, a.job_id, a.name_match, a.reason) >= 0 else 1
    if a.invalidate:
        r.invalidate(a.stage, a.job_id, a.reason)
        return 0
    if a.status:
        return r.status(a.json)
    if a.daemon or a.once:
        return r.daemon(a.gpu_slots, a.cpu_threads, a.poll, a.max_attempts,
                        once=a.once, idle_exit=a.idle_exit)
    return r.status(a.json)


if __name__ == "__main__":
    raise SystemExit(main())
