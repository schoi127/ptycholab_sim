"""Shared helpers of coherence_table.py and gt_only_quantities.py (output paths, CSV writer, registry).

Reported values of these two scripts go to coherence/registry_fragment.json, a separate file with
the same format as evalchain.registry.
"""
from pathlib import Path
import csv
import hashlib
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalchain as ec  # noqa: E402

OUT = ec.ANALYSIS / 'coherence'
FRAGMENT = OUT / 'registry_fragment.json'
ARRAYS = ec.C04 / '60_eval' / 'gt_only_20261111'
FWD_CORE = ec.paths.SIM_ROOT / 'core' / 'batey_lmj_ptycho_forward_benchmark_v6_sweep.py'
C02_MODES = ec.paths.SIM_ROOT / 'campaigns' / 'c02_batey930_20260907' / '00_geometry' / 'mode_count_crosscheck.json'
FWD = ec.C03 / '20_forward'
LABEL = 'exploratory (first-analysis data)'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader()
        for r in rows:
            w.writerow({k: ('' if r.get(k) is None else r.get(k)) for k in fields})
    return path


class Fragment:
    """Registry entries of one script, written to the fragment file at once.

    A re-run replaces the keys of the same script; changed values are logged in change_log.
    """

    def __init__(self, script):
        self.script = str(script); self.entries = []

    def add(self, key, value, unit, source_files, n=None, estimator_id=None, note=None):
        self.entries.append(dict(key=key, value=value, unit=unit, n=n, data_class='exploratory', engine='none',
                                 source_script=self.script, source_files=source_files, estimator_id=estimator_id,
                                 label=LABEL, note=note))

    def write(self):
        OUT.mkdir(parents=True, exist_ok=True)
        if not FRAGMENT.exists():
            ec.registry.init(FRAGMENT)
        ec.registry.register_many(self.entries, update=True, path=FRAGMENT)
        return len(self.entries)
