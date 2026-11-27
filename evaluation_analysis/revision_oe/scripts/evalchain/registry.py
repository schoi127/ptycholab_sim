"""Registry of the values reported in the revised paper (results_registry.json).

Each entry stores the unrounded value under a stable key (e.g. 'regression.S2.seed1.rmse_circ_rad') with
its unit, the number n of realizations or pairs behind it, the data class (exploratory, confirmatory or
merged), the reconstruction engine, the producing script and its input/output tables, and the date.
Changing an existing key requires ``update=True`` and is recorded in ``change_log``.
"""
from pathlib import Path
import datetime
import json
import math
import os
import tempfile

from .paths import ANALYSIS

REGISTRY = ANALYSIS / 'results_registry.json'
DATA_CLASSES = ('exploratory', 'confirmatory', 'merged')
ENGINES = ('A100-cupy', 'MAC-shim', 'mixed', 'none')
FIELDS = ('key', 'value', 'unit', 'n', 'data_class', 'engine', 'source_script', 'source_files', 'date')
EXPLORATORY_LABEL = 'exploratory (already-seen data)'


def empty_registry():
    return dict(schema_version='1.0',
                description='Registry of revised numbers for OE 620308 revision_1. Written only through '
                            'scripts/analysis/evalchain/registry.py::register().',
                fields=dict(key='stable identifier', value='unrounded value', unit='unit string',
                            n='number of realizations or pairs (null if not applicable)',
                            data_class='exploratory | confirmatory | merged',
                            engine='A100-cupy | MAC-shim | mixed | none',
                            source_script='script path', source_files='list of table/array paths',
                            date='ISO date', estimator_id='optional id from 01_prereg/estimators.json',
                            label='optional; exploratory entries carry "exploratory (already-seen data)"',
                            note='optional'),
                allowed=dict(data_class=list(DATA_CLASSES), engine=list(ENGINES)),
                entries={}, change_log=[])


def load(path=REGISTRY):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else empty_registry()


def _clean(v):
    if hasattr(v, 'item'):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _write(reg, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix='.registry_', suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(reg, f, ensure_ascii=False, indent=1, allow_nan=False); f.write('\n')
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def register(key, value, unit, n, data_class, engine, source_script, source_files, date=None, estimator_id=None,
             label=None, note=None, update=False, path=REGISTRY, _reg=None):
    """Register one value and return the entry; with ``_reg`` (a loaded registry) nothing is written yet."""
    if data_class not in DATA_CLASSES:
        raise ValueError(f'data_class must be one of {DATA_CLASSES}')
    if engine not in ENGINES:
        raise ValueError(f'engine must be one of {ENGINES}')
    if not key or not isinstance(key, str):
        raise ValueError('key must be a non-empty string')
    if isinstance(source_files, (str, Path)):
        source_files = [source_files]
    entry = dict(key=key, value=_clean(value), unit=unit, n=_clean(n), data_class=data_class, engine=engine,
                 source_script=str(source_script), source_files=[str(s) for s in source_files],
                 date=date or datetime.date.today().isoformat())
    if estimator_id:
        entry['estimator_id'] = estimator_id
    if label is None and data_class == 'exploratory':
        label = EXPLORATORY_LABEL
    if label:
        entry['label'] = label
    if note:
        entry['note'] = note
    reg = load(path) if _reg is None else _reg
    old = reg['entries'].get(key)
    if old is not None and old != entry:
        changed = {k: (old.get(k), entry.get(k)) for k in set(old) | set(entry) if old.get(k) != entry.get(k) and k != 'date'}
        if changed:
            if not update:
                raise KeyError(f'registry key {key!r} exists with different content {sorted(changed)}; pass update=True')
            reg['change_log'].append(dict(key=key, date=entry['date'], changed={k: dict(old=a, new=b) for k, (a, b) in changed.items()}))
    reg['entries'][key] = entry
    if _reg is None:
        _write(reg, path)
    return entry


def register_many(entries, update=False, path=REGISTRY):
    """Register a list of keyword dicts and write the file once."""
    reg = load(path)
    out = [register(**e, update=update, path=path, _reg=reg) for e in entries]
    _write(reg, path)
    return out


def get(key, path=REGISTRY):
    return load(path)['entries'][key]


def init(path=REGISTRY, overwrite=False):
    """Create an empty registry file; an existing file is kept unless ``overwrite`` is set."""
    path = Path(path)
    if path.exists() and not overwrite:
        return False
    _write(empty_registry(), path)
    return True
