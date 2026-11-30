"""Shared helpers of the phantom and angular-series rank analyses.

Rank classes of FRC crossings, their display, mid-ranks and Spearman rho, the coherence length,
CSV input/output and consistency checks against previously reported numbers.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import csv
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalchain as ec  # noqa: E402

# spurious floating-point flags of some BLAS builds
warnings.filterwarnings('ignore', message='.*encountered in matmul')

LABEL = 'exploratory (first-analysis data)'
OUT = ec.ANALYSIS / 'phantom-rank'
FRAGMENT = OUT / 'registry_fragment.json'
ENGINE = 'A100-cupy'           # all first-analysis reconstructions used here
LAMBDA0_NM = 0.1340370         # nm, 9.25 keV


def xi_nm(fwhm_urad):
    """Gaussian rms coherence length in nm, xi = lambda0 / (2 pi sigma_theta) = 0.3748 lambda0 / FWHM."""
    sigma = float(fwhm_urad) * 1e-6 / (2 * np.sqrt(2 * np.log(2)))
    return LAMBDA0_NM / (2 * np.pi * sigma)


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader()
        for r in rows:
            w.writerow({k: ('' if r.get(k) is None else (repr(float(r[k])) if isinstance(r[k], (float, np.floating)) else r[k])) for k in fields})
    return path


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def sha16(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def crossing_fields(c, eligible=True, prefix=''):
    """Flatten one ``cutoff_from_curve`` result and add its rank class (numeric / S / L / U)."""
    st = c['status']
    return {prefix + 'nm': c['full_period_nm'] if eligible else None,
            prefix + 'status': st if eligible else 'not_eligible',
            prefix + 'rank_class': ec.RANK_CLASS[st] if eligible else 'U',
            prefix + 'bound_nm': c['bound_full_period_nm'] if eligible else None,
            prefix + 'reentry': bool(c['sustained_reentry_after_cutoff'])}


def display_crossing(nm, rank_class, bound_nm, reentry=False):
    """Display form: integer nm, '< bound' for S, text for L and U; a dagger marks re-entry above the threshold."""
    if rank_class == 'numeric':
        s = f'{float(nm):.0f}'
    elif rank_class == 'S':
        s = f'<{float(bound_nm):.0f}' if bound_nm not in (None, '') else '<end ring'
    elif rank_class == 'L':
        s = 'no supported band'
    else:
        s = 'U'
    return s + ('†' if reentry and rank_class == 'numeric' else '')


def rank_with_classes(values, classes):
    """Mid-ranks of crossings with S below and L above every number; U must be removed first."""
    from scipy.stats import rankdata
    key = []
    for v, c in zip(values, classes):
        if c == 'U':
            raise ValueError('U must be excluded before ranking')
        key.append(-np.inf if c == 'S' else (np.inf if c == 'L' else float(v)))
    return rankdata(np.array(key), method='average')


def spearman(x, y_rank_or_values):
    """Spearman rho as the Pearson correlation of mid-ranks (ties allowed); nan if a variable is constant."""
    from scipy.stats import rankdata
    rx = rankdata(np.asarray(x, float), method='average'); ry = rankdata(np.asarray(y_rank_or_values, float), method='average')
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float('nan')
    return float(np.corrcoef(rx, ry)[0, 1])


class Checks:
    """Consistency checks against numbers of the first analysis or the submitted manuscript."""

    def __init__(self):
        self.rows = []

    def num(self, item, quantity, recorded, reproduced, tol, source, kind='abs'):
        if recorded in (None, '') and reproduced in (None, ''):
            ok = True; diff = None
        elif recorded in (None, '') or reproduced in (None, ''):
            ok = False; diff = None
        else:
            diff = abs(float(recorded) - float(reproduced)); ok = bool(diff <= tol)
        self.rows.append(dict(item=item, quantity=quantity, recorded=recorded, reproduced=reproduced, abs_diff=diff,
                              tolerance=tol, passed=ok, recorded_source=str(source), label=LABEL))
        return ok

    def text(self, item, quantity, recorded, reproduced, source):
        ok = str(recorded) == str(reproduced)
        self.rows.append(dict(item=item, quantity=quantity, recorded=recorded, reproduced=reproduced, abs_diff=None,
                              tolerance='exact', passed=ok, recorded_source=str(source), label=LABEL))
        return ok

    @property
    def failed(self):
        return [r for r in self.rows if not r['passed']]
