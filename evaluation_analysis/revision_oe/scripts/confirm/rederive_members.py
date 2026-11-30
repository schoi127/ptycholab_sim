#!/usr/bin/env python3
"""Units table of the revision's confirmatory evaluation: membership and fixed order of the realizations.

One row per reconstruction of the first analysis (September data) and of the new realizations (campaign c04),
built from the run manifests, the return folders and checksum ledgers, the forward and reconstruction
configurations (YAML) and the two record lists of the first analysis.  A unit is classified from its
configurations: the forward settings select the condition, the counts seed selects the series and the round.

  build(...)                         -> dict(rows=[...], problems=[...], inputs={...})
  layer_sets(rows, cond, metric)     -> {'merged', 'expl', 'conf', 'mac'}: members in fixed order
  width_members(rows, layer, metric) -> {width: [rows]} for the 13 angular widths
  diff_units(mine, other_rows)       -> row-by-row comparison with another units table

Run: rederive_members.py --out <folder> [--server-manifest <run_manifest.csv>]
"""
import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import yaml

sys.dont_write_bytecode = True

_REPO = Path(__file__).resolve().parents[4]
SIM_ROOT = os.environ.setdefault('PTYCHOLAB_SIM_ROOT', str(_REPO / 'simulation_reconstruction')).rstrip('/')
CAMPAIGNS = SIM_ROOT + '/campaigns'
C04_DEFAULT = CAMPAIGNS + '/c04_oe_revision_20261111'
C03_DEFAULT = CAMPAIGNS + '/c03_930nm_validation_20260910'
PAPER = os.environ.setdefault('PTYCHO_PAPER_ROOT', str(_REPO / 'evaluation_analysis')).rstrip('/')
INVENTORY = PAPER + '/local_frc_study/20260923-064349/metadata/run_inventory.json'
CONTROLS = PAPER + '/_workspace/analysis_final_reference_20260929/revision_2/reports/recommended_controls.json'
T_CUT = '2026-11-25T18:00:00+09:00'            # cut-off of the queue; jobs/queue_clock.json overrides it
T_NOMINAL = '2026-11-18T18:00:00+09:00'        # nominal end of the campaign
ROLES = ('full', 'even', 'odd')
DATASET_ROLE = {'h5_full': 'full', 'h5_half_A': 'even', 'h5_half_B': 'odd'}
STAT_STAGES = ('P1a', 'P1b', 'P1c', 'P3', 'P4', 'P5')
P2_STAGES = ('P2a', 'P2b', 'P2c', 'P2d', 'P2e')
RNG_SEED_SEPT = 20260991                       # drift and roughness seed of the first-analysis simulations
NEW_DIGITS = (3, 4, 5, 6, 8, 9, 1, 0)          # leading digit of the counts seed for new rounds 1..8 (7 is pseedB)
QE_LEVEL = {0.746298: 'std', 0.23887: 'lo'}    # detector_qe of the first-analysis forward configurations
WIDTHS_13 = (30.0, 45.0, 60.0, 75.0, 90.0, 105.0, 120.0, 135.0, 150.0, 165.0, 181.818, 200.0, 220.0)
# condition numbers, keyed by the first-analysis record that defines the condition
COND_OF_ARM = {'cc_S2_offset_d120_mid': 1, 'cc_S3_offset_d182_lo': 2, 'b30_N1_cells_d120_mid': 16,
               'b30_N2_curves_d120_mid': 17, 'b30_star_d120_mid': 18}
COND_OF_CONTROL = {'d120': 1, 'd182lo': 2, 'd182': 3, 'd150': 4, 'd150lo': 5, 'd030': 6, 'd045': 7, 'd060': 8, 'd075': 9,
                   'd090': 10, 'd105': 11, 'd135': 12, 'd165': 13, 'd200': 14, 'd220': 15}
COND_KEY = {1: 'ref', 2: 'widelo', 3: 'd182', 4: 'd150', 5: 'd150lo', 6: 'd030', 7: 'd045', 8: 'd060', 9: 'd075', 10: 'd090',
            11: 'd105', 12: 'd135', 13: 'd165', 14: 'd200', 15: 'd220', 16: 'cellular', 17: 'curvilinear', 18: 'extstar', 19: 'P5'}
ARM_NAME = {'cc_S2_offset_d120_mid': 'S2', 'cc_S3_offset_d182_lo': 'S3', 'b30_N1_cells_d120_mid': 'N1',
            'b30_N2_curves_d120_mid': 'N2', 'b30_star_d120_mid': 'B30star'}
SAMPLE_OF_COND = {16: 'cellular', 17: 'curvilinear', 18: 'star_ext'}
# two resumed runs whose continuation was accepted before the evaluation
PRIOR_ACCEPTED_JOBS = {'P1a-09-cc_S3_seed1_pseedB__even': 'continuation accepted',
                       'P1a-09-cc_S3_seed1_pseedB__odd': 'continuation accepted'}
RELAUNCH_NOTE = re.compile(r'from checkpoint iter\s*\d+', re.I)       # one match per resumed segment of a run
# fixed order of the series in a condition
SERIES_RANK_A = {'A': 0, 'pilot': 1, 'pseedB': 2, 'pilot_pseedB': 3, 'new': 4, 'P5': 5}
# alternative: pilot pseedB right after the pilot
SERIES_RANK_B = {'A': 0, 'pilot': 1, 'pilot_pseedB': 2, 'pseedB': 3, 'new': 4, 'P5': 5}


class MembersError(RuntimeError):
    pass


def is_side_file(name):
    return name.startswith('._')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def to_shared(p):
    """Map a path written in the records to the same file below SIM_ROOT (the part below ptycholab_v10)."""
    if p is None:
        return None
    p = str(p)
    if p.startswith(('/Volumes/T9/', '/Volumes/T9_SHARED/')):
        k = p.find('/ptycholab_v10/')
        if k >= 0:
            return SIM_ROOT + p[k + len('/ptycholab_v10'):]
    return p


def to_local(p, c04, c03):
    """Map a path written on a reconstruction machine to the same campaign folder on this machine."""
    p = to_shared(str(p))
    for name, root in (('c04_oe_revision_20261111', c04), ('c03_930nm_validation_20260910', c03)):
        k = p.find('/campaigns/' + name)
        if k >= 0:
            return root + p[k + len('/campaigns/' + name):]
    return p


def read_manifest(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def _flat(d, pre=''):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_flat(v, pre + str(k) + '.'))
        else:
            out[pre + str(k)] = v
    return out


MANDATORY_KEYS = ('partial_coherence.angular_fwhm_urad', 'photon_statistics.detector_qe', 'photon_statistics.rng_seed',
                  'photon_statistics.exposure_s', 'photon_statistics.pinhole_flux_photons_per_s', 'sample.pattern', 'scan.nx', 'scan.nz')
NOT_SCIENCE = ('notes', 'output.', 'performance.', 'sweep.', 'photon_statistics.counts_rng_seed')


def science(cfg):
    """The settings of a forward configuration that define the simulated experiment (flat dict).

    Left out: notes, output locations, performance settings (thread counts), the sweep switch and the counts seed.
    Path-valued strings are reduced to their file name (the same file has another prefix on another machine).
    """
    keep = {}
    for k, v in _flat(cfg).items():
        if any(k == n or k.startswith(n) for n in NOT_SCIENCE):
            continue
        if isinstance(v, str) and '/' in v:
            v = os.path.basename(v.rstrip('/'))
        keep[k] = v
    return keep


def same_science(a, b, drop_rng=False):
    """True when two forward configurations agree on every setting both of them state.

    A configuration written before the run states fewer keys than the ``used_config.yaml`` the simulator writes
    (defaults are filled in there); keys stated on one side only are not compared, the mandatory keys must be on both.
    """
    for k in MANDATORY_KEYS:
        if k not in a or k not in b:
            return False
    for k in set(a) & set(b):
        if drop_rng and k == 'photon_statistics.rng_seed':
            continue
        if a[k] != b[k]:
            return False
    return True


class Configs:
    """Cache of YAML configurations."""

    def __init__(self):
        self.cache = {}

    def load(self, path):
        if path not in self.cache:
            with open(path, encoding='utf-8') as f:
                self.cache[path] = yaml.safe_load(f)
        return self.cache[path]

    def forward_facts(self, path):
        cfg = self.load(path); ph = cfg['photon_statistics']
        qe = float(ph['detector_qe'])
        level = next((v for k, v in QE_LEVEL.items() if abs(k - qe) < 1e-9), None)
        return dict(sci=science(cfg), rng_seed=int(ph['rng_seed']),
                    counts_seed=int(ph['counts_rng_seed']), width=float(cfg['partial_coherence']['angular_fwhm_urad']),
                    count_level=level, nx=int(cfg['scan']['nx']), nz=int(cfg['scan']['nz']), pattern=cfg['sample'].get('pattern'))


# Records of the first analysis (60 exploratory units)
def september_records(c03, configs, inventory=INVENTORY, controls=CONTROLS):
    """The 30 first-analysis records (triplet arms and width-series controls), each with an A and a pseedB side.

    Returns (records, forward settings per condition, problems)."""
    recs = []
    inv = json.loads(Path(inventory).read_text())
    for r in inv['runs']:
        if r.get('scope') != 'primary_c03' or r.get('arm') not in COND_OF_ARM or not r.get('eligible_EO'):
            continue
        fwd = to_shared(r['forward_root']); bfwd = to_shared(r['B_forward_root'])
        recs.append(dict(name=f"{ARM_NAME[r['arm']]}_seed{int(r['seed_index'])}", cond=COND_OF_ARM[r['arm']], lineage='triplet',
                         seed_index=int(r['seed_index']), job=r['run_id'], source=str(inventory),
                         A=dict(full=to_shared(r['full']['path']), even=to_shared(r['even']['path']), odd=to_shared(r['odd']['path']),
                                forward_dir=fwd, truth=to_shared(r['truth_path']), config=to_shared(r['forward_config']),
                                counts_seed=int(r['counts_seed'])),
                         B=dict(full=to_shared(r['B_full']['path']), even=None, odd=None, forward_dir=bfwd,
                                # A record's truth
                                truth=to_shared(r['truth_path']), config=to_shared(r['forward_config']),
                                counts_seed=int(r['B_counts_seed'])),
                         n_iterations=int(r['common_iteration']), grid=f"{int(r['scan_nx'])}x{int(r['scan_nz'])}"))
    ctl = json.loads(Path(controls).read_text())['recommended_offset_controls']
    by = {}
    for m in ctl:
        by.setdefault(m['control_id'], {})[m['variant']] = m
    for cid, v in by.items():
        if cid not in COND_OF_CONTROL:
            raise MembersError(f'control {cid} of the record list has no condition number')
        a, b = v['A_triplet'], v['B_fullonly']

        def side(m, halves):
            return dict(full=to_shared(m['full_path']), even=to_shared(m.get('half1_path')) if halves else None,
                        odd=to_shared(m.get('half2_path')) if halves else None,
                        forward_dir=os.path.dirname(to_shared(m['forward_config_path'])), truth=to_shared(m['gt_path']),
                        config=to_shared(m['forward_config_path']), counts_seed=int(m['count_seed']))
        recs.append(dict(name='ctrl_' + cid, cond=COND_OF_CONTROL[cid], lineage='control', seed_index=1, source=str(controls),
                         job=a['run_id'], job_B=b['run_id'], A=side(a, True), B=side(b, False),
                         n_iterations=int(a['n_iterations_config']), grid=f"{int(a['scan_nx'])}x{int(a['scan_nz'])}"))
    # the settings of each condition, from the forward configurations of the records
    cond_key = {}; problems = []
    for r in recs:
        for s in ('A', 'B'):
            facts = configs.forward_facts(r[s]['config'] if s == 'A' or r['lineage'] == 'control'
                                          else os.path.join(r[s]['forward_dir'], 'used_config.yaml'))
            r[s]['facts'] = facts
            if facts['counts_seed'] != r[s]['counts_seed']:
                problems.append(f"{r['name']} {s}: counts seed of the record differs from its forward configuration")
            if not same_science(cond_key.setdefault(r['cond'], facts['sci']), facts['sci']):
                problems.append(f"{r['name']} {s}: forward settings differ inside condition {r['cond']}")
    conds = sorted(cond_key)
    for i, a in enumerate(conds):
        for b in conds[i + 1:]:
            if same_science(cond_key[a], cond_key[b]):
                problems.append(f'conditions {a} and {b} have the same forward settings')
    return recs, cond_key, problems


def _series(rec, side):
    # d120 and d182lo controls: pilots on the same inputs
    pilot = rec['lineage'] == 'control' and rec['cond'] in (1, 2)
    if side == 'A':
        return 'pilot' if pilot else 'A'
    return 'pilot_pseedB' if pilot else 'pseedB'


def _sample(cond):
    return SAMPLE_OF_COND.get(cond, 'star')


def _base_row(uid, tag):
    return dict(uid=uid, unit_id=uid.split(':', 1)[1], engine_tag=tag, engine={'MAC': 'MAC-shim'}.get(tag, 'A100-cupy'))


def september_rows(recs):
    rows = []
    for r in recs:
        for s in ('A', 'B'):
            d = r[s]; f = d['facts']; pair = bool(d['even'] and d['odd'])
            row = _base_row('C03:' + r['name'] + ('' if s == 'A' else '_pseedB'), 'C03')
            row.update(stage='c03', queue_class='c03', job_ids=r['job'] if s == 'A' or 'job_B' not in r else r['job_B'],
                       manifest_file=r['source'], manifest_status='recorded', n_iterations=r['n_iterations'], grid=r['grid'],
                       resume_check_required=False, condition_no=r['cond'], condition_key=COND_KEY[r['cond']], width_urad=f['width'],
                       count_level=f['count_level'], sample=_sample(r['cond']), series=_series(r, s), round=None,
                       lineage=r['lineage'], loader=None, status_role='exploratory',
                       data_class_frc='exploratory' if pair else 'none', data_class_gt='exploratory',
                       path_full=d['full'], path_even=d['even'], path_odd=d['odd'], src_full='own', forward_dir=d['forward_dir'],
                       truth_path=d['truth'], forward_config=d['config'], accepted=True, realization=s,
                       _seed_index=r['seed_index'], _record=r['name'], _counts_seed=f['counts_seed'],
                       _axes_from=None if (pair or r['lineage'] == 'control') else 'C03:' + r['name'])
            rows.append(row)
    return rows


# New realizations (campaign c04): manifests, return folders, ledgers
def discover_returns(c04):
    """{unit name: [return folders that hold 30_recon/<unit>]}; side files ('._') are ignored."""
    found = {}
    for name in sorted(os.listdir(c04)):
        if is_side_file(name) or not name.startswith('a100_return_'):
            continue
        rec = os.path.join(c04, name, '30_recon')
        if not os.path.isdir(rec):
            continue
        for unit in sorted(os.listdir(rec)):
            if not is_side_file(unit) and os.path.isdir(os.path.join(rec, unit)):
                found.setdefault(unit, []).append(os.path.join(c04, name))
    return found


def _return_folders(c04):
    """Return folders that carry server job files, newest first (by the date and time written in the folder name)."""
    names = [n for n in os.listdir(c04) if n.startswith('a100_return_') and os.path.isdir(os.path.join(c04, n, 'jobs', 'a100'))]
    stamp = lambda n: ''.join(re.findall(r'\d+', n[len('a100_return_'):].replace('R0', ''))).ljust(12, '0')
    return [os.path.join(c04, n) for n in sorted(names, key=lambda n: (stamp(n), n), reverse=True)]


def _find_config(candidates):
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _ledger_lines(path):
    with open(path, encoding='utf-8') as f:
        return [ln for ln in f.read().splitlines() if ln.strip()]


def _ledger_hash(path, suffix):
    for ln in _ledger_lines(path):
        parts = ln.split(None, 1)
        if len(parts) == 2 and parts[1].strip().endswith(suffix):
            return parts[0]
    return None


def _before(end, limit):
    if not end:
        return False
    return datetime.fromisoformat(end) <= datetime.fromisoformat(limit)


def _classify_forward(facts, fwd_local, recs, cond_key, problems, unit):
    """(condition, series, round, lineage, first-analysis record and side, family record) of a forward data set.

    ``record`` and ``side`` are set for first-analysis data; ``family`` is the record whose counts seed the
    seed of a new realization is derived from."""
    by_dir = {}
    for r in recs:
        by_dir[r['A']['forward_dir']] = (r, 'A'); by_dir[r['B']['forward_dir']] = (r, 'B')
    if fwd_local in by_dir:                                       # first-analysis data: A series or pseedB
        r, s = by_dir[fwd_local]
        return r['cond'], _series(r, s), None, r['lineage'], r, s, r
    hits = [c for c, k in cond_key.items() if same_science(k, facts['sci'])]
    cond = hits[0] if len(hits) == 1 else None
    # P5: new drift and roughness seed, reference otherwise
    if cond is None:
        if facts['rng_seed'] != RNG_SEED_SEPT and 1 in cond_key and same_science(cond_key[1], facts['sci'], drop_rng=True):
            # the round is the rank of rng_seed, set by the caller
            return 19, 'P5', None, 'triplet', None, None, None
        problems.append(f'{unit}: forward configuration matches no condition of the first analysis')
        return None, None, None, None, None, None, None
    seed = facts['counts_seed']
    for r in recs:
        if r['cond'] != cond:
            continue
        a = r['A']['counts_seed']
        if r['lineage'] == 'control':
            # leading digit 2 of the control seed -> 3,4,5,6,8,9,1,0
            for k, digit in enumerate(NEW_DIGITS, 1):
                if seed == a - 200000000 + digit * 100000000:
                    return cond, 'new', k, 'control', None, None, r
    # reference: S2_seed1 seed + 3000 / + 4000 (seed4, seed5)
    if cond == 1:
        base = next(r for r in recs if r['name'] == 'S2_seed1')['A']['counts_seed']
        for k, n in ((1, 4), (2, 5)):
            if seed == base + (n - 1) * 1000:
                return cond, 'new', k, 'triplet', None, None, None
    problems.append(f'{unit}: counts seed follows no seed rule of the new realizations')
    return cond, None, None, None, None, None, None


def _resume_check(job_rows, targets, verdicts):
    """(required, verdict, segments): a verdict is required when a job was retried or ran in two or more segments."""
    required = False; all_ok = True; seg_max = 1
    for r in job_rows:
        job = r['job_id']
        seg = 1 + len(RELAUNCH_NOTE.findall(r.get('note', '')))
        if targets is not None and job in targets:
            seg = max(seg, int(targets[job].get('run_segments') or 1))
        need = int(r['attempts'] or 0) != 0 or seg >= 2 or (targets is not None and job in targets)
        seg_max = max(seg_max, seg)
        if not need:
            continue
        required = True
        v = (verdicts or {}).get(job, {}).get('verdict', '').strip().lower()
        if job in PRIOR_ACCEPTED_JOBS:
            v = v or 'accept'
        if v != 'accept':
            all_ok = False
    return required, (None if not required else ('accept' if all_ok else 'missing')), seg_max


def _read_keyed(path, key):
    if not path or not os.path.isfile(path):
        return None
    with open(path, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(ln for ln in f if not ln.startswith('#')))
    return {r[key]: r for r in rows}


def campaign_rows(c04, c03, recs, cond_key, configs, server_manifest, mac_manifest, t_cut, resume_targets=None, resume_verdicts=None,
                  loader_rule='a', truth_rule='b'):
    problems = []; rows = []
    returns = discover_returns(c04); ret_folders = _return_folders(c04)
    targets = _read_keyed(resume_targets, 'job_id'); verdicts = _read_keyed(resume_verdicts, 'job_id')
    rec_by_name = {r['name']: r for r in recs}
    srv_sha = sha256_file(server_manifest); mac_sha = sha256_file(mac_manifest) if mac_manifest else None

    def recon_cfg(unit, tag):
        if tag == 'A100':
            ref = os.path.dirname(server_manifest)
            cands = [os.path.join(ref, 'configs', 'recon', unit + '.yaml')] + \
                    [os.path.join(f, 'jobs', 'a100', 'configs', 'recon', unit + '.yaml') for f in ret_folders]
        else:
            cands = [os.path.join(c04, 'configs', 'recon', unit + '.yaml')]
        return _find_config(cands)

    def forward_cfg(unit, fwd_local, tag):
        cands = [os.path.join(fwd_local, 'used_config.yaml')]
        if tag == 'A100':
            ref = os.path.dirname(server_manifest)
            cands += [os.path.join(ref, 'configs', 'forward', os.path.basename(fwd_local) + '.yaml')] + \
                     [os.path.join(f, 'jobs', 'a100', 'configs', 'forward', os.path.basename(fwd_local) + '.yaml') for f in ret_folders]
        cands.append(os.path.join(c04, 'configs', 'forward', os.path.basename(fwd_local) + '.yaml'))
        return _find_config(cands)

    def one(tag, unit, job_rows, manifest, msha):
        stage = job_rows[0]['stage']
        qclass = ('stat' if stage in STAT_STAGES else 'p2' if stage in P2_STAGES else 'x' if stage == 'X'
                  else 'enginecheck' if stage in ('E0', 'R0') else None)
        if qclass is None:
            return None                                           # M0, F0, TEST: no unit of the evaluation
        row = _base_row(f'{tag}:{unit}', tag)
        roles = {}
        for r in job_rows:
            for ds in r['datasets'].split():
                roles[DATASET_ROLE[ds]] = r
        status = sorted({r['status'] for r in job_rows}); done = status == ['done']
        ends = [r['end'] for r in job_rows]; starts = [r['start'] for r in job_rows if r['start']]
        n_iter = {int(r['n_iterations']) for r in job_rows if r['n_iterations']}
        row.update(stage=stage, queue_class=qclass, job_ids=';'.join(r['job_id'] for r in job_rows), manifest_file=manifest,
                   manifest_sha256=msha, manifest_status=status[0] if len(status) == 1 else ';'.join(status),
                   start=min(starts) if starts else None, end=max(ends) if all(ends) else None,
                   ended_before_tcut=bool(done and all(_before(e, t_cut) for e in ends)),
                   ended_before_nominal=bool(done and all(_before(e, T_NOMINAL) for e in ends)),
                   n_iterations=n_iter.pop() if len(n_iter) == 1 else None, grid=job_rows[0]['grid'],
                   attempts=max(int(r['attempts'] or 0) for r in job_rows), p2_group=job_rows[0]['group'] if qclass == 'p2' else None)
        # classification from the configurations
        rc = recon_cfg(unit, tag)
        fwd_local = to_local(configs.load(rc)['input']['data_root'], c04, c03).rstrip('/') if rc else None
        fc = forward_cfg(unit, fwd_local, tag) if fwd_local else None
        # a unit that was never prepared (held rows): no classification
        if fc is None:
            problems.append(f'{tag}:{unit}: no reconstruction or forward configuration found; the row is not classified')
            facts = dict(width=None, count_level=None, counts_seed=None, rng_seed=None)
            cond = series = rnd = lineage = rec = side = family = None
        else:
            facts = configs.forward_facts(fc)
            cond, series, rnd, lineage, rec, side, family = _classify_forward(facts, fwd_local, recs, cond_key, problems, f'{tag}:{unit}')
        row.update(condition_no=cond, condition_key=COND_KEY.get(cond), width_urad=facts['width'], count_level=facts['count_level'],
                   sample=_sample(cond) if cond else None, series=series, round=rnd, lineage=lineage, forward_dir=fwd_local,
                   _counts_seed=facts['counts_seed'], _rng_seed=facts['rng_seed'], _record=rec['name'] if rec else None,
                   _family=family['name'] if family else None,
                   realization=side)
        m = re.search(r'-[rb](\d+)-', unit)                       # self-check only: the round written in the name
        if series == 'new' and (m is None or int(m.group(1)) != rnd):
            problems.append(f'{tag}:{unit}: round of the seed rule ({rnd}) differs from the unit name')
        # status role and data class: a half pair makes the unit confirmatory for FRC, its own full for C_GT/RMSE
        own_full = 'full' in roles; pair = 'even' in roles and 'odd' in roles
        if qclass == 'enginecheck':
            role, cf, cg = 'engine_check', 'exploratory', 'exploratory'
        elif qclass == 'x':
            role, cf, cg = 'cross_only', 'confirmatory', 'none'
        else:
            role = 'record' if tag == 'A100' else 'mac_layer'
            cf = 'confirmatory' if pair else 'none'; cg = 'confirmatory' if own_full else 'none'
        row.update(status_role=role, data_class_frc=cf, data_class_gt=cg)
        # paths
        if tag == 'A100':
            where = returns.get(unit, [])
            ret = where[0] if len(where) == 1 else None
            if done and len(where) != 1:
                problems.append(f'{tag}:{unit}: found in {len(where)} return folders')
            base = os.path.join(ret, '30_recon', unit) if ret else None
            ledger = [os.path.join(ret, 'jobs', 'a100', 'checksums', job_rows[0]['job_id'] + '.sha256')] if ret else []
            row['return_folder'] = ret
        else:
            base = os.path.join(c04, '30_recon', unit) if done else None
            ledger = [os.path.join(c04, 'jobs', 'checksums', r['job_id'] + '.sha256') for r in job_rows] if done else []
        for r_ in ROLES:
            row['path_' + r_] = os.path.join(base, r_, 'reconstruction.h5') if (base and r_ in roles) else None
        row['src_full'] = 'own' if own_full else None
        if rec is not None:                                       # data of the first analysis
            d = rec[side]
            row.update(truth_path=d['truth'], forward_config=d['config'])
            # pseedB half pair: full of the first analysis, same forward data
            if not own_full and pair and qclass in ('stat', 'x'):
                row.update(path_full=d['full'], src_full='C03:' + rec['name'] + ('' if side == 'A' else '_pseedB'))
        elif fwd_local is not None:                               # new realization: its own forward folder
            row.update(truth_path=os.path.join(fwd_local, 'truth_object_maps.h5'), forward_config=os.path.join(fwd_local, 'used_config.yaml'))
            fl = None
            if tag == 'A100' and ret:
                fl = os.path.join(ret, 'jobs', 'a100', 'checksums', job_rows[0]['job_id'] + '__fwd.sha256')
                fl = fl if os.path.isfile(fl) else next((p for p in (os.path.join(f, 'jobs', 'a100', 'checksums', job_rows[0]['job_id'] + '__fwd.sha256')
                                                                     for f in ret_folders) if os.path.isfile(p)), None)
            mac_fl = os.path.join(c04, 'jobs', 'checksums', unit + '__fwd.sha256')
            if fl:
                row['truth_sha256'] = _ledger_hash(fl, f'20_forward/{unit}/truth_object_maps.h5')
            elif os.path.isfile(mac_fl):
                row['truth_sha256'] = _ledger_hash(mac_fl, f'20_forward/{unit}/truth_object_maps.h5')
            if not os.path.isdir(fwd_local) and done:             # forward not returned (P4 rounds 4, 5): round-1 truth
                if truth_rule != 'b':
                    raise MembersError(f'{tag}:{unit}: the forward folder is not on this machine and truth_rule is ({truth_rule}); '
                                       'only (b), the round-1 truth with the same checksum, is implemented')
                sub = next((u for u in sorted(os.listdir(os.path.join(c04, '20_forward')))
                            if not is_side_file(u) and u.endswith(unit.split('-', 2)[-1]) and u.startswith(stage + '-r1-')), None)
                sub_ledger = os.path.join(c04, 'jobs', 'checksums', f'{sub}__fwd.sha256') if sub else None
                sub_hash = _ledger_hash(sub_ledger, f'20_forward/{sub}/truth_object_maps.h5') if sub and os.path.isfile(sub_ledger) else None
                if sub is None or sub_hash is None or sub_hash != row.get('truth_sha256'):
                    problems.append(f'{tag}:{unit}: no substitute truth with the same ledger hash')
                else:
                    sdir = os.path.join(c04, '20_forward', sub)
                    row.update(truth_path=os.path.join(sdir, 'truth_object_maps.h5'), forward_config=os.path.join(sdir, 'used_config.yaml'),
                               truth_substituted_from=sub)
        if own_full and row.get('path_full'):
            row['ckpt_dir'] = os.path.join(os.path.dirname(row['path_full']), 'checkpoints')
            row['frame_corrections_final'] = os.path.join(os.path.dirname(row['path_full']), 'frame_corrections_final.tsv')
        row['stability_timeline'] = os.path.join(fwd_local, 'stability_timeline.tsv') if fwd_local else None
        # acceptance: ended before the cut-off, output files present, checksum ledger present
        have = [p for p in ledger if os.path.isfile(p)]
        row['checksum_file'] = ';'.join(have) if have else None
        row['checksum_lines'] = sum(len(_ledger_lines(p)) for p in have) if have else None
        files_ok = bool(base) and all(os.path.isfile(os.path.join(base, r_, 'reconstruction.h5')) for r_ in roles)
        resume_req, resume_v, seg = (_resume_check(job_rows, targets, verdicts) if (tag == 'MAC' and done) else (False, None, None))
        row.update(resume_check_required=resume_req, resume_check_verdict=resume_v, _segments=seg)
        reasons = []
        if not done:
            # never run: held (hold-...) or closed without a run (not-run-...)
            st = row['manifest_status'] or ''
            reasons.append(('not run: ' if st.startswith(('hold-', 'not-run-')) else 'not finished: ') + st)
        else:
            if not row['ended_before_tcut']:
                reasons.append('ended after the queue cut-off')
            if not files_ok:
                reasons.append('output files not found')
            if len(have) != len(ledger) or not ledger:
                reasons.append('checksum ledger missing')
            if resume_req and resume_v != 'accept':
                reasons.append('resumed row without an acceptance verdict')
        row.update(accepted=not reasons, reject_reason='; '.join(reasons) or None)
        return row

    for tag, manifest, msha in (('A100', server_manifest, srv_sha), ('MAC', mac_manifest, mac_sha)):
        if not manifest:
            continue
        groups = {}
        for r in read_manifest(manifest):
            if r['kind'] == 'recon':
                groups.setdefault(r['unit_id'], []).append(r)
        for unit, job_rows in groups.items():
            row = one(tag, unit, job_rows, manifest, msha)
            if row is not None:
                rows.append(row)
    # P5: no round; the three realizations are ordered by their rng_seed
    for tag in ('A100', 'MAC'):
        p5 = sorted((r for r in rows if r['engine_tag'] == tag and r.get('series') == 'P5'), key=lambda r: r['_rng_seed'])
        for k, r in enumerate(p5, 1):
            r['_seed_index'] = k
    # twin: the same unit finished on both engines; X: the cross unit and its partner
    by_uid = {r['uid']: r for r in rows}
    for r in rows:
        other = ('MAC:' if r['engine_tag'] == 'A100' else 'A100:') + r['unit_id']
        r['twin_uid'] = other if (other in by_uid and r['manifest_status'] == 'done' and by_uid[other]['manifest_status'] == 'done') else None
    for r in rows:
        if r['queue_class'] == 'x':                               # partner: the unit of the same forward data
            mate = [m for m in rows if m['engine_tag'] == 'MAC' and m['queue_class'] == 'stat' and m.get('forward_dir') == r.get('forward_dir')]
            if len(mate) == 1:
                r['x_partner_uid'] = mate[0]['uid']; mate[0]['x_partner_uid'] = r['uid']
            else:
                problems.append(f"{r['uid']}: {len(mate)} second-engine units with the same forward data")
    return rows, problems, dict(server_manifest_sha256=srv_sha, mac_manifest_sha256=mac_sha)


# Statistics membership, fixed order, layers, width members
def finish_rows(rows, loader_rule='a', pilot_order='a'):
    if loader_rule != 'a':
        raise MembersError(f'loader_rule ({loader_rule}) is not implemented; only (a), the loader chosen by lineage')
    rank = {'a': SERIES_RANK_A, 'b': SERIES_RANK_B}[pilot_order]
    for r in rows:
        r['loader'] = {'triplet': 'triplet116', 'control': 'control116'}.get(r.get('lineage'))
        stats = r.get('status_role') in ('record', 'exploratory') and r.get('queue_class') in ('stat', 'c03') and r.get('accepted') is True
        r['in_stats_frc'] = bool(stats and r.get('data_class_frc') in ('confirmatory', 'exploratory') and r.get('path_even') and r.get('path_odd'))
        r['in_stats_gt'] = bool(stats and r.get('data_class_gt') in ('confirmatory', 'exploratory'))
        idx = r.get('round') if r.get('series') == 'new' else r.get('_seed_index')
        if idx is None and r.get('_record'):
            m = re.search(r'_seed(\d+)$', r['_record']); idx = int(m.group(1)) if m else 1
        r['_order_key'] = (rank.get(r.get('series'), 9), idx if idx is not None else 0)
    # order_in_condition: position among the rows of one condition and one engine (first analysis counted with the server)
    groups = {}
    for r in rows:
        if r.get('condition_no') is not None:
            groups.setdefault((r['condition_no'], r['engine_tag'] == 'MAC'), []).append(r)
    for g in groups.values():
        g.sort(key=lambda r: (r['_order_key'], 0 if r['engine_tag'] == 'C03' else 1, r['uid']))
        for k, r in enumerate(g, 1):
            r['order_in_condition'] = k
    return rows


def fixed_order(members):
    return sorted(members, key=lambda r: (r['_order_key'] if '_order_key' in r else (0, 0), r.get('order_in_condition') or 0, r['uid']))


def _by_order(members):
    return sorted(members, key=lambda r: (int(r.get('order_in_condition') or 0), r['uid']))


def layer_sets(rows, condition_no, metric):
    """Members of the merged, exploratory and confirmatory sets and of the 'mac' layer of one condition, fixed order."""
    flag = 'in_stats_frc' if metric == 'frc' else 'in_stats_gt'
    cond = [r for r in rows if r.get('condition_no') == condition_no]
    conf = _by_order([r for r in cond if r.get(flag) is True and r.get('status_role') == 'record'])
    expl = _by_order([r for r in cond if r.get(flag) is True and r.get('status_role') == 'exploratory'])
    mac = _by_order([r for r in cond if r.get('status_role') == 'mac_layer' and r.get('queue_class') == 'stat' and r.get('accepted') is True
                     and (r.get('path_even') and r.get('path_odd') if metric == 'frc' else r.get('data_class_gt') == 'confirmatory')])
    return dict(merged=_by_order(conf + expl), expl=expl, conf=conf, mac=mac)


def nominal_width(w):
    if w is None or w == '':
        return None
    return next((n for n in WIDTHS_13 if abs(float(w) - n) <= 0.01), None)


def width_members(rows, layer, metric):
    """{nominal width: members} of the 13 angular widths: star sample, standard photon count, P5 left out."""
    out = {w: [] for w in WIDTHS_13}
    flag = 'in_stats_frc' if metric == 'frc' else 'in_stats_gt'
    for r in rows:
        if r.get(flag) is not True or r.get('sample') != 'star' or r.get('count_level') != 'std' or r.get('series') == 'P5':
            continue
        role = r.get('status_role')
        if (layer == 'conf' and role != 'record') or (layer == 'expl' and role != 'exploratory') or role not in ('record', 'exploratory'):
            continue
        w = nominal_width(r.get('width_urad'))
        if w is not None:
            out[w].append(r)
    return {w: sorted(v, key=lambda r: (int(r.get('condition_no') or 0), int(r.get('order_in_condition') or 0), r['uid'])) for w, v in out.items()}


def build(c04=C04_DEFAULT, c03=C03_DEFAULT, server_manifest=None, mac_manifest=None, t_cut=None, resume_targets=None, resume_verdicts=None,
          loader_rule='a', pilot_order='a', truth_rule='b', inventory=INVENTORY, controls=CONTROLS):
    c04 = str(c04).rstrip('/'); c03 = str(c03).rstrip('/')
    if server_manifest is None:
        cands = [os.path.join(f, 'jobs', 'a100', 'run_manifest.csv') for f in _return_folders(c04)]
        # default: list of the newest return folder
        server_manifest = next(p for p in cands if os.path.isfile(p))
    if t_cut is None:
        clock = os.path.join(c04, 'jobs', 'queue_clock.json')
        if os.path.isfile(clock):
            with open(clock, encoding='utf-8') as f:
                t_cut = json.load(f)['T_cut']
        else:
            t_cut = T_CUT
    configs = Configs()
    recs, cond_key, problems = september_records(c03, configs, inventory, controls)
    rows = september_rows(recs)
    crows, p2, info = campaign_rows(c04, c03, recs, cond_key, configs, str(server_manifest), mac_manifest and str(mac_manifest), t_cut,
                                    resume_targets, resume_verdicts, loader_rule, truth_rule)
    rows = finish_rows(rows + crows, loader_rule, pilot_order)
    uids = [r['uid'] for r in rows]
    if len(set(uids)) != len(uids):
        problems.append('a unit key appears twice')
    info.update(c04=c04, c03=c03, server_manifest=str(server_manifest), mac_manifest=mac_manifest and str(mac_manifest), t_cut=t_cut,
                inventory=str(inventory), controls=str(controls),
                readings=dict(loader_rule=loader_rule, pilot_pseedb_order=pilot_order, p4_truth_rule=truth_rule),
                n_rows=len(rows))
    return dict(rows=rows, problems=problems + p2, inputs=info)


# Output and row-by-row comparison with another units table
OUT_COLUMNS = ['uid', 'unit_id', 'engine_tag', 'engine', 'stage', 'queue_class', 'job_ids', 'manifest_file', 'manifest_sha256',
               'manifest_status', 'start', 'end', 'ended_before_tcut', 'ended_before_nominal', 'n_iterations', 'grid', 'attempts',
               'resume_check_required', 'resume_check_verdict', 'condition_no', 'condition_key', 'width_urad', 'count_level', 'sample', 'series', 'round',
               'order_in_condition', 'lineage', 'loader', 'status_role', 'data_class_frc', 'data_class_gt', 'in_stats_frc',
               'in_stats_gt', 'path_full', 'path_even', 'path_odd', 'src_full', 'forward_dir', 'truth_path', 'forward_config',
               'truth_sha256', 'truth_substituted_from', 'ckpt_dir', 'frame_corrections_final', 'stability_timeline',
               'return_folder', 'checksum_file', 'checksum_lines', 'accepted', 'reject_reason', 'twin_uid', 'x_partner_uid',
               'p2_group', 'realization']
# columns compared one cell against one cell (the kinds say how); free texts and bookkeeping are not compared
COMPARE = dict(stage='text', queue_class='text', engine_tag='text', manifest_status='text', n_iterations='int', attempts='int0',
               ended_before_tcut='bool', ended_before_nominal='bool', resume_check_required='bool', accepted='bool',
               condition_no='int', width_urad='width', count_level='text', sample='text', series='text', round='int',
               lineage='text', loader='text', status_role='text', data_class_frc='text', data_class_gt='text',
               in_stats_frc='bool', in_stats_gt='bool', twin_uid='text', x_partner_uid='text')
COMPARE_PATHS = dict(path_full='path', path_even='path', path_odd='path', src_full='text', truth_path='path', forward_config='path',
                     truth_sha256='text', truth_substituted_from='text', return_folder='path', checksum_file='pathset',
                     checksum_lines='int')
NOT_COMPARED = ('exclude_reason', 'reject_reason', 'resume_segments', 'resume_check_verdict', 'job_ids', 'manifest_file', 'manifest_sha256',
                'start', 'end', 'grid', 'condition_key', 'forward_dir', 'ckpt_dir', 'frame_corrections_final', 'stability_timeline',
                'done_record', 'postcheck_ok', 'postcheck_reasons', 'checksum_ok', 'checksum_verified_at', 'server_done_at',
                'appledouble_count', 'control_uid', 'p2_group', 'realization', 'order_in_condition (compared as sequences)')


def _norm(v, kind):
    if v is None or v == '':
        return 0 if kind == 'int0' else None
    if kind == 'bool':
        return v if isinstance(v, bool) else {'True': True, 'False': False, 'true': True, 'false': False}.get(str(v), str(v))
    if kind in ('int', 'int0'):
        return int(float(v))
    if kind == 'width':
        n = nominal_width(v)
        return n if n is not None else round(float(v), 6)
    if kind == 'path':
        return os.path.normpath(str(v))
    if kind == 'pathset':
        return tuple(sorted(os.path.normpath(p) for p in str(v).split(';') if p.strip()))
    return str(v)


def _sequences(rows):
    """{(condition, metric or 'mac_frc'/'mac_gt'): [uid ...]} - the induced fixed order among the members."""
    conds = sorted({int(r['condition_no']) for r in rows if r.get('condition_no') not in (None, '')})
    typed = []
    for r in rows:
        t = dict(r)
        for c in ('in_stats_frc', 'in_stats_gt', 'accepted'):
            t[c] = _norm(r.get(c), 'bool')
        t['condition_no'] = _norm(r.get('condition_no'), 'int')
        typed.append(t)
    out = {}
    for c in conds:
        for metric in ('frc', 'gt'):
            s = layer_sets(typed, c, metric)
            out[(c, metric)] = [r['uid'] for r in s['merged']]
            out[(c, 'mac_' + metric)] = [r['uid'] for r in s['mac']]
    return out, typed


SCOPE_EVAL = 'evaluation'
SCOPE_OUT = 'not evaluated (one-off experiment row that neither table accepts)'
ALWAYS_COMPARED = ('stage', 'queue_class', 'engine_tag', 'manifest_status', 'accepted', 'ended_before_tcut', 'in_stats_frc', 'in_stats_gt')


def diff_units(mine, main_rows, paths=True):
    """Row-by-row comparison with another units table: list of dict(uid, column, kind, scope), no cell values.

    ``paths=False`` leaves out the path columns.  A difference in a one-off experiment row (queue class p2) that
    neither table accepts is marked SCOPE_OUT and not counted by count_in_scope, except in ALWAYS_COMPARED columns.
    The fixed order per condition and the width members are compared as well.
    """
    a = {r['uid']: r for r in mine}; b = {r['uid']: r for r in main_rows}
    out = []
    for uid in sorted(set(a) - set(b)):
        out.append(dict(uid=uid, column='(row)', kind='missing in the other table'))
    for uid in sorted(set(b) - set(a)):
        out.append(dict(uid=uid, column='(row)', kind='missing in this table'))
    cols = dict(COMPARE, **(COMPARE_PATHS if paths else {}))
    for uid in sorted(set(a) & set(b)):
        for col, kind in cols.items():
            if col not in b[uid]:
                out.append(dict(uid=uid, column=col, kind='column missing in the other table')); continue
            if _norm(a[uid].get(col), kind) != _norm(b[uid].get(col), kind):
                out.append(dict(uid=uid, column=col, kind='cell differs'))
    for d in out:
        ra, rb = a.get(d['uid']), b.get(d['uid'])
        outside = (ra is not None and rb is not None and d['column'] not in ALWAYS_COMPARED
                   and str(ra.get('queue_class')) == 'p2' and str(rb.get('queue_class')) == 'p2'
                   and _norm(ra.get('accepted'), 'bool') is not True and _norm(rb.get('accepted'), 'bool') is not True)
        d['scope'] = SCOPE_OUT if outside else SCOPE_EVAL
    sa, ta = _sequences(mine); sb, tb = _sequences(main_rows)
    for key in sorted(set(sa) | set(sb), key=str):
        if sa.get(key, []) != sb.get(key, []):
            for uid in sorted(set(sa.get(key, [])) | set(sb.get(key, []))):
                ia = sa.get(key, []).index(uid) if uid in sa.get(key, []) else None
                ib = sb.get(key, []).index(uid) if uid in sb.get(key, []) else None
                if ia != ib:
                    out.append(dict(uid=uid, column=f'order_in_condition[c{key[0]:02d},{key[1]}]', kind='position in the fixed order differs',
                                    scope=SCOPE_EVAL))
    for layer in ('conf', 'expl', 'merged'):
        for metric in ('frc', 'gt'):
            wa = {w: [r['uid'] for r in v] for w, v in width_members(ta, layer, metric).items()}
            wb = {w: [r['uid'] for r in v] for w, v in width_members(tb, layer, metric).items()}
            for w in WIDTHS_13:
                for uid in sorted(set(wa[w]) ^ set(wb[w])):
                    out.append(dict(uid=uid, column=f'width_members[{layer},{metric},{w:g}]', kind='membership differs', scope=SCOPE_EVAL))
    return out


def count_in_scope(diff):
    return sum(1 for d in diff if d.get('scope', SCOPE_EVAL) == SCOPE_EVAL)


def read_units_csv(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def _cell(v):
    if v is None:
        return ''
    if isinstance(v, float):
        return repr(v)
    return str(v)


def write_csv(path, rows, columns):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = str(path) + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(columns)
        for r in rows:
            w.writerow([_cell(r.get(c)) for c in columns])
    os.replace(tmp, path)
    return sha256_file(path)


def write_outputs(result, out_dir):
    """rederive_units.csv, rederive_layers.csv, rederive_width_members.csv, rederive_members.json (hashes, counts)."""
    rows = result['rows']; out_dir = str(out_dir); hashes = {}
    hashes['rederive_units.csv'] = write_csv(os.path.join(out_dir, 'rederive_units.csv'), rows, OUT_COLUMNS)
    lay = []
    for c in sorted({r['condition_no'] for r in rows if r.get('condition_no') is not None}):
        for metric in ('frc', 'gt'):
            for layer, members in layer_sets(rows, c, metric).items():
                lay += [dict(condition_no=c, metric=metric, layer=layer, position=k, uid=r['uid']) for k, r in enumerate(members, 1)]
    hashes['rederive_layers.csv'] = write_csv(os.path.join(out_dir, 'rederive_layers.csv'), lay, ['condition_no', 'metric', 'layer', 'position', 'uid'])
    wm = []
    for layer in ('conf', 'expl', 'merged'):
        for metric in ('frc', 'gt'):
            for w, members in width_members(rows, layer, metric).items():
                wm += [dict(layer=layer, metric=metric, width_urad=w, position=k, uid=r['uid']) for k, r in enumerate(members, 1)]
    hashes['rederive_width_members.csv'] = write_csv(os.path.join(out_dir, 'rederive_width_members.csv'), wm,
                                                     ['layer', 'metric', 'width_urad', 'position', 'uid'])
    summary = dict(inputs=result['inputs'], problems=result['problems'], sha256=hashes,
                   compared_columns=sorted(COMPARE) + sorted(COMPARE_PATHS), not_compared=list(NOT_COMPARED))
    with open(os.path.join(out_dir, 'rederive_members.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    return hashes


def write_diff(diff, path):
    return write_csv(path, diff, ['uid', 'column', 'kind', 'scope'])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Units table of the evaluation: membership and fixed order of the realizations')
    ap.add_argument('--c04', default=C04_DEFAULT); ap.add_argument('--c03', default=C03_DEFAULT)
    ap.add_argument('--server-manifest'); ap.add_argument('--mac-manifest'); ap.add_argument('--t-cut')
    ap.add_argument('--resume-targets'); ap.add_argument('--resume-verdicts')
    ap.add_argument('--loader-rule', default='a'); ap.add_argument('--pilot-order', default='a'); ap.add_argument('--truth-rule', default='b')
    ap.add_argument('--out', required=True, help='output folder')
    a = ap.parse_args(argv)
    res = build(a.c04, a.c03, a.server_manifest, a.mac_manifest, a.t_cut, a.resume_targets, a.resume_verdicts, a.loader_rule, a.pilot_order, a.truth_rule)
    hashes = write_outputs(res, a.out)
    print(f"rows {len(res['rows'])}; problems {len(res['problems'])}; rederive_units.csv sha256 {hashes['rederive_units.csv']}")
    by = {r['uid']: r for r in res['rows']}
    serious = [t for t in res['problems'] if not (by.get(t.split(': ')[0], {}).get('queue_class') == 'p2'
                                                   and by.get(t.split(': ')[0], {}).get('accepted') is not True)]
    print(f'problems on rows inside the scope of the evaluation: {len(serious)}')
    return 1 if serious else 0


if __name__ == '__main__':
    sys.exit(main())
