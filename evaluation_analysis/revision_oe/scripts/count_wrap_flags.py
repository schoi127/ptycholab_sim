#!/usr/bin/env python3
"""Count of reconstructions of the first analysis with a phase-wrap flag.

The phase used for C_GT and C_res is the unwrapped phase aligned to the ground truth by one constant.  A
reconstruction is flagged when at least one pixel of the evaluation region has |aligned phase - GT phase| > pi;
flagged reconstructions stay in the statistics.  The circular error behind RMSE/MAE is bounded by pi and is not
affected.  Covers all first-analysis triplets and second-seed runs and the same-input controls on the 116 nm grid,
and the two phantoms on the native 297 x 297 grid.  Writes per-reconstruction and summary CSV tables.
Run as:  python count_wrap_flags.py
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import collections
import csv
import datetime
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalchain as ec  # noqa: E402

OUT = ec.ANALYSIS / 'wrap-flag'
FRAGMENT = OUT / 'registry_fragment.json'
SCRIPT = str(Path(__file__).resolve())
LABEL = 'exploratory (already-seen data)'
EST = 'WRAP-FLAG (amendment A-58 to prereg 4.5)'


def count(display, gt, mask, circ_error=None):
    err = np.asarray(display, float) - np.asarray(gt, float); m = np.asarray(mask, bool)
    out = dict(n_mask_pixels=int(m.sum()), n_array_pixels=int(m.size),
               n_pixels_abs_error_gt_pi_in_mask=int((abs(err[m]) > np.pi).sum()),
               n_pixels_abs_error_gt_pi_whole_array=int((abs(err) > np.pi).sum()),
               max_abs_error_in_mask_rad=float(abs(err[m]).max()), max_abs_error_whole_array_rad=float(abs(err).max()))
    out['wrap_flag'] = out['n_pixels_abs_error_gt_pi_in_mask'] > 0
    if circ_error is not None:      # pixels where unwrapped and circular error differ by a multiple of 2 pi
        out['n_pixels_unwrapped_ne_circular_in_mask'] = int((abs(err[m] - np.asarray(circ_error)[m]) > 1e-6).sum())
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []; inputs = []

    def add(source, group, unit, variant, role, grid, c, path):
        rows.append(dict(source=source, group=group, unit=unit, variant=variant, role=role, grid=grid, **c, label=LABEL, file=str(path)))
        inputs.append(str(path))

    # Realizations: A triplet and second-seed full reconstruction on the 116 nm grid
    inv = ec.load_inventory()
    for run in inv:
        rid = run['run_id']; arm = run['arm'] if isinstance(run.get('arm'), str) else rid.rsplit('/', 1)[0]
        try:
            res = ec.evaluate_triplet_116(run); a = res['arrays']
            for role, key in (('full', 'full_phase'), ('even', 'half1_phase'), ('odd', 'half2_phase')):
                add('inventory', arm, rid, 'A', role, '116 nm C146', count(a[key], a['gt_phase'], a['mask'], a['error'] if role == 'full' else None),
                    run[role]['path'])
            if run.get('B_full'):
                d = res['d']; fb = ec.evaluate_fullonly_116(run['B_full'], d['x_m'], d['z_m'], run['truth_path'], run['forward_config']); b = fb['arrays']
                add('inventory', arm, rid, 'B', 'full', '116 nm C146', count(b['full_phase'], b['gt_phase'], b['mask'], b['error']), run['B_full']['path'])
        except Exception as ex:                                   # failures are listed in the table
            rows.append(dict(source='inventory', group=arm, unit=rid, variant='A', role='all', grid='116 nm C146', error_message=repr(ex)[:300], label=LABEL))
        print('inventory', rid, flush=True)

    # Same-input controls (angular-spread series and count levels) on the 116 nm grid
    cache = {}
    for m in ec.load_controls():
        cid = m['control_id']; var = 'A' if m['variant'] == 'A_triplet' else 'B'; mm = ec.remap(m)
        res = ec.evaluate_control(m, cache); a = res['arrays']
        add('control', 'cal_paperfov/nohalo', cid, var, 'full', '116 nm C146', count(a['full_phase'], a['gt_phase'], a['mask'], a['error']), mm['full_path'])
        if 'half1_phase' in a:
            add('control', 'cal_paperfov/nohalo', cid, var, 'even', '116 nm C146', count(a['half1_phase'], a['gt_phase'], a['mask']), mm['half1_path'])
            add('control', 'cal_paperfov/nohalo', cid, var, 'odd', '116 nm C146', count(a['half2_phase'], a['gt_phase'], a['mask']), mm['half2_path'])
        print('control', cid, var, flush=True)

    # Phantoms on the native 297 x 297 grid
    runs = {r['run_id']: r for r in inv}
    for arm in ('b30_N1_cells_d120_mid', 'b30_N2_curves_d120_mid'):
        for seed in (1, 2):
            run = runs[f'{arm}/seed{seed}']
            for var, path in (('A', run['full']['path']), ('B', run['B_full']['path'])):
                row, a, _ = ec.native_c297_individual(path, run['truth_path'], run['forward_config'])
                add('native', arm, run['run_id'], var, 'full', 'native C297', count(row['_display'], a['gt_phase'], a['mask'], row['_error']), path)
        print('native', arm, flush=True)

    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(OUT / 'wrap_flag_units.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    ok = [r for r in rows if 'wrap_flag' in r]
    summ = []
    keyf = lambda r: (r['source'], r['group'], r['grid'], r['variant'], 'full' if r['role'] == 'full' else 'half')
    for k in sorted(set(map(keyf, ok))):
        rr = [r for r in ok if keyf(r) == k]; fl = [r for r in rr if r['wrap_flag']]
        summ.append(dict(source=k[0], group=k[1], grid=k[2], variant=k[3], role_class=k[4], n_reconstructions=len(rr), n_wrap_flagged=len(fl),
                         flagged_units=';'.join(f"{r['unit']}:{r['role']}" for r in fl),
                         max_pixels_abs_error_gt_pi=max(r['n_pixels_abs_error_gt_pi_in_mask'] for r in rr),
                         max_abs_error_in_mask_rad=max(r['max_abs_error_in_mask_rad'] for r in rr), label=LABEL))
    # Totals: every distinct reconstruction file once (the d120 control also appears among the realizations)
    for rc in ('full', 'half'):
        seen = {}
        for r in ok:
            if ('full' if r['role'] == 'full' else 'half') == rc and r['grid'] == '116 nm C146':
                seen.setdefault(r['file'], r)
        fl = [r for r in seen.values() if r['wrap_flag']]
        summ.append(dict(source='all', group='all distinct reconstruction files', grid='116 nm C146', variant='A and B', role_class=rc,
                         n_reconstructions=len(seen), n_wrap_flagged=len(fl), flagged_units=';'.join(f"{r['unit']}:{r['variant']}:{r['role']}" for r in fl),
                         max_pixels_abs_error_gt_pi=max(r['n_pixels_abs_error_gt_pi_in_mask'] for r in seen.values()),
                         max_abs_error_in_mask_rad=max(r['max_abs_error_in_mask_rad'] for r in seen.values()), label=LABEL))
    with open(OUT / 'wrap_flag_summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)

    ent = []
    slug = lambda s: s.replace('/', '.').replace(' ', '_')
    gridtag = {'116 nm C146': 'C146', 'native C297': 'native_C297'}
    for r in ok:
        k = f"wrap_flag.expl.unit.{gridtag[r['grid']]}.{slug(r['unit'])}.{r['variant']}.{r['role']}"
        note = ('error = aligned_display(phase) - GT phase inside the evaluation mask (prereg 4.5, amendment A-58); flagged reconstructions stay in the '
                'statistics and the circular error of prereg 4.4 is unchanged')
        ent.append(dict(key=k + '.n_pixels_abs_error_gt_pi', value=r['n_pixels_abs_error_gt_pi_in_mask'], unit='count', n=1, data_class='exploratory',
                        engine='A100-cupy', source_script=SCRIPT, source_files=[str(OUT / 'wrap_flag_units.csv')], estimator_id=EST, note=note))
        ent.append(dict(key=k + '.max_abs_error_rad', value=r['max_abs_error_in_mask_rad'], unit='rad', n=1, data_class='exploratory',
                        engine='A100-cupy', source_script=SCRIPT, source_files=[str(OUT / 'wrap_flag_units.csv')], estimator_id=EST, note=note))
    for s in summ:
        k = f"wrap_flag.expl.summary.{gridtag[s['grid']]}.{slug(s['group'])}.{slug(s['variant'])}.{s['role_class']}"
        ent.append(dict(key=k + '.n_wrap_flagged', value=s['n_wrap_flagged'], unit='count', n=s['n_reconstructions'], data_class='exploratory',
                        engine='A100-cupy', source_script=SCRIPT, source_files=[str(OUT / 'wrap_flag_summary.csv')], estimator_id=EST,
                        note=f"number of reconstructions with at least one pixel of |error| > pi; flagged: {s['flagged_units'] or 'none'}"))
    if FRAGMENT.exists():
        FRAGMENT.unlink()                                        # regenerated as a whole; keys are stable
    ec.registry.register_many(ent, path=FRAGMENT)
    failed = [r for r in rows if 'wrap_flag' not in r]
    (OUT / 'wrap_flag_run.json').write_text(json.dumps(dict(
        script=SCRIPT, label=LABEL, date=datetime.date.today().isoformat(), n_units=len(ok), n_not_evaluable=len(failed),
        not_evaluable=[dict(unit=r['unit'], error=r.get('error_message')) for r in failed],
        n_flagged=sum(r['wrap_flag'] for r in ok), flagged=[f"{r['source']}:{r['unit']}:{r['variant']}:{r['role']}:{r['grid']}" for r in ok if r['wrap_flag']],
        by_group={f'{k[0]}|{k[1]}|{k[2]}': v for k, v in collections.Counter((r['source'], r['group'], r['grid']) for r in ok if r['wrap_flag']).items()},
        registry_entries=len(ent), input_files=sorted(set(inputs))), ensure_ascii=False, indent=1) + '\n')
    for s in summ:
        print(s['source'], s['group'], s['grid'], s['variant'], s['role_class'], s['n_wrap_flagged'], '/', s['n_reconstructions'], s['flagged_units'][:120])
    print('units', len(ok), 'not evaluable', len(failed), 'registry entries', len(ent))


if __name__ == '__main__':
    main()
