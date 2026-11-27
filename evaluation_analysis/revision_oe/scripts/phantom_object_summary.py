"""Object-level summary of the half-data FRC of the phantoms and the extended-scan star (Supplement S7).

Reads the tables of phantom_frc_regions.py and writes phantom_object_summary.csv.  Per object and estimator
(raw and three-bin) on the central region C146: crossings in seed order, counts of numeric / S / L / U, the
order-statistic median (U removed; not defined when U exceeds a quarter of the pairs; the two middle values
are shown, not averaged), groups of crossings (single linkage, gap <= 20 nm) and the ranges of RING-16 and of
the full-data RMSE.  No interval is given because every object has fewer than 6 pairs.
"""
from phantom_rank_common import *   # noqa: F401,F403
import json

SCRIPT = str(Path(__file__).resolve())


def main():
    pairs = [r for r in read_csv(OUT / 'phantom_frc_pairs.csv') if r['region'] == 'C146']
    regs = read_csv(OUT / 'phantom_registration_regA.csv'); rows = []; entries = []
    for obj in ('cellular', 'curvilinear', 'extended_star'):
        ps = sorted((r for r in pairs if r['object'] == obj), key=lambda r: int(r['seed']))
        rm = [float(r['rmse_full_rad']) for r in ps]; r16 = [float(r['RING_16']) for r in ps]
        for key, est in (('raw', 'FRC-A'), ('ma3', 'FRC-B')):
            cls = [r[key + '_rank_class'] for r in ps]; disp = [r[key + '_display'] for r in ps]
            n = len(ps); n_u = cls.count('U')
            kept = sorted(((-np.inf if c == 'S' else np.inf if c == 'L' else float(r[key + '_nm'])), d)
                          for r, c, d in zip(ps, cls, disp) if c != 'U')
            if n_u > n / 4:
                med = 'not defined (U exceeds a quarter of the pairs; prereg 4.2)'
            elif len(kept) % 2:
                med = kept[len(kept) // 2][1]
            else:
                med = kept[len(kept) // 2 - 1][1] + '–' + kept[len(kept) // 2][1]
            nums = [v for v, _ in kept if np.isfinite(v)]; groups = []
            for v in nums:
                if groups and v - groups[-1][-1] <= 20:
                    groups[-1].append(v)
                else:
                    groups.append([v])
            row = dict(object=obj, region='C146 (116 nm grid, main region of prereg 4.12)', estimator_id=est, n_pairs=n, n_numeric=len(nums),
                       n_S=cls.count('S'), n_L=cls.count('L'), n_U=n_u, n_after_U_removed=n - n_u, crossings_seed_order='; '.join(disp),
                       median_order_statistic=med, dip_groups='; '.join(f'{g[0]:.0f}-{g[-1]:.0f} nm (n={len(g)})' for g in groups) or 'none',
                       interval='not given: fewer than 6 pairs (prereg 4.2)', RING_16_min=min(r16), RING_16_max=max(r16),
                       rmse_full_C146_min_rad=min(rm), rmse_full_C146_max_rad=max(rm), label=LABEL, engine=ENGINE,
                       note='S (bound) ranks shortest but does not mean best fidelity (prereg DESIGN CHOICE 9)')
            rows.append(row)
            k = f'phantom.{obj}.C146.summary.{est.replace("-", "_")}'
            for q, unit in (('crossings_seed_order', 'nm (display)'), ('median_order_statistic', 'nm (display)'), ('dip_groups', 'text'), ('n_U', 'count'), ('n_S', 'count')):
                entries.append(dict(key=f'{k}.{q}', value=row[q], unit=unit, n=n, data_class='exploratory', engine=ENGINE, source_script=SCRIPT,
                                    source_files=[str(OUT / 'phantom_object_summary.csv')], estimator_id=est, note='descriptive; not a decision of prereg 5.7'))
        k = f'phantom.{obj}.C146.summary'
        for q, v in (('rmse_full_min_rad', min(rm)), ('rmse_full_max_rad', max(rm)), ('RING_16_min', min(r16)), ('RING_16_max', max(r16))):
            entries.append(dict(key=f'{k}.{q}', value=v, unit='rad' if 'rmse' in q else '1', n=len(ps), data_class='exploratory', engine=ENGINE, source_script=SCRIPT,
                                source_files=[str(OUT / 'phantom_object_summary.csv')], estimator_id='GT-RMSE' if 'rmse' in q else 'RING-16'))
        rr = [r for r in regs if r['object'] == obj]
        if rr:
            mags = [float(r['shift_magnitude_nm']) for r in rr]
            for q, v in (('regA_shift_magnitude_min_nm', min(mags)), ('regA_shift_magnitude_max_nm', max(mags)),
                         ('regA_relative_rmse_reduction_max', max((float(r['rmse_before_rad']) - float(r['rmse_after_rad'])) / float(r['rmse_before_rad']) for r in rr))):
                entries.append(dict(key=f'phantom.{obj}.native_C297.summary.{q}', value=v, unit='nm' if q.endswith('nm') else '1', n=len(rr), data_class='exploratory',
                                    engine=ENGINE, source_script=SCRIPT, source_files=[str(OUT / 'phantom_registration_regA.csv')], estimator_id='REG-A',
                                    note='over 4 individual full-data reconstructions and 2 mean images (n=2 each); oracle registration'))
    write_csv(OUT / 'phantom_object_summary.csv', rows)
    old = json.loads(FRAGMENT.read_text()); old['entries'] = {k: v for k, v in old['entries'].items() if '.summary.' not in k or not k.startswith('phantom.')}
    FRAGMENT.write_text(json.dumps(old, ensure_ascii=False, indent=1) + '\n')
    ec.registry.register_many(entries, update=True, path=FRAGMENT)
    for r in rows:
        print(r['object'], r['estimator_id'], '|', r['crossings_seed_order'], '| median', r['median_order_statistic'], '| groups', r['dip_groups'], '| U', r['n_U'])
    print('entries', len(entries))


if __name__ == '__main__':
    main()
