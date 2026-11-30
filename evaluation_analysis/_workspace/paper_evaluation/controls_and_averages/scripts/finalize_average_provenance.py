#!/usr/bin/env python3
"""Record explicit subset confirmation and source manifests; no image calculation."""
from pathlib import Path
import sys, json, csv, collections
sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parents[1]
PREV = OUT.parent / 'region_metrics'

def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

def main():
    protocol_path = OUT / 'reports/averaging_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    provenance = ('The authors explicitly confirmed inclusion of S3 seeds 2,4,5 and '
                  'exclusion of seeds 1,3 after inspection. This is a post-hoc '
                  'selection, not a preregistered exclusion. All five A '
                  'realizations remain in the individual tables and all-five sensitivity.')
    protocol.update(s3_selection_status='author_confirmed',
                    s3_selection_timing='posthoc_after_inspection',
                    s3_selection_provenance=provenance,
                    confirmation_changes_numerical_results=False)
    dump(protocol_path, protocol)
    summary_path = OUT / 'tables/summary.json'
    summary = json.loads(summary_path.read_text())
    summary['S3']['selection'] = dict(status='author_confirmed',
        timing='posthoc_after_inspection', included_seeds=[2,4,5],
        excluded_seeds=[1,3], all_five_retained=True, provenance=provenance)
    dump(summary_path, summary)
    inputs = json.loads((OUT / 'reports/source_provenance.json').read_text())
    previous = read_csv(PREV / 'tables/dataset_manifest.csv')
    lookup = {}
    for row in previous:
        arm = 'B' if row['run_id'].endswith('_pseedB') else 'A'
        key = (row['dataset'], int(row['seed']), arm)
        assert key not in lookup, key
        lookup[key] = row
    grouped = collections.defaultdict(list)
    detail = []
    for source in inputs:
        ds, seed, arm = source['dataset'], source['seed'], source['arm']
        key = (ds, seed, arm)
        row = lookup[key]
        groups = ['all_' + arm]
        if ds == 'S3' and arm == 'A' and seed in [2,4,5]:
            groups.append('selected_A')
        d = dict(source, display_region=source['region_id'].replace('R','M'),
                 averaging_groups=';'.join(groups), run_id=row['run_id'],
                 gt_path=row['gt_path'], full_reconstruction_path=row['full_reconstruction_path'],
                 half1_path=row['half1_path'], half2_path=row['half2_path'],
                 selection_status='author_confirmed_posthoc' if ds=='S3' and arm=='A' else 'all_available',
                 included_in_selected_S3_A=ds=='S3' and arm=='A' and seed in [2,4,5],
                 use='overview_only' if source['overview'] else ('regional_quantitative' if source['region_id'] else 'global_quantitative'),
                 FRC_used=arm=='A' and ds in ('S2','S3','B30_star') and not source['overview'])
        assert Path(source['path']).is_file()
        grouped[key].append(d)
        detail.append(d)
    rows = []
    for key, sources in grouped.items():
        ds, seed, arm = key
        row = dict(lookup[key])
        groups = sorted(set(g for s in sources for g in s['averaging_groups'].split(';')))
        row.update(revision_2_arm=arm,
                   revision_2_averaging_groups=';'.join(groups),
                   revision_2_source_array_paths=json.dumps([s['path'] for s in sources]),
                   revision_2_source_array_sha256=json.dumps({s['path']:s['sha256'] for s in sources}),
                   revision_2_region_ids=';'.join(s['region_id'] for s in sources if s['region_id']),
                   revision_2_display_regions=';'.join(s['display_region'] for s in sources if s['region_id']),
                   revision_2_included_in_primary_A=arm=='A' and (ds!='S3' or seed in [2,4,5]),
                   revision_2_included_in_all_A_or_B=True,
                   revision_2_selection_status='author_confirmed_posthoc' if ds=='S3' and arm=='A' else 'all_available',
                   revision_2_excluded_from_selected_S3_A=ds=='S3' and arm=='A' and seed in [1,3],
                   revision_2_FRC_scope='GT_only_author_scope' if ds in ('N1','N2') else ('not_evaluable_no_B_half_pair' if arm=='B' else 'MA3_FRC_of_separate_half_image_means'),
                   revision_2_primary_ROI='M0-M7 preserved103x103@116nm; native full-field overview only' if ds=='B30_star' else 'preserved146x146@116nm')
        rows.append(row)
    write_csv(OUT / 'tables/dataset_manifest.csv', rows)
    write_csv(OUT / 'tables/average_input_manifest.csv', detail)
    assert len(rows)==30 and len(detail)==78, (len(rows),len(detail))
    qa=dict(unique_original_realizations=len(rows),
            phase_array_inputs=len(detail),
            original_A_triplets=sum(v['revision_2_arm']=='A' for v in rows),
            original_B_fullonly=sum(v['revision_2_arm']=='B' for v in rows),
            original_sources_recalculated=False,
            selection_confirmation_changes_numerical_results=False,
            source_links_found=True,
            controls_manifest='tables/selected_control_manifest.csv; controls are separate from the phase averaging inputs')
    dump(OUT / 'reports/MANIFEST_QA.json', qa)
    print(json.dumps(qa, indent=2))

if __name__=='__main__':
    main()
