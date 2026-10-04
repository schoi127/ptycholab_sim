#!/usr/bin/env python3
"""Read-only metadata inventory for the local FRC study; never loads images.

Enumerates every c03 reconstruction.h5, identifies all 40 predefined core runs,
and includes the six previously indexed c02 historical runs separately. Reads
HDF5 attributes, dataset shapes, and coordinate vectors only. Old adaptive
selected iterations are retained as provenance but never used for pair choice.
"""
import argparse, csv, hashlib, json, os, re, time
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
import h5py
import numpy as np
import yaml

PROJECT=Path(os.environ.setdefault('PTYCHOLAB_SIM_ROOT',str(Path(__file__).resolve().parents[4]/'simulation_reconstruction')));os.environ.setdefault('PTYCHOLAB_SIM_DATA_ROOT',os.environ['PTYCHOLAB_SIM_ROOT'])
C3='c03_930nm_validation_20260910'
HISTORY=Path(os.environ.get('PTYCHO_PAPER_ROOT',Path(__file__).resolve().parents[3]))/'paper_audit/20260922-142745/evidence/HISTORICAL_RUN_INDEX.csv'

def clean(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,bytes):return v.decode('utf-8','replace')
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v).__name__)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def remap(p,project):
    if not p:return None
    p=os.path.expandvars(str(p))
    # Run records written on the computers that ran the campaign hold absolute paths below a project folder named
    # ptycholab_v10; the part below that folder is mapped into the project root. Paths below the project root are kept.
    root=str(project).rstrip('/')
    if p.startswith('/') and not (p==root or p.startswith(root+'/')):
        i=p.find('/ptycholab_v10')
        while i>=0:
            j=i+len('/ptycholab_v10')
            if j==len(p) or p[j]=='/':return project/p[j:].lstrip('/')
            i=p.find('/ptycholab_v10',j)
    return Path(p)
def read_yaml(p):return yaml.safe_load(p.read_text()) if p and p.exists() else {}
def read_json(p):return json.loads(p.read_text()) if p and p.exists() else {}
def first_existing(paths):return next((p for p in paths if p.exists()),None)

def header(p):
    if p is None or not p.exists():return dict(path=str(p) if p else None,exists=False,available_iterations=[])
    try:
        with h5py.File(p,'r') as h:
            attrs={k:clean(v) if isinstance(v,(np.generic,np.ndarray,bytes)) else v for k,v in h.attrs.items()}
            curvesize=int(h['error_curve'].size) if 'error_curve' in h else None
            final=int(attrs.get('n_iterations') or curvesize or 0)
            axes={}
            for key in ('object_x_m','object_z_m','object_crop_x_m','object_crop_z_m'):
                if key not in h:continue
                v=h[key][:].astype(float)
                axes[key]=dict(n=len(v),min_m=float(v.min()),max_m=float(v.max()),first_m=float(v[0]),last_m=float(v[-1]),
                    step_m=float(np.median(np.diff(v))) if len(v)>1 else None,
                    ascending=bool(np.all(np.diff(v)>0)),sha256=hashlib.sha256(v.tobytes()).hexdigest())
            datasets={k:dict(shape=list(h[k].shape),dtype=str(h[k].dtype)) for k in ('object_real','object_imag','object_crop_real','object_crop_imag','illumination_map') if k in h}
        cps={int(q.parent.name[5:]):str(q) for q in (p.parent/'checkpoints').glob('iter_*/state.npz') if q.parent.name[5:].isdigit()}
        avail=sorted(set(cps)|({final} if final>0 else set()))
        valid=all(k in datasets and len(datasets[k]['shape'])==2 for k in ('object_real','object_imag')) and all(k in axes for k in ('object_x_m','object_z_m'))
        return dict(path=str(p),exists=True,valid_object_2d=valid,final_iteration=final,error_curve_length=curvesize,
            final_iteration_matches_error_length=final==curvesize if curvesize is not None else None,
            available_iterations=avail,checkpoint_paths=cps,axes=axes,datasets=datasets,pixel_nm=attrs.get('sample_pixel_nm'),
            n_frames=attrs.get('n_frames'),dataset_name=attrs.get('dataset_name'),exposure_fraction=attrs.get('exposure_fraction'),
            dataset_random_seed=attrs.get('dataset_random_seed'),selected_convergence_iter_ignored=attrs.get('selected_convergence_iter'),
            n_modes=attrs.get('n_modes'),mixed_state_path=attrs.get('mixed_state_path'),
            illumination_dataset='illumination_map' if 'illumination_map' in datasets else None,
            blur_aware_projection=attrs.get('blur_aware_projection'),blur_sigma_comp_px=attrs.get('blur_sigma_comp_px'),
            blur_sigma_source=attrs.get('blur_sigma_source'),probe_prior_is_truth=attrs.get('probe_prior_is_truth'),
            method=attrs.get('method'),attrs=attrs)
    except Exception as e:return dict(path=str(p),exists=True,valid_object_2d=False,available_iterations=[],error=f'{type(e).__name__}: {e}')

def primary(runid):
    if '_pseedB' in runid:return False
    if runid.startswith(('b30_star_d120_mid/seed','b30_N1_cells_d120_mid/seed','b30_N2_curves_d120_mid/seed','cc_')):return True
    return runid in ('cal_center_nohalo/d120','cal_paperfov/nohalo/d120')

def choice(info,it):
    info=dict(info)
    if it is None or it not in info['available_iterations']:
        info.update(read_path=None,read_kind=None,read_iteration=None);return info
    if it==info.get('final_iteration'):
        info.update(read_path=info['path'],read_kind='h5_final',read_iteration=it)
    else:
        q=info['checkpoint_paths'][it]
        with np.load(q) as z:
            actual=int(z['iteration']) if 'iteration' in z else None
            names=z.files
        good=actual==it and 'object_real' in names and 'object_imag' in names
        info.update(read_path=q if good else None,read_kind='npz_checkpoint' if good else None,read_iteration=it if good else None,
            checkpoint_iteration_verified=good)
    return info

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,default=PROJECT);ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]);args=ap.parse_args()
    project=args.project;out=args.out;(out/'metadata').mkdir(exist_ok=True,parents=True);(out/'tables').mkdir(exist_ok=True,parents=True);t0=time.perf_counter()
    with HISTORY.open(encoding='utf-8-sig',newline='') as f:hist=list(csv.DictReader(f))
    hist_by_full={str(remap(q['full_reconstruction'],project)):q for q in hist}
    c3=project/'campaigns'/C3
    allh5=sorted((c3/'30_recon').rglob('reconstruction.h5'))
    bases={p.parent.parent for p in allh5 if p.parent.name in ('full','even','odd')}
    historical_bases={remap(q['full_reconstruction'],project).parent.parent for q in hist if q['campaign'].startswith('c02_')}
    bases|=historical_bases;cache={};runs=[]
    def getheader(p):
        key=str(p)
        if key not in cache:cache[key]=header(p)
        return cache[key]
    for base in sorted(bases):
        try:
            campaign=base.relative_to(project/'campaigns').parts[0];camp=project/'campaigns'/campaign
            runid=str(base.relative_to(camp/'30_recon'));arm=runid.split('/')[0]
            scope='historical_c02' if campaign!=C3 else ('companion_B' if '_pseedB' in runid else ('primary_c03' if primary(runid) else 'diagnostic_c03'))
            histories=hist_by_full.get(str(base/'full/reconstruction.h5'),{})
            cfgpath=first_existing([base/k/'used_reconstruction_config.yaml' for k in ('full','even','odd')]+[base/'used_config.yaml'])
            rc=read_yaml(cfgpath);fr=remap((rc.get('input') or {}).get('data_root'),project)
            if fr is None and histories.get('forward_config'):fr=remap(histories['forward_config'],project).parent
            fcpath=fr/'used_config.yaml' if fr else None;fsumpath=fr/'simulation_summary.json' if fr else None
            fc=read_yaml(fcpath);fs=read_json(fsumpath);sample=fc.get('sample') or {};scan=fc.get('scan') or {};phot=fc.get('photon_statistics') or {};star=fs.get('star') or {};blur=fc.get('partial_coherence') or {}
            isstar=star.get('has_siemens_star',sample.get('pattern')=='au_on_sinx_siemens_star')
            center=(star.get('center_um') or sample.get('center_offset_um') or [0.,0.]) if isstar else [None,None]
            trip={k:getheader(base/k/'reconstruction.h5') for k in ('full','even','odd')}
            common=set.intersection(*(set(v['available_iterations']) for v in trip.values()))
            common=sorted(i for i in common if i<=min([v.get('final_iteration',0) for v in trip.values()]))
            it=500 if 500 in common else (common[-1] if common else None)
            trip={k:choice(v,it) for k,v in trip.items()}
            bbase=base.with_name(base.name+'_pseedB')
            if histories.get('B_reconstruction'):bp=remap(histories['B_reconstruction'],project)
            else:bp=bbase/'full/reconstruction.h5'
            bi=choice(getheader(bp),it)
            brcpath=bp.parent/'used_reconstruction_config.yaml'
            brc=read_yaml(brcpath);bfr=remap((brc.get('input') or {}).get('data_root'),project)
            bfc=read_yaml(bfr/'used_config.yaml' if bfr else None);bfs=read_json(bfr/'simulation_summary.json' if bfr else None)
            bphot=bfc.get('photon_statistics') or {}
            truth=fr/'truth_object_maps.h5' if fr else None
            evalfile=remap(histories.get('evaluation_file'),project)
            candidates=[camp/'60_eval/b30'/runid/'eval_arrays.npz',camp/'60_eval/cal_center'/runid/'eval_arrays.npz']
            if evalfile:candidates.insert(0,evalfile.parent/'eval_arrays.npz')
            ea=first_existing(candidates)
            reasons=[]
            if not all(v.get('exists') for v in trip.values()):reasons.append('missing_full_even_or_odd_reconstruction')
            if not all(v.get('valid_object_2d') for v in trip.values()):reasons.append('invalid_or_missing_2d_object_and_axes')
            if it is None:reasons.append('no_common_saved_iteration_for_full_even_odd')
            elif not all(v.get('read_path') for v in trip.values()):reasons.append('checkpoint_iteration_or_object_fields_not_verified')
            if not fc:reasons.append('forward_configuration_missing')
            if not truth or not truth.exists():reasons.append('truth_map_missing_for_paired_GT_analysis')
            if phot.get('poissonize') is False:reasons.append('deterministic_noiseless_counts_not_independent_Poisson_halves')
            eligible=not reasons
            axes=[v.get('axes',{}) for v in trip.values()]
            commonextent={}
            if all('object_x_m' in ax and 'object_z_m' in ax for ax in axes):
                commonextent={coord:[max(a[coord]['min_m'] for a in axes),min(a[coord]['max_m'] for a in axes)] for coord in ('object_x_m','object_z_m')}
            expected=(fs.get('photon_statistics') or {}).get('open_target_photons_per_point')
            if expected is None and all(k in phot for k in ('pinhole_flux_photons_per_s','exposure_s','detector_qe')):expected=phot['pinhole_flux_photons_per_s']*phot['exposure_s']*phot['detector_qe']
            sharedseed=phot.get('rng_seed');objseed=phot.get('object_rng_seed')
            if objseed is None and sharedseed is not None:objseed=sharedseed+11
            bshared=bphot.get('rng_seed');bobjseed=bphot.get('object_rng_seed')
            if bobjseed is None and bshared is not None:bobjseed=bshared+11
            acountseed=(fs.get('photon_statistics') or {}).get('counts_rng_seed',phot.get('counts_rng_seed'))
            bcountseed=(bfs.get('photon_statistics') or {}).get('counts_rng_seed',bphot.get('counts_rng_seed'))
            b_expected=(bfs.get('photon_statistics') or {}).get('open_target_photons_per_point')
            scope_reason={'primary_c03':'All runs in predefined B30 + cal_center/paperfov d120 + cc collections; no outcomes used.',
                'diagnostic_c03':'Outside predefined core40: historical/algorithm/implementation diagnostic; inventoried, not pooled in primary comparisons.',
                'companion_B':'Independent full-count B companion; paired with A at identical iteration when available, not a separate EO run.',
                'historical_c02':'Earlier campaign and protocol; metadata-only historical context, not pooled in primary collection.'}[scope]
            seedmatch=re.search(r'(?:^|/)seed(\d+)(?:$|_)',runid)
            row=dict(uid=campaign+':'+runid,run_id=runid,campaign=campaign,arm=arm,scope=scope,scope_reason=scope_reason,
                seed_index=int(seedmatch.group(1)) if seedmatch else None,eligible_EO=eligible,
                eligible_AB_at_common_iteration=eligible and bool(bi.get('read_path')) and bool(bi.get('valid_object_2d')),
                common_iteration=it,common_available_iterations=common,iteration_rule='Prefer common saved 500; otherwise largest shared saved iteration no later than the minimum final iteration. Never adaptive per-channel selection.',
                full=trip['full'],even=trip['even'],odd=trip['odd'],B_full=bi,common_full_extent_m=commonextent,
                full_even_odd_axes_identical=all(axes[0].get(c,{}).get('sha256')==a.get(c,{}).get('sha256') for a in axes[1:] for c in ('object_x_m','object_z_m')),
                forward_root=str(fr) if fr else None,forward_config=str(fcpath) if fcpath else None,forward_summary=str(fsumpath) if fsumpath else None,
                B_forward_root=str(bfr) if bfr else None,B_counts_seed=bcountseed,B_shared_source_seed=bshared,B_object_seed=bobjseed,
                B_expected_full_counts_per_position=b_expected,
                AB_counts_seed_distinct=(acountseed!=bcountseed) if acountseed is not None and bcountseed is not None else None,
                AB_source_and_object_seeds_equal=(sharedseed==bshared and objseed==bobjseed) if bshared is not None and bobjseed is not None else None,
                AB_nominal_exposure_equal=(np.isclose(expected,b_expected,rtol=0,atol=1e-6)) if expected is not None and b_expected is not None else None,
                reconstruction_config=str(cfgpath) if cfgpath else None,truth_path=str(truth) if truth else None,
                evaluation_arrays=str(ea) if ea else None,evaluation_file=str(evalfile) if evalfile else None,
                illumination_source={'path':trip['full'].get('path'),'dataset':'illumination_map','coordinate_axes':['object_z_m','object_x_m'],'normalization':'divide by global maximum before local extraction; reader must perform this'} if trip['full'].get('illumination_dataset') else None,
                sample_kind=sample.get('pattern'),sample_image_path=str(remap(sample.get('image_path'),project)) if sample.get('image_path') else None,
                has_siemens_star=bool(isstar),star_center_x_um=center[0],star_center_z_um=center[1],n_star=(star.get('n_spokes') or sample.get('n_star')) if isstar else None,
                center_coordinate_convention='sample.center_offset_um = star centre (x,z) in scan / reconstruction coordinate frame; scan_placement.center_offset_um is its negative.',
                scan_nx=scan.get('nx'),scan_nz=scan.get('nz'),scan_step_um=scan.get('step_um'),scan_trajectory=scan.get('trajectory'),
                coherence_angular_fwhm_urad=blur.get('angular_fwhm_urad'),partial_coherence_enabled=blur.get('enabled'),partial_coherence_model=blur.get('model'),partial_coherence_mode=blur.get('mode'),
                expected_full_counts_per_position=expected,expected_half_counts_per_position=expected/2 if expected is not None else None,
                exposure_s=phot.get('exposure_s'),pinhole_flux_photons_per_s=phot.get('pinhole_flux_photons_per_s'),aggregate_efficiency=phot.get('detector_qe'),
                counts_seed=acountseed,shared_source_seed=sharedseed,object_seed=objseed,
                noise_model='Poisson' if phot.get('poissonize') else ('deterministic' if phot.get('poissonize') is False else 'unknown'),
                half_split_mode=(fc.get('temporal') or {}).get('half_split_mode'),temporal_subframes=(fc.get('temporal') or {}).get('subframes_per_position'),
                energy_center_eV=(fc.get('energy') or {}).get('center_eV'),energy_nodes=(fc.get('energy') or {}).get('n_samples'),
                detector_config=fc.get('detector'),stability_config=fc.get('stability'),reconstruction_settings=rc.get('reconstruction'),
                correction_settings=rc.get('correction'),regularization_settings=rc.get('regularization'),
                mixed_state_reconstruction=rc.get('mixed_state'),partial_coherence_reconstruction=rc.get('partial_coherence'),
                half_dataset_independence_config=rc.get('half_dataset_independence'),
                forward_engine_metadata=fs.get('engine'),exclusion_reasons=reasons,
                historical_selected_iterations_ignored=histories.get('selected_iterations'))
            runs.append(row)
        except Exception as e:
            runs.append(dict(uid=str(base),run_id=str(base),scope='inventory_error',eligible_EO=False,exclusion_reasons=[f'{type(e).__name__}: {e}']))
    core=[r for r in runs if r['scope']=='primary_c03'];scope_counts=Counter(r['scope'] for r in runs)
    def config_differences(a,b,prefix=''):
        differences=[]
        for k in sorted(set(a)|set(b)):
            if not prefix and k in ('notes','output'):continue
            p=prefix+k;x=a.get(k);y=b.get(k)
            if isinstance(x,dict) and isinstance(y,dict):differences.extend(config_differences(x,y,p+'.'))
            elif x!=y:differences.append(dict(field=p,A=x,B=y))
        return differences
    core_by_id={r['run_id']:r for r in core};matched_diffs=[]
    for left,right in [('cc_S1_center_d120_mid','cc_S5_center_d182_mid'),('cc_S4_center_d182_lo','cc_S5_center_d182_mid'),
                       ('cc_S1_center_d120_mid','cc_S2_offset_d120_mid'),('cc_S3_offset_d182_lo','cc_S4_center_d182_lo'),
                       ('cc_O1_bb_d120_mid','cc_O1_bb_d182_lo'),('cc_O2_ms_d120_mid','cc_O2_ms_d182_lo')]:
        a=core_by_id[left+'/seed1'];b=core_by_id[right+'/seed1']
        matched_diffs.append(dict(A=a['uid'],B=b['uid'],A_config=a['forward_config'],B_config=b['forward_config'],
            excluded_nonphysics_sections=['notes','output'],differences=config_differences(read_yaml(Path(a['forward_config'])),read_yaml(Path(b['forward_config'])))))
    flat=[]
    for r in runs:
        row={k:r.get(k) for k in ('uid','run_id','campaign','arm','scope','scope_reason','seed_index','eligible_EO','eligible_AB_at_common_iteration','common_iteration',
            'forward_root','forward_config','forward_summary','reconstruction_config','truth_path','evaluation_arrays','evaluation_file',
            'sample_kind','sample_image_path','has_siemens_star','star_center_x_um','star_center_z_um','n_star','scan_nx','scan_nz','scan_step_um',
            'coherence_angular_fwhm_urad','expected_full_counts_per_position','expected_half_counts_per_position','exposure_s','aggregate_efficiency',
            'counts_seed','shared_source_seed','object_seed','B_forward_root','B_counts_seed','B_shared_source_seed','B_object_seed','B_expected_full_counts_per_position',
            'AB_counts_seed_distinct','AB_source_and_object_seeds_equal','AB_nominal_exposure_equal','noise_model','half_split_mode','energy_center_eV','full_even_odd_axes_identical')}
        for k in ('full','even','odd','B_full'):
            v=r.get(k,{})
            row.update({k+'_path':v.get('path'),k+'_exists':v.get('exists'),k+'_final_iteration':v.get('final_iteration'),
                k+'_read_path':v.get('read_path'),k+'_read_kind':v.get('read_kind'),k+'_available_iterations':json.dumps(v.get('available_iterations',[])),
                k+'_pixel_nm':v.get('pixel_nm'),k+'_n_frames':v.get('n_frames'),k+'_object_shape':json.dumps(v.get('datasets',{}).get('object_real',{}).get('shape')),
                k+'_crop_shape':json.dumps(v.get('datasets',{}).get('object_crop_real',{}).get('shape')),
                k+'_crop_x_extent_um':json.dumps([v.get('axes',{}).get('object_crop_x_m',{}).get(z) for z in ('min_m','max_m')]),
                k+'_crop_z_extent_um':json.dumps([v.get('axes',{}).get('object_crop_z_m',{}).get(z) for z in ('min_m','max_m')])})
        # Unit-explicit values in CSV; nested JSON uses native metres.
        for k in list(row):
            if k.endswith('_extent_um'):
                row[k]=json.dumps([x*1e6 if x is not None else None for x in json.loads(row[k])])
        row['exclusion_reasons']='; '.join(r.get('exclusion_reasons',[]));flat.append(row)
    with (out/'tables/run_inventory.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(flat[0]));wr.writeheader();wr.writerows(flat)
    result=dict(schema_version='local-frc-run-inventory/1.0',utc=datetime.now(timezone.utc).isoformat(),source_project=str(project),
        source_h5_count_c03=len(allh5),source_h5_count_by_arm=dict(Counter(p.relative_to(c3/'30_recon').parts[0] for p in allh5)),
        scope_counts=dict(scope_counts),primary_candidates=[r['uid'] for r in core],primary_count=len(core),primary_eligible_EO=sum(r['eligible_EO'] for r in core),
        primary_common_iterations=dict(Counter(str(r['common_iteration']) for r in core)),
        core_integrity_checks=dict(exactly_40_core_runs=len(core)==40,all_EO_usable=all(r['eligible_EO'] for r in core),
            all_AB_usable_at_common_iteration=all(r['eligible_AB_at_common_iteration'] for r in core),
            all_common_iteration_500=all(r['common_iteration']==500 for r in core),
            all_full_even_odd_axes_identical=all(r['full_even_odd_axes_identical'] for r in core),
            all_final_iterations_match_error_curve_length=all(r[k]['final_iteration_matches_error_length'] for r in core for k in ('full','even','odd','B_full')),
            all_AB_counts_seeds_distinct=all(r['AB_counts_seed_distinct'] for r in core),
            all_AB_source_object_seeds_equal=all(r['AB_source_and_object_seeds_equal'] for r in core),
            all_AB_expected_exposures_equal=all(r['AB_nominal_exposure_equal'] for r in core),
            all_Poisson_binomial_thinning=all(r['noise_model']=='Poisson' and r['half_split_mode']=='binomial_thinning' for r in core)),
        matched_forward_configuration_comparisons=matched_diffs,
        primary_exclusions=[dict(uid=r['uid'],reasons=r['exclusion_reasons']) for r in core if not r['eligible_EO']],
        runs=runs,elapsed_seconds=time.perf_counter()-t0,script_sha256=sha(__file__),historical_index=str(HISTORY),
        star_center_source=dict(path=str(project/'core/batey_lmj_ptycho_forward_benchmark_v6_sweep.py'),line=1119,
            convention='STAR centre in SCAN frame, same x_m/z_m frame used by reconstruction. Positive offset is not negated.'),
        natural_comparisons=[
            {'arms':['cc_S1_center_d120_mid','cc_S2_offset_d120_mid'],'varied':'star centre only in intended design; compare sample/noise seeds and config before causal attribution'},
            {'arms':['cc_S3_offset_d182_lo','cc_S4_center_d182_lo'],'varied':'star centre at lower photon budget and broader angular source'},
            {'arms':['cc_S4_center_d182_lo','cc_S5_center_d182_mid'],'varied':'photon budget at fixed centred star and ~181.818 urad angular source'},
            {'arms':['cc_S1_center_d120_mid','cc_S5_center_d182_mid'],'varied':'angular FWHM 120 vs ~181.818 urad at same nominal photon budget'},
            {'arms':['cc_S1_center_d120_mid','b30_star_d120_mid'],'varied':'20x20 vs 30x30 coverage; total dose changes, not a dose-matched geometry-only comparison'}],
        limitations=['This inventory reads metadata and coordinate vectors only; no object/probe/intensity images are read.',
            'Completed arrays and common iteration do not imply a scientific success or convergence.',
            'Counts/seeds/configuration indicate nominal independence; the count arrays are not exhaustively tested here.',
            'Additional c03 diagnostic runs are listed but excluded from the predefined primary core40 by scope, never by image quality or FRC result.',
            'The six c02 records are historical index context, not a complete enumeration of every c02 reconstruction.',
            'For final HDF5 object arrays read_kind=h5_final; for checkpoint objects axes still come from reconstruction.h5.'])
    (out/'metadata/run_inventory.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=clean))
    print(json.dumps({k:result[k] for k in ('source_h5_count_c03','scope_counts','primary_count','primary_eligible_EO','primary_common_iterations','primary_exclusions','elapsed_seconds')},ensure_ascii=False))

if __name__=='__main__':main()
