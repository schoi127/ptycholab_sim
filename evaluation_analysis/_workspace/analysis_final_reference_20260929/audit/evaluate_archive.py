"""Read-only evaluation of archived reconstruction states, never reconstruction.

All HDF5 opens are mode r. No simulation/reconstruction module is imported.
Historical algorithms and conditions are explicitly excluded from manuscript pooling.
"""
from pathlib import Path
import os,sys,csv,json,hashlib,importlib.util,collections,re,gzip
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np,h5py,yaml
HERE=Path(__file__).resolve().parent;OUT=HERE.parent;SOURCE=Path(os.environ.setdefault('PTYCHOLAB_SIM_ROOT',str(Path(__file__).resolve().parents[4]/'simulation_reconstruction')));os.environ.setdefault('PTYCHOLAB_SIM_DATA_ROOT',os.environ['PTYCHOLAB_SIM_ROOT'])
spec=importlib.util.spec_from_file_location('final_evaluator',OUT/'scripts/evaluate_final.py');E=importlib.util.module_from_spec(spec);spec.loader.exec_module(E)
GRID=(np.arange(146)-72.5)*.116
ALIASES={'full':'full','h5_full':'full','even':'even','h5_half_A':'even','odd':'odd','h5_half_B':'odd','even_epoch':'even_epoch','odd_epoch':'odd_epoch'}
def remap(s):
    if not s:return None
    s=os.path.expandvars(str(s))
    if '/ptycholab_v10/' in s:return SOURCE/s.split('/ptycholab_v10/',1)[1]
    return Path(s)
def loadjson(p):
    try:return json.loads(p.read_text())
    except Exception:return {}
def safe(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,bytes):return x.decode(errors='replace')
    return x
def objload(p):
    with h5py.File(p,'r') as h:
        if 'object_crop_x_m' not in h or 'object_crop_z_m' not in h:raise ValueError('missing physical object crop coordinates')
        x=h['object_crop_x_m'][:]*1e6;z=h['object_crop_z_m'][:]*1e6
        if 'object_crop_real' in h:
            obj=h['object_crop_real'][:].astype(float)+1j*h['object_crop_imag'][:].astype(float)
        else:
            xx=h['object_x_m'][:]*1e6;zz=h['object_z_m'][:]*1e6
            ix=int(np.argmin(abs(xx-x[0])));iz=int(np.argmin(abs(zz-z[0])))
            obj=h['object_real'][iz:iz+len(z),ix:ix+len(x)].astype(float)+1j*h['object_imag'][iz:iz+len(z),ix:ix+len(x)].astype(float)
        xx=h['object_x_m'][:]*1e6;zz=h['object_z_m'][:]*1e6
        ix=int(np.argmin(abs(xx-x[0])));iz=int(np.argmin(abs(zz-z[0])))
        illum=h['illumination_map'][iz:iz+len(z),ix:ix+len(x)].astype(float);illum/=illum.max()
        attrs={k:safe(v) for k,v in h.attrs.items()}
    return x,z,obj,illum,attrs
def clean(r):
    return {k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in r.items()}
def main():
    inv=list(csv.DictReader((HERE/'all_stored_reconstruction_inventory.csv').open()))
    groups=collections.defaultdict(list)
    for r in inv:groups[r['run_dir']].append(r)
    # Exact saved output paths provide a config fallback where old run_summary is absent.
    config_index=collections.defaultdict(list)
    ip=HERE/'directory_tree_inventory.csv'
    with (ip.open() if ip.exists() else gzip.open(str(ip)+'.gz','rt')) as f:
        for row in csv.DictReader(f):
            p=Path(row['path'])
            if p.suffix not in ('.yaml','.yml') or 'recon' not in str(p):continue
            try:
                cfg=yaml.safe_load(p.read_text());op=remap(cfg.get('output',{}).get('out_root'))
                if op:config_index[str(op)].append((p,cfg))
            except Exception:pass
    # Primary evaluator owns 40 complete A-arm cases and their available full-only B repeats.
    old=loadjson(E.LEGACY/'metadata/run_inventory.json')
    handled={str(Path(r['full']['path']).parent.parent) for r in old.get('runs',[]) if r.get('scope')=='primary_c03' and r.get('eligible_EO')}
    handled|={x+'_pseedB' for x in list(handled)}
    rows=[];elig=[];rings=[];details=[];seen_arrays={};total=len(groups)
    for i,(runstr,items) in enumerate(sorted(groups.items()),1):
        run=Path(runstr);roles={ALIASES.get(r['role'],r['role']):Path(r['path']) for r in items};runid=str(run.relative_to(SOURCE))
        stored_role_names=','.join(sorted(roles));epoch_pair=False
        if 'even' not in roles and 'odd' not in roles and 'even_epoch' in roles and 'odd_epoch' in roles:
            roles['even']=roles.pop('even_epoch');roles['odd']=roles.pop('odd_epoch');epoch_pair=True
        b={'archive_run_id':runid,'source_run_dir':str(run),'scope':'historical archive; excluded from main-dataset pooling','existing_roles':stored_role_names,'epoch_split_diagnostic':epoch_pair,'n_existing_reconstructions':len(items),'primary_evaluator_owns':runstr in handled,'roi':'matched116_C146','evaluation_pixel_nm':116.0,'roi_side_um':16.936}
        if runstr in handled:
            elig.append(dict(**b,status='evaluated in primary/context final tables',reason='Primary evaluator owns this exact run; not duplicated in archive table'));continue
        summary=loadjson(run/'run_summary.json');cp=remap(summary.get('config_path'));cfg={};reason=[]
        if cp and cp.exists():
            try:cfg=yaml.safe_load(cp.read_text())
            except Exception as ex:reason.append('invalid reconstruction config: '+str(ex))
        else:
            possible=config_index.get(runstr,[])
            unique_inputs={str(remap(c.get('input',{}).get('data_root'))) for _,c in possible}
            if len(possible)==1:cp,cfg=possible[0]
            elif possible and len(unique_inputs)==1:
                cp,cfg=possible[0];reason.append('multiple reconstruction config files share the same forward input; actual algorithm fields taken from HDF5')
            else:reason.append('no unique saved reconstruction config mapping')
        data=remap(cfg.get('input',{}).get('data_root'));fp=(data/'used_config.yaml') if data else None
        fc={}
        if fp and fp.exists():
            try:fc=yaml.safe_load(fp.read_text())
            except Exception as ex:reason.append('invalid forward metadata: '+str(ex))
        tp=(data/'truth_object_maps.h5') if data else None
        if tp and not tp.exists():
            alternatives=list(data.glob('*truth*object*.h5')) if data.exists() else []
            if len(alternatives)==1:tp=alternatives[0]
        b.update(reconstruction_config_path=str(cp) if cp else '',forward_data_path=str(data) if data else '',forward_config_path=str(fp) if fp else '',gt_path=str(tp) if tp and tp.exists() else '',object=fc.get('sample',{}).get('pattern','unknown'),angular_fwhm_urad=fc.get('partial_coherence',{}).get('angular_fwhm_urad'),scan_nx=fc.get('scan',{}).get('nx'),scan_nz=fc.get('scan',{}).get('nz'),reconstruction_method=cfg.get('reconstruction',{}).get('method'),reconstruction_blur=cfg.get('partial_coherence',{}).get('mode'),source_seed=fc.get('photon_statistics',{}).get('rng_seed'),count_seed=fc.get('photon_statistics',{}).get('counts_rng_seed'),poissonize=fc.get('photon_statistics',{}).get('poissonize'),half_split_mode=fc.get('temporal',{}).get('half_split_mode'))
        loaded={};errors={};iterations={}
        for role,p in roles.items():
            try:
                x,z,o,illum,attrs=objload(p);wx=E.weights(x,GRID);wz=E.weights(z,GRID)
                u=o/np.maximum(abs(o),1e-30);uu=wz@u@wx.T;ii=wz@illum@wx.T
                ph,_=E.phasefield(uu);loaded[role]={'unit':uu,'phase':ph,'illum':ii,'native':(x,z,o,wx,wz),'attrs':attrs}
                rs=loadjson(p.parent/'reconstruction_summary.json');iterations[role]=rs.get('n_iterations',attrs.get('n_iterations'))
                h=hashlib.sha256(np.ascontiguousarray(o).tobytes()).hexdigest();loaded[role]['native_phase_source_sha256']=h
                if h in seen_arrays:loaded[role]['identical_array_to']=seen_arrays[h]
                else:seen_arrays[h]=str(p)
            except Exception as ex:errors[role]=type(ex).__name__+': '+str(ex)
        actual=loaded.get('full',loaded.get('even',{})).get('attrs',{})
        b.update(iterations=json.dumps(iterations),load_errors=json.dumps(errors),metadata_notes='; '.join(reason),full_path=str(roles.get('full','')),half1_path=str(roles.get('even','')),half2_path=str(roles.get('odd','')),actual_method=actual.get('method'),actual_n_probe_modes=actual.get('n_probe_modes',1),historical_modes_infeasible=actual.get('MODES_INFEASIBLE'),actual_blur_form=actual.get('blur_aware_form'))
        row=dict(**b,gt_status='not evaluable from existing results',gt_reason='',frc_status='not evaluable from existing results',frc_reason='')
        if 'full' not in loaded:row['gt_reason']='full state missing or not usable: '+errors.get('full','not stored')
        elif not tp or not tp.exists() or not fp or not fp.exists():row['gt_reason']='saved GT thickness maps or corresponding material metadata missing'
        else:
            try:
                a=loaded['full'];x,z,o,wx,wz=a['native'];truth=E.load_truth(tp,x*1e-6,z*1e-6,fp)
                needed=np.outer(np.any(abs(wz)>0,axis=0),np.any(abs(wx)>0,axis=0))
                if not truth['valid'][needed].all():raise ValueError('saved GT does not cover full fixed-ROI antialias support')
                tu=wz@np.exp(1j*np.nan_to_num(truth['phase'],nan=0))@wx.T;mask=a['illum']>=.25
                if mask.sum()<8:raise ValueError('insufficient illuminated pixels for GT phase error')
                m,e=E.gt_metrics(a['unit'],tu,mask);gp,_=E.phasefield(tu)
                row.update(**m,gt_status='evaluated',gt_reason='',phase_pearson_r=float(np.corrcoef(a['phase'][mask],gp[mask])[0,1]),gt_native_array_sha256=a['native_phase_source_sha256'],identical_full_array_to=a.get('identical_array_to',''))
            except Exception as ex:row['gt_reason']=type(ex).__name__+': '+str(ex)
        missing=[r for r in ('even','odd') if r not in loaded]
        if missing:row['frc_reason']='missing/unusable half state(s): '+','.join(missing)
        elif iterations.get('even')!=iterations.get('odd'):row['frc_reason']='stored final half states have different iteration counts; no checkpoint selection introduced'
        else:
            try:
                masks=[loaded[r]['illum']>=.25 for r in ('even','odd')];mask=(loaded['full']['illum']>=.25) if 'full' in loaded else masks[0]&masks[1]
                coverage=float(mask.mean());row['illumination25_coverage']=coverage
                if coverage<.9:raise ValueError(f'fixed ROI illumination coverage {coverage:.6g} below 0.90')
                f=E.calculate_frc(loaded['even']['phase'],loaded['odd']['phase'],116.);cuts,arr=E.all_crossings(f)
                row.update(frc_status='evaluated',frc_reason='',half_iteration=iterations.get('even'))
                row['frc_noise_interpretation']=('temporal epoch diagnostic: halves may carry different expected intensities' if epoch_pair else ('photon-noise half consistency' if fc.get('photon_statistics',{}).get('poissonize') else 'diagnostic: noise independence not established or no Poisson noise'))
                for k,c in cuts.items():
                    row['frc_'+k+'_nm']=c['full_period_nm'];row['frc_'+k+'_status']=c['public_status'];row['frc_'+k+'_bound_nm']=c['bound_full_period_nm']
                    details.append(dict(archive_run_id=runid,estimator=k,**c))
                    for j in range(65):rings.append(dict(archive_run_id=runid,estimator=k,bin_index=j,frequency_cycles_per_um=float(f['freq_cycles_per_um'][j]),frc=float(arr['frc_'+k][j]) if np.isfinite(arr['frc_'+k][j]) else None,halfbit=float(f['halfbit_nominal'][j]),valid=bool(arr['frc_'+k+'_valid'][j])))
            except Exception as ex:row['frc_reason']=type(ex).__name__+': '+str(ex)
        rows.append(clean(row));elig.append(dict(**b,status='postanalysis attempted',gt_status=row['gt_status'],gt_reason=row['gt_reason'],frc_status=row['frc_status'],frc_reason=row['frc_reason']))
        if i%10==0:
            print(f'archive group {i}/{total}; GT={sum(r["gt_status"]=="evaluated" for r in rows)} FRC={sum(r["frc_status"]=="evaluated" for r in rows)}',flush=True)
            E.csvwrite(OUT/'tables/archive_postanalysis.csv',rows);E.csvwrite(OUT/'tables/archive_eligibility_manifest.csv',elig)
    E.csvwrite(OUT/'tables/archive_postanalysis.csv',rows);E.csvwrite(OUT/'tables/archive_eligibility_manifest.csv',elig);E.csvwrite(OUT/'tables/archive_frc_curves.csv',rings);E.writejson(HERE/'archive_crossings.json',details)
    summary={'all_run_directories':total,'primary_evaluator_owned':sum(r['primary_evaluator_owns'] for r in elig),'archive_attempted':len(rows),'archive_gt_evaluated':sum(r['gt_status']=='evaluated' for r in rows),'archive_frc_evaluated':sum(r['frc_status']=='evaluated' for r in rows),'gt_reasons':dict(collections.Counter(r['gt_reason'] for r in rows if r['gt_reason'])),'frc_reasons':dict(collections.Counter(r['frc_reason'] for r in rows if r['frc_reason'])),'all_reconstruction_files_accounted':sum(r['n_existing_reconstructions'] for r in elig),'array_duplicate_count':sum(bool(r.get('identical_full_array_to')) for r in rows),'policy':'Historical results are not pooled with final manuscript datasets. Same fixed evaluation settings; failures and missing data retained.'}
    E.writejson(HERE/'archive_postanalysis_summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
