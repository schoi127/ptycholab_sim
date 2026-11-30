#!/usr/bin/env python3
"""Read-only postanalysis of archived single-factor controls; no reconstruction."""
from pathlib import Path
import os,sys,json,csv,hashlib,datetime,importlib.util
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
OUT=Path(__file__).resolve().parents[1];FINAL=OUT.parent
sys.path.insert(0,str(FINAL/'scripts'));import evaluate_final as e
spec=importlib.util.spec_from_file_location('archive_reader',FINAL/'audit/evaluate_archive.py');reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
GRID=(np.arange(146)-72.5)*.116
manifest=json.loads((OUT/'reports/recommended_controls.json').read_text())
truth_cache={};source_stats={};regression=[];curves=[];crossings=[]
old={r['source_run_dir']:r for r in e.readcsv(FINAL/'tables/archive_postanalysis.csv')}
for r in e.readcsv(FINAL/'tables/all_final_metrics.csv'):
 if r.get('run_id'):
  path=str(reader.SOURCE)+'/campaigns/c03_930nm_validation_20260910/30_recon/'+r['run_id'];old[path]=r

def stat(p):
 q=Path(p);s=q.stat();source_stats[str(q)]={'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
def load_one(m,with_halves=True):
 units={};phas={};info={};illum=None;truthunit=None
 for role in ('full','half1','half2'):
  path=m.get(role+'_path')
  if not path or(role!='full'and not with_halves):continue
  stat(path);x,z,obj,il,attrs=reader.objload(Path(path));wx=e.weights(x,GRID);wz=e.weights(z,GRID)
  u=obj/np.maximum(abs(obj),1e-30);uu=wz@u@wx.T;units[role]=uu
  phas[role],info[role]=e.phasefield(uu)
  if role=='full':
   illum=wz@il@wx.T
   key=(m['gt_path'],hashlib.sha256(x.tobytes()+z.tobytes()).hexdigest())
   if key not in truth_cache:
    stat(m['gt_path']);truth=e.load_truth(m['gt_path'],x*1e-6,z*1e-6,m['forward_config_path']);needed=np.outer(np.any(abs(wz)>0,axis=0),np.any(abs(wx)>0,axis=0))
    if not truth['valid'][needed].all():raise ValueError('stored GT lacks antialias support')
    truth_cache[key]=wz@np.exp(1j*np.nan_to_num(truth['phase'],nan=0))@wx.T
   truthunit=truth_cache[key]
 mask=illum>=.25
 gp,_=e.phasefield(truthunit);gtm,error=e.gt_metrics(units['full'],truthunit,mask)
 display={r:e.aligned_display(p,gp,mask)for r,p in phas.items()}
 gtm['phase_pearson_r']=float(np.corrcoef(display['full'][mask],gp[mask])[0,1]);gtm['gt_phase_std_rad']=float(gp[mask].std());gtm['recon_phase_std_rad']=float(display['full'][mask].std())
 arr=dict(full_phase=display['full'],gt_phase=gp,error=error,mask=mask,x_um=GRID,z_um=GRID,pixel_nm=116.,illumination=illum)
 if 'half1'in display:arr.update(half1_phase=display['half1'],half2_phase=display['half2'])
 return arr,gtm,phas

def evaluate(m,flux=False):
 cid=m.get('control_id',m['family']+'_'+str(int(m['flux_multiplier'])) if flux else '')
 variant=m.get('variant','historical_fullonly');a,g,phas=load_one(m,not flux)
 row=dict(control_id=cid,variant=variant,source_run_dir=m['run_dir'],run_id=m['run_id'],angular_fwhm_urad=m['angular_fwhm_urad'],source_flux_photons_per_s=m['source_flux_photons_per_s'],exposure_s=m['exposure_s'],detector_qe=m['detector_qe'],expected_photon_count=m['expected_open_count'],count_seed=m['count_seed'],source_seed=m['source_seed'],sampling='matched116_C146',pixel_nm=116.,roi_side_um=16.936,frc_eligible=float(a['mask'].mean())>=.90,illumination25_coverage=float(a['mask'].mean()),**g)
 if flux:row.update(family=m['family'],flux_multiplier=m['flux_multiplier'],actual_iterations=m['actual_iterations'],original_n_star=m['n_star'])
 else:row.update(angular_ladder=m['angular_ladder'],count_pair=m['count_pair'])
 if 'half1'in phas:
  f=e.calculate_frc(phas['half1'],phas['half2'],116.)
  for key,width in [('raw',1),('ma3',3)]:
   yy,v=e.smooth(f['signed'],f['valid'],width);c=e.cutoff_from_curve(f['freq_cycles_per_um'],yy,f['halfbit_nominal'],v)
   row['frc_'+key+'_nm']=c['full_period_nm']if row['frc_eligible']else None
   row['frc_'+key+'_status']=e.public_status(c['status'])if row['frc_eligible']else'no_valid_crossing'
   row['frc_'+key+'_bound_nm']=c['bound_full_period_nm']if row['frc_eligible']else None
   row['frc_'+key+'_reentry']=c['sustained_reentry_after_cutoff'];crossings.append(dict(control_id=cid,variant=variant,estimator=key,**c))
   for j in range(len(yy)):curves.append(dict(control_id=cid,variant=variant,estimator=key,angular_fwhm_urad=m['angular_fwhm_urad'],expected_photon_count=m['expected_open_count'],bin_index=j,frequency_cycles_per_um=float(f['freq_cycles_per_um'][j]),frc=float(yy[j])if np.isfinite(yy[j])else None,halfbit=float(f['halfbit_nominal'][j]),valid=bool(v[j]),ring_count=int(f['ring_count'][j])))
 else:
  for key in ['raw','ma3']:row.update({f'frc_{key}_nm':None,f'frc_{key}_status':'not_evaluable_from_existing_results',f'frc_{key}_bound_nm':None})
  row['frc_reason']='No stored half reconstructions; full-data GT only.'
 row['frc_nominal_nm']=row['frc_ma3_nm'];row['frc_nominal_status']=row['frc_ma3_status'];row['frc_nominal_bound_nm']=row['frc_ma3_bound_nm']
 dest=OUT/('arrays_source_flux'if flux else'arrays_control');dest.mkdir(exist_ok=True)
 name=cid+('_A'if variant=='A_triplet'else'_B'if variant=='B_fullonly'else'');np.savez_compressed(dest/(name+'.npz'),**a)
 row['array_path']=str((dest/(name+'.npz')).relative_to(OUT))
 prev=old.get(m['run_dir'],{})
 for key in ['rmse_circ_rad','mae_circ_rad','frc_ma3_nm']:
  before=prev.get(key);after=row.get(key)
  if before not in('',None)and after is not None:
   delta=float(after)-float(before);regression.append(dict(control_id=cid,variant=variant,metric=key,archived=float(before),recomputed=after,difference=delta,passed=abs(delta)<1e-8))
 print(cid,variant,'RMSE',round(row['rmse_circ_rad'],5),'MA3',row['frc_ma3_nm'],row['frc_ma3_status'],flush=True)
 return row

rows=[evaluate(m)for m in manifest['recommended_offset_controls']]
e.csvwrite(OUT/'tables/control_metrics.csv',rows);e.csvwrite(OUT/'tables/control_frc_curves.csv',curves);e.writejson(OUT/'reports/control_crossing_details.json',crossings)
conditions={}
for cid in dict.fromkeys(r['control_id']for r in rows):
 rr=[r for r in rows if r['control_id']==cid];a=next(r for r in rr if r['variant']=='A_triplet');b=next(r for r in rr if r['variant']=='B_fullonly')
 conditions[cid]=dict(A=a,B=b,n_half_pairs=1,n_full_realizations=2,rmse_full_A_B=e.stats([r['rmse_circ_rad']for r in rr]),mae_full_A_B=e.stats([r['mae_circ_rad']for r in rr]),phase_pearson_full_A_B=e.stats([r['phase_pearson_r']for r in rr]))
summary=dict(protocol='fixed signed phase Hann65-ring MA3, half-bit, support3/below3, C146 at116nm; same final evaluator; no parameter tuning',conditions=conditions,angular_level_order=[m['control_id']for m in manifest['recommended_offset_controls']if m['variant']=='A_triplet'and m['angular_ladder']],count_pairs=[{'angular_fwhm_urad':150.,'LOW':'d150lo','MID':'d150'},{'angular_fwhm_urad':181.8180769230769,'LOW':'d182lo','MID':'d182'}],repeat_scope='one A halfpair per condition; A and B give two full-data GT observations, never two FRC repeats; no average images used')
e.writejson(OUT/'tables/control_summary.json',summary)
flux=[evaluate(m,True)for m in manifest['historical_source_flux_controls']]
e.csvwrite(OUT/'tables/source_flux_metrics.csv',flux)
e.writejson(OUT/'tables/source_flux_summary.json',{'scope':'Historical centered n_star36 source-flux-only full-data comparisons; different model and reconstruction family from primary C03; no halfpairs','families':{family:sorted([r for r in flux if r['family']==family],key=lambda x:x['source_flux_photons_per_s'])for family in dict.fromkeys(r['family']for r in flux)}})
e.csvwrite(OUT/'tables/control_regression_validation.csv',regression)
immut=[]
for path,s in source_stats.items():
 st=Path(path).stat();immut.append(dict(path=path,bytes_before=s['bytes'],bytes_after=st.st_size,mtime_ns_before=s['mtime_ns'],mtime_ns_after=st.st_mtime_ns,unchanged=s['bytes']==st.st_size and s['mtime_ns']==st.st_mtime_ns))
e.writejson(OUT/'reports/control_postanalysis_QA.json',{'offset_rows':len(rows),'flux_rows':len(flux),'regression_n':len(regression),'regression_failed':[r for r in regression if not r['passed']],'source_immutability':immut,'all_read_sources_unchanged':all(r['unchanged']for r in immut),'policy':'Only original HDF5 mode r and same stored-data postanalysis; no forward/noise/reconstruction; all outputs controls_and_averages only.'})
print('Finished; regression',len(regression),'failed',sum(not r['passed']for r in regression),flush=True)
