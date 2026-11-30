"""Fixed 1.16um phase-box assessment of existing named reconstructions only."""
from pathlib import Path
import sys,os,json,csv,hashlib,datetime,collections,re
sys.dont_write_bytecode=True
import numpy as np
import postprocess_core as c
e=c.e;OUT=c.HERE;FINAL=c.FINAL
ROWS=[];CURVES=[];ENSEMBLE=[];NATIVE=[];MAN=[];FAIL=[];CROSS=[];QA=[];SOURCES={};GROUPS=collections.defaultdict(list)

def read(n):return e.readcsv(OUT/'tables'/n)
def slug(x):return re.sub(r'[^A-Za-z0-9_.-]+','_',str(x))
def finite(x):return float(x)if np.isfinite(x)else None
def save():
 for name,rows in [('image_metrics.csv',ROWS),('frc_curves.csv',CURVES),('frc_ensemble_curves.csv',ENSEMBLE),('native_artifact_manifest.csv',NATIVE),('evaluation_manifest.csv',MAN),('not_evaluable.csv',FAIL)]:e.csvwrite(OUT/'tables'/name,rows)
 e.writejson(OUT/'reports/crossing_details.json',CROSS)

def identification(m,sampling,region='global'):
 seed=m.get('seed')or''
 case=slug(m['dataset']+'_'+m['arm']+'_seed'+seed+('_flux'+str(m['flux_multiplier'])if m.get('flux_multiplier')else''))
 return dict(case_id=case+'_'+sampling+'_'+region,dataset=m['dataset'],condition_id=m['dataset'],arm=m['arm'],seed=seed,group='individual',region_id=region,sampling=sampling,
             scope=m['scope'],photon_level=m['photon_level'],angular_fwhm_urad=m['angular_fwhm_urad'],expected_photons=m['expected_photons'],count_seed=m['count_seed'],source_seed=m['source_seed'],n_included=1,included_seeds=seed)

def frc_columns(cut):
 return dict(raw_FRC_nm=cut['full_period_nm'],raw_FRC_frequency_cycles_per_um=cut['cutoff_frequency_cycles_per_um'],raw_FRC_status=cut['public_status'],raw_FRC_bound_nm=cut['bound_full_period_nm'],raw_FRC_reentry=cut['sustained_reentry_after_cutoff'])

def evaluate_array(a,ident,do_pair=True):
 ident=dict(ident,pixel_nm=float(a['pixel_nm']),actual_n=len(a['x_um']),roi_side_um=len(a['x_um'])*float(a['pixel_nm'])/1000,
            mask_coverage=float(a['mask'].mean()),FRC_illumination_coverage=float(a['frc_mask'].mean()),source_support_coverage=float(a['source_support'].mean()))
 destination='arrays/'+ident['case_id']+'.npz';ident['array_path']=destination
 results={};spectra={}
 for stage,tag in [('baseline','before'),('box1160','after')]:
  p=a['full_'+tag+'_unaligned']
  g,error,display=c.phase_metrics(p,a['gt_phase'],a['mask'])
  a['full_'+tag]=display;a['error_'+tag+'_gt_raw']=error
  row=dict(**ident,stage=stage,GT_target='unfiltered',**(g or {}),GT_evaluable=g is not None)
  if do_pair and 'half1_'+tag+'_unaligned'in a:
   f,cut,valid=c.raw_frc(a['half1_'+tag+'_unaligned'],a['half2_'+tag+'_unaligned'],a['pixel_nm'],bool(a['frc_eligible']),common_band=True)
   row.update(frc_columns(cut));CROSS.append(dict(**ident,stage=stage,cutoff=cut));spectra[stage]=(f,cut,valid)
   for j in range(65):CURVES.append(dict(**ident,stage=stage,bin_index=j,frequency_cycles_per_um=float(f['freq_cycles_per_um'][j]),frc_raw=finite(f['signed'][j]),halfbit=float(f['halfbit_nominal'][j]),valid=bool(valid[j]),ring_count=int(f['ring_count'][j])))
   a['frc_'+tag]=f['signed'];a['frc_frequency']=f['freq_cycles_per_um'];a['halfbit']=f['halfbit_nominal'];a['frc_'+tag+'_valid']=valid
  else:row.update(raw_FRC_status='not_evaluable_from_existing_results'if do_pair else'not_computed_for_mean_images',raw_FRC_nm=None,raw_FRC_bound_nm=None)
  for role in('half1','half2'):
   if role+'_'+tag+'_unaligned'in a:a[role+'_'+tag]=c.phase_metrics(a[role+'_'+tag+'_unaligned'],a['gt_phase'],a['mask'])[2]
  ROWS.append(row);results[stage]=row
 g,error,display=c.phase_metrics(a['full_after_unaligned'],a['gt_filtered'],a['mask_secondary'])
 a['error_after_gt_filtered']=error;a['full_after_aligned_filtered_GT']=display
 ROWS.append(dict(**ident,stage='box1160',GT_target='box1160',GT_evaluable=g is not None,secondary_mask_coverage=float(a['mask_secondary'].mean()),**(g or {})))
 np.savez_compressed(OUT/destination,**a)
 return results,spectra,destination

def regression(m,a,results,spectra,ident):
 p=Path(m['cache_path'])if m.get('cache_path')else None
 if ident['sampling']=='matched116_C146'and ident['region_id']=='global'and p and p.exists():
  with np.load(p)as old:
   if 'frc_raw'in old and spectra:
    delta=float(np.nanmax(abs(spectra['baseline'][0]['signed']-old['frc_raw'])))
    QA.append(dict(check='Baseline raw FRC versus archived',case_id=ident['case_id'],max_abs_difference=delta,passed=delta<1e-8))
   g,_,_=c.phase_metrics(old['full_phase'],old['gt_phase'],old['mask'])
   if g and results['baseline'].get('rmse_circ_rad')is not None:
    d=abs(g['rmse_circ_rad']-results['baseline']['rmse_circ_rad']);QA.append(dict(check='Baseline GT RMSE versus archived',case_id=ident['case_id'],difference=d,passed=d<1e-8))

def process(m):
 states={};case=slug(m['dataset']+'_'+m['arm']+'_seed'+(m['seed']or'')+('_flux'+str(m['flux_multiplier'])if m.get('flux_multiplier')else''))
 for role in('full','half1','half2'):
  path=m.get(role+'_path')
  if not path:continue
  s=c.load_state(path);states[role]=s;SOURCES[path]=s['source_stat']
  dest='processed_native/'+case+'_'+role+'.npz';record=c.save_native(s,OUT/dest)
  record.update(dataset=m['dataset'],condition_id=m['dataset'],arm=m['arm'],seed=m['seed'],role=role,scope=m['scope'],path=dest,artifact_scope='full_saved_object_crop_with_original_canvas_halo')
  NATIVE.append(record)
 specs=[('matched116_C146','matched116',146,(0.,0.),'global')]
 if m['dataset']in('S2','N1','N2'):specs.append(('native_C297','native',297,(0.,0.),'global'))
 if m['dataset']=='B30_star':
  geo=e.readcsv(FINAL/'native_grid_metrics/tables/roi_geometry_revision5.csv')
  for region in ['C']+[f'M{i}'for i in range(8)]:
   for width in([103]if region=='C'else[103,131]):
    gg=next(x for x in geo if x['region_id']==region and int(x['width116_px'])==width and x['sampling']=='matched116')
    center=(float(gg['center_x_um']),float(gg['center_z_um']))
    specs.append((f'matched116_C{width}','matched116',width,center,region))
    if region=='C':specs.append(('native_C210','native',210,center,region))
 for name,sampling,n,center,region in specs:
  ident=identification(m,name,region)
  try:
   a=c.prepare_roi(states,m['gt_path'],m['forward_config_path'],sampling,n,center)
   results,spectra,dest=evaluate_array(a,ident)
   regression(m,a,results,spectra,ident)
   MAN.append(dict(**ident,array_path=dest,full_path=m['full_path'],half1_path=m['half1_path'],half2_path=m['half2_path'],gt_path=m['gt_path'],forward_config_path=m['forward_config_path'],evaluation_status='evaluated',GT_mask_coverage=float(a['mask'].mean()),secondary_GT_mask_coverage=float(a['mask_secondary'].mean())))
   key=(m['dataset'],m['arm'],name,region,m['photon_level'],m['angular_fwhm_urad'])
   GROUPS[key].append(dict(ident=ident,array_path=dest,spectra=spectra))
   if name=='matched116_C146':print('ROI',case,'RMSE',results['baseline'].get('rmse_circ_rad'),'->',results['box1160'].get('rmse_circ_rad'),'raw FRC',results['baseline'].get('raw_FRC_nm'),'->',results['box1160'].get('raw_FRC_nm'),flush=True)
  except Exception as exc:
   FAIL.append(dict(**ident,reason=type(exc).__name__+': '+str(exc),full_path=m['full_path']))
   print('ROI_FAILED',case,name,region,str(exc),flush=True)
 save()

def ensemble(items,group):
 entries=items;ident=dict(entries[0]['ident']);seeds=[int(x['ident']['seed'])for x in entries if str(x['ident']['seed']).isdigit()]
 ident.update(group=group,seed='',n_included=len(entries),included_seeds=','.join(map(str,seeds)))
 ident['case_id']=slug(ident['dataset']+'_'+group+'_'+ident['sampling']+'_'+ident['region_id'])
 aitems=[]
 for item in entries:
  with np.load(OUT/item['array_path'])as z:aitems.append({k:z[k]for k in z.files})
 first=aitems[0]
 a={k:first[k]for k in('gt_phase','gt_filtered','x_um','z_um','pixel_nm')}
 for k in('mask','mask_secondary','frc_mask','source_support'):a[k]=np.logical_and.reduce([x[k]for x in aitems])
 a['illumination']=np.mean([x['illumination']for x in aitems],axis=0);a['frc_eligible']=np.array(all(bool(x['frc_eligible'])for x in aitems)and a['frc_mask'].mean()>=.9)
 for x in aitems[1:]:
  assert np.allclose(x['x_um'],first['x_um'],atol=1e-10)and np.allclose(x['z_um'],first['z_um'],atol=1e-10)
  assert np.allclose(x['gt_phase'],first['gt_phase'],atol=1e-9,equal_nan=True)
 for role in('full','half1','half2'):
  for tag in('before','after'):
   key=role+'_'+tag+'_unaligned'
   if key in first:a[key]=np.mean([x[key]for x in aitems],axis=0)
 results,_,dest=evaluate_array(a,ident,do_pair=False)
 for stage in('baseline','box1160'):
  if not all(stage in x['spectra']for x in entries):continue
  spectra=[x['spectra'][stage]for x in entries];f0=spectra[0][0]
  valid=np.logical_and.reduce([x[2]for x in spectra]);y=np.array([x[0]['signed']for x in spectra]);mu=np.full(65,np.nan);sd=mu.copy()
  mu[valid]=y[:,valid].mean(axis=0);sd[valid]=y[:,valid].std(axis=0,ddof=1)
  cut=e.cutoff_from_curve(f0['freq_cycles_per_um'],mu,f0['halfbit_nominal'],valid);cut['public_status']=e.public_status(cut['status'])
  CROSS.append(dict(**ident,stage=stage,aggregation='mean_individual_raw_FRC',cutoff=cut))
  for j in range(65):ENSEMBLE.append(dict(**ident,stage=stage,bin_index=j,frequency_cycles_per_um=float(f0['freq_cycles_per_um'][j]),rawcurve_mean=finite(mu[j]),sample_sd=finite(sd[j]),band_lower=finite(mu[j]-sd[j]),band_upper=finite(mu[j]+sd[j]),halfbit=float(f0['halfbit_nominal'][j]),valid=bool(valid[j]),n=len(entries),**frc_columns(cut)))
  results[stage].update(frc_columns(cut),FRC_aggregation='mean_of_individual_raw_curves_not_FRC_of_mean_images')
 MAN.append(dict(**ident,array_path=dest,evaluation_status='mean full image and separate seed-curve mean',input_array_paths=json.dumps([x['array_path']for x in entries])))

def main():
 inventory=read('reconstruction_input_inventory.csv')
 # Alias selection is semantic, never based on image quality: name shared pilot
 # offset/cal_d120 files by their control identity for the existing control plots.
 canonical={};aliases=[]
 for m in inventory:
  path=m['full_path']
  if path not in canonical or m['dataset']=='d120':canonical[path]=m
 for m in inventory:
  ref=canonical[m['full_path']]
  aliases.append(dict(dataset=m['dataset'],arm=m['arm'],seed=m['seed'],full_path=m['full_path'],canonical_dataset=ref['dataset'],canonical_arm=ref['arm'],canonical_seed=ref['seed'],is_alias=(m['dataset'],m['arm'])!=(ref['dataset'],ref['arm'])))
 e.csvwrite(OUT/'tables/logical_source_aliases.csv',aliases)
 items=list(canonical.values());items.sort(key=lambda m:((['S2','S3','N1','N2','d120','d182','d182lo'].index(m['dataset'])if m['dataset']in ['S2','S3','N1','N2','d120','d182','d182lo']else 99),m['dataset'],m['arm'],m['seed']))
 for i,m in enumerate(items,1):
  print('PROCESS',i,'/',len(items),m['dataset'],m['arm'],m['seed'],flush=True)
  try:process(m)
  except Exception as exc:FAIL.append(dict(dataset=m['dataset'],arm=m['arm'],seed=m['seed'],full_path=m['full_path'],reason=type(exc).__name__+': '+str(exc)));print('SOURCE_FAILED',str(exc),flush=True)
 for key,items in GROUPS.items():
  if len(items)<2 or not all(str(x['ident']['seed']).isdigit()for x in items):continue
  ensemble(items,'all_'+key[1])
  if key[0]=='S3'and key[1]=='A':ensemble([x for x in items if int(x['ident']['seed'])in(2,4,5)],'selected_A')
 immutable=[]
 for path,before in SOURCES.items():
  st=Path(path).stat();immutable.append(dict(path=path,unchanged=st.st_size==before['bytes']and st.st_mtime_ns==before['mtime_ns'],**before))
 effects=[]
 for before in [r for r in ROWS if r['stage']=='baseline'and r['GT_target']=='unfiltered']:
  after=next(r for r in ROWS if r['case_id']==before['case_id']and r['stage']=='box1160'and r['GT_target']=='unfiltered')
  secondary=next(r for r in ROWS if r['case_id']==before['case_id']and r['stage']=='box1160'and r['GT_target']=='box1160')
  effect={k:before[k]for k in('case_id','dataset','condition_id','arm','seed','group','region_id','sampling','scope','n_included','array_path')}
  for k in('rmse_circ_rad','mae_circ_rad','phase_pearson_r','contrast_transfer_diagnostic','gradient_correlation','gradient_transfer_diagnostic'):
   b=before.get(k);a=after.get(k);effect[k+'_before']=b;effect[k+'_after']=a;effect[k+'_delta']=a-b if a is not None and b is not None else None
  for k in('rmse_circ_rad','mae_circ_rad'):
   b=before.get(k);a=after.get(k);effect[k+'_reduction_percent']=100*(1-a/b)if a is not None and b else None;effect[k+'_against_filtered_GT']=secondary.get(k)
  for tag,row in [('before',before),('after',after)]:
   for k in('raw_FRC_nm','raw_FRC_status','raw_FRC_bound_nm','raw_FRC_reentry'):effect[k+'_'+tag]=row.get(k)
  effects.append(effect)
 e.csvwrite(OUT/'tables/paired_effects.csv',effects)
 save();summary=dict(frozen_protocol='reports/EVALUATOR_PROTOCOL.json',logical_references=len(inventory),unique_full_inputs=len(canonical),unique_states=len(SOURCES),native_artifacts=len(NATIVE),metric_rows=len(ROWS),array_manifest='tables/evaluation_manifest.csv',paired_effects='tables/paired_effects.csv',n_failures=len(FAIL),mean_groups=[dict(dataset=r['dataset'],group=r['group'],region_id=r['region_id'],sampling=r['sampling'],stage=r['stage'],rmse=r.get('rmse_circ_rad'),mae=r.get('mae_circ_rad'),raw_FRC_nm=r.get('raw_FRC_nm'),raw_FRC_status=r.get('raw_FRC_status'))for r in ROWS if r['group']!='individual'and r['GT_target']=='unfiltered'],baseline_regressions=QA,all_baseline_regressions_pass=all(x['passed']for x in QA),sources_unchanged=all(x['unchanged']for x in immutable))
 e.writejson(OUT/'tables/summary.json',summary);e.writejson(OUT/'reports/NUMERICAL_QA.json',dict(summary=summary,baseline_regression=QA,source_immutability=immutable,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 print('DONE',json.dumps({k:summary[k]for k in('logical_references','unique_full_inputs','unique_states','native_artifacts','metric_rows','n_failures','all_baseline_regressions_pass')},indent=2),flush=True)

if __name__=='__main__':main()
