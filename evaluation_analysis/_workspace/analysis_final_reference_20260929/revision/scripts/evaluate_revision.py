#!/usr/bin/env python3
"""Revision-only, read-only re-evaluation of existing reconstructions.

Nominal FRC is now the three-bin estimator of this revision. Existing final outputs
and original reconstruction files are never modified.
"""
from pathlib import Path
import os,sys,json,csv,copy,datetime,hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
sys.dont_write_bytecode=True
import numpy as np,h5py

OUT=Path(__file__).resolve().parents[1]
FINAL=OUT.parent
sys.path.insert(0,str(FINAL/'scripts'))
import evaluate_final as e
from study_io import load_triplet,phase_input,fixed_rois,crop,native_slice
from gt_support import load_truth

GLOBAL=('S2','S3','N1','N2')
PROTOCOL={
 'version':'three-bin-regional-revision/1.0',
 'frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'source_policy':'Existing final and original inputs read-only; no forward, reconstruction, probe update or photon-noise draw.',
 'nominal_estimator':'Three-bin centered moving average, adopted for this revision. This supersedes the preceding manuscript nominal five-bin choice; no claim of prospective preregistration.',
 'global_datasets':['S2','S3','N1','N2'],
 'global_roi':'Existing common scan-center 146x146 at116nm;16.936um side. All A half pairs and B full-only GT realizations retained.',
 'regional_source_definition':'Existing B30 R0–R7 at star-center + r930(cos theta,sin theta); theta=22.5+45k degrees, r930=72*0.930/(2pi)um; original native210pixel realized centers preserved.',
 'region_name_status':'The authors confirmed that existing R0–R7 are to be displayed as M0–M7, one-to-one. Original R source keys and geometry are preserved; only display labels change. See reports/REGION_LABELS.json.',
 'regional_primary':'103x103 at116nm,11.948um side;103=round(210*native_pixel_nm/116), chosen from geometry before regional evaluation. Original realized native-R210 center unchanged.',
 'regional_native_sensitivity':'Original R210, native57.01225nm,11.97257um. It has a different ring spacing and three-bin frequency width from116nm results.',
 'filter_margin':'Read original full HDF5 canvas beyond the earlier illumination crop when necessary to supply the unchanged full antialias kernel; no padding or extrapolation. Test actual source and saved-GT extent. Report ROI illumination coverage separately.',
 'filter':'Same existing unit-phasor separable Kaiser-sinc antialias operator:0.9 newNyquist,beta8.6,nativehalfwidth18/(0.9*native_dx/0.116).',
 'frc':'Signed phase, own-mean removal,Hann,65rings,0.99Nyquist,>=32pixels/ring,first2ignored; original nominal half-bit. Three originally-valid finite bins per complete smoothing window; frequency coordinates unchanged.',
 'crossing':'First three valid bins above threshold establish support; first connected downcrossing followed by three below; interpolate FRC-threshold; keep numerical_crossing/endpoint_bound/unresolved_crossing/no_valid_crossing distinct.',
 'gt':'Circular RMSE/MAE/P95 after one global circular-mean phase only, using finite GT and illumination>=.25. FRC ROI eligibility>=.90; no hard mask inside FRC.',
 'comparison_scope':'S2 vs S3 changes angular spread and count together, not an isolated causal contrast. Region locations are correlated spatial samples; noise seeds are repeats. Local and global ROI sizes are explicitly different.',
 'smoothing_width_by_sampling':'MA3 has equal spectral width for116nm global and regional inputs; native57nm MA3 has a different physical bandwidth and remains sensitivity only.'}

def write(name,data):e.csvwrite(OUT/'tables'/name,data)
def save(name,data):e.writejson(OUT/name,data)
def arrread(path):
 with np.load(path)as n:return {k:n[k]for k in n.files}
def arrayhash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def evaluate_arrays(a):
 mask=a['mask'].astype(bool)
 g,error=e.gt_metrics(np.exp(1j*a['full_phase']),np.exp(1j*a['gt_phase']),mask)
 g['phase_pearson_r']=float(np.corrcoef(a['full_phase'][mask],a['gt_phase'][mask])[0,1])
 g['gt_phase_std_rad']=float(a['gt_phase'][mask].std())
 g['recon_phase_std_rad']=float(a['full_phase'][mask].std())
 f=None;cuts={};fa={}
 if 'half1_phase'in a and 'half2_phase'in a:
  f=e.calculate_frc(a['half1_phase'],a['half2_phase'],float(a['pixel_nm']))
  for width,key in [(1,'raw'),(3,'ma3')]:
   y,v=e.smooth(f['signed'],f['valid'],width)
   c=e.cutoff_from_curve(f['freq_cycles_per_um'],y,f['halfbit_nominal'],v)
   cuts[key]={**c,'public_status':e.public_status(c['status'])};fa['frc_'+key]=y;fa['frc_'+key+'_valid']=v
  fa.update(frc_frequency=f['freq_cycles_per_um'],threshold=f['halfbit_nominal'])
 return g,error,f,cuts,fa

def metric_row(ident,a):
 g,error,f,cuts,fa=evaluate_arrays(a)
 coverage=float(a['mask'].mean());eligible=coverage>=.90
 row=dict(**ident,illumination25_coverage=coverage,frc_eligible=eligible,**g)
 for key in ('raw','ma3'):
  c=cuts.get(key)
  row.update({f'frc_{key}_nm':c['full_period_nm']if c and eligible else None,
   f'frc_{key}_status':c['public_status']if c and eligible else ('no_valid_crossing'if c else'not_evaluable_from_existing_results'),
   f'frc_{key}_bound_nm':c['bound_full_period_nm']if c and eligible else None,
   f'frc_{key}_reentry':c['sustained_reentry_after_cutoff']if c else None})
 row['frc_nominal_nm']=row['frc_ma3_nm'];row['frc_nominal_status']=row['frc_ma3_status']
 row['frc_nominal_bound_nm']=row['frc_ma3_bound_nm']
 if not cuts:row['frc_reason']='No stored B half reconstructions; GT-only result.'
 return row,error,f,cuts,fa

def curve_rows(ident,f,cuts,fa):
 rows=[]
 if f is None:return rows
 for key,width in [('raw',1),('ma3',3)]:
  y=fa['frc_'+key];v=fa['frc_'+key+'_valid']
  for j in range(len(y)):
   rows.append(dict(**ident,estimator=key,window_bins=width,bin_index=j,frequency_cycles_per_um=float(f['freq_cycles_per_um'][j]),
    frc=float(y[j])if np.isfinite(y[j])else None,halfbit=float(f['halfbit_nominal'][j]),valid=bool(v[j]),ring_count=int(f['ring_count'][j])))
 return rows

def summarize(rows):
 aa=[r for r in rows if r['variant']=='A_triplet'];bb=[r for r in rows if r['variant']=='B_fullonly'];s={}
 s['n_realizations']=len(aa);s['n_half_pairs']=len(aa);s['n_full_B']=len(bb);s['n_full_available']=len(aa)+len(bb)
 for key,col in [('rmse','rmse_circ_rad'),('mae','mae_circ_rad'),('phase_pearson_r','phase_pearson_r')]:
  s[key]=e.stats([r[col]for r in aa]);s['fullonly_B_'+('pearson_r'if key=='phase_pearson_r'else key)]=e.stats([r[col]for r in bb])
 s['all_full_rmse']=e.stats([r['rmse_circ_rad']for r in rows])
 for key in ('raw','ma3'):
  z=e.stats([r['frc_'+key+'_nm']for r in aa]);z['statuses']={k:sum(r['frc_'+key+'_status']==k for r in aa)for k in dict.fromkeys(r['frc_'+key+'_status']for r in aa)}
  z['complete_numerical_sample']=z['n']==len(aa);z['endpoint_bounds_nm']=e.stats([r['frc_'+key+'_bound_nm']for r in aa])
  z['statistical_scope']='all A realizations'if z['complete_numerical_sample']else'numerical-crossing subset only; no uncensored dataset median'
  s[key]=z
 s['nominal_window_bins']=3
 return s

def global_analysis():
 old=e.readcsv(FINAL/'tables/all_final_metrics.csv');oldB=e.readcsv(FINAL/'tables/fullonly_B_gt_metrics.csv')
 selected=[r for r in old if r['dataset']in GLOBAL]
 rows=[];curves=[];regressions=[];diagnostics=[];s3rows=[];provenance=[]
 for oldrow in selected:
  ds=oldrow['dataset'];seed=int(oldrow['seed'])
  for variant,suffix in [('A_triplet',''),('B_fullonly','_fullonly_B')]:
   path=FINAL/f'arrays/{ds}_seed{seed}{suffix}.npz';a=arrread(path)
   ident=dict(dataset=ds,seed=seed,run_id=oldrow['run_id']+('_pseedB'if suffix else''),variant=variant,sampling='matched116_C146',
    pixel_nm=116.,roi_side_um=16.936,expected_photons_per_position=float(oldrow['expected_photons_per_position']),
    angular_fwhm_urad=float(oldrow['angular_fwhm_urad']),scan_nx=int(oldrow['scan_nx']))
   row,error,f,cuts,fa=metric_row(ident,a);rows.append(row)
   if f is not None:
    curves.extend(curve_rows(ident,f,cuts,fa))
    for key,c in cuts.items():
     diagnostics.append(dict(**ident,estimator=key,**c))
     prev=float(oldrow['frc_'+key+'_nm'])if oldrow['frc_'+key+'_nm']else None
     delta=abs(prev-row['frc_'+key+'_nm'])if prev is not None and row['frc_'+key+'_nm']is not None else None
     regressions.append(dict(**ident,comparison=f'global_{key}_recalculation',old_nm=prev,new_nm=row['frc_'+key+'_nm'],delta_nm=delta,passed=oldrow['frc_'+key+'_status']==row['frc_'+key+'_status']and(delta is None or delta<1e-8)))
     if ds=='S3':
      for j in range(65):
       y=fa['frc_'+key][j];valid=fa['frc_'+key+'_valid'][j]
       selected=next((x for x in c['downcrossing_candidates']if c['full_period_nm']is not None and abs(x['full_period_nm']-c['full_period_nm'])<1e-8),None)
       s3rows.append(dict(seed=seed,estimator=key,bin_index=j,frequency_cycles_per_um=float(f['freq_cycles_per_um'][j]),
        frc=float(y)if np.isfinite(y)else None,threshold=float(f['halfbit_nominal'][j]),margin=float(y-f['halfbit_nominal'][j])if np.isfinite(y)else None,
        valid=bool(valid),supported_start_bin=c['supported_start_bin'],selected_crossing_bin=selected['first_new_side_bin']if selected else None,
        selected_frequency=c['cutoff_frequency_cycles_per_um'],selected_period_nm=c['full_period_nm'],crossing_status=c['public_status']))
   prevgt=oldrow if variant=='A_triplet'else next(r for r in oldB if r['dataset']==ds and int(r['seed'])==seed)
   err=abs(row['rmse_circ_rad']-float(prevgt['rmse_circ_rad']))
   regressions.append(dict(**ident,comparison='global_GT_recalculation',delta_rmse_rad=err,passed=err<1e-12))
   # Preserve only required revised channels; no change to stored source arrays.
   arrays={k:a[k]for k in ('x_um','z_um','pixel_nm','gt_phase','full_phase','mask','illumination')}
   if variant=='A_triplet':arrays.update(half1_phase=a['half1_phase'],half2_phase=a['half2_phase'])
   arrays.update(error=error,**fa)
   np.savez_compressed(OUT/f'arrays/{ds}_seed{seed}{suffix}.npz',**arrays)
   provenance.append(dict(**ident,source=str(path),source_sha256=arrayhash(path)))
 summaries={}
 for ds in GLOBAL:
  rr=[r for r in rows if r['dataset']==ds];v=summarize(rr);v.update(photon_count=rr[0]['expected_photons_per_position'],angular_fwhm_urad=rr[0]['angular_fwhm_urad'],scan_nx=rr[0]['scan_nx']);summaries[ds]=v
 write('global_metrics.csv',rows);write('all_final_metrics.csv',[r for r in rows if r['variant']=='A_triplet']);write('fullonly_B_gt_metrics.csv',[r for r in rows if r['variant']=='B_fullonly'])
 write('global_frc_curves.csv',curves);write('s3_crossing_bin_diagnostics.csv',s3rows)
 save('tables/summary.json',summaries);save('reports/global_crossing_details.json',diagnostics)
 return rows,regressions,provenance

def load_extended(run,rois,variant):
 """Supply full filter margins from saved object canvas, not from padding."""
 roles=('full','even','odd')if variant=='A_triplet'else('full',)
 specs={role:run[role]for role in roles}if variant=='A_triplet'else{'full':run['B_full']}
 with h5py.File(specs['full']['path'],'r')as h:
  fullx=h['object_x_m'][:];fullz=h['object_z_m'][:];dx=float(np.median(np.diff(fullx)))*1e6
  kernel_margin_um=18/(.9*dx/.116)*dx
  half_target=51*.116
  xmin=min(r['center_x_um']for r in rois)-half_target-kernel_margin_um-3*dx
  xmax=max(r['center_x_um']for r in rois)+half_target+kernel_margin_um+3*dx
  zmin=min(r['center_z_um']for r in rois)-half_target-kernel_margin_um-3*dx
  zmax=max(r['center_z_um']for r in rois)+half_target+kernel_margin_um+3*dx
  x=fullx[(fullx*1e6>=xmin)&(fullx*1e6<=xmax)];z=fullz[(fullz*1e6>=zmin)&(fullz*1e6<=zmax)]
 objects={};illumination=None;src=[]
 for role,spec in specs.items():
  with h5py.File(spec['path'],'r')as h:
   xx=h['object_x_m'][:];zz=h['object_z_m'][:];sx=native_slice(xx,x[0],len(x));sz=native_slice(zz,z[0],len(z))
   assert np.allclose(xx[sx],x,atol=1e-12,rtol=0)and np.allclose(zz[sz],z,atol=1e-12,rtol=0)
   if spec.get('read_kind','h5_final')=='h5_final':obj=h['object_real'][sz,sx].astype(float)+1j*h['object_imag'][sz,sx].astype(float)
   else:
    with np.load(spec['read_path'])as n:obj=n['object_real'][sz,sx].astype(float)+1j*n['object_imag'][sz,sx].astype(float)
   objects[role]=obj
   if role=='full':
    il=h['illumination_map'][:].astype(float);illumination=il[sz,sx]/il.max()
  src.append(dict(role=role,path=spec['path'],read_path=spec.get('read_path',spec['path']),iteration=spec.get('read_iteration',run['common_iteration'])))
 truthpath=run['truth_path']if variant=='A_triplet'else str(Path(run['B_forward_root'])/'truth_object_maps.h5')
 cfg=run['forward_config']if variant=='A_triplet'else str(Path(run['B_forward_root'])/'used_config.yaml')
 truth=load_truth(truthpath,x,z,cfg)
 assert truth['valid'].all(),'Saved GT does not cover full anti-alias kernel input; no extrapolation allowed'
 return dict(objects=objects,x_m=x,z_m=z,illumination=illumination,truth=truth,source_files=src,kernel_margin_um=kernel_margin_um)

def region_arrays(d,roi,sampling,native_phase=None):
 cx=roi['center_x_um'];cz=roi['center_z_um'];x=d['x_m']*1e6;z=d['z_m']*1e6
 if sampling=='matched116_R103':
  gx=cx+(np.arange(103)-51)*.116;gz=cz+(np.arange(103)-51)*.116
  wx=e.weights(x,gx);wz=e.weights(z,gz);sample=lambda a:wz@a@wx.T;pixel=116.
 else:
  # Native coordinates are exactly the historical square, without remapping.
  dx=float(np.median(np.diff(x)));gx=cx+(np.arange(210)-104.5)*dx;gz=cz+(np.arange(210)-104.5)*dx
  sx=native_slice(x,gx[0],210);sz=native_slice(z,gz[0],210);sample=lambda a:a[sz,sx];gx=x[sx];gz=z[sz];pixel=dx*1000
 tu=sample(np.exp(1j*d['truth']['phase']));gp,_=e.phasefield(tu);illum=sample(d['illumination']);mask=illum>=.25
 a=dict(gt_phase=gp,mask=mask,illumination=illum,x_um=gx,z_um=gz,pixel_nm=np.array(pixel))
 for role,obj in d['objects'].items():
  unit=sample(obj/np.maximum(abs(obj),1e-30));p,_=e.phasefield(unit)
  if sampling=='native_R210'and native_phase is not None and role in native_phase:
   p=crop(native_phase[role],roi)
  name={'full':'full_phase','even':'half1_phase','odd':'half2_phase'}[role]
  a[name]=e.aligned_display(p,gp,mask)
 return a

def region_analysis():
 inv=json.loads((e.LEGACY/'metadata/run_inventory.json').read_text())['runs']
 runs=[r for r in inv if r['scope']=='primary_c03'and r['eligible_EO']and r['run_id'].startswith('b30_star_d120_mid/')]
 legacy={(r['run_id'],r['roi_id']):r for r in e.readcsv(e.LEGACY/'tables/frc_summary.csv')if r['variant']=='phase_primary'}
 rows=[];native=[];curves=[];nativecurves=[];geometry=[];checks=[];sources=[];details=[];failures=[]
 for run in runs:
  seed=e.label(run)[1];old=load_triplet(run);rois=[r for r in fixed_rois(run,old)if r['roi_id'].startswith('R')and r['size_px']==210]
  if len(rois)!=8 or not all(r['inside_common_grid']for r in rois):raise ValueError('Original R0–R7 native210 squares not available without clipping')
  native_ph={role:phase_input(obj,old['illumination']>=.25)[0]for role,obj in old['objects'].items()}
  # Full-field display uses saved native field and one constant only.
  tg=load_truth(run['truth_path'],old['x_m'],old['z_m'],run['forward_config']);gt=tg['phase']-tg['phase'].mean();mask=old['illumination']>=.25
  ph=e.aligned_display(native_ph['full'],gt,mask);g,err=e.gt_metrics(np.exp(1j*ph),np.exp(1j*gt),mask)
  np.savez_compressed(OUT/f'arrays/B30_star_seed{seed}_fullfield.npz',x_um=old['x_m']*1e6,z_um=old['z_m']*1e6,
   pixel_nm=np.array(old['pixel_nm']),gt_phase=gt,full_phase=ph,error=err,mask=mask,illumination=old['illumination'])
  for variant,suffix in [('A_triplet',''),('B_fullonly','_fullonly_B')]:
   extended=load_extended(run,rois,variant)
   if variant=='B_fullonly':
    sx=native_slice(extended['x_m'],old['x_m'][0],len(old['x_m']));sz=native_slice(extended['z_m'],old['z_m'][0],len(old['z_m']))
    bu=extended['objects']['full'][sz,sx];bi=extended['illumination'][sz,sx];bm=bi>=.25
    bg=extended['truth']['phase'][sz,sx];bg=bg-bg.mean();bp=phase_input(bu,bm)[0];bp=e.aligned_display(bp,bg,bm)
    _,be=e.gt_metrics(np.exp(1j*bp),np.exp(1j*bg),bm)
    np.savez_compressed(OUT/f'arrays/B30_star_seed{seed}_fullfield_fullonly_B.npz',x_um=old['x_m']*1e6,z_um=old['z_m']*1e6,
     pixel_nm=np.array(old['pixel_nm']),gt_phase=bg,full_phase=bp,error=be,mask=bm,illumination=bi)
   sources.append(dict(seed=seed,variant=variant,source_files=extended['source_files'],native_read_extent_um=[float(extended['x_m'][0]*1e6),float(extended['x_m'][-1]*1e6),float(extended['z_m'][0]*1e6),float(extended['z_m'][-1]*1e6)],kernel_margin_um=extended['kernel_margin_um'],truth=extended['truth']['meta']))
   for roi in rois:
    region=roi['roi_id'].split('_')[0]
    for sampling,target in [('matched116_R103',rows),('native_R210',native)]:
     ident=dict(dataset='B30_star',region_id=region,seed=seed,run_id=run['run_id']+('_pseedB'if suffix else''),variant=variant,sampling=sampling,
      center_x_um=roi['center_x_um'],center_z_um=roi['center_z_um'],requested_center_x_um=roi['requested_x_um'],requested_center_z_um=roi['requested_z_um'],
      angle_deg=roi['angle_deg'],roi_side_um=11.948 if sampling=='matched116_R103'else roi['side_um'],pixel_nm=116.0 if sampling=='matched116_R103'else old['pixel_nm'])
     try:
      a=region_arrays(extended,roi,sampling,native_ph if variant=='A_triplet'else None)
      row,err,f,cuts,fa=metric_row(ident,a);target.append(row)
      (curves if sampling=='matched116_R103'else nativecurves).extend(curve_rows(ident,f,cuts,fa))
      for key,c in cuts.items():details.append(dict(**ident,estimator=key,**c))
      if sampling=='matched116_R103':
       aa=dict(a);aa.update(error=err,**fa);np.savez_compressed(OUT/f'arrays/B30_star_seed{seed}_{region}{suffix}.npz',**aa)
       # Inspect the saved filter input extent, not a synthesized padding field.
       k=extended['kernel_margin_um'];xm=extended['x_m']*1e6;zm=extended['z_m']*1e6
       geom=dict(**ident,n_pixels=103,native_size_px=210,native_roi_side_um=roi['side_um'],side_difference_um=11.948-roi['side_um'],
        mask_fraction=row['mask_fraction'],frc_eligible=row['frc_eligible'],filter_input_margin_um=k,
        source_margin_x_low_um=float(a['x_um'][0]-xm[0]),source_margin_x_high_um=float(xm[-1]-a['x_um'][-1]),
        source_margin_z_low_um=float(a['z_um'][0]-zm[0]),source_margin_z_high_um=float(zm[-1]-a['z_um'][-1]),
        outside_legacy_illumination_crop=bool(a['x_um'][0]-k<old['x_m'][0]*1e6 or a['x_um'][-1]+k>old['x_m'][-1]*1e6 or a['z_um'][0]-k<old['z_m'][0]*1e6 or a['z_um'][-1]+k>old['z_m'][-1]*1e6),
        input_gt_all_valid=bool(extended['truth']['valid'].all()))
       assert min(geom[k]for k in ['source_margin_x_low_um','source_margin_x_high_um','source_margin_z_low_um','source_margin_z_high_um'])>extended['kernel_margin_um']
       geometry.append(geom)
      elif variant=='A_triplet':
       prev=legacy[(run['run_id'],roi['roi_id'])];nm=float(prev['cutoff_full_period_nm'])if prev['cutoff_full_period_nm']else None;delta=abs(nm-row['frc_raw_nm'])if nm is not None and row['frc_raw_nm']is not None else None
       checks.append(dict(**ident,comparison='native_R210_original_raw_regression',old_nm=nm,new_nm=row['frc_raw_nm'],delta_nm=delta,
        passed=e.public_status(prev['frc_status'])==row['frc_raw_status']and(delta is None or delta<1e-7)))
     except Exception as exc:
      import traceback
      failures.append(dict(**ident,error=str(exc),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
  print('B30 regional complete seed',seed,flush=True)
 write('region_metrics.csv',rows);write('region_native_sensitivity.csv',native);write('region_frc_curves.csv',curves);write('region_native_frc_curves.csv',nativecurves);write('region_geometry.csv',geometry)
 save('reports/regional_crossing_details.json',details);save('reports/regional_provenance.json',sources)
 summary={'label_scheme':PROTOCOL['region_name_status']}
 for kind,data,sampling in [('primary',rows,'matched116_R103'),('native',native,'native_R210')]:
  regionstats={region:summarize([r for r in data if r['region_id']==region])for region in [f'R{k}'for k in range(8)]}
  summary[kind]=dict(sampling=sampling,pixel_nm=116.0 if kind=='primary'else old['pixel_nm'],roi_side_um=11.948 if kind=='primary'else rois[0]['side_um'],regions=regionstats)
 spatial={'A':[],'B':[]}
 for v,key in [('A_triplet','A'),('B_fullonly','B')]:
  for seed in (1,2,3):
   rr=[r for r in rows if r['variant']==v and r['seed']==seed];vals=[r['rmse_circ_rad']for r in rr]
   spatial[key].append(dict(seed=seed,n_regions=len(rr),regional_rmse_mean=float(np.mean(vals)),regional_rmse_median=float(np.median(vals)),min=float(min(vals)),max=float(max(vals)),
    n_numerical=sum(r['frc_ma3_status']=='numerical_crossing'for r in rr),n_bounds=sum(r['frc_ma3_status']=='endpoint_bound'for r in rr)))
 spatial['cluster_summary']={key+'_rmse_mean':e.stats([r['regional_rmse_mean']for r in spatial[key]])for key in ('A','B')}
 spatial['interpretation']='The eight overlapping spatial regions are not independent noise replicates. These summaries cluster by seed and do not infer a population confidence interval from24regions.'
 summary['seed_spatial']=spatial
 save('tables/regional_summary.json',summary);write('region_seed_spatial.csv',[dict(variant=key,**r)for key in ('A','B')for r in spatial[key]])
 return checks,failures

def global_native_sensitivity(globalrows):
 inv=json.loads((e.LEGACY/'metadata/run_inventory.json').read_text())['runs'];rows=[]
 for run in inv:
  if run['scope']!='primary_c03'or not run['eligible_EO']:continue
  ds,seed=e.label(run)
  if ds not in GLOBAL:continue
  d=load_triplet(run);truth=load_truth(run['truth_path'],d['x_m'],d['z_m'],run['forward_config'])
  ph={role:phase_input(obj,d['illumination']>=.25)[0]for role,obj in d['objects'].items()}
  c210=next(r for r in fixed_rois(run,d)if r['roi_id']=='C_210')
  ix=int(np.argmin(abs(d['x_m'])));iz=int(np.argmin(abs(d['z_m'])))
  for name,sl in [('native_C210',(slice(c210['z_start'],c210['z_stop']),slice(c210['x_start'],c210['x_stop']))),('native_C297',(slice(iz-148,iz+149),slice(ix-148,ix+149)))]:
   n=210 if name.endswith('210') else 297;gp=truth['phase'][sl];gp=gp-gp.mean();mask=d['illumination'][sl]>=.25
   a=dict(x_um=d['x_m'][sl[1]]*1e6,z_um=d['z_m'][sl[0]]*1e6,pixel_nm=np.array(d['pixel_nm']),gt_phase=gp,mask=mask,illumination=d['illumination'][sl])
   for role in ph:a[{'full':'full_phase','even':'half1_phase','odd':'half2_phase'}[role]]=e.aligned_display(ph[role][sl],gp,mask)
   ident=dict(dataset=ds,seed=seed,run_id=run['run_id'],variant='A_triplet',sampling=name,pixel_nm=d['pixel_nm'],roi_side_um=n*d['pixel_nm']*.001)
   row,*_=metric_row(ident,a);rows.append(row)
  rows.append(next(r for r in globalrows if r['dataset']==ds and int(r['seed'])==seed and r['variant']=='A_triplet'))
 write('global_native_sensitivity.csv',rows)

def crossing_diagnostics():
 details=json.loads((OUT/'reports/global_crossing_details.json').read_text());bins=e.readcsv(OUT/'tables/s3_crossing_bin_diagnostics.csv')
 candidates=[];seeds=[]
 metrics=e.readcsv(OUT/'tables/global_metrics.csv')
 for seed in range(1,6):
  row=next(r for r in metrics if r['dataset']=='S3'and int(r['seed'])==seed and r['variant']=='A_triplet')
  seeds.append(dict(seed=seed,raw_nm=row['frc_raw_nm'],ma3_nm=row['frc_ma3_nm'],raw_status=row['frc_raw_status'],ma3_status=row['frc_ma3_status'],
   ma3_minus_raw_nm=float(row['frc_ma3_nm'])-float(row['frc_raw_nm'])if row['frc_ma3_nm']and row['frc_raw_nm']else None))
 for record in details:
  if record['dataset']!='S3':continue
  seed=record['seed'];key=record['estimator'];lookup={int(r['bin_index']):r for r in bins if int(r['seed'])==seed and r['estimator']==key}
  for direction,field in [('down','downcrossing_candidates'),('up','upcrossing_candidates')]:
   for candidate in record[field]:
    j=candidate['first_new_side_bin'];selected=direction=='down'and record['full_period_nm']is not None and abs(candidate['full_period_nm']-record['full_period_nm'])<1e-8
    rr=dict(seed=seed,estimator=key,direction=direction,**candidate,selected=selected)
    for i in range(3):
     q=lookup.get(j+i);rr[f'following_margin_{i}']=float(q['margin'])if q and q['margin']else None;rr[f'following_valid_{i}']=q['valid']if q else False
    candidates.append(rr)
 write('s3_crossing_candidates.csv',candidates);write('s3_seed_crossing_summary.csv',seeds)

def filter_margin_diagnostics():
 inv=json.loads((e.LEGACY/'metadata/run_inventory.json').read_text())['runs'];rows=[]
 for run in inv:
  if run['scope']!='primary_c03'or not run['eligible_EO']or not run['run_id'].startswith('b30_star_d120_mid/'):continue
  seed=e.label(run)[1];old=load_triplet(run);rois=[r for r in fixed_rois(run,old)if r['roi_id'].startswith('R')and r['size_px']==210]
  for variant in ('A_triplet','B_fullonly'):
   d=load_extended(run,rois,variant);x=d['x_m']*1e6;z=d['z_m']*1e6
   inside_x=(x>=old['x_m'][0]*1e6-1e-12)&(x<=old['x_m'][-1]*1e6+1e-12)
   inside_z=(z>=old['z_m'][0]*1e6-1e-12)&(z<=old['z_m'][-1]*1e6+1e-12)
   outside=~(inside_z[:,None]&inside_x[None,:]);low=d['illumination']<.25
   for roi in rois:
    gx=roi['center_x_um']+(np.arange(103)-51)*.116;gz=roi['center_z_um']+(np.arange(103)-51)*.116
    ax=abs(e.weights(x,gx));az=abs(e.weights(z,gz))
    ext=az@outside.astype(float)@ax.T;dim=az@low.astype(float)@ax.T
    # This bounds the possible unit-phasor contribution from the specified
    # source pixels. It does not alter any field, metric or filter coefficient.
    rows.append(dict(dataset='B30_star',seed=seed,variant=variant,region_id=roi['roi_id'].split('_')[0],
     max_absolute_weight_outside_legacy_crop=float(ext.max()),mean_absolute_weight_outside_legacy_crop=float(ext.mean()),
     max_absolute_weight_from_illumination_below25=float(dim.max()),mean_absolute_weight_from_illumination_below25=float(dim.mean()),
     interpretation='L1 contribution bound for unit-phasor input; no cropped/padded alternative image created.'))
 write('filter_margin_diagnostics.csv',rows)

def main():
 for folder in ('tables','arrays','reports'):(OUT/folder).mkdir(parents=True,exist_ok=True)
 prior_protocol=OUT/'reports/evaluation_protocol.json'
 if prior_protocol.exists():
  previous=json.loads(prior_protocol.read_text());PROTOCOL['frozen_utc']=previous['frozen_utc']
 PROTOCOL['last_execution_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
 save('reports/evaluation_protocol.json',PROTOCOL)
 globalrows,checks,prov=global_analysis();save('reports/global_provenance.json',prov)
 regionalchecks,failures=region_analysis();checks+=regionalchecks
 global_native_sensitivity(globalrows);crossing_diagnostics();filter_margin_diagnostics()
 write('regression_validation.csv',checks)
 manifest=[r for r in e.readcsv(FINAL/'tables/dataset_manifest.csv')if r['dataset']in GLOBAL+('B30_star',)]
 for row in manifest:
  row['revision_nominal_frc']='MA3'
  row['revision_scope']='regional R0-R7 primary; global excluded from main numeric comparison'if row['dataset']=='B30_star'else'global matched116_C146'
  row['preceding_array_path']=row.pop('array_path','')
  row['derived_array_pattern']='arrays/B30_star_seed{seed}_R{region}{B_suffix}.npz'if row['dataset']=='B30_star'else' arrays/{dataset}_seed{seed}{B_suffix}.npz'.strip()
 write('dataset_manifest.csv',manifest)
 qa=dict(global_rows=len(globalrows),manifest_rows=len(manifest),checks=len(checks),passed=sum(r['passed']for r in checks),failed=[r for r in checks if not r['passed']],regional_failures=failures)
 save('reports/NUMERICAL_QA.json',qa)
 print(json.dumps(qa,indent=2),flush=True)
 if failures or qa['failed']:raise SystemExit(1)

if __name__=='__main__':main()
