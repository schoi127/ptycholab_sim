#!/usr/bin/env python3
"""Read-only native C210/physical-match and fixed-annulus post-analysis."""
from pathlib import Path
import sys,os,json,csv,hashlib,datetime
sys.dont_write_bytecode=True
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np,h5py
OUT=Path(__file__).resolve().parents[1];FINAL=OUT.parent;os.environ.setdefault('PTYCHOLAB_SIM_ROOT',str(Path(__file__).resolve().parents[5]/'simulation_reconstruction'));os.environ.setdefault('PTYCHOLAB_SIM_DATA_ROOT',os.environ['PTYCHOLAB_SIM_ROOT'])
sys.path.insert(0,str(FINAL/'scripts'))
import evaluate_final as e
sys.path.insert(0,str(FINAL/'controls_and_averages/scripts'))
import evaluate_averages as a
from study_io import load_triplet,phase_input,fixed_rois,crop,native_slice
from gt_support import load_truth
PROTOCOL=json.loads((OUT/'reports/C210_PROTOCOL.json').read_text())
SOURCE_STATS={};QA=[];MANIFEST=[];CURVES=[];INDCURVES=[];METRICS=[];ANNULI=[]
ROLES={'full':'full_phase','even':'half1_phase','odd':'half2_phase'}
PIXEL=57.01225091028409;HALFWIDTH=.232

def stat(path):
 p=Path(path);s=p.stat();SOURCE_STATS[str(p)]=(s.st_size,s.st_mtime_ns)
def save(name,value):e.writejson(OUT/name,value)
def write(name,rows):e.csvwrite(OUT/'tables'/name,rows)
def read(path):
 with np.load(path)as n:return {k:n[k]for k in n.files}
def assert_close(name,a0,b0,tol=1e-9):
 delta=float(np.nanmax(abs(np.asarray(a0)-np.asarray(b0))));QA.append(dict(check=name,max_abs_difference=delta,passed=delta<tol))
 if delta>=tol:raise AssertionError((name,delta))
def own(p,mask):return a.unwrap_self(p,mask)[0]
def source_objects(run):
 d=load_triplet(run)
 for role in ('full','even','odd'):stat(run[role]['path'])
 stat(run['truth_path']);stat(run['forward_config'])
 d['truth']=load_truth(run['truth_path'],d['x_m'],d['z_m'],run['forward_config'])
 d['phase']={role:phase_input(obj,d['illumination']>=.25)[0]for role,obj in d['objects'].items()}
 return d
def full_native(path,x,z):
 stat(path)
 with h5py.File(path,'r')as h:
  xx=h['object_x_m'][:];zz=h['object_z_m'][:];sx=native_slice(xx,x[0],len(x));sz=native_slice(zz,z[0],len(z))
  obj=h['object_real'][sz,sx].astype(float)+1j*h['object_imag'][sz,sx].astype(float)
  il=h['illumination_map'][:];illum=il[sz,sx].astype(float)/float(il.max())
  attrs={k:h.attrs[k].item()if isinstance(h.attrs[k],np.generic)else h.attrs[k]for k in ('n_iterations','n_frames')if k in h.attrs}
 return obj,illum,attrs
def array_set(d,roi,sampling):
 x=d['x_m']*1e6;z=d['z_m']*1e6
 if sampling=='native_C210':
  sl=(slice(roi['z_start'],roi['z_stop']),slice(roi['x_start'],roi['x_stop']))
  sample=lambda v:v[sl];gx=x[sl[1]];gz=z[sl[0]];pixel=d['pixel_nm']
 else:
  gx=roi['center_x_um']+(np.arange(103)-51)*.116;gz=roi['center_z_um']+(np.arange(103)-51)*.116
  wx=e.weights(x,gx);wz=e.weights(z,gz);sample=lambda v:wz@v@wx.T;pixel=116.
 illumination=sample(d['illumination']);mask=illumination>=.25
 gp=e.phasefield(sample(np.exp(1j*d['truth']['phase'])))[0]
 out=dict(gt_phase=gp,illumination=illumination,mask=mask,x_um=gx,z_um=gz,pixel_nm=np.array(pixel))
 for role,obj in d['objects'].items():
  p=sample(d['phase'][role])if sampling=='native_C210'else e.phasefield(sample(obj/np.maximum(abs(obj),1e-30)))[0]
  out[ROLES[role]]=own(p,mask)
 return out
def metrics(arr,ident):
 g,err,disp=a.phase_metrics(arr['full_phase'],arr['gt_phase'],arr['mask']);arr=arr.copy()
 arr.update(full_phase_unaligned=arr['full_phase'],full_phase=disp,error=err)
 row=dict(**ident,pixel_nm=float(arr['pixel_nm']),roi_side_um=len(arr['x_um'])*float(arr['pixel_nm'])/1000,
          illumination25_coverage=float(arr['mask'].mean()),**g)
 cuts={}
 if 'half1_phase'in arr:
  f,cuts,fa=a.frc_from_halves(arr['half1_phase'],arr['half2_phase'],float(arr['pixel_nm']))
  row.update(a.crossing_columns(cuts));arr.update(fa)
 else:row['frc_evaluation']=('not_evaluable_from_existing_results: no saved B half pair' if ident.get('arm')=='B' else 'GT_only_reference_scope: existing A halves are not evaluated for this native S2 reference')
 return row,arr,cuts
def mean_arrays(values):
 first=values[0];mask=np.logical_and.reduce([v['mask']for v in values]);roles=['full_phase']+(['half1_phase','half2_phase']if'half1_phase'in first else[])
 for v in values[1:]:
  assert_close('same ensemble x axes',first['x_um'],v['x_um']);assert_close('same ensemble z axes',first['z_um'],v['z_um']);assert_close('same ensemble GT',first['gt_phase'],v['gt_phase'])
 out={k:first[k]for k in ('gt_phase','x_um','z_um','pixel_nm')};out.update(mask=mask,illumination=np.mean([v['illumination']for v in values],axis=0))
 out.update({role:np.mean([v[role]for v in values],axis=0)for role in roles})
 return out
def group_summary(rows):
 return {name:e.stats([r.get(key)for r in rows])for name,key in [('rmse','rmse_circ_rad'),('mae','mae_circ_rad'),('frc_ma3','frc_ma3_nm')]}
def reference_native_S2(inventory):
 vals=[]
 for run in inventory:
  if run['run_id']not in [f'cc_S2_offset_d120_mid/seed{k}'for k in(1,2,3)]:continue
  d=source_objects(run);ix=int(np.argmin(abs(d['x_m'])));iz=int(np.argmin(abs(d['z_m'])));sl=(slice(iz-148,iz+149),slice(ix-148,ix+149))
  mask=d['illumination'][sl]>=.25;gp=e.phasefield(np.exp(1j*d['truth']['phase'][sl]))[0]
  v=dict(full_phase=own(d['phase']['full'][sl],mask),gt_phase=gp,mask=mask,illumination=d['illumination'][sl],x_um=d['x_m'][sl[1]]*1e6,z_um=d['z_m'][sl[0]]*1e6,pixel_nm=np.array(d['pixel_nm']))
  vals.append(v)
 mean=mean_arrays(vals);row,arr,_=metrics(mean,dict(dataset='S2',sampling='native_C297',group='all_A',arm='A',seed='',n_included=3))
 np.savez_compressed(OUT/'arrays/S2_native_C297_all_A_mean.npz',**arr)
 return row

def fullfields(path,truth_path,config,reference_d,roi,central_arrays):
 """Read existing full canvas for pre-fixed annuli and complete filter support."""
 # Largest fixed ring plus fixed half-width sets the evaluation field, not results.
 maxrad=72*max(PROTOCOL['fixed_annular_periods_nm'])/(2*np.pi*1000)+HALFWIDTH
 nh=int(np.ceil(maxrad/.116));grid=np.arange(-nh,nh+1)*.116
 margin=2.320+3*PIXEL/1000;extent=float(grid[-1])+margin
 with h5py.File(path,'r')as h:
  xx=h['object_x_m'][:];zz=h['object_z_m'][:]
 with h5py.File(truth_path,'r')as h:
  tx=h['x_m'][:];tz=h['z_m'][:]
 x=xx[(abs(xx*1e6)<=extent)&(xx>=tx[0])&(xx<=tx[-1])];z=zz[(abs(zz*1e6)<=extent)&(zz>=tz[0])&(zz<=tz[-1])]
 obj,illum,_=full_native(path,x,z);stat(truth_path);stat(config)
 truth=load_truth(truth_path,x,z,config);assert truth['valid'].all(),'Stored GT must cover full annular/filter source field'
 mask=illum>=.25;p=phase_input(obj,mask)[0];u=obj/np.maximum(abs(obj),1e-30)
 # The central gauge is determined by the fixed C210, never by an annulus.
 native=central_arrays['native_C210'];csx=native_slice(x*1e6,native['x_um'][0],210);csz=native_slice(z*1e6,native['z_um'][0],210)
 p=p-p[csz,csx][native['mask']].mean()
 assert_close('native extended-field C210 phase gauge regression',p[csz,csx],native['full_phase'],1e-8)
 gt_native=truth['phase'];delta=float(np.mean(gt_native[csz,csx]-native['gt_phase']));gt_native=gt_native-delta
 # Whole evaluated native field preserves original grid coordinates.
 sx=np.where(abs(x*1e6)<=float(grid[-1]))[0];sz=np.where(abs(z*1e6)<=float(grid[-1]))[0]
 sl=np.ix_(sz,sx);dn=dict(full_phase=p[sl],gt_phase=gt_native[sl],mask=mask[sl],illumination=illum[sl],x_um=x[sx]*1e6,z_um=z[sz]*1e6,pixel_nm=np.array(PIXEL))
 # Outer fixed annuli can be unevaluable after full-support filtering because
 # the stored GT ends earlier than the original reconstructed object canvas.
 support=min(-x[0]*1e6,x[-1]*1e6,-z[0]*1e6,z[-1]*1e6)-2.320
 nh_matched=min(nh,int(np.floor(support/.116)))
 grid=np.arange(-nh_matched,nh_matched+1)*.116
 wx=e.weights(x*1e6,grid);wz=e.weights(z*1e6,grid)
 pu=e.phasefield(wz@u@wx.T)[0];gtu=e.phasefield(wz@np.exp(1j*truth['phase'])@wx.T)[0];il=wz@illum@wx.T
 # Evaluate the same unit phasor at the C103 coordinates to transfer one gauge.
 c=central_arrays['matched116_C103'];cxw=e.weights(x*1e6,c['x_um']);czw=e.weights(z*1e6,c['z_um'])
 # Separate phasefield calls differ only by their self-origin and 2pi branch.
 center_phase=e.phasefield(czw@u@cxw.T)[0]
 assert_close('matched central input regression',own(center_phase,c['mask']),c['full_phase'],1e-8)
 # Use self circular origins to express full-field and central phases in one gauge.
 fullunit=wz@u@wx.T;centerunit=czw@u@cxw.T
 of=float(np.angle(np.mean(fullunit/np.maximum(abs(fullunit),1e-30))))
 oc=float(np.angle(np.mean(centerunit/np.maximum(abs(centerunit),1e-30))))
 pc=np.angle(centerunit*np.exp(-1j*of));pc=own(pc,c['mask'])
 # Recover the full-field phase origin from an unwrapped central patch generated with that origin.
 from skimage.restoration import unwrap_phase
 center_same=np.asarray(unwrap_phase(np.angle(centerunit*np.exp(-1j*of)),rng=0),float)
 full_same=np.asarray(unwrap_phase(np.angle(fullunit*np.exp(-1j*of)),rng=0),float)
 full_same-=center_same[c['mask']].mean()
 # Global integer ambiguity is anchored by the same central component; data have no C103 wrap discontinuities.
 assert_close('same-origin matched C103 phase regression',center_same-center_same[c['mask']].mean(),c['full_phase'],1e-8)
 gtfull=wz@np.exp(1j*truth['phase'])@wx.T;gtcenter=czw@np.exp(1j*truth['phase'])@cxw.T
 go=float(np.angle(np.mean(gtfull/np.maximum(abs(gtfull),1e-30))))
 gp=np.asarray(unwrap_phase(np.angle(gtfull*np.exp(-1j*go)),rng=0),float)
 gc=np.asarray(unwrap_phase(np.angle(gtcenter*np.exp(-1j*go)),rng=0),float)
 gp-=float(np.mean(gc-c['gt_phase']))
 dm=dict(full_phase=full_same,gt_phase=gp,mask=il>=.25,illumination=il,x_um=grid,z_um=grid,pixel_nm=np.array(116.))
 return {'native_C210':dn,'matched116_C103':dm}

def annulus_row(field,central_metric,sampling,group,seed,period,ref,kind='fixed_grid',source_sampling=''):
 radius=72*period/(2*np.pi*1000);inner=radius-HALFWIDTH;outer=radius+HALFWIDTH
 x=field['x_um'];z=field['z_um'];X,Z=np.meshgrid(x,z);rad=np.hypot(X,Z);disk=(rad>=inner)&(rad<outer)
 mask=disk&field['mask'];npix=int(disk.sum());coverage=float(mask.sum()/npix)if npix else 0.
 complete=bool(inner>=0 and min(-x[0],x[-1],-z[0],z[-1])>=outer)
 metricok=complete and coverage>=.9 and int(mask.sum())>=32
 samplingok=period>=2*float(field['pixel_nm']);eligible=metricok and samplingok
 reasons=[]
 if not complete:reasons.append('incomplete_annular_geometry')
 if coverage<.9:reasons.append('illumination_coverage_below90percent')
 if int(mask.sum())<32:reasons.append('fewer_than32_valid_pixels')
 if not samplingok:reasons.append('period_below_sampling_Nyquist; structural_validation_not_evaluable')
 row=dict(sampling=sampling,group=group,seed=seed,period_nm=float(period),radius_um=float(radius),annulus_inner_um=float(inner),annulus_outer_um=float(outer),
          annulus_width_um=.464,analysis_kind=kind,frc_candidate_source_sampling=source_sampling,full_circle=complete,illumination25_coverage=coverage,
          n_annular_pixels=npix,n_valid_pixels=int(mask.sum()),metric_eligible=metricok,structural_eligible=eligible,eligible=eligible,reason=';'.join(reasons),
          alpha_source='one fixed C210/C103 global circular constant; no annular refit',alpha_rad=central_metric['alpha_rad'],
          reference_rmse_rad=ref['rmse_circ_rad'],reference_mae_rad=ref['mae_circ_rad'],screen_pass=None,
          rmse_circ_rad=None,mae_circ_rad=None,gt_signed_harmonic_transfer=None,phase_pearson_r=None)
 # C210 centers are slightly offset; report whether the whole annulus fits its actual square.
 cx=PROTOCOL['C210']['center_x_um'];cz=PROTOCOL['C210']['center_z_um'];halfside=(210*PIXEL/1000 if sampling=='native_C210'else 11.948)/2
 row['within_C210_physical_square']=bool(outer<=min(halfside-abs(cx),halfside-abs(cz)))
 if metricok:
  g,err=e.gt_metrics(np.exp(1j*field['full_phase']),np.exp(1j*field['gt_phase']),mask,alpha=central_metric['alpha_rad'])
  row.update(rmse_circ_rad=g['rmse_circ_rad'],mae_circ_rad=g['mae_circ_rad'],p95_abs_circ_rad=g['p95_abs_circ_rad'])
  rec=field['full_phase'][mask];gt=field['gt_phase'][mask]
  row['phase_pearson_r']=float(np.corrcoef(rec,gt)[0,1])
  th=np.arctan2(Z[mask],X[mask]);harm=np.exp(-72j*th)
  rc=np.mean((rec-rec.mean())*harm);gc=np.mean((gt-gt.mean())*harm)
  row['gt_harmonic_amplitude_rad']=float(2*abs(gc));row['rec_harmonic_amplitude_rad']=float(2*abs(rc))
  row['gt_signed_harmonic_transfer']=float(np.real(rc*np.conj(gc))/abs(gc)**2)if abs(gc)>1e-10 and eligible else None
  row['harmonic_phase_offset_rad']=float(np.angle(rc*np.conj(gc)))if abs(gc)>1e-10 and eligible else None
  row['screen_pass']=bool(g['rmse_circ_rad']<=ref['rmse_circ_rad']and g['mae_circ_rad']<=ref['mae_circ_rad'])if eligible else None
 return row

def main():
 for f in ('tables','arrays','reports'):(OUT/f).mkdir(exist_ok=True)
 inv=json.loads((e.LEGACY/'metadata/run_inventory.json').read_text())['runs']
 runs=[r for r in inv if r['scope']=='primary_c03'and r['run_id']in[f'b30_star_d120_mid/seed{k}'for k in(1,2,3)]]
 oldgeom={(r['run_id'],r['roi_id']):r for r in e.readcsv(e.LEGACY/'tables/roi_geometry.csv')}
 oldfrc={(r['run_id'],r['roi_id']):r for r in e.readcsv(e.LEGACY/'tables/frc_summary.csv')if r['variant']=='phase_primary'}
 oldrings={}
 for r in e.readcsv(e.LEGACY/'tables/ring_statistics.csv'):
  if r['run_id'].startswith('b30_star')and r['roi_id']=='C_210'and r['variant']=='phase_primary':oldrings.setdefault(r['run_id'],[]).append(r)
 previous=[{k:(os.path.expandvars(v)if str(k).endswith('_path')and isinstance(v,str)else v)for k,v in r.items()}for r in e.readcsv(FINAL/'controls_and_averages/tables/dataset_manifest.csv')]
 lookup={(r['dataset'],int(r['seed']),r['revision_2_arm']):r for r in previous}
 storage={sampling:{arm:[]for arm in('A','B')}for sampling in('native_C210','matched116_C103')};fullstore={sampling:{arm:[]for arm in('A','B')}for sampling in storage};individual_rows={sampling:{arm:[]for arm in('A','B')}for sampling in storage}
 geometry=[]
 for run in runs:
  seed=e.label(run)[1];d=source_objects(run);roi=next(r for r in fixed_rois(run,d)if r['roi_id']=='C_210');geometry.append(dict(seed=seed,**roi,pixel_nm=d['pixel_nm']))
  assert run['n_star']==72 and run['star_center_x_um']==0 and run['star_center_z_um']==0
  original=oldgeom[(run['run_id'],'C_210')]
  for k in('x_start','x_stop','z_start','z_stop'):assert int(original[k])==roi[k]
  for arm in('A','B'):
   row=lookup[('B30_star',seed,arm)];data=d
   if arm=='B':
    obj,il,_=full_native(row['full_reconstruction_path'],d['x_m'],d['z_m']);stat(row['gt_path']);stat(row['gt_config_path'])
    truth=load_truth(row['gt_path'],d['x_m'],d['z_m'],row['gt_config_path']);assert_close('B GT versus same-object A GT',truth['phase'],d['truth']['phase'])
    data=dict(d,objects={'full':obj},illumination=il,truth=truth,phase={'full':phase_input(obj,il>=.25)[0]})
   central={}
   for sampling in storage:
    ar=array_set(data,roi,sampling);central[sampling]=ar;storage[sampling][arm].append(ar)
    ident=dict(dataset='B30_star',sampling=sampling,group='individual_'+arm,arm=arm,seed=seed,n_included=1)
    met,saved,cuts=metrics(ar,ident);METRICS.append(met);individual_rows[sampling][arm].append(met)
    np.savez_compressed(OUT/f'arrays/B30_star_{sampling}_seed{seed}_{arm}.npz',**saved)
    if arm=='A':
     if sampling=='native_C210':
      ref=oldfrc[(run['run_id'],'C_210')]
      assert_close('legacy native C210 raw cutoff seed'+str(seed),met['frc_raw_nm'],float(ref['cutoff_full_period_nm']),1e-7)
      ring=np.array([float(r['signed'])for r in oldrings[run['run_id']]])
      assert_close('legacy native C210 raw curve seed'+str(seed),saved['frc_raw'],ring,1e-9)
     for j in range(65):INDCURVES.append(dict(sampling=sampling,seed=seed,bin_index=j,frequency_cycles_per_um=float(saved['frc_frequency'][j]),frc_raw=float(saved['frc_raw'][j]),frc_ma3=float(saved['frc_ma3'][j])if np.isfinite(saved['frc_ma3'][j])else None,halfbit=float(saved['threshold'][j]),valid=bool(saved['frc_ma3_valid'][j])))
   fields=fullfields(row['full_reconstruction_path'],row['gt_path'],row['gt_config_path'],data,roi,central)
   for sampling,field in fields.items():fullstore[sampling][arm].append(field)
   MANIFEST.append({k:row[k]for k in('dataset','seed','run_id','full_reconstruction_path','half1_path','half2_path','gt_path','gt_config_path','noise_counts_seed','shared_source_seed','object_seed','reconstruction_iteration')}|dict(arm=arm,scan_geometry='30x30',angular_fwhm_urad=120.,expected_photon_count=522408.6,original_roi='C_210',native_pixel_nm=PIXEL,original_side_um=210*PIXEL/1000))
  print('Loaded and checked B30 seed',seed,flush=True)
 refold=json.loads((FINAL/'controls_and_averages/tables/summary.json').read_text())['S2']['groups']['all_A']['mean_metrics']
 refnative=reference_native_S2(inv);refs={'matched116':{k:refold[k]for k in('rmse_circ_rad','mae_circ_rad','pixel_nm','roi_side_um')},'native_C297':refnative}
 summary=dict(samplings={},references=refs,radial=dict(fixed_periods_nm=PROTOCOL['fixed_annular_periods_nm'],annulus_width_um=.464,rows_csv='tables/c210_annular_metrics.csv',screen='Both RMSE and MAE no greater than same-sampling S2; empirical diagnostic only, not resolution/visibility certification.'))
 centralmeans={};fieldmeans={}
 for sampling in storage:
  groups={};centralmeans[sampling]={};fieldmeans[sampling]={}
  for arm in('A','B'):
   g='all_'+arm;mean=mean_arrays(storage[sampling][arm]);met,saved,cuts=metrics(mean,dict(dataset='B30_star',sampling=sampling,group=g,arm=arm,seed='',n_included=3))
   centralmeans[sampling][arm]=met;METRICS.append(met);fieldmeans[sampling][arm]=mean_arrays(fullstore[sampling][arm])
   path=f'arrays/B30_star_{sampling}_{g}_mean.npz'
   if arm=='A':
    allcurves=[];valids=[]
    for ar in storage[sampling][arm]:
     _,_,fa=a.frc_from_halves(ar['half1_phase'],ar['half2_phase'],float(ar['pixel_nm']));allcurves.append(fa['frc_ma3']);valids.append(fa['frc_ma3_valid'])
    ys=np.array(allcurves);valid=np.logical_and.reduce(valids);ym=np.full(65,np.nan);sd=ym.copy();ym[valid]=ys[:,valid].mean(axis=0);sd[valid]=ys[:,valid].std(axis=0,ddof=1)
    saved.update(frc_seed_curve_mean=ym,frc_seed_curve_sample_sd=sd,seed_mean_minus_sd=ym-sd,seed_mean_plus_sd=ym+sd,seed_band_valid=valid)
    seedcuts={key:{**e.cutoff_from_curve(saved['frc_frequency'],values,saved['threshold'],valid)}for key,values in [('mean',ym),('minus_sd',ym-sd),('plus_sd',ym+sd)]}
    for key,v in seedcuts.items():v['public_status']=e.public_status(v['status'])
    for j in range(65):CURVES.append(dict(sampling=sampling,bin_index=j,frequency_cycles_per_um=float(saved['frc_frequency'][j]),frc_mean_images_raw=float(saved['frc_raw'][j]),frc_mean_images_ma3=float(saved['frc_ma3'][j])if np.isfinite(saved['frc_ma3'][j])else None,frc_seed_curve_mean=float(ym[j])if valid[j]else None,frc_seed_curve_sample_sd=float(sd[j])if valid[j]else None,seed_mean_minus_sd=float(ym[j]-sd[j])if valid[j]else None,seed_mean_plus_sd=float(ym[j]+sd[j])if valid[j]else None,halfbit=float(saved['threshold'][j]),valid=bool(valid[j])))
   np.savez_compressed(OUT/path,**saved)
   ff=fieldmeans[sampling][arm];g2,err=e.gt_metrics(np.exp(1j*ff['full_phase']),np.exp(1j*ff['gt_phase']),ff['mask'],alpha=met['alpha_rad'])
   np.savez_compressed(OUT/f'arrays/B30_star_{sampling}_{g}_fullfield.npz',**ff,error=err,alpha_rad=np.array(met['alpha_rad']))
   groups[g]=dict(n_included=3,seeds=[1,2,3],mean_metrics=met,individual_summary=group_summary(individual_rows[sampling][arm]),array_path=path)
   if arm=='A':groups[g]['seed_curve_crossings']=seedcuts
  summary['samplings'][sampling]=dict(groups=groups)
  print(sampling,groups['all_A']['mean_metrics'],flush=True)
 # Fixed sweep precedes any post-hoc candidate, and its geometry never changes.
 for sampling in storage:
  ref=refs['native_C297'if sampling=='native_C210'else'matched116']
  for arm in('A','B'):
   for period in PROTOCOL['fixed_annular_periods_nm']:
    ANNULI.append(annulus_row(fieldmeans[sampling][arm],centralmeans[sampling][arm],sampling,'all_'+arm,'',period,ref))
    for i,field in enumerate(fullstore[sampling][arm]):ANNULI.append(annulus_row(field,individual_rows[sampling][arm][i],sampling,'individual_'+arm,i+1,period,ref))
 for source_sampling in storage:
  period=centralmeans[source_sampling]['A'].get('frc_ma3_nm')
  if period is None:continue
  for sampling in storage:
   ref=refs['native_C297'if sampling=='native_C210'else'matched116']
   for arm in('A','B'):ANNULI.append(annulus_row(fieldmeans[sampling][arm],centralmeans[sampling][arm],sampling,'all_'+arm,'',period,ref,'posthoc_FRC_candidate',source_sampling))
 summary['radial']['mean_A_fixed_rows']=[r for r in ANNULI if r['group']=='all_A'and r['analysis_kind']=='fixed_grid']
 summary['radial']['candidate_rows']=[r for r in ANNULI if r['analysis_kind']=='posthoc_FRC_candidate']
 write('c210_metrics.csv',METRICS);write('c210_mean_curves.csv',CURVES);write('c210_individual_curves.csv',INDCURVES);write('c210_annular_metrics.csv',ANNULI);write('c210_dataset_manifest.csv',MANIFEST);write('c210_geometry.csv',geometry)
 save('tables/c210_summary.json',summary)
 for p,(size,mtime)in SOURCE_STATS.items():
  now=Path(p).stat();QA.append(dict(check='source unchanged',path=p,passed=now.st_size==size and now.st_mtime_ns==mtime))
 save('reports/C210_NUMERICAL_QA.json',dict(n=len(QA),passed=sum(q['passed']for q in QA),failed=[q for q in QA if not q['passed']],checks=QA,protocol_sha256=hashlib.sha256((OUT/'reports/C210_PROTOCOL.json').read_bytes()).hexdigest()))
 print('COMPLETE',len(METRICS),'metrics',len(ANNULI),'annulus rows;QA',sum(q['passed']for q in QA),'/',len(QA),flush=True)

if __name__=='__main__':main()
