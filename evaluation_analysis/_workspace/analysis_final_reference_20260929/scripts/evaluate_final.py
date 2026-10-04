#!/usr/bin/env python3
"""Read-only post-analysis of existing full/even/odd reconstructions.

No simulation or reconstruction module is imported or executed. Source HDF5
files are opened with mode='r'; outputs are restricted to the analysis folder.
"""
from pathlib import Path
import os, sys, json, csv, re, hashlib, datetime, argparse
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
from scipy.ndimage import binary_erosion, map_coordinates
from skimage.restoration import unwrap_phase

_ORIGINAL_PROJECT = Path(__file__).resolve().parents[3]  # default analysis root: evaluation_analysis/ of this repository
ROOT = Path(os.environ.get('PTYCHO_PAPER_ROOT', str(_ORIGINAL_PROJECT))).resolve()
OUT = Path(__file__).resolve().parents[1]
LEGACY = ROOT/'local_frc_study/20260923-064349'
RECENT = ROOT/'_workspace/batey_virtual_lab_20260928/evaluation'
sys.path.insert(0, str(LEGACY/'scripts'))
from study_io import load_triplet, phase_input, fixed_rois, crop
from gt_support import load_truth
from frc_core import calculate_frc, cutoff_from_curve

WINDOWS = (1, 3, 5, 7)
MAIN = ('S2', 'S1', 'S5', 'S4', 'B30_star', 'N1', 'N2')
PROTOCOL = {
 'version':'final-existing-reconstruction-postanalysis/1.0',
 'source_policy':'Existing data only; read-only originals; no simulation, reconstruction or noise generation.',
 'primary_roi':'146 by 146 pixels, 116 nm, 16.936 um square; nominal scan center (0,0), unchanged for all datasets.',
 'sampling':'Identical separable Kaiser-windowed sinc filtering of unit phasors for reconstruction and physical GT, followed by sampling, phase angle and deterministic unwrap.',
 'filter':{'cutoff_fraction_new_nyquist':0.9,'kaiser_beta':8.6,'native_halfwidth':'18 / (0.9*native_dx/target_dx)'},
 'frc':'Signed real phase cross spectrum; independent mean removal; separable Hann; 65 linear rings to 0.99 Nyquist; nominal half-bit; minimum 32 Fourier pixels; first two bins ignored.',
 'moving_average_bins':[3,5,7],
 'moving_average_provenance':str(RECENT/'frc_moving_average/protocol.json'),
 'moving_average':'Centered equal weights; every contributing bin originally valid and finite; full windows only; unchanged frequencies and half-bit threshold.',
 'crossing':'First 3 valid above-threshold bins establish support; first connected crossing with 3 valid below-threshold bins; linear interpolation of FRC minus threshold.',
 'nominal_resolution':'Median across photon-noise realizations of five-bin FRC full-period crossing, d=1/f. Width is estimator sensitivity, never an independent repeat.',
 'gt_fidelity':'Circular RMSE after one circular-mean global constant on illumination >=0.25 and valid truth. No translation, rotation, gain, ramp or affine fit.',
 'frc_mask':'Illumination coverage >=90% eligibility; never multiply binary mask inside the Hann FRC ROI.',
 'display':'Independent constant GT alignment for full and half displays only; all phases relative to GT ROI mean. No display clipping enters a metric.',
 'sensitivities':['native C210 and native297','116nm C120 and C172','illumination cutoffs 0.1,0.25,0.5 and eroded mask','ROI circular, whole-field circular, ROI arithmetic constant alignment'],
 'reference':'930 nm is a published benchmark only; no width or ROI selected to match it.'}

def serial(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,Path):return str(x)
 raise TypeError(type(x).__name__)

def writejson(path,obj):
 path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=serial,allow_nan=False)+'\n')

def csvwrite(path,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def readcsv(path):
 with path.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def label(run):
 rid=run['run_id']; seed=int(re.search(r'/seed(\d+)$',rid).group(1)) if '/seed' in rid else 1
 if rid.startswith('b30_star'):ds='B30_star'
 elif rid.startswith('b30_N1'):ds='N1'
 elif rid.startswith('b30_N2'):ds='N2'
 elif rid.startswith('cc_S'):ds=rid.split('_')[1]
 elif rid.startswith('cc_O'):ds=rid.split('_')[1]+'_'+('120_MID' if 'd120' in rid else '182_LOW')
 else:ds='pilot_center' if 'center' in rid else 'pilot_offset'
 return ds,seed

def weights(src,dst,dxnew=.116):
 dx=float(np.median(np.diff(src)));a=.9*dx/dxnew;radius=18/a
 d=(dst[:,None]-src[None,:])/dx
 if not(np.all((dst-src[0])/dx>radius) and np.all((src[-1]-dst)/dx>radius)):
  raise ValueError('Insufficient original field for fixed antialias filter margin')
 inside=abs(d)<=radius;w=np.zeros_like(d)
 w[inside]=np.i0(8.6*np.sqrt(1-(d[inside]/radius)**2))/np.i0(8.6)
 w*=a*np.sinc(a*d);w/=w.sum(axis=1,keepdims=True)
 return w

def phasefield(unit):
 u=np.asarray(unit);off=float(np.angle(np.mean(u/np.maximum(abs(u),1e-30))))
 p=np.angle(u*np.exp(-1j*off))
 jumps=int((abs(np.diff(p,axis=0))>np.pi).sum()+(abs(np.diff(p,axis=1))>np.pi).sum())
 if jumps:p=np.asarray(unwrap_phase(p,rng=0))
 return p-p.mean(),dict(self_offset_rad=off,branch_jump_edges=jumps,unwrap_applied=bool(jumps))

def smooth(y,valid,width):
 y=np.asarray(y,float);v=np.asarray(valid,bool)&np.isfinite(y)
 if width==1:return y.copy(),v.copy()
 h=width//2;z=np.full(len(y),np.nan);ok=np.zeros(len(y),bool)
 for j in range(h,len(y)-h):
  sl=slice(j-h,j+h+1)
  if v[sl].all():z[j]=y[sl].mean();ok[j]=True
 return z,ok

def public_status(status):
 return {'valid_cutoff':'numerical_crossing','bound':'endpoint_bound',
         'no_sustained_crossing':'unresolved_crossing'}.get(status,'no_valid_crossing')

def gt_metrics(unit,truth_unit,mask,alpha=None):
 mask=np.asarray(mask,bool)&np.isfinite(unit)&np.isfinite(truth_unit)&(abs(unit)>1e-20)&(abs(truth_unit)>1e-20)
 rel=unit*np.conj(truth_unit);rel/=np.maximum(abs(rel),1e-30)
 if alpha is None:alpha=float(np.angle(np.mean(rel[mask])))
 e=np.angle(rel*np.exp(-1j*alpha));v=e[mask]
 return dict(rmse_circ_rad=float(np.sqrt(np.mean(v*v))),mae_circ_rad=float(np.mean(abs(v))),
             p95_abs_circ_rad=float(np.percentile(abs(v),95)),p99_abs_circ_rad=float(np.percentile(abs(v),99)),
             alpha_rad=alpha,metric_pixels=int(mask.sum()),mask_fraction=float(mask.mean())),e

def aligned_display(p,gt,mask):
 a=float(np.angle(np.mean(np.exp(1j*(p[mask]-gt[mask])))))
 d=p-a;d-=2*np.pi*np.round((np.mean(d[mask])-np.mean(gt[mask]))/(2*np.pi))
 return d

def all_crossings(f):
 result={};arrays={}
 for width in WINDOWS:
  y,v=smooth(f['signed'],f['valid'],width)
  c=cutoff_from_curve(f['freq_cycles_per_um'],y,f['halfbit_nominal'],v)
  key='raw' if width==1 else f'ma{width}'
  result[key]=dict(**c,public_status=public_status(c['status']),window_bins=width)
  arrays['frc_'+key]=y;arrays['frc_'+key+'_valid']=v
 return result,arrays

def stats(vals):
 v=np.array([x for x in vals if x is not None and np.isfinite(x)],float)
 return dict(n=len(v),median=float(np.median(v)) if len(v) else None,
             min=float(v.min()) if len(v) else None,max=float(v.max()) if len(v) else None,
             q25=float(np.percentile(v,25)) if len(v) else None,q75=float(np.percentile(v,75)) if len(v) else None,
             mean=float(v.mean()) if len(v) else None)

def selfcheck():
 for w in WINDOWS:
  z,v=smooth(np.ones(31),np.ones(31,bool),w);assert np.allclose(z[v],1)
  a=np.arange(31,dtype=float);z,v=smooth(a,np.ones(31,bool),w);assert np.allclose(z[v],a[v])
  mask=np.ones(31,bool);mask[15]=False;z,v=smooth(a,mask,w)
  assert not v[max(0,15-w//2):16+w//2].any()
 t=np.full(20,.3);f=np.arange(1,21,dtype=float)
 y=np.r_[np.full(8,.8),np.full(12,-.2)];v=np.ones(20,bool)
 c=cutoff_from_curve(f,y,t,v);assert c['status']=='valid_cutoff' and c['cutoff_frequency_cycles_per_um']==8.5
 assert cutoff_from_curve(f,np.ones(20),t,v)['status']=='bound'
 assert cutoff_from_curve(f,np.zeros(20),t,v)['status']=='all_below'
 gp=np.array([[3.13,-3.13],[.5,-.6]]);u=np.exp(1j*(gp+.7));m=np.ones(gp.shape,bool)
 g,e=gt_metrics(u,np.exp(1j*gp),m);assert g['rmse_circ_rad']<1e-14
 # Half-to-half FRC stays invariant under independent constant phase offsets.
 a=np.arange(64*64).reshape(64,64)/4096; b=np.cos(a*30)+a
 f1=calculate_frc(a,b,116);f2=calculate_frc(a+15,b-8,116)
 assert np.allclose(f1['signed'],f2['signed'],atol=1e-9,equal_nan=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--only',default='');args=ap.parse_args()
 for name in ('tables','arrays','reports'): (OUT/name).mkdir(parents=True,exist_ok=True)
 writejson(OUT/'reports/evaluation_protocol.json',PROTOCOL);selfcheck()
 inventory=json.loads((LEGACY/'metadata/run_inventory.json').read_text())
 runs=[r for r in inventory['runs'] if r['scope']=='primary_c03' and r['eligible_EO']]
 if args.only:runs=[r for r in runs if args.only in r['run_id']]
 # Processing order puts manuscript data first; it never changes selection.
 runs.sort(key=lambda r:(MAIN.index(label(r)[0]) if label(r)[0] in MAIN else 99,label(r)))
 oldrows={(r['run_id'],r['roi_id']):r for r in readcsv(LEGACY/'tables/frc_summary.csv') if r['variant']=='phase_primary'}
 oldrings={}
 for r in readcsv(LEGACY/'tables/ring_statistics.csv'):
  if r['variant']=='phase_primary':oldrings.setdefault((r['run_id'],r['roi_id']),[]).append(r)
 recent={(r['run_id'],r['representation'],r['channel']):r for r in json.loads((RECENT/'frc_summary.json').read_text())}
 oldma={(r['case'],int(r['window_bins'])):r for r in readcsv(RECENT/'frc_moving_average/cutoffs.csv') if r['kind']=='single' and r['representation']=='matched116' and r['channel']=='phase'}
 metrics=[];manifest=[];frcrows=[];gtfrcrows=[];details=[];regression=[];sensitivity=[];directional=[];arcrows=[];tilerows=[];sources=[];failures=[]
 grid=(np.arange(146)-72.5)*.116
 for count,run in enumerate(runs):
  ds,seed=label(run);rid=run['run_id'];ident=dict(dataset=ds,seed=seed,run_id=rid)
  print(f'[{count+1}/{len(runs)}] {rid}',flush=True)
  try:
   d=load_triplet(run);x=d['x_m']*1e6;z=d['z_m']*1e6
   truth=load_truth(run['truth_path'],d['x_m'],d['z_m'],run['forward_config'])
   if not truth['valid'].all():raise ValueError('Saved truth fails to cover original common field; no extrapolation allowed')
   native_phase={role:phase_input(obj,d['illumination']>=.25)[0] for role,obj in d['objects'].items()}
   native_unit={role:obj/np.maximum(abs(obj),1e-30) for role,obj in d['objects'].items()}
   wx=weights(x,grid);wz=weights(z,grid)
   resamp=lambda a:wz@a@wx.T
   units={role:resamp(u) for role,u in native_unit.items()}
   tu=resamp(np.exp(1j*truth['phase']));gp,gmeta=phasefield(tu)
   illumination=resamp(d['illumination']);mask=illumination>=.25
   occ=np.clip(resamp(truth['occupancy']),0,1)
   phase={};pmeta={}
   for role,u in units.items():phase[role],pmeta[role]=phasefield(u)
   fidelity,error=gt_metrics(units['full'],tu,mask)
   f=calculate_frc(phase['even'],phase['odd'],116.0);cuts,farrays=all_crossings(f)
   eligible=float(mask.mean())>=.90
   row=dict(**ident,role_in_manuscript='primary' if ds in MAIN else 'context',object=run['sample_kind'],
      scan_nx=run['scan_nx'],scan_nz=run['scan_nz'],angular_fwhm_urad=run['coherence_angular_fwhm_urad'],
      photon_condition='LOW' if '_lo/' in rid else 'MID',expected_photons_per_position=run['expected_full_counts_per_position'],
      roi_id='matched116_C146',pixel_nm=116.0,native_pixel_nm=d['pixel_nm'],roi_side_um=16.936,
      illumination25_coverage=float(mask.mean()),frc_eligible=eligible,**fidelity)
   row['phase_pearson_r']=float(np.corrcoef(aligned_display(phase['full'],gp,mask)[mask],gp[mask])[0,1])
   gtphase_std=float(gp[mask].std());row['gt_phase_std_rad']=gtphase_std
   row['recon_phase_std_rad']=float(phase['full'][mask].std())
   for key,c in cuts.items():
    row['frc_'+key+'_nm']=c['full_period_nm'] if eligible else None
    row['frc_'+key+'_status']=c['public_status'] if eligible else 'no_valid_crossing'
    row['frc_'+key+'_legacy_status']=c['status']
    row['frc_'+key+'_bound_nm']=c['bound_full_period_nm'] if eligible else None
    row['frc_'+key+'_reentry']=c['sustained_reentry_after_cutoff']
    y=farrays['frc_'+key];valid=farrays['frc_'+key+'_valid']
    for j in range(65):frcrows.append(dict(**ident,window_bins=c['window_bins'],bin_index=j,frequency_cycles_per_um=float(f['freq_cycles_per_um'][j]),frc=float(y[j]) if np.isfinite(y[j]) else None,halfbit=float(f['halfbit_nominal'][j]),valid=bool(valid[j]),ring_count=int(f['ring_count'][j])))
    details.append(dict(**ident,estimator=key,**c))
   # Physical validation is a correlation curve, never thresholded for a GT resolution.
   gf=calculate_frc(phase['full'],gp,116.0)
   j930=int(np.searchsorted(f['ring_edges_cycles_per_um'],1000/930)-1)
   row['half_frc_930']=float(f['signed'][j930]);row['gt_spectral_correlation_930']=float(gf['signed'][j930])
   for j in range(65):gtfrcrows.append(dict(**ident,bin_index=j,frequency_cycles_per_um=float(gf['freq_cycles_per_um'][j]),gt_reconstruction_signed_correlation=float(gf['signed'][j]),valid=bool(gf['valid'][j])))
   for tx in range(-8,8):
    for tz in range(-8,8):
     X,Z=np.meshgrid(grid,grid);tile=(X>=tx)&(X<tx+1)&(Z>=tz)&(Z<tz+1)&mask
     au=tile&(occ>.85);mem=tile&(occ<.15)
     if min(au.sum(),mem.sum())<4:continue
     pu=units['full']/np.maximum(abs(units['full']),1e-30);gtu=tu/np.maximum(abs(tu),1e-30)
     a=float(np.angle(np.mean(pu[au])*np.conj(np.mean(pu[mem]))));b=float(np.angle(np.mean(gtu[au])*np.conj(np.mean(gtu[mem]))))
     tilerows.append(dict(**ident,tile_x_um=tx,tile_z_um=tz,recon_material_contrast_rad=a,gt_material_contrast_rad=b,reversed=bool(a*b<0)))
   local=[r for r in tilerows if r['run_id']==rid]
   row['local_contrast_tiles']=len(local);row['local_contrast_reversal_fraction']=float(np.mean([r['reversed']for r in local])) if local else None
   metrics.append(row)
   # All required provenance resolves to existing HDF5 files or explicit checkpoints.
   manifest.append(dict(**ident,role_in_manuscript=row['role_in_manuscript'],object=row['object'],noise_counts_seed=run['counts_seed'],
    shared_source_seed=run['shared_source_seed'],object_seed=run['object_seed'],scan_geometry=f"{run['scan_nx']}x{run['scan_nz']}",scan_step_um=run['scan_step_um'],
    angular_fwhm_urad=row['angular_fwhm_urad'],photon_condition=row['photon_condition'],expected_photon_count=row['expected_photons_per_position'],
    expected_half_photon_count=row['expected_photons_per_position']/2,gt_path=run['truth_path'],gt_config_path=run['forward_config'],
    full_reconstruction_path=run['full']['path'],half1_path=run['even']['path'],half2_path=run['odd']['path'],
    full_read_path=run['full']['read_path'],half1_read_path=run['even']['read_path'],half2_read_path=run['odd']['read_path'],
    native_specimen_pixel_nm=d['pixel_nm'],evaluation_pixel_nm=116.0,valid_mask='finite GT and resampled normalized illumination >= 0.25',
    roi='nominal scan center (0,0);146x146 pixels;16.936um square',frc_mask='no binary pixel mask;coverage eligibility only',
    reconstruction_iteration=run['common_iteration'],frame_count=run['full']['n_frames'],
    half_split=run['half_split_mode'],gt_central_energy_eV=truth['meta']['energy_eV'],array_path=f'arrays/{ds}_seed{seed}.npz',
    gt_sha256=sha(run['truth_path']),forward_config_sha256=sha(run['forward_config'])))
   display={role:aligned_display(phase[role],gp,mask) for role in phase}
   np.savez_compressed(OUT/f'arrays/{ds}_seed{seed}.npz',gt_phase=gp,full_phase=display['full'],half1_phase=display['even'],half2_phase=display['odd'],error=error,
    mask=mask,illumination=illumination,occupancy=occ,x_um=grid,z_um=grid,pixel_nm=np.array(116.0),frc_frequency=f['freq_cycles_per_um'],threshold=f['halfbit_nominal'],
    gt_spectral_correlation=gf['signed'],**farrays)
   # Matched116 regression against previous raw and moving-average results.
   old=recent.get((rid,'matched116','phase'))
   if old:
    a=old['primary']['full_period_nm'];b=cuts['raw']['full_period_nm']
    delta=abs(a-b) if a is not None and b is not None else None
    regression.append(dict(**ident,comparison='matched116_previous_raw',roi_id='C146',old_status=old['primary']['status'],new_status=cuts['raw']['status'],old_nm=a,new_nm=b,absolute_error_nm=delta,
     passed=old['primary']['status']==cuts['raw']['status'] and (delta is None or delta<.02),reason='Previous evaluation used float32 stored phases; current evaluation reloads original complex fields.'))
   for width in (3,5,7):
    old=oldma.get((rid,width))
    if old:
     a=float(old['full_period_nm']) if old['full_period_nm'] else None;b=cuts['ma'+str(width)]['full_period_nm'];delta=abs(a-b) if a is not None and b is not None else None
     regression.append(dict(**ident,comparison=f'matched116_previous_ma{width}',roi_id='C146',old_status=old['status'],new_status=cuts['ma'+str(width)]['status'],old_nm=a,new_nm=b,absolute_error_nm=delta,passed=old['status']==cuts['ma'+str(width)]['status'] and(delta is None or delta<.02)))
   # Reload-and-recalculate historical C210/R0..R7 FRC from original complex HDF5.
   rois=fixed_rois(run,d)
   for roi in rois:
    if roi['size_px']!=210 or not roi['inside_common_grid']:continue
    ff=calculate_frc(crop(native_phase['even'],roi),crop(native_phase['odd'],roi),d['pixel_nm'])
    old=oldrows.get((rid,roi['roi_id']))
    if old:
     a=float(old['cutoff_full_period_nm']) if old['cutoff_full_period_nm'] else None;b=ff['primary']['full_period_nm'];delta=abs(a-b) if a is not None and b is not None else None
     ringold=oldrings[(rid,roi['roi_id'])];delta_y=float(np.nanmax(abs(ff['signed']-np.array([float(r['signed'])for r in ringold]))))
     regression.append(dict(**ident,comparison='legacy_original_complex_native',roi_id=roi['roi_id'],old_status=old['frc_status'],new_status=ff['primary']['status'],old_nm=a,new_nm=b,
       absolute_error_nm=delta,maximum_frc_absolute_error=delta_y,passed=old['frc_status']==ff['primary']['status'] and(delta is None or delta<1e-7) and delta_y<1e-9))
    native_mask=crop(d['illumination'],roi)>=.25;nt=crop(np.exp(1j*truth['phase']),roi);nf=crop(native_unit['full'],roi)
    g,_=gt_metrics(nf,nt,native_mask)
    if roi['roi_id']=='C_210':
     fc,fa=all_crossings(ff)
     sensitivity.append(dict(**ident,kind='sampling_roi',variant='native_C210',roi_side_um=roi['side_um'],pixel_nm=d['pixel_nm'],**g,frc_ma5_nm=fc['ma5']['full_period_nm'],frc_ma5_status=fc['ma5']['public_status']))
    if roi['roi_id'].startswith('R'):
     gg=calculate_frc(crop(native_phase['full'],roi),crop(truth['phase'],roi),d['pixel_nm'])
     q=ff['freq_cycles_per_um'];jj=int(np.searchsorted(ff['ring_edges_cycles_per_um'],1000/930)-1);hi=(q>=1000/220)&(q<=1000/135)&ff['valid']
     directional.append(dict(**ident,roi_id=roi['roi_id'],angle_deg=roi['angle_deg'],eligible=roi['eligible'],coverage25=roi['coverage25'],
      frc_raw_nm=ff['primary']['full_period_nm'],frc_raw_status=public_status(ff['primary']['status']),half_frc_930=float(ff['signed'][jj]),gt_correlation_930=float(gg['signed'][jj]),
      half_frc_135_220nm_mean=float(ff['signed'][hi].mean()) if hi.any() else None,gt_correlation_135_220nm_mean=float(gg['signed'][hi].mean())if hi.any()else None,**g))
   # Native297 retains the same nominal field size to isolate sampling from ROI.
   ix=int(np.argmin(abs(x)));iz=int(np.argmin(abs(z)));sl=(slice(iz-148,iz+149),slice(ix-148,ix+149))
   ff=calculate_frc(native_phase['even'][sl],native_phase['odd'][sl],d['pixel_nm']);fc,_=all_crossings(ff)
   g,_=gt_metrics(native_unit['full'][sl],np.exp(1j*truth['phase'][sl]),d['illumination'][sl]>=.25)
   sensitivity.append(dict(**ident,kind='sampling_roi',variant='native_C297',roi_side_um=297*d['pixel_nm']*.001,pixel_nm=d['pixel_nm'],**g,frc_ma5_nm=fc['ma5']['full_period_nm'],frc_ma5_status=fc['ma5']['public_status']))
   sensitivity.append(dict(**ident,kind='sampling_roi',variant='matched116_C146',roi_side_um=16.936,pixel_nm=116.,**fidelity,frc_ma5_nm=cuts['ma5']['full_period_nm'],frc_ma5_status=cuts['ma5']['public_status']))
   for n in (120,172):
    gx=(np.arange(n)-(n-1)/2)*.116;ax=weights(x,gx);az=weights(z,gx);sample=lambda a:az@a@ax.T
    pu={role:sample(u)for role,u in native_unit.items()};pt=sample(np.exp(1j*truth['phase']));pi=sample(d['illumination']);ff=calculate_frc(phasefield(pu['even'])[0],phasefield(pu['odd'])[0],116.);fc,_=all_crossings(ff);g,_=gt_metrics(pu['full'],pt,pi>=.25)
    sensitivity.append(dict(**ident,kind='sampling_roi',variant=f'matched116_C{n}',roi_side_um=n*.116,pixel_nm=116.,**g,frc_ma5_nm=fc['ma5']['full_period_nm'],frc_ma5_status=fc['ma5']['public_status']))
   for threshold in (.10,.25,.50):
    g,_=gt_metrics(units['full'],tu,illumination>=threshold)
    sensitivity.append(dict(**ident,kind='mask',variant=f'illumination_{threshold:g}',**g))
   g,_=gt_metrics(units['full'],tu,binary_erosion(mask,iterations=2));sensitivity.append(dict(**ident,kind='mask',variant='mask_eroded_2pixels',**g))
   whole_g,_=gt_metrics(native_unit['full'],np.exp(1j*truth['phase']),d['illumination']>=.25)
   g,_=gt_metrics(units['full'],tu,mask,alpha=whole_g['alpha_rad']);sensitivity.append(dict(**ident,kind='constant_alignment',variant='native_whole_field_circular_constant',**g))
   # This sensitivity also fits only a constant, never an image transform.
   diff=np.angle(units['full']*np.conj(tu));base=fidelity['alpha_rad'];arithmetic=base+float(np.mean(np.angle(np.exp(1j*(diff[mask]-base)))))
   g,_=gt_metrics(units['full'],tu,mask,alpha=arithmetic);sensitivity.append(dict(**ident,kind='constant_alignment',variant='ROI_arithmetic_residual_constant',**g))
   sensitivity.append(dict(**ident,kind='constant_alignment',variant='ROI_circular_constant_primary',**fidelity))
   if run.get('n_star'):
    theta=np.linspace(0,2*np.pi,7200,endpoint=False);sx=run['star_center_x_um'];sz=run['star_center_z_um'];pairs=run['n_star']
    for period in (620,930,1800,2600,3400):
     radius=pairs*period*.001/(2*np.pi);xx=sx+radius*np.cos(theta);zz=sz+radius*np.sin(theta)
     valid=(xx>=grid[0])&(xx<=grid[-1])&(zz>=grid[0])&(zz<=grid[-1]);cov=float(valid.mean());a=dict(**ident,period_nm=period,radius_um=radius,arc_coverage_fraction=cov,equivalent_pairs=cov*pairs)
     if valid.sum()<72 or cov*pairs<2:a['status']='insufficient_geometric_coverage'
     else:
      coords=[(zz[valid]-grid[0])/.116,(xx[valid]-grid[0])/.116]
      pp=map_coordinates(display['full'],coords,order=1,mode='nearest');pg=map_coordinates(gp,coords,order=1,mode='nearest');tt=theta[valid]
      design=np.column_stack([np.ones(len(tt)),np.cos(pairs*tt),np.sin(pairs*tt)])
      ca=np.linalg.lstsq(design,pp,rcond=None)[0];cb=np.linalg.lstsq(design,pg,rcond=None)[0];ratio=(ca[1]-1j*ca[2])/(cb[1]-1j*cb[2])
      a.update(status='evaluated',signed_inphase_transfer=float(ratio.real),amplitude_transfer=float(abs(ratio)),profile_r=float(np.corrcoef(pp,pg)[0,1]))
     arcrows.append(a)
   sources.append(dict(**ident,source_files=d['sources'],gt_metadata=truth['meta'],phase_metadata=pmeta))
   print(f"  RMSE={row['rmse_circ_rad']:.5f}; MA5={row['frc_ma5_nm']} ({row['frc_ma5_status']})",flush=True)
  except Exception as exc:
   import traceback
   failures.append(dict(**ident,error=str(exc),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
  # Progress checkpoints permit independent figure/manuscript work.
  csvwrite(OUT/'tables/all_final_metrics.csv',metrics);csvwrite(OUT/'tables/dataset_manifest.csv',manifest);csvwrite(OUT/'tables/frc_curves.csv',frcrows)
 # Derived tables retain each seed, each estimator width and its status.
 for name,datasets in [('s2_reference_resolution',('S2',)),('s1_vs_s5_angular_spread',('S1','S5')),('s4_vs_s5_photon_count',('S4','S5')),('b30_object_generalization',('B30_star','N1','N2'))]:
  csvwrite(OUT/f'tables/{name}.csv',[r for r in metrics if r['dataset'] in datasets])
 for name,rows in [('gt_spectral_correlation',gtfrcrows),('regression_validation',regression),('sensitivity',sensitivity),('directional_930_validation',directional),('arc_validation',arcrows),('local_structural_fidelity',tilerows)]:csvwrite(OUT/f'tables/{name}.csv',rows)
 summaries={}
 for ds in dict.fromkeys(r['dataset']for r in metrics):
  rr=[r for r in metrics if r['dataset']==ds];g=dict(n_realizations=len(rr),rmse=stats([r['rmse_circ_rad']for r in rr]),mae=stats([r['mae_circ_rad']for r in rr]),phase_pearson_r=stats([r['phase_pearson_r']for r in rr]),
   photon_count=rr[0]['expected_photons_per_position'],angular_fwhm_urad=rr[0]['angular_fwhm_urad'],scan_nx=rr[0]['scan_nx'])
  for key in ('raw','ma3','ma5','ma7'):
   g[key]=stats([r['frc_'+key+'_nm']for r in rr]);g[key]['statuses']={s:sum(r['frc_'+key+'_status']==s for r in rr)for s in dict.fromkeys(r['frc_'+key+'_status']for r in rr)}
  # Envelope is sensitivity, never n=3*N independent realizations.
  g['smoothing_envelope_nm']=stats([r['frc_'+key+'_nm']for r in rr for key in ('ma3','ma5','ma7')]);g['smoothing_envelope_nm'].pop('n')
  summaries[ds]=g
 qa=dict(selfchecks='passed',expected_selected_runs=len(runs),completed_runs=len(metrics),failures=failures,
   regression_rows=len(regression),regression_passed=sum(r['passed']for r in regression),regression_failed=[r for r in regression if not r['passed']],
   no_source_mutation='Source files opened read-only; no reconstruction/forward module imported.',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 writejson(OUT/'tables/summary.json',summaries);writejson(OUT/'reports/NUMERICAL_QA.json',qa)
 writejson(OUT/'reports/crossing_details.json',details);writejson(OUT/'reports/source_provenance.json',sources)
 print(json.dumps(summaries,indent=2),flush=True)
 if failures or qa['regression_failed']:raise SystemExit(1)

if __name__=='__main__':main()
