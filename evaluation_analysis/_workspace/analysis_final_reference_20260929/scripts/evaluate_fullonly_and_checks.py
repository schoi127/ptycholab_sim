#!/usr/bin/env python3
"""Additional existing full-only B observations and provenance checks.

The B suffix is a distinct photon-count seed, not an extra half-data pair.
"""
from pathlib import Path
import json,csv,sys
import numpy as np,h5py
import evaluate_final as e
from study_io import native_slice
from gt_support import load_truth

def read_object(spec,x_m,z_m):
 with h5py.File(spec['path'],'r')as h:
  xx=h['object_x_m'][:];zz=h['object_z_m'][:]
  sx=native_slice(xx,x_m[0],len(x_m));sz=native_slice(zz,z_m[0],len(z_m))
  assert np.allclose(xx[sx],x_m,atol=1e-12,rtol=0)
  assert np.allclose(zz[sz],z_m,atol=1e-12,rtol=0)
  if spec.get('read_kind','h5_final')=='h5_final':obj=h['object_real'][sz,sx].astype(float)+1j*h['object_imag'][sz,sx].astype(float)
  else:
   with np.load(spec['read_path'])as n:obj=n['object_real'][sz,sx].astype(float)+1j*n['object_imag'][sz,sx].astype(float)
  ill=h['illumination_map'][sz,sx].astype(float);ill/=ill.max()
 return obj,ill

def main():
 inv=json.loads((e.LEGACY/'metadata/run_inventory.json').read_text())
 runs=[r for r in inv['runs'] if r['scope']=='primary_c03' and r['eligible_EO']]
 archives={r['run_id']:r for r in json.loads((e.LEGACY/'metadata/analysis_runs.json').read_text())}
 arows=e.readcsv(e.OUT/'tables/all_final_metrics.csv')
 primary_ids={r['run_id']for r in arows}
 manifest=[r for r in e.readcsv(e.OUT/'tables/dataset_manifest.csv') if r['run_id'] in primary_ids]
 aa={r['run_id']:r for r in arows}; rows=[];checks=[];sources=[];errors=[]
 grid=(np.arange(146)-72.5)*.116
 for run in runs:
  rid=run['run_id'];ds,seed=e.label(run);ident=dict(dataset=ds,seed=seed,run_id=rid)
  cachepath=e.LEGACY/archives[rid]['array_path']
  with np.load(cachepath)as n:
   x=n['x_m'];z=n['z_m'];cached_gt=n['gt_phase'];cached_full=n['phase_full']
   truth=load_truth(run['truth_path'],x,z,run['forward_config'])
   err=float(np.nanmax(abs(truth['phase']-cached_gt)))
   checks.append(dict(**ident,comparison='saved_gt_cache_vs_original_thickness_reference',max_phase_difference_rad=err,passed=err<1e-6,cache_sha256=e.sha(cachepath),expected_cache_sha256=archives[rid]['array_sha256']))
   assert checks[-1]['cache_sha256']==checks[-1]['expected_cache_sha256']
  spec=run.get('B_full',{})
  if not spec.get('exists'):continue
  try:
   obj,ill=read_object(spec,x,z);wx=e.weights(x*1e6,grid);wz=e.weights(z*1e6,grid);sample=lambda a:wz@a@wx.T
   u=sample(obj/np.maximum(abs(obj),1e-30));tu=sample(np.exp(1j*truth['phase']));mi=sample(ill);mask=mi>=.25
   g,error=e.gt_metrics(u,tu,mask);ph,pmeta=e.phasefield(u);gp,_=e.phasefield(tu);display=e.aligned_display(ph,gp,mask)
   bcount=run.get('B_counts_seed');acount=run['counts_seed'];brun=rid+'_pseedB'
   row=dict(dataset=ds,seed=seed,run_id=brun,paired_A_run_id=rid,reconstruction_variant='independent_full_B',
    role_in_manuscript='GT_only_auxiliary',noise_counts_seed=bcount,A_noise_counts_seed=acount,
    same_source_and_object_seed=run.get('AB_source_and_object_seeds_equal'),same_nominal_exposure=run.get('AB_nominal_exposure_equal'),
    reconstruction_iteration=spec.get('read_iteration',spec.get('final_iteration')),full_path=spec['path'],
    half1_path='',half2_path='',FRC_status='not_evaluable_from_existing_results',FRC_reason='No stored half1/half2 reconstructions for this B count-seed realization',
    angular_fwhm_urad=run['coherence_angular_fwhm_urad'],expected_photons_per_position=run['expected_full_counts_per_position'],
    pixel_nm=116.,roi_side_um=16.936,**g,phase_pearson_r=float(np.corrcoef(display[mask],gp[mask])[0,1]))
   row['paired_A_rmse_circ_rad']=float(aa[rid]['rmse_circ_rad']);row['B_minus_A_rmse_rad']=row['rmse_circ_rad']-row['paired_A_rmse_circ_rad']
   rows.append(row)
   np.savez_compressed(e.OUT/f'arrays/{ds}_seed{seed}_fullonly_B.npz',gt_phase=gp,full_phase=display,error=error,mask=mask,illumination=mi,x_um=grid,z_um=grid,pixel_nm=np.array(116.))
   base=dict(next(r for r in manifest if r['run_id']==rid))
   base.update(run_id=brun,reconstruction_variant='independent_full_B',role_in_manuscript='GT_only_auxiliary',noise_counts_seed=bcount,
    gt_path=str(Path(run['B_forward_root'])/'truth_object_maps.h5'),gt_config_path=str(Path(run['B_forward_root'])/'used_config.yaml'),
    full_reconstruction_path=spec['path'],full_read_path=spec.get('read_path',spec['path']),half1_path='',half2_path='',half1_read_path='',half2_read_path='',
    reconstruction_iteration=row['reconstruction_iteration'],array_path=f'arrays/{ds}_seed{seed}_fullonly_B.npz',
    FRC_status=row['FRC_status'],FRC_reason=row['FRC_reason'],half_split='no stored half reconstructions')
   # Ground-truth equality must be verified, never assumed from names.
   bg=Path(base['gt_path']);bc=Path(base['gt_config_path'])
   if bg.exists() and bc.exists():
    bt=load_truth(bg,x,z,bc);gterr=float(np.nanmax(abs(bt['phase']-truth['phase'])))
    assert gterr<1e-10,'B truth differs from A; cannot share reference'
    base.update(gt_sha256=e.sha(bg),forward_config_sha256=e.sha(bc))
   else:raise FileNotFoundError('B existing GT/config not present')
   manifest.append(base)
   sources.append(dict(dataset=ds,seed=seed,run_id=brun,source_B_full=spec['path'],source_B_truth=str(bg),source_A_truth=run['truth_path'],
      max_A_B_truth_phase_difference_rad=gterr,counts_seed_A=acount,counts_seed_B=bcount,
      branch_definition='Independent full-dose Poisson realization with distinct count seed; no stored half reconstructions; not an extra nominal FRC repeat.'))
   print(brun,row['rmse_circ_rad'],flush=True)
  except Exception as exc:
   import traceback
   errors.append(dict(**ident,error=str(exc),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
 for r in manifest:
  r.setdefault('reconstruction_variant','A_full_half_triplet')
  r.setdefault('FRC_status','evaluable_from_existing_half_reconstructions')
 e.csvwrite(e.OUT/'tables/fullonly_B_gt_metrics.csv',rows);e.csvwrite(e.OUT/'tables/dataset_manifest.csv',manifest)
 e.csvwrite(e.OUT/'tables/gt_cache_regression.csv',checks);e.writejson(e.OUT/'reports/fullonly_B_provenance.json',sources)
 # Explicitly separate numerical-only descriptive summaries from entire datasets.
 summaries=json.loads((e.OUT/'tables/summary.json').read_text())
 for ds,s in summaries.items():
  ar=[r for r in arows if r['dataset']==ds];br=[r for r in rows if r['dataset']==ds]
  s['n_half_pairs']=len(ar);s['n_full_B']=len(br);s['n_full_available']=len(ar)+len(br)
  s['fullonly_B_rmse']=e.stats([r['rmse_circ_rad']for r in br]);s['fullonly_B_mae']=e.stats([r['mae_circ_rad']for r in br]);s['fullonly_B_pearson_r']=e.stats([r['phase_pearson_r']for r in br])
  s['all_full_rmse']=e.stats([float(r['rmse_circ_rad'])for r in ar]+[r['rmse_circ_rad']for r in br])
  for key in ('raw','ma3','ma5','ma7'):
   s[key]['complete_numerical_sample']=s[key]['n']==s['n_realizations']
   s[key]['statistical_scope']='all A realizations' if s[key]['complete_numerical_sample'] else 'numerical-crossing subset only; not a dataset resolution median'
   s[key]['endpoint_bounds_nm']=e.stats([float(r['frc_'+key+'_bound_nm'])for r in ar if r['frc_'+key+'_bound_nm']])
  env=s['smoothing_envelope_nm'];s['smoothing_envelope_nm']={k:env[k]for k in ('min','max')}
  s['smoothing_envelope_nm']['scope']='Envelope of numerical crossings over fixed widths and A seeds; widths are not independent repeats; censored cases kept in estimator status counts.'
 e.writejson(e.OUT/'tables/summary.json',summaries)
 contrast=[]
 for name,first,second in [('angular_spread','S1','S5'),('photon_count','S4','S5')]:
  for seed in (1,2,3):
   a=next(r for r in arows if r['dataset']==first and int(r['seed'])==seed);b=next(r for r in arows if r['dataset']==second and int(r['seed'])==seed)
   contrast.append(dict(comparison=name,seed=seed,dataset_A=first,dataset_B=second,
    A_rmse_circ_rad=float(a['rmse_circ_rad']),B_rmse_circ_rad=float(b['rmse_circ_rad']),B_minus_A_rmse_rad=float(b['rmse_circ_rad'])-float(a['rmse_circ_rad']),
    A_ma5_status=a['frc_ma5_status'],B_ma5_status=b['frc_ma5_status'],A_ma5_nm=a['frc_ma5_nm'],B_ma5_nm=b['frc_ma5_nm'],
    note='Index-matched descriptive subset; labels alone do not establish identical Poisson draws across arms.'))
 e.csvwrite(e.OUT/'tables/matched_seed_contrasts.csv',contrast)
 e.writejson(e.OUT/'reports/FULLONLY_AND_GT_QA.json',dict(fullonly_B_evaluated=len(rows),gt_cache_checks=len(checks),gt_cache_passed=sum(r['passed']for r in checks),errors=errors,
  manifest_rows=len(manifest),maximum_gt_cache_difference_rad=max(r['max_phase_difference_rad']for r in checks)))
 if errors or not all(r['passed']for r in checks):raise SystemExit(1)

if __name__=='__main__':main()
