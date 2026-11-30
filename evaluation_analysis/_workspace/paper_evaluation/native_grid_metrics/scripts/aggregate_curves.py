#!/usr/bin/env python3
"""Aggregation of the existing FRC curves of c210_extended_scan; no reconstruction or new noise.

Native full-image GT evaluation is delegated to evaluate_native_gt.py. This
script does not calculate FRC between averaged reconstruction images.
"""
from pathlib import Path
import os,sys,json,csv,hashlib,datetime,shutil
sys.dont_write_bytecode=True
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
OUT=Path(__file__).resolve().parents[1];F=OUT.parent;R3=F/'c210_extended_scan';R4=F/'roi_sampling'
sys.path.insert(0,str(F/'scripts'));import evaluate_final as e
SOURCE={};CHECKS=[];ROWS=[];IND=[];MEAN=[];DETAIL=[];GROUPS=[];PROVENANCE=[]
PROTOCOL=dict(baseline='c210_extended_scan',primary='Per-seed half1 versus half2 signed Hann FRC; one MA3 per seed; pointwise mean and sampleSD(ddof=1) over the fixed included seed set.',no_mean_half_image_FRC_computed=True,nrings=65,nedges=66,ma_width=3,threshold='Unchanged nominal half-bit for the ring Fourier sample count; never multiplied by number of seeds or MAwidth.',validity='Full centered MA3 window only; every contributing original bin valid; use intersection across included seeds without missing-seed substitution.',crossing='First3 contiguous valid above; first connected downcrossing with3 contiguous valid below; linear margin interpolation; retain reentries, unresolved and endpoint states.',sample_SD='Conditional count-seed curve variability; not SEM, confidence interval, resolution uncertainty or independent-source reproducibility.',S3_selection=dict(selected=[2,4,5],excluded=[1,3],selection='Previously author-confirmed post-hoc selection after inspecting outlying FRC; all5 sensitivity retained; subsetSD not total variability.'),GT='Existing mean full-phase GT metric definitions are unchanged. N1/N2 additionally use native297 and one global phase constant only.',smoothing_provenance='Each reused MA3 is checked against exactly one strict MA3 of its archived raw curve; final aggregation uses that singly smoothed curve.',native_matched='Common physical FRC edges and preserved centers, near-identical physical sides. Native full-band diagnostics remain separately labeled.',B30_enlargement='Previously support-only selected131 at116nm/native266; no new ROI search.',annuli='Original fixed annuli retained;167.026nm mean-half-image-selected annulus retained only as legacy fixed diagnostic, not current primary cutoff.')
def track(p):
 p=Path(p);SOURCE[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def rd(p):return e.readcsv(track(p))
def rj(p):return json.loads(track(p).read_text())
def arr(p):
 with np.load(track(p))as z:return{k:z[k]for k in z.files}
def finite(x):return float(x)if np.isfinite(x)else None
def check(name,a,b,tol=1e-10,**ids):
 aa=np.asarray(a);bb=np.asarray(b);delta=float(np.nanmax(abs(aa-bb)))if aa.size else 0.
 ok=aa.shape==bb.shape and np.array_equal(np.isnan(aa),np.isnan(bb))and delta<tol
 CHECKS.append(dict(check=name,max_abs_difference=delta,passed=ok,**ids));assert ok,(name,ids,delta)
def statusrow(ids,cut):
 row=dict(**ids)
 for key,c in cut.items():
  row.update({f'frc_{key}_nm':c['full_period_nm'],f'frc_{key}_frequency_cycles_per_um':c['cutoff_frequency_cycles_per_um'],f'frc_{key}_status':e.public_status(c['status']),f'frc_{key}_bound_nm':c['bound_full_period_nm'],f'frc_{key}_reentry':c['sustained_reentry_after_cutoff'],f'frc_{key}_nonmonotonic':c['nonmonotonic_after_cutoff'],f'frc_{key}_candidate_count':len(c['downcrossing_candidates']),f'frc_{key}_supported_start_bin':c['supported_start_bin'],f'frc_{key}_last_valid_bin':c['last_valid_bin'],f'frc_{key}_valid_bin_count':c['valid_bin_count']})
 return row
def pack(raw,ma,frequency,threshold,rawvalid,source,**meta):
 raw=np.asarray(raw,float);ma=np.asarray(ma,float);rv=np.asarray(rawvalid,bool)
 calc,mv=e.smooth(raw,rv,3);check('Single MA3 reproduces archived curve',ma,calc,1e-12,source=source)
 return dict(raw=raw,ma3=ma,f=np.asarray(frequency,float),t=np.asarray(threshold,float),raw_valid=rv,ma3_valid=mv,source=source,**meta)
def aggregate(ids,seeds,values):
 n=len(seeds);base=values[0];records=[];samevalid={}
 for v in values[1:]:
  check('Same frequency grid across selected seeds',v['f'],base['f'],1e-12,**ids)
  check('Same threshold across selected seeds',v['t'],base['t'],1e-12,**ids)
 for seed,v in zip(seeds,values):
  ident=dict(**ids,row_kind='individual',seed=seed,n_seeds=n,seeds=','.join(map(str,seeds)))
  cuts={k:e.cutoff_from_curve(v['f'],v[k],v['t'],v[k+'_valid'])for k in('raw','ma3')}
  row=statusrow(ident,cuts);ROWS.append(row);records.append(row)
  DETAIL.append(dict(**ident,cutoffs=cuts));PROVENANCE.append(dict(**ident,curve_source=v['source']))
  for j in range(65):IND.append(dict(**ident,bin_index=j,frequency_cycles_per_um=float(v['f'][j]),frc_raw=finite(v['raw'][j]),frc_ma3=finite(v['ma3'][j]),halfbit=finite(v['t'][j]),raw_valid=bool(v['raw_valid'][j]),ma3_valid=bool(v['ma3_valid'][j])))
 cuts={};mus={};sds={}
 for key in('raw','ma3'):
  valid=np.logical_and.reduce([v[key+'_valid']for v in values]);yy=np.array([v[key]for v in values]);mu=np.full(65,np.nan);sd=np.full(65,np.nan)
  mu[valid]=yy[:,valid].mean(axis=0)
  if n>=2:sd[valid]=yy[:,valid].std(axis=0,ddof=1)
  cuts[key]=e.cutoff_from_curve(base['f'],mu,base['t'],valid);mus[key]=mu;sds[key]=sd;samevalid[key]=valid
 ident=dict(**ids,row_kind='seed_curve_mean',seed='',n_seeds=n,seeds=','.join(map(str,seeds)))
 row=statusrow(ident,cuts);ROWS.append(row);DETAIL.append(dict(**ident,cutoffs=cuts))
 for j in range(65):MEAN.append(dict(**ident,bin_index=j,frequency_cycles_per_um=float(base['f'][j]),mean_raw=finite(mus['raw'][j]),mean_ma3=finite(mus['ma3'][j]),sample_sd=finite(sds['ma3'][j]),band_lower=finite(mus['ma3'][j]-sds['ma3'][j]),band_upper=finite(mus['ma3'][j]+sds['ma3'][j]),halfbit=finite(base['t'][j]),valid=bool(samevalid['ma3'][j]),valid_seed_count=sum(v['ma3_valid'][j]for v in values)))
 statuses={s:sum(r['frc_ma3_status']==s for r in records)for s in sorted({r['frc_ma3_status']for r in records})}
 numeric=[r['frc_ma3_nm']for r in records if r['frc_ma3_nm']is not None]
 summary=dict(**ids,seeds=seeds,n_seeds=n,mean_curve=row,individual=records,individual_status_counts=statuses,individual_crossing_statistics=e.stats(numeric)if len(numeric)==n else None,individual_n_numeric=len(numeric),sd_defined=n>=2,crossing_details=cuts)
 GROUPS.append(summary);return summary
def main():
 for folder in('tables','reports','arrays_native'):(OUT/folder).mkdir(exist_ok=True)
 # Global S2/S3: revision3 retains these individual curves from revision2.
 rawrows=rd(R3/'tables/individual_frc_curves.csv');manifest=rd(R3/'tables/dataset_manifest.csv')
 for ds,groups in [('S2',{'all_A':[1,2,3]}),('S3',{'selected_A':[2,4,5],'all_A':[1,2,3,4,5]})]:
  for group,seeds in groups.items():
   values=[]
   for seed in seeds:
    rr=sorted([r for r in rawrows if r['dataset']==ds and r['group']=='all_A'and r['arm']=='A'and r['seed']==str(seed)],key=lambda r:int(r['bin_index']));assert len(rr)==65
    v=pack([float(r['frc_raw'])if r['frc_raw']else np.nan for r in rr],[float(r['frc_ma3'])if r['frc_ma3']else np.nan for r in rr],[float(r['frequency_cycles_per_um'])for r in rr],[float(r['threshold'])for r in rr],[r['raw_valid']=='True'for r in rr],str(R3/'tables/individual_frc_curves.csv'))
    values.append(v)
   aggregate(dict(dataset=ds,region_id='global',group=group,width116_px=146,sampling='matched116',evaluator_mode='common_band',pixel_nm=116.,roi_side_um=16.936,actual_n=146,center_x_um=0.,center_z_um=0.),seeds,values)
 # Baseline M103, support-qualified enlargement M131 and central C210 match.
 roicurves=rd(R4/'tables/roi_individual_curves.csv');geo=rd(R4/'tables/roi_geometry.csv');selected_geo=[]
 for region in ['C']+[f'M{k}'for k in range(8)]:
  for width in([103]if region=='C'else[103,131]):
   for sampling in('matched116','native'):
    ge=next(r for r in geo if r['region_id']==region and r['width116_px']==str(width)and r['sampling']==sampling);selected_geo.append(ge)
    a=arr(R4/f'arrays/{region}_w{width}_{sampling}_mean.npz')
    for mode in(['common_band']if sampling=='matched116'else['common_band','native_fullband']):
     values=[]
     for seed in(1,2,3):
      rr=sorted([r for r in roicurves if r['region_id']==region and r['width116_px']==str(width)and r['sampling']==sampling and r['seed']==str(seed)and r['evaluator_mode']==mode],key=lambda r:int(r['bin_index']));assert len(rr)==65
      raw=np.array([float(r['frc_raw'])if r['frc_raw']else np.nan for r in rr]);rv=(a[mode+'_ring_count']>=32)&np.isfinite(raw);rv[:2]=False
      values.append(pack(raw,[float(r['frc_ma3'])if r['frc_ma3']else np.nan for r in rr],[float(r['frequency_cycles_per_um'])for r in rr],[float(r['halfbit'])for r in rr],rv,str(R4/'tables/roi_individual_curves.csv')))
     ids=dict(dataset='B30_star',region_id=region,group='all_A',width116_px=width,sampling=sampling,evaluator_mode=mode,pixel_nm=float(ge['pixel_nm']),roi_side_um=float(ge['roi_side_um']),actual_n=int(ge['actual_n']),center_x_um=float(ge['center_x_um']),center_z_um=float(ge['center_z_um']))
     aggregate(ids,[1,2,3],values)
 # Independent controls retain one half-pair per level: SD is absent, not zero.
 controls=rd(R3/'tables/control_frc_curves.csv');controlsummary=rj(R3/'tables/control_summary.json')
 for cid,c in controlsummary['conditions'].items():
  raw=sorted([r for r in controls if r['control_id']==cid and r['estimator']=='raw'],key=lambda r:int(r['bin_index']));ma=sorted([r for r in controls if r['control_id']==cid and r['estimator']=='ma3'],key=lambda r:int(r['bin_index']));assert len(raw)==65
  v=pack([float(r['frc'])if r['frc']else np.nan for r in raw],[float(r['frc'])if r['frc']else np.nan for r in ma],[float(r['frequency_cycles_per_um'])for r in raw],[float(r['halfbit'])for r in raw],[r['valid']=='True'for r in raw],str(R3/'tables/control_frc_curves.csv'))
  aggregate(dict(dataset='offset_control',region_id=cid,group='all_A',width116_px=146,sampling='matched116',evaluator_mode='common_band',pixel_nm=116.,roi_side_um=16.936,actual_n=146,center_x_um=0.,center_z_um=0.),[c['A']['count_seed']],[v])
 diagnostic=e.ROOT/'_workspace/spectral_fidelity_check';verification=rj(diagnostic/'s2_original_verification.json')
 s2=next(g for g in GROUPS if g['dataset']=='S2');check('S2 mean-curve cutoff versus original verification',s2['mean_curve']['frc_ma3_nm'],verification['seed_curve_mean_crossing']['full_period_nm'],1e-9)
 for r,s in zip(s2['individual'],verification['summaries']):check('S2 seed cutoff versus original verification',r['frc_ma3_nm'],s['frc_ma3_nm'],1e-9,seed=r['seed'])
 spectral=rd(diagnostic/'s2_spectral_fidelity_curves.csv');e.csvwrite(OUT/'tables/s2_spectral_fidelity_curves.csv',spectral)
 targetrows=[dict(seed=s['seed'],**t)for s in verification['summaries']for t in s['targets']];e.csvwrite(OUT/'tables/s2_spectral_targets.csv',targetrows)
 # Preserve fixed annuli and mark the obsolete image-mean candidate explicitly.
 ann=rd(R3/'tables/c210_annular_metrics.csv')
 for row in ann:
  old=row['analysis_kind'];row['revision3_analysis_kind']=old
  row['revision5_interpretation']='Preserved fixed-grid annular GT diagnostic'if old=='fixed_grid'else'Legacy fixed diagnostic selected using revision3 mean-half-image FRC; not current seed-curve-mean cutoff'
  row['selected_by_revision5_primary_FRC']=False
 e.csvwrite(OUT/'tables/c210_annular_revision5.csv',ann)
 # Region ranges refer to target geometry, not achieved resolution.
 e.csvwrite(OUT/'tables/roi_geometry_revision5.csv',selected_geo)
 # Link each actual source seed and its role, preserving count-seed provenance.
 for row in manifest:
  row.update(revision5_primary_FRC='seedwise half-pair -> single MA3 -> pointwise mean/sampleSD'if row['dataset']in('S2','S3','B30_star')and row['revision_2_arm']=='A'else'not primary FRC',revision5_GT_sampling='native_C297'if row['dataset']in('N1','N2')else'preserved revision3, plus matched-nativeS2 auxiliary')
 e.csvwrite(OUT/'tables/source_manifest_revision5.csv',manifest)
 for name,rows in [('frc_metrics.csv',ROWS),('frc_curves_individual.csv',IND),('frc_curves_mean.csv',MEAN),('frc_provenance.csv',PROVENANCE)]:e.csvwrite(OUT/'tables'/name,rows)
 summary=dict(protocol=PROTOCOL,groups=GROUPS,global_groups={g['dataset']+'_'+g['group']:g for g in GROUPS if g['dataset']in('S2','S3')},spectral_verification_source=str(diagnostic/'s2_original_verification.json'),spectral_targets=targetrows,source_geometry='tables/roi_geometry_revision5.csv',legacy_annuli='tables/c210_annular_revision5.csv')
 e.writejson(OUT/'tables/frc_summary.json',summary)
 immutable=[]
 for p,h in SOURCE.items():ok=hashlib.sha256(Path(p).read_bytes()).hexdigest()==h;assert ok;immutable.append(dict(path=p,sha256=h,unchanged=ok))
 qa=dict(protocol=PROTOCOL,frc_checks=CHECKS,frc_checks_passed=sum(q['passed']for q in CHECKS),sources=immutable,crossing_details=DETAIL,notes=['No FRC of mean half images is computed.','S2 spectral verification reused after matching dataset,ROI,curve processing and cutoff.','Original131 support-only size selection retained; no additional width search.','C210 legacy annular cutoffs must not be described as current primary FRC-selected.'],completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 e.writejson(OUT/'reports/NUMERICAL_QA.json',qa)
 print('FRC complete',len(GROUPS),'groups',len(ROWS),'metric rows',len(CHECKS),'checks',flush=True)
 for g in GROUPS:
  if g['dataset']in('S2','S3')or g['region_id']=='C':print(g['dataset'],g['region_id'],g['group'],g['sampling'],g['evaluator_mode'],g['mean_curve']['frc_ma3_nm'],g['mean_curve']['frc_ma3_status'],flush=True)
if __name__=='__main__':main()
