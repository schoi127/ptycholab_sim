#!/usr/bin/env python3
"""Average unwrapped existing phase images, then evaluate the mean images.

No reconstruction/forward/noise function is imported or executed. Writes are
restricted to controls_and_averages. The inputs from scripts/ and region_metrics/ are read-only.
"""
from pathlib import Path
import os,sys,json,csv,argparse,hashlib,datetime
sys.dont_write_bytecode=True
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
from skimage.restoration import unwrap_phase

OUT=Path(__file__).resolve().parents[1];FINAL=OUT.parent;PREV=FINAL/'region_metrics'
sys.path.insert(0,str(FINAL/'scripts'))
import evaluate_final as e

DATASETS={'S2':[1,2,3],'S3':[1,2,3,4,5],'N1':[1,2],'N2':[1,2]}
PROTOCOL={
 'version':'unwrapped-phase-ensemble/1.0',
 'source_policy':'Read-only existing reconstructed phase arrays and stored GT; no forward, reconstruction, probe update, or photon-noise realization.',
 'averaging':'For each image independently, choose a circular self-origin, deterministically unwrap its wrapped phase in2D,rng0,subtract its own valid-mask arithmetic mean,then form the pixelwise arithmetic mean of unwrapped real phases. Neither GT nor inter-image fitting enters averaging.',
 'GT':'Only after averaging, fit one circular-mean GT phase constant for evaluation/display; circular RMSE/MAE/P95/P99 are calculated from the mean image, not from a mean of individual errors.',
 'half_groups':'Average corresponding half1 images separately from corresponding half2 images using exactly the same included count seeds; calculate FRC between those two image means. Do not average FRC curves to define the ensemble result.',
 'FRC':'Signed real phase,ownROImean,Hann,65rings to0.99Nyquist,minimum32ringpixels,ignorefirst2,originalnominalhalfbit,strictfullwindowMA3,first3above thenfirstconnected3below,linearinterpolation of margin.',
 'band':'Pointwise minimum/maximum of individual included-seed MA3 curves on common valid bins. Descriptive range,not confidence interval. Mean-image FRC is unrestricted and may lie outside the band.',
 'sampling':'S2/S3/N1/N2 preserved146x146@116nm;B30 preservedfixed103x103@116nm regions. No spatial registration,phase ramp,gain fit,newROI or extra filter.',
 'regions':'Original R0–R7 source keys displayed as author-confirmed M0–M7;regional quantities use the same3Aseeds;B full-only mean is separate. Overlapping regions are not independent noise repeats.',
 'N1_N2':'GT fidelity only:individual andmean full phase,with A andadditionalB evaluated separately. No N1/N2 FRC is computed in this revision.',
 'dose':'An n-image ensemble uses n existing full-dose realizations (and n corresponding half-dose realizations per FRC arm). It is distinct from single-realization performance.',
 'B_fullonly':'Existing B full reconstructions form separate GT-only averages;no artificial Bhalf pair is constructed.',
 'selection':'S3 selectedA group is executed only when selected seed indices are supplied. Provenance distinguishes an inferred subset pending optional correction from explicit confirmation. All5Aandall5Bplusindividual outcomes remain available regardless of post-hoc selection.'}

def read(path):
 with np.load(path)as n:return {k:n[k]for k in n.files}
def write(name,rows):e.csvwrite(OUT/'tables'/name,rows)
def save(name,data):e.writejson(OUT/name,data)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def unwrap_self(p,mask):
 unit=np.exp(1j*np.asarray(p,float));mask=np.asarray(mask,bool)
 origin=float(np.angle(np.mean(unit[mask])))
 wrapped=np.angle(unit*np.exp(-1j*origin))
 up=np.asarray(unwrap_phase(wrapped,wrap_around=False,rng=0),float)
 phase_equivalence=float(np.max(abs(np.exp(1j*up)-np.exp(1j*wrapped))))
 mean=float(np.mean(up[mask]));centered=up-mean
 jumps=int((abs(np.diff(wrapped,axis=0))>np.pi).sum()+(abs(np.diff(wrapped,axis=1))>np.pi).sum())
 return centered,dict(self_circular_origin_rad=origin,unwrapped_mask_mean_rad=mean,branch_jumps_before_unwrap=jumps,
  exp_i_unwrap_equivalence_max=phase_equivalence,mask_pixels=int(mask.sum()))

def frc_from_halves(a,b,pixel_nm):
 f=e.calculate_frc(a,b,pixel_nm);cuts={};arrays={}
 for key,width in [('raw',1),('ma3',3)]:
  y,v=e.smooth(f['signed'],f['valid'],width);c=e.cutoff_from_curve(f['freq_cycles_per_um'],y,f['halfbit_nominal'],v)
  cuts[key]={**c,'public_status':e.public_status(c['status'])};arrays['frc_'+key]=y;arrays['frc_'+key+'_valid']=v
 arrays.update(frc_frequency=f['freq_cycles_per_um'],threshold=f['halfbit_nominal'],frc_valid=arrays['frc_ma3_valid'])
 return f,cuts,arrays

def phase_metrics(p,gt,mask):
 g,error=e.gt_metrics(np.exp(1j*p),np.exp(1j*gt),mask)
 display=e.aligned_display(p,gt,mask)
 g['phase_pearson_r']=float(np.corrcoef(display[mask],gt[mask])[0,1]);g['gt_phase_std_rad']=float(gt[mask].std());g['recon_phase_std_rad']=float(p[mask].std())
 return g,error,display

def summarize(values):return e.stats(values)
def crossing_columns(cuts):
 row={}
 for key,c in cuts.items():
  row.update({f'frc_{key}_nm':c['full_period_nm'],f'frc_{key}_status':c['public_status'],f'frc_{key}_bound_nm':c['bound_full_period_nm'],f'frc_{key}_reentry':c['sustained_reentry_after_cutoff']})
 return row

class Evaluation:
 def __init__(self):
  self.individual=[];self.means=[];self.curves=[];self.indiv_curves=[];self.qa=[];self.provenance=[];self.crossings=[];self.cache={}

 def get(self,dataset,seed,arm,region_id='',overview=False):
  key=(dataset,seed,arm,region_id,overview)
  if key in self.cache:return self.cache[key]
  suffix='_fullonly_B'if arm=='B'else''
  if overview:path=PREV/f'arrays/B30_star_seed{seed}_fullfield{suffix}.npz'
  elif region_id:path=PREV/f'arrays/B30_star_seed{seed}_{region_id}{suffix}.npz'
  else:path=PREV/f'arrays/{dataset}_seed{seed}{suffix}.npz'
  source=read(path);mask=source['mask'].astype(bool)
  dofrc=dataset in ('S2','S3','B30_star')and arm=='A'and not overview
  roles=['full_phase']+(['half1_phase','half2_phase']if dofrc else[])
  fields={}
  for role in roles:
   phase,meta=unwrap_self(source[role],mask)
   shifted,_=unwrap_self(source[role]+.731,mask)
   delta=float(np.max(abs(phase-shifted)))
   old=source[role]-np.mean(source[role][mask]);old_delta=float(np.max(abs(phase-old)))
   self.qa.append(dict(dataset=dataset,seed=seed,arm=arm,region_id=region_id,overview=overview,role=role,**meta,
    arbitrary_global_constant_invariance_max=delta,prior_unwrapped_field_difference_max=old_delta,
    passed=meta['exp_i_unwrap_equivalence_max']<1e-12 and delta<1e-9))
   fields[role]=phase
  result=dict(source=source,fields=fields,mask=mask,path=path,dofrc=dofrc)
  self.cache[key]=result;self.provenance.append(dict(dataset=dataset,seed=seed,arm=arm,region_id=region_id,overview=overview,path=str(path),sha256=sha(path)))
  return result

 def group(self,dataset,group,seeds,arm='A',region_id='',overview=False):
  inputs=[self.get(dataset,seed,arm,region_id,overview)for seed in seeds]
  first=inputs[0]['source'];gt=first['gt_phase'];pixel=float(first['pixel_nm']);mask=np.logical_and.reduce([x['mask']for x in inputs])
  assert mask.any()
  for v in inputs[1:]:
   assert np.array_equal(first['x_um'],v['source']['x_um'])and np.array_equal(first['z_um'],v['source']['z_um']),'No inter-image spatial registration is permitted'
   assert np.allclose(gt,v['source']['gt_phase'],atol=1e-10,rtol=0),'Different GT fields cannot form one same-object ensemble'
  roles=list(inputs[0]['fields']);mean={role:np.mean(np.stack([v['fields'][role]for v in inputs]),axis=0)for role in roles}
  base=dict(dataset=dataset,group=group,region_id=region_id,display_region=region_id.replace('R','M')if region_id else'',arm=arm,
   included_seeds=','.join(map(str,seeds)),n_included=len(seeds),pixel_nm=pixel,roi_side_um=len(first['x_um'])*pixel*.001,
   average_kind='arithmetic_mean_of_independently_unwrapped_self-centered_phases',gt_mask_fraction=float(mask.mean()))
  g,error,display=phase_metrics(mean['full_phase'],gt,mask)
  arrays=dict(gt_phase=gt,full_phase=display,full_phase_unaligned=mean['full_phase'],error=error,mask=mask,
   illumination=np.mean(np.stack([v['source']['illumination']for v in inputs]),axis=0),
   x_um=first['x_um'],z_um=first['z_um'],pixel_nm=np.array(pixel),included_seeds=np.array(seeds,dtype=int))
  row=dict(**base,**g)
  indiv=[];indiv_frc=[]
  for seed,v in zip(seeds,inputs):
   gi,_,_=phase_metrics(v['fields']['full_phase'],gt,mask)
   ii=dict(**base,seed=seed,**gi)
   if v['dofrc']:
    f,c,fa=frc_from_halves(v['fields']['half1_phase'],v['fields']['half2_phase'],pixel)
    ii.update(crossing_columns(c));indiv_frc.append((f,c,fa));
    # Re-unwrapping should preserve the prior individual evaluator, up to a
    # harmless constant. Keep the comparison explicit rather than assuming it.
    prev=v['source'];frc_delta=float(np.nanmax(abs(fa['frc_raw']-prev['frc_raw'])))
    self.qa.append(dict(dataset=dataset,group=group,region_id=region_id,seed=seed,check='individual_FRC_reunwrap_regression',maximum_FRC_difference=frc_delta,passed=frc_delta<1e-9))
    for j in range(65):self.indiv_curves.append(dict(**base,seed=seed,bin_index=j,frequency_cycles_per_um=float(fa['frc_frequency'][j]),
      frc_raw=float(fa['frc_raw'][j])if np.isfinite(fa['frc_raw'][j])else None,frc_ma3=float(fa['frc_ma3'][j])if np.isfinite(fa['frc_ma3'][j])else None,
      threshold=float(fa['threshold'][j]),raw_valid=bool(fa['frc_raw_valid'][j]),ma3_valid=bool(fa['frc_ma3_valid'][j])))
   elif arm=='B':ii['frc_evaluation']='not_evaluable_from_existing_results: no B half pair'
   else:ii['frc_evaluation']='excluded_from_revision_scope: N1/N2 GT only'
   indiv.append(ii)
  if inputs[0]['dofrc']:
   f,c,fa=frc_from_halves(mean['half1_phase'],mean['half2_phase'],pixel);row.update(crossing_columns(c))
   all_y=np.stack([v[2]['frc_ma3']for v in indiv_frc]);all_valid=np.logical_and.reduce([v[2]['frc_ma3_valid']for v in indiv_frc])
   lo=np.full(65,np.nan);hi=np.full(65,np.nan);lo[all_valid]=all_y[:,all_valid].min(axis=0);hi[all_valid]=all_y[:,all_valid].max(axis=0)
   bandvalid=all_valid&np.isfinite(lo)&np.isfinite(hi)
   outside=bandvalid&fa['frc_ma3_valid']&((fa['frc_ma3']<lo-1e-12)|(fa['frc_ma3']>hi+1e-12))
   # The following diagnostic explicitly separates FRC(mean images) from
   # mean(FRC images). It is never used as the reported ensemble curve.
   avgcurve=np.full(65,np.nan);avgcurve[all_valid]=all_y[:,all_valid].mean(axis=0)
   row['mean_FRC_outside_individual_band_bins']=int(outside.sum());row['individual_band_valid_bins']=int(bandvalid.sum())
   row['max_difference_from_arithmetic_mean_individual_FRC']=float(np.nanmax(abs(fa['frc_ma3']-avgcurve)))
   arrays.update(half1_phase=mean['half1_phase'],half2_phase=mean['half2_phase'],band_min=lo,band_max=hi,band_valid=bandvalid,**fa)
   for j in range(65):self.curves.append(dict(**base,bin_index=j,frequency_cycles_per_um=float(fa['frc_frequency'][j]),
    frc_raw=float(fa['frc_raw'][j])if np.isfinite(fa['frc_raw'][j])else None,frc_ma3=float(fa['frc_ma3'][j])if np.isfinite(fa['frc_ma3'][j])else None,
    threshold=float(fa['threshold'][j]),band_min=float(lo[j])if np.isfinite(lo[j])else None,band_max=float(hi[j])if np.isfinite(hi[j])else None,
    raw_valid=bool(fa['frc_raw_valid'][j]),ma3_valid=bool(fa['frc_ma3_valid'][j]),band_valid=bool(bandvalid[j]),mean_curve_outside_band=bool(outside[j])))
   for key,detail in c.items():self.crossings.append(dict(**base,estimator=key,**detail))
  elif arm=='B':row['frc_evaluation']='not_evaluable_from_existing_results: no B half pair'
  else:row['frc_evaluation']='excluded_from_revision_scope: N1/N2 GT only'
  name=f'{dataset}_{region_id+"_"if region_id else""}{group}_mean.npz'
  if overview:name=f'B30_star_fullfield_{group}_mean.npz'
  np.savez_compressed(OUT/'arrays'/name,**arrays)
  if not overview:
   self.individual.extend(indiv);self.means.append(row)
  indsummary={name:summarize([v[key]for v in indiv])for name,key in [('rmse','rmse_circ_rad'),('mae','mae_circ_rad'),('phase_pearson_r','phase_pearson_r')]}
  if inputs[0]['dofrc']:
   for key in ('raw','ma3'):
    stat=summarize([v['frc_'+key+'_nm']for v in indiv]);stat['statuses']={s:sum(v['frc_'+key+'_status']==s for v in indiv)for s in dict.fromkeys(v['frc_'+key+'_status']for v in indiv)}
    stat['complete_numerical_sample']=stat['n']==len(seeds);stat['endpoint_bounds_nm']=summarize([v['frc_'+key+'_bound_nm']for v in indiv]);indsummary[key]=stat
  return dict(n_included=len(seeds),seeds=seeds,arm=arm,mean_metrics=row,individual_summary=indsummary,array_path='arrays/'+name,
   band_definition='Pointwise included-seed MA3 minimum/maximum; descriptive range,notconfidenceinterval; mean-imageFRC may lie outside.'if inputs[0]['dofrc']else None)

 def output(self):
  write('mean_metrics.csv',self.means);write('individual_metrics.csv',self.individual)
  write('mean_frc_curves.csv',self.curves);write('individual_frc_curves.csv',self.indiv_curves);write('unwrap_and_regression_QA.csv',self.qa)
  save('reports/crossing_details.json',self.crossings);save('reports/source_provenance.json',self.provenance)
  report=dict(qa_rows=len(self.qa),passed=sum(v['passed']for v in self.qa),failed=[v for v in self.qa if not v['passed']],mean_metric_rows=len(self.means),individual_metric_rows=len(self.individual),
   operations='Existing-phase unwrapping,global constants,arithmetic averages and post-analysis only; no reconstruction/forward/noise generation.')
  save('reports/NUMERICAL_QA.json',report)
  return report

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--s3-selected',default='',help='Existing seed numbers included in the selected analysis,comma separated. No default subset is applied.')
 ap.add_argument('--selection-status',default='author_confirmed',choices=['inferred_pending_optional_correction','explicitly_confirmed_posthoc_selection','author_confirmed']);args=ap.parse_args()
 selected=[int(v)for v in args.s3_selected.split(',')if v]
 if selected and(not set(selected)<=set(DATASETS['S3'])or len(selected)!=len(set(selected))):raise ValueError('Invalid confirmed S3 seed set')
 for folder in ('tables','arrays','reports'):(OUT/folder).mkdir(parents=True,exist_ok=True)
 PROTOCOL['s3_selected_seeds']=selected or None;PROTOCOL['s3_selection_status']=args.selection_status if selected else'pending_confirmation; only all5groups executed'
 if selected:
  PROTOCOL['s3_selection_timing']='posthoc_after_inspection'
  PROTOCOL['s3_selection_provenance']=('The authors explicitly confirmed inclusion of S3 seeds 2,4,5 and exclusion of seeds 1,3 after inspection. This is a post-hoc selection, not a preregistered exclusion. All five A realizations remain in the individual tables and all-five sensitivity.' if args.selection_status in ('author_confirmed','explicitly_confirmed_posthoc_selection') else 'Seeds 2,4,5 retained and 1,3 excluded as inferred after inspection, pending optional correction. This is post-hoc selection, not explicit confirmation. All five A realizations remain in sensitivity.')
 PROTOCOL['created_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save('reports/averaging_protocol.json',PROTOCOL)
 ev=Evaluation();summary={}
 for ds,seeds in DATASETS.items():
  groups={'all_A':ev.group(ds,'all_A',seeds,'A'),'all_B':ev.group(ds,'all_B',seeds,'B')}
  if ds=='S3'and selected:groups['selected_A']=ev.group(ds,'selected_A',selected,'A')
  summary[ds]=dict(groups=groups,primary_group='selected_A'if ds=='S3'and selected else'all_A',frc_in_scope=ds in ('S2','S3'))
  if ds=='S3'and selected:summary[ds]['selection']=dict(status=PROTOCOL['s3_selection_status'],timing='posthoc_after_inspection',included_seeds=selected,excluded_seeds=[v for v in seeds if v not in selected],all_five_retained=True,provenance=PROTOCOL['s3_selection_provenance'])
  print(ds,{g:(v['mean_metrics'].get('frc_ma3_nm'),v['mean_metrics']['rmse_circ_rad'])for g,v in groups.items()},flush=True)
 save('tables/summary.json',summary)
 regions={}
 for k in range(8):
  region=f'R{k}';groups={armgroup:ev.group('B30_star',armgroup,[1,2,3],arm,region)for armgroup,arm in [('all_A','A'),('all_B','B')]}
  regions[region]=dict(display_region=f'M{k}',groups=groups)
  print('B30',region,groups['all_A']['mean_metrics'].get('frc_ma3_nm'),groups['all_A']['mean_metrics']['frc_ma3_status'],flush=True)
 for group,arm in [('all_A','A'),('all_B','B')]:ev.group('B30_star',group,[1,2,3],arm,overview=True)
 save('tables/regional_summary.json',dict(regions=regions,label_mapping={f'R{k}':f'M{k}'for k in range(8)},
  spatial_note='Regions overlap and share the same3noise realizations; no spatial replication or independent error bars are inferred.'))
 qa=ev.output();print(json.dumps(qa,indent=2),flush=True)
 if qa['failed']:raise SystemExit(1)

if __name__=='__main__':main()
