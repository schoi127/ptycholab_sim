# Copied from evaluation_analysis/_workspace/analysis_final_reference_20260929/revision_5/scripts/evaluate_revision5.py
import numpy as np
from . import _v_evaluate_final as e

SOURCE={}

CHECKS=[]

ROWS=[]

IND=[]

MEAN=[]

DETAIL=[]

GROUPS=[]

PROVENANCE=[]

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
