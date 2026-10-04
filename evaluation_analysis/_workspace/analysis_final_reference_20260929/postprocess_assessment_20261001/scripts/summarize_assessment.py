"""Join completed before/after tables; no image calculation or parameter change."""
from pathlib import Path
import csv,json,collections,datetime
ROOT=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((ROOT/'tables/image_metrics.csv').open()))
lookup={(r['case_id'],r['stage'],r['GT_target']):r for r in rows}
def number(r,k):
 try:return float(r[k]) if r.get(k)not in('',None)else None
 except ValueError:return None
effects=[]
for before in rows:
 if before['stage']!='baseline' or before['GT_target']!='unfiltered':continue
 after=lookup[(before['case_id'],'box1160','unfiltered')];secondary=lookup[(before['case_id'],'box1160','box1160')]
 out={k:before[k]for k in('case_id','dataset','condition_id','arm','seed','group','region_id','sampling','scope','n_included','array_path')}
 for k in('rmse_circ_rad','mae_circ_rad','phase_pearson_r','contrast_transfer_diagnostic','gradient_correlation','gradient_transfer_diagnostic'):
  b=number(before,k);a=number(after,k);out[k+'_before']=b;out[k+'_after']=a;out[k+'_delta']=a-b if a is not None and b is not None else None
 for k in('rmse_circ_rad','mae_circ_rad'):
  b=number(before,k);a=number(after,k);out[k+'_reduction_percent']=100*(1-a/b)if a is not None and b else None;out[k+'_against_filtered_GT']=number(secondary,k)
 for tag,r in [('before',before),('after',after)]:
  for k in('raw_FRC_nm','raw_FRC_status','raw_FRC_bound_nm','raw_FRC_reentry'):out[k+'_'+tag]=r.get(k)
 effects.append(out)
with (ROOT/'tables/paired_effects.csv').open('w')as f:
 writer=csv.DictWriter(f,fieldnames=list(effects[0]));writer.writeheader();writer.writerows(effects)
summary={}
for ds in sorted({r['dataset']for r in effects}):
 individual=[r for r in effects if r['dataset']==ds and r['group']=='individual'and r['region_id']=='global'and r['sampling']=='matched116_C146']
 pairs=[r for r in individual if r['rmse_circ_rad_before'] is not None and r['rmse_circ_rad_after']is not None]
 summary[ds]=dict(n_individual=len(individual),n_RMSE_decreased=sum(r['rmse_circ_rad_delta']<0 for r in pairs),n_MAE_decreased=sum(r['mae_circ_rad_delta']<0 for r in pairs),n_contrast_transfer_decreased=sum(r['contrast_transfer_diagnostic_delta']<0 for r in pairs if r['contrast_transfer_diagnostic_delta']is not None),
                 rawFRC_before_status_counts=dict(collections.Counter(r['raw_FRC_status_before']for r in individual)),rawFRC_after_status_counts=dict(collections.Counter(r['raw_FRC_status_after']for r in individual)),
                 mean_images=[r for r in effects if r['dataset']==ds and r['group']!='individual'and r['region_id']=='global'])
(ROOT/'tables/dataset_effect_summary.json').write_text(json.dumps(dict(source='paired_effects.csv',GT_target='unfiltered original GT at each declared sampling',FRC='raw only; separate seedcurve mean',datasets=summary,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2)+'\n')
print('Joined',len(effects),'paired image comparisons across',len(summary),'dataset/control labels')
