#!/usr/bin/env python3
"""One bounded ROI selection using coordinates and illumination only.

No phase/object/GT-thickness arrays, error, correlation or FRC are read/computed.
"""
from pathlib import Path
import os,sys,json,csv,hashlib,datetime
sys.dont_write_bytecode=True
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np,h5py
OUT=Path(__file__).resolve().parents[1];FINAL=OUT.parent
ROOT=FINAL.parent.parent
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def readcsv(path):
 with open(path,newline='')as f:return list(csv.DictReader(f))
def weights(src,dst):
 dx=float(np.median(np.diff(src)));a=.9*dx/.116;radius=18/a
 if not(np.all((dst-src[0])/dx>radius)and np.all((src[-1]-dst)/dx>radius)):raise ValueError('Incomplete filter source support')
 d=(dst[:,None]-src[None,:])/dx;inside=abs(d)<=radius;w=np.zeros_like(d)
 w[inside]=np.i0(8.6*np.sqrt(1-(d[inside]/radius)**2))/np.i0(8.6)
 w*=a*np.sinc(a*d);w/=w.sum(axis=1,keepdims=True);return w
def native_slice(axis,first,n):
 i=int(np.argmin(abs(axis-first)))
 if not np.isclose(axis[i],first,rtol=0,atol=1e-12)or i+n>len(axis):raise ValueError('Native source support/grid mismatch')
 return slice(i,i+n)
def main():
 started=now();source_stats={};data=[]
 inv=json.loads((ROOT/'local_frc_study/20260923-064349/metadata/run_inventory.json').read_text())['runs']
 runs=[r for r in inv if r['scope']=='primary_c03'and r['run_id']in[f'b30_star_d120_mid/seed{k}'for k in(1,2,3)]]
 geo=readcsv(FINAL/'revision/tables/region_geometry.csv')
 centers={f'M{k}':tuple(float(next(r for r in geo if r['region_id']==f'R{k}'and r['seed']=='1'and r['variant']=='A_triplet')[c])for c in('center_x_um','center_z_um'))for k in range(8)}
 for run in runs:
  axes=[]
  for role in('full','even','odd'):
   path=Path(run[role]['path']);st=path.stat();source_stats[str(path)]=(st.st_size,st.st_mtime_ns)
   with h5py.File(path,'r')as h:
    x=h['object_x_m'][:]*1e6;z=h['object_z_m'][:]*1e6
    axes.append((x,z))
    if role=='full':im=h['illumination_map'][:].astype(float);im/=im.max();fx=x;fz=z
  assert all(np.array_equal(x,fx)and np.array_equal(z,fz)for x,z in axes)
  path=Path(run['truth_path']);st=path.stat();source_stats[str(path)]=(st.st_size,st.st_mtime_ns)
  with h5py.File(path,'r')as h:tx=h['x_m'][:]*1e6;tz=h['z_m'][:]*1e6
  ix=np.flatnonzero(abs(fx)<=23);iz=np.flatnonzero(abs(fz)<=23);x=fx[ix];z=fz[iz]
  vx=(x>=tx[0]-np.median(np.diff(tx))*1e-6)&(x<=tx[-1]+np.median(np.diff(tx))*1e-6)
  vz=(z>=tz[0]-np.median(np.diff(tz))*1e-6)&(z<=tz[-1]+np.median(np.diff(tz))*1e-6)
  data.append(dict(seed=int(run['run_id'].split('seed')[-1]),x=x,z=z,im=im[np.ix_(iz,ix)],gt_valid=np.outer(vz,vx),dx=float(np.median(np.diff(x)))))
 rows=[];candidates=[]
 for width in range(104,140):
  native_n=2*int(np.rint(width*.116/(2*data[0]['dx'])));candidate_rows=[]
  for region,(cx,cz)in centers.items():
   for sampling in('native','matched116'):
    masks=[];seedrows=[]
    for d in data:
     sourceok=True;gtok=False;mask=None
     try:
      if sampling=='native':
       gx=cx+(np.arange(native_n)-(native_n-1)/2)*d['dx'];gz=cz+(np.arange(native_n)-(native_n-1)/2)*d['dx']
       sx=native_slice(d['x'],gx[0],native_n);sz=native_slice(d['z'],gz[0],native_n)
       il=d['im'][sz,sx];gtok=bool(d['gt_valid'][sz,sx].all())
      else:
       gx=cx+(np.arange(width)-(width-1)/2)*.116;gz=cz+(np.arange(width)-(width-1)/2)*.116
       margin=2.320+2*d['dx'];ix=np.flatnonzero((d['x']>=gx[0]-margin)&(d['x']<=gx[-1]+margin));iz=np.flatnonzero((d['z']>=gz[0]-margin)&(d['z']<=gz[-1]+margin))
       wx=weights(d['x'][ix],gx);wz=weights(d['z'][iz],gz);sl=np.ix_(iz,ix)
       needed=np.outer(np.any(abs(wz)>0,axis=0),np.any(abs(wx)>0,axis=0));gtok=bool(d['gt_valid'][sl][needed].all())
       il=wz@d['im'][sl]@wx.T
      mask=il>=.25;coverage=float(mask.mean());masks.append(mask)
     except ValueError:sourceok=False;coverage=0
     row=dict(width116_px=width,native_width_px=native_n,region_id=region,sampling=sampling,group='individual',seed=d['seed'],illumination25_coverage=coverage,source_supported=sourceok,gt_supported=gtok,passes=sourceok and gtok and coverage>=.9)
     seedrows.append(row);candidate_rows.append(row)
    common=float(np.logical_and.reduce(masks).mean())if len(masks)==3 else 0.
    allsource=all(r['source_supported']for r in seedrows);allgt=all(r['gt_supported']for r in seedrows)
    candidate_rows.append(dict(width116_px=width,native_width_px=native_n,region_id=region,sampling=sampling,group='all_A_intersection',seed='',illumination25_coverage=common,source_supported=allsource,gt_supported=allgt,passes=allsource and allgt and common>=.9))
  rows.extend(candidate_rows);candidates.append(dict(width116_px=width,native_width_px=native_n,all_pass=all(r['passes']for r in candidate_rows),minimum_coverage=min(r['illumination25_coverage']for r in candidate_rows)))
 passing=[r for r in candidates if r['all_pass']];selected=max(passing,key=lambda r:r['width116_px'])if passing else None
 csvpath=OUT/'tables/support_width_search.csv'
 with open(csvpath,'w',newline='')as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 changes=[]
 for path,(size,mtime)in source_stats.items():
  st=Path(path).stat();assert(st.st_size,st.st_mtime_ns)==(size,mtime);changes.append(dict(path=path,size=size,mtime_ns=mtime,unchanged=True))
 result=dict(amendment='One additional support-constrained width, after initial 103/140/172 outcomes; all original conditions retained.',selection_started_utc=started,selection_completed_utc=now(),selected=selected,candidates=candidates,criteria='Maximize integer matched width104..139; every M0-M7, Aseed1/2/3 and ensemble intersection, both sampling representations require illumination>=.25 coverage>=.90 and complete reconstruction/filter and savedGT coordinate support. Native nearest-even width preserves old center.',phase_objects_GT_values_loaded=False,FRC_or_GT_errors_calculated=False,phase_FRC_or_GT_error_used_in_selection=False,search_csv='tables/support_width_search.csv',search_csv_sha256=hashlib.sha256(csvpath.read_bytes()).hexdigest(),selection_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_immutability=changes)
 (OUT/'reports/SUPPORT_WIDTH_SELECTION.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(dict(selected=selected,rows=len(rows),completed=result['selection_completed_utc']),indent=2))
if __name__=='__main__':main()
