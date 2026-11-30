#!/usr/bin/env python3
"""Native-grid GT metrics from existing full reconstructions only."""
from pathlib import Path
import os,sys,json,hashlib,datetime
sys.dont_write_bytecode=True
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np,h5py
OUT=Path(__file__).resolve().parents[1];F=OUT.parent;R3=F/'c210_extended_scan';os.environ.setdefault('PTYCHOLAB_SIM_ROOT',str(Path(__file__).resolve().parents[5]/'simulation_reconstruction'));os.environ.setdefault('PTYCHOLAB_SIM_DATA_ROOT',os.environ['PTYCHOLAB_SIM_ROOT'])
sys.path.insert(0,str(F/'scripts'));import evaluate_final as e
sys.path.insert(0,str(F/'controls_and_averages/scripts'));import evaluate_averages as avg
from study_io import phase_input
from gt_support import load_truth
N=297;STATS={};QA=[];ROWS=[];MAN=[]
PROTOCOL=dict(ROI='297 native pixels per side, centered on the original specimen-grid pixel nearest nominal scan center(0,0); no translation fit or pixel interpolation of reconstruction.',FOV_reason='Nearest integer native size matching preceding146x146at116nm field; same pre-existing nativeC297 convention as revision3 S2 reference.',GT='Saved physical GT sampled bilinearly onto original reconstruction coordinates; no GT re-generation, no fit except one global circular-mean phase constant after image averaging.',mask='finite savedGT and relative illumination>=.25; mean-image evaluation on seed-mask intersection.',averaging='Deterministic unwrap of each existing full phase; subtract its own valid-mask arithmetic phase mean; equal arithmetic average; GT-independent averaging then one global GT constant.',metrics='Circular RMSE,MAE,P95,P99 and signed phase Pearson correlation. Mean-image errors are recomputed from that image, not mean individual errors.',native_S2_reference='same native-grid size/mask/constant/aggregation rules; geometric scene differences remain. Empirical error comparison only, never a visibility or resolution threshold.',FRC='No N1/N2 FRC computed. Native S2 is GT-only auxiliary. A and B count arms remain separate.')
def stat(p):
 p=Path(p);s=p.stat();STATS[str(p)]=(s.st_size,s.st_mtime_ns)
def check(name,a,b,tol=1e-9,**ids):
 delta=float(np.max(abs(np.asarray(a)-np.asarray(b))));ok=delta<tol;QA.append(dict(check=name,max_abs_difference=delta,passed=ok,**ids));assert ok,(name,delta)
def metrics(a,identity):
 g,error,display=avg.phase_metrics(a['full_phase'],a['gt_phase'],a['mask'])
 row=dict(**identity,pixel_nm=float(a['pixel_nm']),actual_n=N,roi_side_um=N*float(a['pixel_nm'])/1000,center_x_um=float((a['x_um'][0]+a['x_um'][-1])/2),center_z_um=float((a['z_um'][0]+a['z_um'][-1])/2),illumination25_coverage=float(a['mask'].mean()),sampling='native_C297',**g)
 out=dict(a,full_phase_unaligned=a['full_phase'],full_phase=display,error=error)
 return row,out
def main():
 manifest=[{k:(os.path.expandvars(v)if str(k).endswith('_path')and isinstance(v,str)else v)for k,v in r.items()}for r in e.readcsv(R3/'tables/dataset_manifest.csv')];store={}
 selected=[m for m in manifest if m['dataset']in('S2','N1','N2')]
 for m in selected:
  ds=m['dataset'];arm=m['revision_2_arm'];seed=int(m['seed']);path=m['full_reconstruction_path'];stat(path);stat(m['gt_path']);stat(m['gt_config_path'])
  with h5py.File(path,'r')as h:
   xx=h['object_x_m'][:];zz=h['object_z_m'][:];cx=int(np.argmin(abs(xx)));cz=int(np.argmin(abs(zz)));sx=slice(cx-148,cx+149);sz=slice(cz-148,cz+149)
   x=xx[sx];z=zz[sz];assert len(x)==len(z)==N
   obj=h['object_real'][sz,sx].astype(float)+1j*h['object_imag'][sz,sx].astype(float)
   il=h['illumination_map'][:];illum=il[sz,sx].astype(float)/float(il.max());iterations=int(h.attrs['n_iterations']);frames=int(h.attrs['n_frames'])
  truth=load_truth(m['gt_path'],x,z,m['gt_config_path']);assert truth['valid'].all()
  mask=(illum>=.25)&truth['valid'];assert mask.mean()>=.9
  p0=phase_input(obj,mask)[0];p,um=avg.unwrap_self(p0,mask);assert um['exp_i_unwrap_equivalence_max']<1e-12
  gp=e.phasefield(np.exp(1j*truth['phase']))[0]
  a=dict(full_phase=p,gt_phase=gp,mask=mask,illumination=illum,x_um=x*1e6,z_um=z*1e6,pixel_nm=np.array(float(np.median(np.diff(x)))*1e9))
  ident=dict(dataset=ds,arm=arm,group='individual',seed=seed,n_included=1,noise_count_seed=m['noise_counts_seed'],aggregation='individual full-data reconstruction')
  row,display=metrics(a,ident);dest=f'arrays_native/{ds}_seed{seed}_{arm}.npz';row['array_path']=dest;np.savez_compressed(OUT/dest,**display);ROWS.append(row)
  store.setdefault((ds,arm),[]).append(dict(a=a,row=row))
  MAN.append(dict(dataset=ds,arm=arm,seed=seed,count_seed=m['noise_counts_seed'],source_rng=m['shared_source_seed'],full_path=path,GT_path=m['gt_path'],forward_config_path=m['gt_config_path'],native_pixel_nm=float(a['pixel_nm']),actual_n=N,x_start_index=sx.start,x_stop_index=sx.stop,z_start_index=sz.start,z_stop_index=sz.stop,x_min_um=float(a['x_um'][0]),x_max_um=float(a['x_um'][-1]),z_min_um=float(a['z_um'][0]),z_max_um=float(a['z_um'][-1]),iteration=iterations,frames=frames,mask='relativeillum>=.25 and validGT; no spatial registration',GT_alignment_dof='one global phase constant',array_path=dest))
  QA.append(dict(check='Unwrap preserves phase phasor',dataset=ds,seed=seed,arm=arm,max_difference=um['exp_i_unwrap_equivalence_max'],passed=True))
 summary=dict(protocol=PROTOCOL,datasets={})
 for(ds,arm),items in store.items():
  a0=items[0]['a'];mask=np.logical_and.reduce([i['a']['mask']for i in items])
  for i in items[1:]:
   for key in('x_um','z_um','gt_phase'):check('Native ensemble identical coordinates/GT',a0[key],i['a'][key],1e-9,dataset=ds,arm=arm,field=key)
  a={k:a0[k]for k in('gt_phase','x_um','z_um','pixel_nm')};a.update(mask=mask,illumination=np.mean([i['a']['illumination']for i in items],axis=0),full_phase=np.mean([i['a']['full_phase']for i in items],axis=0))
  seeds=[int(i['row']['seed'])for i in items];group='all_'+arm;ident=dict(dataset=ds,arm=arm,group=group,seed='',n_included=len(items),noise_count_seed='',aggregation='arithmetic mean of independently unwrapped self-centered full phases')
  row,display=metrics(a,ident);dest=f'arrays_native/{ds}_{group}_mean.npz';row['array_path']=dest;np.savez_compressed(OUT/dest,**display);ROWS.append(row)
  entry=dict(seeds=seeds,n=len(items),mean_metrics=row,individual_metrics=[i['row']for i in items],array_path=dest,individual_summary={k:e.stats([i['row'][v]for i in items])for k,v in [('rmse','rmse_circ_rad'),('mae','mae_circ_rad'),('phase_r','phase_pearson_r')]})
  summary['datasets'].setdefault(ds,{'groups':{}})['groups'][group]=entry
  print(ds,group,'native mean RMSE',row['rmse_circ_rad'],'MAE',row['mae_circ_rad'],flush=True)
  if ds=='S2'and arm=='A':
   p=R3/'arrays/S2_native_C297_all_A_mean.npz';oldhash=hashlib.sha256(p.read_bytes()).hexdigest()
   with np.load(p)as old:
    for key in('x_um','z_um','error'):check('Native S2 reference reproduces revision3',display[key],old[key],1e-9,field=key)
   assert hashlib.sha256(p.read_bytes()).hexdigest()==oldhash
 for p,(size,mtime)in STATS.items():
  st=Path(p).stat();ok=(st.st_size,st.st_mtime_ns)==(size,mtime);QA.append(dict(check='Original native-GT source unchanged',path=p,bytes=size,mtime_ns=mtime,passed=ok));assert ok
 e.csvwrite(OUT/'tables/native_gt_metrics.csv',ROWS);e.csvwrite(OUT/'tables/native_gt_manifest.csv',MAN);e.writejson(OUT/'tables/native_gt_summary.json',summary)
 path=OUT/'reports/NUMERICAL_QA.json';report=json.loads(path.read_text());report.update(native_GT_protocol=PROTOCOL,native_GT_checks=QA,native_GT_checks_passed=sum(x['passed']for x in QA),native_GT_completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());e.writejson(path,report)
 print('Native GT complete',len(ROWS),'rows',len(QA),'passedchecks')
if __name__=='__main__':main()
