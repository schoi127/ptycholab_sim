#!/usr/bin/env python3
"""Existing B30 ROI-size/sampling comparisons; fixed protocol, read-only sources."""
from pathlib import Path
import sys,os,json,csv,hashlib,datetime,argparse
sys.dont_write_bytecode=True
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np,h5py
OUT=Path(__file__).resolve().parents[1];FINAL=OUT.parent
sys.path.insert(0,str(FINAL/'scripts'));import evaluate_final as e
sys.path.insert(0,str(FINAL/'controls_and_averages/scripts'));import evaluate_averages as avg
from study_io import phase_input,native_slice
from gt_support import load_truth
P=json.loads((OUT/'reports/ROI_PROTOCOL.json').read_text())
WIDTHS=dict(zip(P['matched116_widths_px'],P['native_widths_px']))
STATS={};HASHES={};QA=[];ROWS=[];MEANCURVES=[];INDCURVES=[];GEOMETRY=[];CROSSINGS=[]
EXTENSION=False

def val(x):return float(x)if np.isfinite(x)else None
def stat(p):
 p=Path(p);st=p.stat();STATS[str(p)]=(st.st_size,st.st_mtime_ns)
def tracked_array(p):
 p=Path(p);HASHES[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 with np.load(p)as n:return{k:n[k]for k in n.files}
def save(name,data):e.writejson(OUT/name,data)
def write(name,rows):
 path=OUT/'tables'/name
 if EXTENSION and path.exists():rows=e.readcsv(path)+rows
 e.csvwrite(path,rows)
def close(name,a,b,tol=1e-8,**identity):
 err=float(np.nanmax(abs(np.asarray(a)-np.asarray(b))));ok=err<tol
 QA.append(dict(check=name,max_abs_difference=err,passed=ok,**identity))
 if not ok:raise AssertionError((name,identity,err))

def source(run):
 #23um half-field exceeds the largest fixed target plus complete filter margin.
 specs={role:run[role]for role in('full','even','odd')};objects={};phase={}
 with h5py.File(specs['full']['path'],'r')as h:
  xx=h['object_x_m'][:];zz=h['object_z_m'][:]
 x=xx[abs(xx*1e6)<=23];z=zz[abs(zz*1e6)<=23]
 for role,sp in specs.items():
  stat(sp['path'])
  with h5py.File(sp['path'],'r')as h:
   xx=h['object_x_m'][:];zz=h['object_z_m'][:];sx=native_slice(xx,x[0],len(x));sz=native_slice(zz,z[0],len(z))
   obj=h['object_real'][sz,sx].astype(float)+1j*h['object_imag'][sz,sx].astype(float);objects[role]=obj
   if role=='full':
    im=h['illumination_map'][:];illum=im[sz,sx].astype(float)/float(im.max())
  phase[role]=phase_input(obj,illum>=.25)[0]
 stat(run['truth_path']);stat(run['forward_config']);truth=load_truth(run['truth_path'],x,z,run['forward_config'])
 return dict(x=x*1e6,z=z*1e6,pixel_nm=float(np.median(np.diff(x)))*1e9,objects=objects,phase=phase,illum=illum,truth=truth)

def prepare(d,center,width,sampling):
 cx,cz=center['center_x_um'],center['center_z_um'];dx=d['pixel_nm']/1000
 sourceok=True;reason=[]
 if sampling=='native':
  n=WIDTHS[width];gx=cx+(np.arange(n)-(n-1)/2)*dx;gz=cz+(np.arange(n)-(n-1)/2)*dx
  sx=native_slice(d['x'],gx[0],n);sz=native_slice(d['z'],gz[0],n);gx=d['x'][sx];gz=d['z'][sz];sl=(sz,sx)
  assert len(gx)==n and len(gz)==n
  il=d['illum'][sl];truthok=bool(d['truth']['valid'][sl].all());pixel=d['pixel_nm']
  ph={role:d['phase'][role][sl]for role in d['phase']}
  gp=e.phasefield(np.exp(1j*d['truth']['phase'][sl]))[0]if truthok else np.full((n,n),np.nan)
  filtergtfraction=float(d['truth']['valid'][sl].mean())
 else:
  n=width;gx=cx+(np.arange(n)-(n-1)/2)*.116;gz=cz+(np.arange(n)-(n-1)/2)*.116;pixel=116.
  # Source crop includes every nonzero filter coefficient, never truncates it.
  mx=2.320+2*dx;ix=np.flatnonzero((d['x']>=gx[0]-mx)&(d['x']<=gx[-1]+mx));iz=np.flatnonzero((d['z']>=gz[0]-mx)&(d['z']<=gz[-1]+mx))
  xx=d['x'][ix];zz=d['z'][iz];sl=np.ix_(iz,ix)
  wx=e.weights(xx,gx);wz=e.weights(zz,gz);needed=np.outer(np.any(abs(wz)>0,axis=0),np.any(abs(wx)>0,axis=0))
  valid=d['truth']['valid'][sl];truthok=bool(valid[needed].all());filtergtfraction=float(valid[needed].mean())
  il=wz@d['illum'][sl]@wx.T
  ph={role:e.phasefield(wz@(obj[sl]/np.maximum(abs(obj[sl]),1e-30))@wx.T)[0]for role,obj in d['objects'].items()}
  if truthok:
   # Positions outside nonzero support may be NaN in the larger rectangular
   # input block; all contributing values were explicitly verified above.
   unit=np.exp(1j*np.nan_to_num(d['truth']['phase'][sl],nan=0.));gp=e.phasefield(wz@unit@wx.T)[0]
  else:gp=np.full((n,n),np.nan)
 mask=il>=.25;coverage=float(mask.mean());frcok=sourceok and coverage>=.9;gtok=frcok and truthok
 if not truthok:reason.append('saved_GT_incomplete_for_declared_sampling_filter')
 if coverage<.9:reason.append('illumination_coverage_below90percent')
 a=dict(x_um=gx,z_um=gz,pixel_nm=np.array(pixel),mask=mask,illumination=il,gt_phase=gp,
        source_supported=np.array(sourceok),gt_supported=np.array(truthok),frc_eligible=np.array(frcok),gt_eligible=np.array(gtok))
 for role,p in ph.items():a[{'full':'full_phase','even':'half1_phase','odd':'half2_phase'}[role]]=avg.unwrap_self(p,mask)[0]
 meta=dict(actual_n=n,pixel_nm=pixel,roi_side_um=n*pixel/1000,illumination25_coverage=coverage,source_supported=sourceok,
           gt_supported=truthok,gt_eligible=gtok,frc_eligible=frcok,gt_reason=';'.join(reason),frc_reason=''if frcok else'illumination_coverage_below90percent',
           GT_filter_support_valid_fraction=filtergtfraction,center_x_um=float((gx[0]+gx[-1])/2),center_z_um=float((gz[0]+gz[-1])/2),
           side_difference_from116_um=n*pixel/1000-width*.116,nyquist_fullperiod_nm=2*pixel)
 close('Original ROI center preserved',np.array([meta['center_x_um'],meta['center_z_um']]),np.array([cx,cz]),1e-10)
 return a,meta

def geometric(a,meta,ident):
 x=a['x_um'];z=a['z_um'];dx=float(a['pixel_nm'])/1000;X,Z=np.meshgrid(x,z);r=np.hypot(X,Z);period=2*np.pi*r/72*1000
 edge=(x[0]-dx/2,x[-1]+dx/2,z[0]-dx/2,z[-1]+dx/2)
 nearx=0 if edge[0]<=0<=edge[1]else min(abs(edge[0]),abs(edge[1]));nearz=0 if edge[2]<=0<=edge[3]else min(abs(edge[2]),abs(edge[3]))
 rmin=float(np.hypot(nearx,nearz));rmax=float(max(np.hypot(xx,zz)for xx in edge[:2]for zz in edge[2:]))
 pattern=(r>=P['star']['inner_radius_um'])&(r<=P['star']['outer_radius_um']);illpattern=pattern&a['mask']
 a.update(period_nm=period,pattern_mask=pattern)
 row=dict(**ident,**meta,x_pixel_min_um=float(x[0]),x_pixel_max_um=float(x[-1]),z_pixel_min_um=float(z[0]),z_pixel_max_um=float(z[-1]),
  x_edge_min_um=float(edge[0]),x_edge_max_um=float(edge[1]),z_edge_min_um=float(edge[2]),z_edge_max_um=float(edge[3]),
  radius_pixel_min_um=float(r.min()),radius_pixel_max_um=float(r.max()),radius_edge_min_um=rmin,radius_edge_max_um=rmax,
  fullperiod_pixel_min_nm=float(period.min()),fullperiod_pixel_max_nm=float(period.max()),halfpitch_pixel_min_nm=float(period.min()/2),halfpitch_pixel_max_nm=float(period.max()/2),
  fullperiod_edge_min_nm=2*np.pi*rmin/72*1000,fullperiod_edge_max_nm=2*np.pi*rmax/72*1000,
  pattern_fullperiod_min_nm=float(period[pattern].min()),pattern_fullperiod_max_nm=float(period[pattern].max()),
  illuminated_pattern_fullperiod_min_nm=float(period[illpattern].min()),illuminated_pattern_fullperiod_max_nm=float(period[illpattern].max()),
  includes_blank_inner_core=bool((r<P['star']['inner_radius_um']).any()),pattern_domain_fraction=float(pattern.mean()),
  center_fullperiod_nm=float(2*np.pi*np.hypot(meta['center_x_um'],meta['center_z_um'])/72*1000))
 return row

def gt(a,meta):
 if meta['gt_eligible']:
  g,err,display=avg.phase_metrics(a['full_phase'],a['gt_phase'],a['mask'])
 else:
  g={k:None for k in('rmse_circ_rad','mae_circ_rad','p95_abs_circ_rad','p99_abs_circ_rad','alpha_rad','phase_pearson_r','gt_phase_std_rad','recon_phase_std_rad')}
  err=np.full(a['full_phase'].shape,np.nan);display=a['full_phase']
 return g,err,display

def frc(a,meta,mode):
 pixel=float(a['pixel_nm']);fraction=.99 if mode=='native_fullband'else .99*pixel/116
 f=e.calculate_frc(a['half1_phase'],a['half2_phase'],pixel,nyquist_fraction=fraction)
 results={};arrays={}
 for key,width in(('raw',1),('ma3',3)):
  yy,valid=e.smooth(f['signed'],f['valid'],width)
  if not meta['frc_eligible']:valid=np.zeros(65,bool)
  c=e.cutoff_from_curve(f['freq_cycles_per_um'],yy,f['halfbit_nominal'],valid)
  c['public_status']=e.public_status(c['status'])if meta['frc_eligible']else'not_evaluable'
  results[key]=c;arrays['frc_'+key]=yy;arrays['frc_'+key+'_valid']=valid
 arrays.update(frc_frequency=f['freq_cycles_per_um'],halfbit=f['halfbit_nominal'],ring_count=f['ring_count'],ring_edges=f['ring_edges_cycles_per_um'])
 if mode=='common_band':close('Physical common frequency edges',f['ring_edges_cycles_per_um'],np.linspace(0,.99/(2*.116),66),1e-12)
 return results,arrays

def metricrow(ident,meta,g,cuts,mode):
 row=dict(**ident,evaluator_mode=mode,**meta,**g)
 for key,c in cuts.items():row.update({f'frc_{key}_nm':c['full_period_nm'],f'frc_{key}_status':c['public_status'],f'frc_{key}_bound_nm':c['bound_full_period_nm'],f'frc_{key}_reentry':c['sustained_reentry_after_cutoff']})
 return row

def main():
 global WIDTHS,EXTENSION
 parser=argparse.ArgumentParser();parser.add_argument('--selected-support-extension',action='store_true');args=parser.parse_args();EXTENSION=args.selected_support_extension
 if EXTENSION:
  selection=json.loads((OUT/'reports/SUPPORT_WIDTH_SELECTION.json').read_text());chosen=selection['selected'];assert chosen and chosen['all_pass']
  assert hashlib.sha256((OUT/selection['search_csv']).read_bytes()).hexdigest()==selection['search_csv_sha256']
  assert not selection['phase_FRC_or_GT_error_used_in_selection']
  WIDTHS={chosen['width116_px']:chosen['native_width_px']}
  original_summary=json.loads((OUT/'tables/roi_summary.json').read_text());original_widths=json.loads(json.dumps(original_summary['regions']))
  assert all(str(chosen['width116_px'])not in r['widths']for r in original_summary['regions'].values()),'Selected extension already evaluated; no duplicate rerun.'
  evaluation_started=datetime.datetime.now(datetime.timezone.utc).isoformat()
  assert evaluation_started>selection['selection_completed_utc']
 for folder in('tables','arrays','reports'):(OUT/folder).mkdir(exist_ok=True)
 inv=json.loads((e.LEGACY/'metadata/run_inventory.json').read_text())['runs'];runs=[r for r in inv if r['scope']=='primary_c03'and r['run_id']in[f'b30_star_d120_mid/seed{k}'for k in(1,2,3)]]
 oldgeo=e.readcsv(FINAL/'region_metrics/tables/region_geometry.csv');centers={f'M{k}':next(r for r in oldgeo if r['region_id']==f'R{k}'and r['seed']=='1'and r['variant']=='A_triplet')for k in range(8)}
 cgeo=e.readcsv(FINAL/'c210_extended_scan/tables/c210_geometry.csv')[0];centers['C']=cgeo
 centers={key:{'center_x_um':float(v['center_x_um']),'center_z_um':float(v['center_z_um'])}for key,v in centers.items()}
 storage={};manifest=[];references={};overview_sources=[]
 for run in runs:
  seed=e.label(run)[1];d=source(run);overview_sources.append(d)
  for region in P['regions']:
   for width in WIDTHS:
    for sampling in('native','matched116'):
     ident=dict(dataset='B30_star',region_id=region,width116_px=width,sampling=sampling,group='individual',seed=seed,n_included=1)
     a,meta=prepare(d,centers[region],width,sampling);g,error,display=gt(a,meta);modes=['common_band']+(['native_fullband']if sampling=='native'else[])
     fs={}
     for mode in modes:
      cuts,fa=frc(a,meta,mode);row=metricrow(ident,meta,g,cuts,mode);ROWS.append(row);fs[mode]=(cuts,fa)
      for j in range(65):INDCURVES.append(dict(**ident,evaluator_mode=mode,bin_index=j,frequency_cycles_per_um=float(fa['frc_frequency'][j]),frc_raw=val(fa['frc_raw'][j]),frc_ma3=val(fa['frc_ma3'][j]),halfbit=val(fa['halfbit'][j]),valid=bool(fa['frc_ma3_valid'][j]),frc_eligible=meta['frc_eligible']))
     if width==103 and sampling=='matched116':
      oldpath=FINAL/(f'region_metrics/arrays/B30_star_seed{seed}_R{region[1:]}.npz'if region!='C'else f'c210_extended_scan/arrays/B30_star_matched116_C103_seed{seed}_A.npz')
      old=tracked_array(oldpath);key='frc_frequency'
      close('Baseline103 FRCraw source regression',fs['common_band'][1]['frc_raw'],old['frc_raw'],1e-8,region=region,seed=seed)
      close('Baseline103 MA3 source regression',fs['common_band'][1]['frc_ma3'],old['frc_ma3'],1e-8,region=region,seed=seed)
      oldg=e.gt_metrics(np.exp(1j*old['full_phase']),np.exp(1j*old['gt_phase']),old['mask'])[0]
      close('Baseline103 GT RMSE regression',g['rmse_circ_rad'],oldg['rmse_circ_rad'],1e-10,region=region,seed=seed)
      close('Baseline103 identical physical x',a['x_um'],old['x_um'],1e-10,region=region,seed=seed)
     storage.setdefault((region,width,sampling),[]).append(dict(a=a,meta=meta,gt=g,frc=fs))
  manifest.append(dict(run_id=run['run_id'],seed=seed,full_path=run['full']['path'],half1_path=run['even']['path'],half2_path=run['odd']['path'],gt_path=run['truth_path'],config_path=run['forward_config'],iteration=run['common_iteration'],expected_counts=run['expected_full_counts_per_position'],n_star=72,star_center_x_um=0,star_center_z_um=0))
  print('All fixed ROIs prepared for seed',seed,flush=True)
 summary=original_summary if EXTENSION else dict(protocol='reports/ROI_PROTOCOL.json',regions={})
 if EXTENSION:summary['support_only_amendment']='reports/SUPPORT_WIDTH_SELECTION.json'
 for(region,width,sampling),items in storage.items():
  a0=items[0]['a'];mask=np.logical_and.reduce([v['a']['mask']for v in items]);meta=dict(items[0]['meta']);coverage=float(mask.mean());frcok=all(v['meta']['frc_eligible']for v in items)and coverage>=.9;gtok=frcok and all(v['meta']['gt_supported']for v in items)
  meta.update(illumination25_coverage=coverage,frc_eligible=frcok,gt_eligible=gtok)
  a={k:a0[k]for k in('gt_phase','x_um','z_um','pixel_nm')};a.update(mask=mask,illumination=np.mean([v['a']['illumination']for v in items],axis=0),gt_supported=np.array(meta['gt_supported']),gt_eligible=np.array(gtok),frc_eligible=np.array(frcok))
  for role in('full_phase','half1_phase','half2_phase'):a[role]=np.mean([v['a'][role]for v in items],axis=0)
  for v in items[1:]:
   close('Ensemble axes identical',a0['x_um'],v['a']['x_um'],1e-12)
   if meta['gt_supported']:close('Ensemble GT identical',a0['gt_phase'],v['a']['gt_phase'],1e-10)
  ident=dict(dataset='B30_star',region_id=region,width116_px=width,sampling=sampling,group='all_A',seed='',n_included=3)
  g,error,display=gt(a,meta);geom=geometric(a,meta,ident);GEOMETRY.append(geom)
  saved=dict(a,full_phase_unaligned=a['full_phase'],full_phase=display,error=error)
  meanrow=dict(**ident,**meta,**g);frcout={}
  for mode in items[0]['frc']:
   cuts,fa=frc(a,meta,mode);row=metricrow(ident,meta,g,cuts,mode);ROWS.append(row);frcout[mode]=row
   for name,c in cuts.items():CROSSINGS.append(dict(**ident,evaluator_mode=mode,estimator=name,**c))
   yy=np.array([v['frc'][mode][1]['frc_ma3']for v in items]);valid=np.logical_and.reduce([v['frc'][mode][1]['frc_ma3_valid']for v in items]);mu=np.full(65,np.nan);sd=mu.copy();mu[valid]=yy[:,valid].mean(axis=0);sd[valid]=yy[:,valid].std(axis=0,ddof=1)
   for key,value in fa.items():saved[mode+'_'+key]=value
   saved[mode+'_seed_curve_mean']=mu;saved[mode+'_seed_curve_sd']=sd
   for j in range(65):MEANCURVES.append(dict(**ident,evaluator_mode=mode,bin_index=j,frequency_cycles_per_um=float(fa['frc_frequency'][j]),frc_mean_images_raw=val(fa['frc_raw'][j]),frc_mean_images_ma3=val(fa['frc_ma3'][j]),frc_seed_curve_mean=val(mu[j]),frc_seed_curve_sample_sd=val(sd[j]),seed_mean_minus_sd=val(mu[j]-sd[j]),seed_mean_plus_sd=val(mu[j]+sd[j]),halfbit=val(fa['halfbit'][j]),valid=bool(valid[j]and fa['frc_ma3_valid'][j]),frc_eligible=meta['frc_eligible'],ring_count=int(fa['ring_count'][j])))
  path=f'arrays/{region}_w{width}_{sampling}_mean.npz';np.savez_compressed(OUT/path,**saved)
  if width==103 and sampling=='matched116':
   op=FINAL/(f'controls_and_averages/arrays/B30_star_R{region[1:]}_all_A_mean.npz'if region!='C'else'c210_extended_scan/arrays/B30_star_matched116_C103_all_A_mean.npz');old=tracked_array(op)
   close('Baseline103 ensemble FRC regression',saved['common_band_frc_ma3'],old['frc_ma3'],1e-8,region=region)
   close('Baseline103 ensemble GT regression',error,old['error'],1e-9,region=region)
  stats={name:e.stats([v['gt'][key]for v in items])for name,key in(('rmse','rmse_circ_rad'),('mae','mae_circ_rad'))}
  entry=dict(mean_metrics=meanrow,frc=frcout,individual_summary=stats,geometry=geom,array_path=path)
  summary['regions'].setdefault(region,{'widths':{}})['widths'].setdefault(str(width),{'samplings':{}})['samplings'][sampling]=entry
 for region,item in summary['regions'].items():
  for width,w in item['widths'].items():
   both=all(v['mean_metrics']['gt_eligible']for v in w['samplings'].values());w['paired_GT_eligible']=both
   w['paired_FRC_eligible']=all(v['mean_metrics']['frc_eligible']for v in w['samplings'].values())
 if not EXTENSION:
  # Overview is saved GT on the original native object lattice, within storedGT.
  d=overview_sources[0];valid=d['truth']['valid'];ix=np.flatnonzero(valid.any(axis=0));iz=np.flatnonzero(valid.any(axis=1));sl=np.ix_(iz,ix);xx=d['x'][ix];zz=d['z'][iz];X,Z=np.meshgrid(xx,zz);rad=np.hypot(X,Z);gp=e.phasefield(np.exp(1j*d['truth']['phase'][sl]))[0];il=np.mean([v['illum'][sl]for v in overview_sources],axis=0)
  np.savez_compressed(OUT/'arrays/overview_native.npz',gt_phase=gp,x_um=xx,z_um=zz,pixel_nm=np.array(d['pixel_nm']),illumination=il,mask=il>=.25,period_nm=2*np.pi*rad/72*1000,pattern_mask=(rad>=P['star']['inner_radius_um'])&(rad<=P['star']['outer_radius_um']))
  write('dataset_manifest.csv',manifest)
 else:
  for region,old in original_widths.items():
   for width,value in old['widths'].items():QA.append(dict(check='Initial condition numerics preserved exactly',region=region,width=width,passed=summary['regions'][region]['widths'][width]==value))
  support=e.readcsv(OUT/'tables/support_width_search.csv')
  for row in ROWS:
   if row['region_id']=='C' or row['evaluator_mode']!='common_band':continue
   prior=next(r for r in support if int(r['width116_px'])==row['width116_px'] and r['region_id']==row['region_id']and r['sampling']==row['sampling']and r['seed']==str(row['seed']))
   close('Metric evaluation matches prior support-only coverage',row['illumination25_coverage'],float(prior['illumination25_coverage']),1e-12,region=row['region_id'],seed=row['seed'],sampling=row['sampling'])
   assert row['frc_eligible']and row['gt_eligible']
 write('roi_metrics.csv',ROWS);write('roi_mean_curves.csv',MEANCURVES);write('roi_individual_curves.csv',INDCURVES);write('roi_geometry.csv',GEOMETRY);save('tables/roi_summary.json',summary)
 save('reports/roi_crossing_details.json',(json.loads((OUT/'reports/roi_crossing_details.json').read_text())if EXTENSION else[])+CROSSINGS)
 for path,(size,mtime)in STATS.items():
  st=Path(path).stat();QA.append(dict(check='Original source unchanged',path=path,bytes_before=size,bytes_after=st.st_size,mtime_ns_before=mtime,mtime_ns_after=st.st_mtime_ns,passed=st.st_size==size and st.st_mtime_ns==mtime))
 for path,sha in HASHES.items():QA.append(dict(check='Previous array hash unchanged',path=path,expected_sha256=sha,passed=hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha))
 report=dict(n=len(QA),passed=sum(q['passed']for q in QA),failed=[q for q in QA if not q['passed']],checks=QA,protocol_sha256=hashlib.sha256((OUT/'reports/ROI_PROTOCOL.json').read_bytes()).hexdigest())
 if EXTENSION:report.update(selection_completed_utc=selection['selection_completed_utc'],evaluation_started_utc=evaluation_started,evaluation_completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selection_sha256=hashlib.sha256((OUT/'reports/SUPPORT_WIDTH_SELECTION.json').read_bytes()).hexdigest())
 save('reports/SUPPORT_EXTENSION_QA.json'if EXTENSION else'reports/NUMERICAL_QA.json',report)
 print('Finished',len(ROWS),'metric rows',len(GEOMETRY),'geometry rows',len(QA),'QAchecks',flush=True)
 for region in P['regions']:
  for width in WIDTHS:
   w=summary['regions'][region]['widths'][str(width)]
   print(region,width,{sp:dict(FRC=v['frc']['common_band']['frc_ma3_status'],nm=v['frc']['common_band']['frc_ma3_nm'],GT=v['mean_metrics']['gt_eligible'],coverage=v['mean_metrics']['illumination25_coverage'])for sp,v in w['samplings'].items()},flush=True)

if __name__=='__main__':main()
