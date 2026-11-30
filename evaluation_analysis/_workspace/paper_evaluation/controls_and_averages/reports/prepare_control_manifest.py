from pathlib import Path
import csv,json,hashlib,collections,copy
import numpy as np,h5py
OUT=Path(__file__).resolve().parents[1];data=json.loads((OUT/'reports/star_config_evidence.json').read_text());rows=[d['metadata']for d in data.values()]
def h(o):return hashlib.sha256(json.dumps(o,sort_keys=True,default=str).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()if p and Path(p).is_file()else None
def cw(p,rs):
 with p.open('w',newline='')as f:w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def deepmerge(a,b):
 out=copy.deepcopy(a)
 for k,v in b.items():out[k]=deepmerge(out.get(k,{}),v)if isinstance(v,dict)else copy.deepcopy(v)
 return out
def effective_reco(d):
 c=copy.deepcopy(d['recon_raw']);ov=c.pop('dataset_overrides',{}).get('h5_full',{});c=deepmerge(c,ov)
 for k in ('output','analysis','gpu','notes'):c.pop(k,None)
 c.get('input',{}).pop('data_root',None)
 return c
for d in data.values():d['effective_full_reco_hash']=h(effective_reco(d))
factors=['partial_coherence.angular_fwhm_urad','photon_statistics.detector_qe','photon_statistics.pinhole_flux_photons_per_s','photon_statistics.exposure_s']
candidates=[];grps=[]
for factor in factors:
 g=collections.defaultdict(list)
 for r in rows:
  d=data[r['run_dir']];f=d['forward_scientific'];reco=d['effective_full_reco_hash']if factor.endswith('pinhole_flux_photons_per_s')else r['reconstruction_scientific_hash']
  key=(h({k:v for k,v in f.items()if k!=factor}),reco);g[key].append(r)
 for key,rs in g.items():
  values={str(data[x['run_dir']]['forward_scientific'].get(factor))for x in rs}
  if len(values)<2:continue
  group=factor.split('.')[-1]+'_'+key[0][:8]+'_'+key[1][:8]
  grps.append(dict(group_id=group,factor=factor,n_runs=len(rs),n_triplets=sum(r['complete_triplet']for r in rs),levels=sorted(values),offset=any(r['center_x_um']or r['center_z_um']for r in rs),reconstruction_check='effective h5_full override merged'if factor.endswith('pinhole_flux_photons_per_s')else'raw normalized identical',run_ids=[r['run_id']for r in rs]))
  for r in rs:candidates.append({'control_group':group,'factor':factor,'factor_value':data[r['run_dir']]['forward_scientific'].get(factor),**r})
cw(OUT/'tables/control_candidates.csv',candidates)
(OUT/'reports/control_candidate_groups.json').write_text(json.dumps(grps,indent=2,ensure_ascii=False))
levels=['d030','d045','d060','d075','d090','d105','d120','d135','d150','d165','d182','d200','d220','d150lo','d182lo'];selected=[]
for cid in levels:
 for variant,suffix in [('A_triplet',''),('B_fullonly','_pseedB')]:
  tail='cal_paperfov/nohalo/'+cid+suffix;r=next(r for r in rows if r['run_id'].endswith(tail));d=data[r['run_dir']]
  m=dict(r,control_id=cid,variant=variant,angular_ladder=not cid.endswith('lo'),count_pair=cid.rstrip('lo')if cid in ('d150','d150lo','d182','d182lo')else'')
  fp=Path(m['forward_config_path']).parent
  for name in ['stability_timeline.tsv','positions.tsv','recommended_bad_positions.txt']:m[name.replace('.','_')+'_sha256']=sha(fp/name)
  m['initial_probe_sha256']=sha(m['probe_h5']);m['forward_config_sha256']=sha(m['forward_config_path']);m['reconstruction_config_sha256']=sha(m['reconstruction_config_path'])
  with h5py.File(m['gt_path'],'r')as f:
   hh=hashlib.sha256()
   for key in sorted(f):hh.update(key.encode());hh.update(f[key][:].tobytes())
   m['gt_arrays_sha256']=hh.hexdigest()
  actual={}
  for role in ['full','half1','half2']:
   path=m[role+'_path']
   if not path:continue
   with h5py.File(path,'r')as f:
    attrs={k:(v.item()if isinstance(v,np.generic)else str(v))for k,v in f.attrs.items()if k in ['n_iterations','method','basis','blur_aware_form','blur_sigma_comp_px','blur_sigma_source','n_frames','n_probe_modes','probe_prior_is_truth','probe_prior_model','sample_pixel_nm','position_refinement_enabled']}
    attrs['frame_indices_sha256']=hashlib.sha256(f['frame_indices'][:].tobytes()).hexdigest();actual[role]=attrs
  m['actual_HDF5_metadata']=actual;selected.append(m)
flux=[]
for r in rows:
 if '_workspace/30_recon_anchor/'in r['run_id']:
  if not any(r['run_id']in g['run_ids']for g in grps if g['factor']=='photon_statistics.pinhole_flux_photons_per_s'):continue
  m=dict(r,family=r['run_id'].split('/')[2],flux_multiplier=float(r['source_flux_photons_per_s'])/5000)
  fp=Path(m['forward_config_path']).parent
  probe=Path(m['probe_h5']);probe=probe if probe.is_absolute()else fp/probe
  m['resolved_probe_h5']=str(probe);m['probe_sha256']=sha(probe);m['timeline_sha256']=sha(fp/'stability_timeline.tsv');m['effective_full_reco_hash']=data[r['run_dir']]['effective_full_reco_hash']
  with h5py.File(m['gt_path'],'r')as f:
   hh=hashlib.sha256()
   for key in sorted(f):hh.update(key.encode());hh.update(f[key][:].tobytes())
   m['gt_arrays_sha256']=hh.hexdigest()
  flux.append(m)
summary={'scope':'all original952 reconstruction files/581 run groups;452 identified star runs with readable forward/reconstruction config; historical source flux family retained separately','recommended_offset_controls':selected,'historical_source_flux_controls':flux,'offset_scientific_controls':{'angular_values_urad':sorted(set(m['angular_fwhm_urad']for m in selected if m['angular_ladder'])),'count_pairs':['d150 vs d150lo','d182 vs d182lo'],'actual_changed_count_parameter':'photon_statistics.detector_qe','source_flux_fixed_photons_per_s':5000,'exposure_fixed_s':140,'nominal_counts':[167209.0,522408.6],'per_condition':'one A full/half triplet and one independent B full-only realization; no seed spread for A-only FRC'},'evidence_checks':{'offset_gt_array_hashes':sorted(set(m['gt_arrays_sha256']for m in selected)),'offset_timeline_hashes':sorted(set(m['stability_timeline_tsv_sha256']for m in selected)),'offset_position_hashes':sorted(set(m['positions_tsv_sha256']for m in selected)),'offset_initial_probe_hashes':sorted(set(m['initial_probe_sha256']for m in selected))},'exclusions':'Other comparable historical families remain in candidates table; no result-dependent selection. Centered S1/S5,S4/S5 and confounded S2/S3 are retained as provenance/context, not primary isolated-effects panels.'}
(OUT/'reports/recommended_controls.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
cw(OUT/'tables/selected_control_manifest.csv',[{k:(json.dumps(v)if isinstance(v,dict)else v)for k,v in m.items()}for m in selected])
cw(OUT/'tables/source_flux_manifest.csv',flux)
print('Candidate groups',len(grps),'candidate-memberships',len(candidates),'selected offset',len(selected),'flux',len(flux));print(summary['evidence_checks'])
for g in grps:
 if g['factor'].endswith('pinhole_flux_photons_per_s'):print(g['group_id'],g['levels'],g['n_runs'])
