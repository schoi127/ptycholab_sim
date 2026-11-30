#!/usr/bin/env python3
"""Coordinate/GT morphology checks and descriptive annular profiles, read-only inputs."""
from pathlib import Path
import sys,os,json,csv,hashlib
sys.dont_write_bytecode=True
import numpy as np,h5py
OUT=Path(__file__).resolve().parents[1];FINAL=OUT.parent;os.environ.setdefault('PTYCHOLAB_SIM_ROOT',str(Path(__file__).resolve().parents[5]/'simulation_reconstruction'));os.environ.setdefault('PTYCHOLAB_SIM_DATA_ROOT',os.environ['PTYCHOLAB_SIM_ROOT'])
def load(p):
 with np.load(p)as n:return{k:n[k]for k in n.files}
def write(name,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with(OUT/'tables'/name).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
 p=OUT/'tables/c210_summary.json';s=json.loads(p.read_text())
 # Label correction only: the existing A half files were intentionally outside
 # this S2 native GT-reference subanalysis, rather than missing.
 s['references']['native_C297']['frc_evaluation']='GT_only_reference_scope: existing A halves are not evaluated for this native S2 reference'
 p.write_text(json.dumps(s,indent=2,ensure_ascii=False)+'\n')
 checks=[];harmonic=[];profiles=[]
 geometry=list(csv.DictReader((OUT/'tables/c210_geometry.csv').open()))
 for seed in(1,2,3):
  g=next(r for r in geometry if int(r['seed'])==seed)
  for arm in('A','B'):
   suffix=''if arm=='A'else'_fullonly_B'
   old=load(FINAL/f'region_metrics/arrays/B30_star_seed{seed}_fullfield{suffix}.npz')
   cur=load(OUT/f'arrays/B30_star_native_C210_seed{seed}_{arm}.npz')
   sl=(slice(int(g['z_start']),int(g['z_stop'])),slice(int(g['x_start']),int(g['x_stop'])))
   for axis,aa in [('x_um',1),('z_um',0)]:
    delta=float(np.max(abs(cur[axis]-old[axis][sl[aa]])))
    checks.append(dict(check='C210 coordinate identity',seed=seed,arm=arm,axis=axis,max_abs_um=delta,passed=delta<1e-12))
   for role in('full_phase','gt_phase'):
    diff=cur[role]-old[role][sl];constant=float(diff.mean());residual=float(np.max(abs(diff-constant)))
    checks.append(dict(check='C210 identical pixels plus one global phase',seed=seed,arm=arm,role=role,global_constant_rad=constant,max_nonconstant_difference_rad=residual,passed=residual<1e-8))
 # Compare the entire overlapping mean field as well as each central crop.
 current=load(OUT/'arrays/B30_star_native_C210_all_A_fullfield.npz')
 previous=load(FINAL/'controls_and_averages/arrays/B30_star_fullfield_all_A_mean.npz')
 ix=int(np.argmin(abs(current['x_um']-previous['x_um'][0])));iz=int(np.argmin(abs(current['z_um']-previous['z_um'][0])))
 sl=(slice(iz,iz+len(previous['z_um'])),slice(ix,ix+len(previous['x_um'])))
 for role in('full_phase','gt_phase'):
  diff=current[role][sl]-previous[role];constant=float(diff.mean());residual=float(np.max(abs(diff-constant)))
  checks.append(dict(check='Extended mean field versus previous native full-field mean',role=role,global_constant_rad=constant,max_nonconstant_difference_rad=residual,passed=residual<1e-8))
 manifest=list(csv.DictReader((OUT/'tables/c210_dataset_manifest.csv').open()))
 truthpath=os.path.expandvars(manifest[0]['gt_path'])
 with h5py.File(truthpath,'r')as h:
  attrs={k:(v.tolist()if isinstance(v,np.ndarray)else v.item()if isinstance(v,np.generic)else v)for k,v in h.attrs.items()if k.startswith('star.')}
 # Fixed GT angular-order diagnostic: no fitted center, rotation or phase warp.
 for sampling in('native_C210','matched116_C103'):
  field=load(OUT/f'arrays/B30_star_{sampling}_all_A_fullfield.npz');X,Z=np.meshgrid(field['x_um'],field['z_um']);r=np.hypot(X,Z);th=np.arctan2(Z,X)
  periods=[930.,s['samplings']['native_C210']['groups']['all_A']['mean_metrics']['frc_ma3_nm']]
  for period in periods:
   radius=72*period/(2*np.pi*1000);ring=(r>=radius-.232)&(r<radius+.232)&field['mask'];gt=field['gt_phase'][ring];ang=th[ring]
   powers=np.array([2*abs(np.mean((gt-gt.mean())*np.exp(-1j*n*ang)))for n in range(1,145)])
   peak=int(np.argmax(powers))+1
   structural=period>=2*float(field['pixel_nm'])
   for n,power in enumerate(powers,1):harmonic.append(dict(sampling=sampling,period_nm=period,angular_order=n,gt_harmonic_amplitude_rad=float(power),structural_sampling_eligible=structural))
   checks.append(dict(check='Saved GT angular harmonic peak at known center',sampling=sampling,period_nm=period,expected_order=72,maximum_order=peak,order72_amplitude_rad=float(powers[71]),
     structural_sampling_eligible=structural,passed=peak==72 if structural else True,note='Undersampled candidate at116nm is descriptive only and is not required to reproduce the physical harmonic.'))
   deg=(np.degrees(ang)+360)%360;bins=np.floor(deg).astype(int)
   rec=(field['full_phase']-float(field['alpha_rad']))[ring];eps=np.angle(np.exp(1j*(rec-gt)))
   for b in range(360):
    m=bins==b;n=int(m.sum())
    profiles.append(dict(sampling=sampling,period_nm=period,radius_um=radius,annulus_width_um=.464,theta_deg=b+.5,theta_width_deg=1.,pixel_count=n,
      gt_phase=float(gt[m].mean())if n else None,mean_phase=float(rec[m].mean())if n else None,circular_error=float(eps[m].mean())if n else None,
      circular_RMSE=float(np.sqrt(np.mean(eps[m]**2)))if n else None,structural_sampling_eligible=structural,
      profile_kind='mean of actual valid Cartesian annulus pixels in fixed1degreeangularbin; display diagnostic only; no interpolation or registration'))
 write('c210_annular_profiles.csv',profiles);write('c210_GT_harmonics.csv',harmonic)
 summary=dict(source_GT_attributes=attrs,coordinate_fit='none: original pixel coordinates and GT metadata center(0,0), no translation/rotation/gain/ramp',
  checks=checks,passed=sum(r['passed']for r in checks),n=len(checks),failed=[r for r in checks if not r['passed']],
  annular_profiles='tables/c210_annular_profiles.csv',harmonic_source='tables/c210_GT_harmonics.csv',
  profile_note='Fixed1degree bins average actual annulus pixels for plotting only. GT circular metrics remain unbinned pixel metrics. A native-FRC candidate below232nm remains ineligible for structural validation at116nm.',
  S2_reference_label_correction='A3 GT-only reference; numerical values unchanged; A half pairs exist but are outside this native GT-only subanalysis.')
 (OUT/'reports/C210_COORDINATE_QA.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps({k:v for k,v in summary.items()if k not in ('checks','source_GT_attributes')},indent=2))
 for q in checks:
  if q['check']=='Saved GT angular harmonic peak at known center':print(q)
 if summary['failed']:raise SystemExit(1)
if __name__=='__main__':main()
