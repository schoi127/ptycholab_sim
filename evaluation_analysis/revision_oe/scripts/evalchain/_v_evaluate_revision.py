# Copied from evaluation_analysis/_workspace/analysis_final_reference_20260929/revision/scripts/evaluate_revision.py
from pathlib import Path
import numpy as np, h5py
from . import _v_evaluate_final as e
from ._v_study_io import load_triplet, phase_input, fixed_rois, crop, native_slice
from ._v_gt_support import load_truth

def evaluate_arrays(a):
 mask=a['mask'].astype(bool)
 g,error=e.gt_metrics(np.exp(1j*a['full_phase']),np.exp(1j*a['gt_phase']),mask)
 g['phase_pearson_r']=float(np.corrcoef(a['full_phase'][mask],a['gt_phase'][mask])[0,1])
 g['gt_phase_std_rad']=float(a['gt_phase'][mask].std())
 g['recon_phase_std_rad']=float(a['full_phase'][mask].std())
 f=None;cuts={};fa={}
 if 'half1_phase'in a and 'half2_phase'in a:
  f=e.calculate_frc(a['half1_phase'],a['half2_phase'],float(a['pixel_nm']))
  for width,key in [(1,'raw'),(3,'ma3')]:
   y,v=e.smooth(f['signed'],f['valid'],width)
   c=e.cutoff_from_curve(f['freq_cycles_per_um'],y,f['halfbit_nominal'],v)
   cuts[key]={**c,'public_status':e.public_status(c['status'])};fa['frc_'+key]=y;fa['frc_'+key+'_valid']=v
  fa.update(frc_frequency=f['freq_cycles_per_um'],threshold=f['halfbit_nominal'])
 return g,error,f,cuts,fa

def load_extended(run,rois,variant):
 """Supply full filter margins from saved object canvas, not from padding."""
 roles=('full','even','odd')if variant=='A_triplet'else('full',)
 specs={role:run[role]for role in roles}if variant=='A_triplet'else{'full':run['B_full']}
 with h5py.File(specs['full']['path'],'r')as h:
  fullx=h['object_x_m'][:];fullz=h['object_z_m'][:];dx=float(np.median(np.diff(fullx)))*1e6
  kernel_margin_um=18/(.9*dx/.116)*dx
  half_target=51*.116
  xmin=min(r['center_x_um']for r in rois)-half_target-kernel_margin_um-3*dx
  xmax=max(r['center_x_um']for r in rois)+half_target+kernel_margin_um+3*dx
  zmin=min(r['center_z_um']for r in rois)-half_target-kernel_margin_um-3*dx
  zmax=max(r['center_z_um']for r in rois)+half_target+kernel_margin_um+3*dx
  x=fullx[(fullx*1e6>=xmin)&(fullx*1e6<=xmax)];z=fullz[(fullz*1e6>=zmin)&(fullz*1e6<=zmax)]
 objects={};illumination=None;src=[]
 for role,spec in specs.items():
  with h5py.File(spec['path'],'r')as h:
   xx=h['object_x_m'][:];zz=h['object_z_m'][:];sx=native_slice(xx,x[0],len(x));sz=native_slice(zz,z[0],len(z))
   assert np.allclose(xx[sx],x,atol=1e-12,rtol=0)and np.allclose(zz[sz],z,atol=1e-12,rtol=0)
   if spec.get('read_kind','h5_final')=='h5_final':obj=h['object_real'][sz,sx].astype(float)+1j*h['object_imag'][sz,sx].astype(float)
   else:
    with np.load(spec['read_path'])as n:obj=n['object_real'][sz,sx].astype(float)+1j*n['object_imag'][sz,sx].astype(float)
   objects[role]=obj
   if role=='full':
    il=h['illumination_map'][:].astype(float);illumination=il[sz,sx]/il.max()
  src.append(dict(role=role,path=spec['path'],read_path=spec.get('read_path',spec['path']),iteration=spec.get('read_iteration',run['common_iteration'])))
 truthpath=run['truth_path']if variant=='A_triplet'else str(Path(run['B_forward_root'])/'truth_object_maps.h5')
 cfg=run['forward_config']if variant=='A_triplet'else str(Path(run['B_forward_root'])/'used_config.yaml')
 truth=load_truth(truthpath,x,z,cfg)
 assert truth['valid'].all(),'Saved GT does not cover full anti-alias kernel input; no extrapolation allowed'
 return dict(objects=objects,x_m=x,z_m=z,illumination=illumination,truth=truth,source_files=src,kernel_margin_um=kernel_margin_um)

def region_arrays(d,roi,sampling,native_phase=None):
 cx=roi['center_x_um'];cz=roi['center_z_um'];x=d['x_m']*1e6;z=d['z_m']*1e6
 if sampling=='matched116_R103':
  gx=cx+(np.arange(103)-51)*.116;gz=cz+(np.arange(103)-51)*.116
  wx=e.weights(x,gx);wz=e.weights(z,gz);sample=lambda a:wz@a@wx.T;pixel=116.
 else:
  # Native coordinates are exactly the historical square, without remapping.
  dx=float(np.median(np.diff(x)));gx=cx+(np.arange(210)-104.5)*dx;gz=cz+(np.arange(210)-104.5)*dx
  sx=native_slice(x,gx[0],210);sz=native_slice(z,gz[0],210);sample=lambda a:a[sz,sx];gx=x[sx];gz=z[sz];pixel=dx*1000
 tu=sample(np.exp(1j*d['truth']['phase']));gp,_=e.phasefield(tu);illum=sample(d['illumination']);mask=illum>=.25
 a=dict(gt_phase=gp,mask=mask,illumination=illum,x_um=gx,z_um=gz,pixel_nm=np.array(pixel))
 for role,obj in d['objects'].items():
  unit=sample(obj/np.maximum(abs(obj),1e-30));p,_=e.phasefield(unit)
  if sampling=='native_R210'and native_phase is not None and role in native_phase:
   p=crop(native_phase[role],roi)
  name={'full':'full_phase','even':'half1_phase','odd':'half2_phase'}[role]
  a[name]=e.aligned_display(p,gp,mask)
 return a
