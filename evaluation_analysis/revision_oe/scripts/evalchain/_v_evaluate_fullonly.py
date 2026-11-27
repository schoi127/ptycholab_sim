# Copied from evaluation_analysis/_workspace/analysis_final_reference_20260929/scripts/evaluate_fullonly_and_checks.py
import numpy as np, h5py
from ._v_study_io import native_slice

def read_object(spec,x_m,z_m):
 with h5py.File(spec['path'],'r')as h:
  xx=h['object_x_m'][:];zz=h['object_z_m'][:]
  sx=native_slice(xx,x_m[0],len(x_m));sz=native_slice(zz,z_m[0],len(z_m))
  assert np.allclose(xx[sx],x_m,atol=1e-12,rtol=0)
  assert np.allclose(zz[sz],z_m,atol=1e-12,rtol=0)
  if spec.get('read_kind','h5_final')=='h5_final':obj=h['object_real'][sz,sx].astype(float)+1j*h['object_imag'][sz,sx].astype(float)
  else:
   with np.load(spec['read_path'])as n:obj=n['object_real'][sz,sx].astype(float)+1j*n['object_imag'][sz,sx].astype(float)
  ill=h['illumination_map'][sz,sx].astype(float);ill/=ill.max()
 return obj,ill
