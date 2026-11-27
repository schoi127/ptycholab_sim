# Copied from evaluation_analysis/_workspace/analysis_final_reference_20260929/audit/evaluate_archive.py
import numpy as np, h5py

def safe(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,bytes):return x.decode(errors='replace')
    return x

def objload(p):
    with h5py.File(p,'r') as h:
        if 'object_crop_x_m' not in h or 'object_crop_z_m' not in h:raise ValueError('missing physical object crop coordinates')
        x=h['object_crop_x_m'][:]*1e6;z=h['object_crop_z_m'][:]*1e6
        if 'object_crop_real' in h:
            obj=h['object_crop_real'][:].astype(float)+1j*h['object_crop_imag'][:].astype(float)
        else:
            xx=h['object_x_m'][:]*1e6;zz=h['object_z_m'][:]*1e6
            ix=int(np.argmin(abs(xx-x[0])));iz=int(np.argmin(abs(zz-z[0])))
            obj=h['object_real'][iz:iz+len(z),ix:ix+len(x)].astype(float)+1j*h['object_imag'][iz:iz+len(z),ix:ix+len(x)].astype(float)
        xx=h['object_x_m'][:]*1e6;zz=h['object_z_m'][:]*1e6
        ix=int(np.argmin(abs(xx-x[0])));iz=int(np.argmin(abs(zz-z[0])))
        illum=h['illumination_map'][iz:iz+len(z),ix:ix+len(x)].astype(float);illum/=illum.max()
        attrs={k:safe(v) for k,v in h.attrs.items()}
    return x,z,obj,illum,attrs
