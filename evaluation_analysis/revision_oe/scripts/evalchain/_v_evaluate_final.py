# Copied from evaluation_analysis/_workspace/analysis_final_reference_20260929/scripts/evaluate_final.py
from pathlib import Path
import csv, re, json
import numpy as np
from skimage.restoration import unwrap_phase
from ._v_study_io import load_triplet, phase_input, fixed_rois, crop, native_slice
from ._v_gt_support import load_truth
from ._v_frc_core import calculate_frc, cutoff_from_curve

WINDOWS = (1, 3, 5, 7)

MAIN = ('S2', 'S1', 'S5', 'S4', 'B30_star', 'N1', 'N2')

def serial(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,Path):return str(x)
 raise TypeError(type(x).__name__)

def readcsv(path):
 with path.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))

def label(run):
 rid=run['run_id']; seed=int(re.search(r'/seed(\d+)$',rid).group(1)) if '/seed' in rid else 1
 if rid.startswith('b30_star'):ds='B30_star'
 elif rid.startswith('b30_N1'):ds='N1'
 elif rid.startswith('b30_N2'):ds='N2'
 elif rid.startswith('cc_S'):ds=rid.split('_')[1]
 elif rid.startswith('cc_O'):ds=rid.split('_')[1]+'_'+('120_MID' if 'd120' in rid else '182_LOW')
 else:ds='pilot_center' if 'center' in rid else 'pilot_offset'
 return ds,seed

def weights(src,dst,dxnew=.116):
 dx=float(np.median(np.diff(src)));a=.9*dx/dxnew;radius=18/a
 d=(dst[:,None]-src[None,:])/dx
 if not(np.all((dst-src[0])/dx>radius) and np.all((src[-1]-dst)/dx>radius)):
  raise ValueError('Insufficient original field for fixed antialias filter margin')
 inside=abs(d)<=radius;w=np.zeros_like(d)
 w[inside]=np.i0(8.6*np.sqrt(1-(d[inside]/radius)**2))/np.i0(8.6)
 w*=a*np.sinc(a*d);w/=w.sum(axis=1,keepdims=True)
 return w

def phasefield(unit):
 u=np.asarray(unit);off=float(np.angle(np.mean(u/np.maximum(abs(u),1e-30))))
 p=np.angle(u*np.exp(-1j*off))
 jumps=int((abs(np.diff(p,axis=0))>np.pi).sum()+(abs(np.diff(p,axis=1))>np.pi).sum())
 if jumps:p=np.asarray(unwrap_phase(p,rng=0))
 return p-p.mean(),dict(self_offset_rad=off,branch_jump_edges=jumps,unwrap_applied=bool(jumps))

def smooth(y,valid,width):
 y=np.asarray(y,float);v=np.asarray(valid,bool)&np.isfinite(y)
 if width==1:return y.copy(),v.copy()
 h=width//2;z=np.full(len(y),np.nan);ok=np.zeros(len(y),bool)
 for j in range(h,len(y)-h):
  sl=slice(j-h,j+h+1)
  if v[sl].all():z[j]=y[sl].mean();ok[j]=True
 return z,ok

def public_status(status):
 return {'valid_cutoff':'numerical_crossing','bound':'endpoint_bound',
         'no_sustained_crossing':'unresolved_crossing'}.get(status,'no_valid_crossing')

def gt_metrics(unit,truth_unit,mask,alpha=None):
 mask=np.asarray(mask,bool)&np.isfinite(unit)&np.isfinite(truth_unit)&(abs(unit)>1e-20)&(abs(truth_unit)>1e-20)
 rel=unit*np.conj(truth_unit);rel/=np.maximum(abs(rel),1e-30)
 if alpha is None:alpha=float(np.angle(np.mean(rel[mask])))
 e=np.angle(rel*np.exp(-1j*alpha));v=e[mask]
 return dict(rmse_circ_rad=float(np.sqrt(np.mean(v*v))),mae_circ_rad=float(np.mean(abs(v))),
             p95_abs_circ_rad=float(np.percentile(abs(v),95)),p99_abs_circ_rad=float(np.percentile(abs(v),99)),
             alpha_rad=alpha,metric_pixels=int(mask.sum()),mask_fraction=float(mask.mean())),e

def aligned_display(p,gt,mask):
 a=float(np.angle(np.mean(np.exp(1j*(p[mask]-gt[mask])))))
 d=p-a;d-=2*np.pi*np.round((np.mean(d[mask])-np.mean(gt[mask]))/(2*np.pi))
 return d

def all_crossings(f):
 result={};arrays={}
 for width in WINDOWS:
  y,v=smooth(f['signed'],f['valid'],width)
  c=cutoff_from_curve(f['freq_cycles_per_um'],y,f['halfbit_nominal'],v)
  key='raw' if width==1 else f'ma{width}'
  result[key]=dict(**c,public_status=public_status(c['status']),window_bins=width)
  arrays['frc_'+key]=y;arrays['frc_'+key+'_valid']=v
 return result,arrays

def stats(vals):
 v=np.array([x for x in vals if x is not None and np.isfinite(x)],float)
 return dict(n=len(v),median=float(np.median(v)) if len(v) else None,
             min=float(v.min()) if len(v) else None,max=float(v.max()) if len(v) else None,
             q25=float(np.percentile(v,25)) if len(v) else None,q75=float(np.percentile(v,75)) if len(v) else None,
             mean=float(v.mean()) if len(v) else None)

def selfcheck():
 for w in WINDOWS:
  z,v=smooth(np.ones(31),np.ones(31,bool),w);assert np.allclose(z[v],1)
  a=np.arange(31,dtype=float);z,v=smooth(a,np.ones(31,bool),w);assert np.allclose(z[v],a[v])
  mask=np.ones(31,bool);mask[15]=False;z,v=smooth(a,mask,w)
  assert not v[max(0,15-w//2):16+w//2].any()
 t=np.full(20,.3);f=np.arange(1,21,dtype=float)
 y=np.r_[np.full(8,.8),np.full(12,-.2)];v=np.ones(20,bool)
 c=cutoff_from_curve(f,y,t,v);assert c['status']=='valid_cutoff' and c['cutoff_frequency_cycles_per_um']==8.5
 assert cutoff_from_curve(f,np.ones(20),t,v)['status']=='bound'
 assert cutoff_from_curve(f,np.zeros(20),t,v)['status']=='all_below'
 gp=np.array([[3.13,-3.13],[.5,-.6]]);u=np.exp(1j*(gp+.7));m=np.ones(gp.shape,bool)
 g,e=gt_metrics(u,np.exp(1j*gp),m);assert g['rmse_circ_rad']<1e-14
 # Half-to-half FRC stays invariant under independent constant phase offsets.
 a=np.arange(64*64).reshape(64,64)/4096; b=np.cos(a*30)+a
 f1=calculate_frc(a,b,116);f2=calculate_frc(a+15,b-8,116)
 assert np.allclose(f1['signed'],f2['signed'],atol=1e-9,equal_nan=True)
