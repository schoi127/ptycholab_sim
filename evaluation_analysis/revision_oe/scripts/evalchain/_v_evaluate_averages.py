# Copied from evaluation_analysis/_workspace/analysis_final_reference_20260929/revision_2/scripts/evaluate_averages.py
import numpy as np
from skimage.restoration import unwrap_phase
from . import _v_evaluate_final as e

def unwrap_self(p,mask):
 unit=np.exp(1j*np.asarray(p,float));mask=np.asarray(mask,bool)
 origin=float(np.angle(np.mean(unit[mask])))
 wrapped=np.angle(unit*np.exp(-1j*origin))
 up=np.asarray(unwrap_phase(wrapped,wrap_around=False,rng=0),float)
 phase_equivalence=float(np.max(abs(np.exp(1j*up)-np.exp(1j*wrapped))))
 mean=float(np.mean(up[mask]));centered=up-mean
 jumps=int((abs(np.diff(wrapped,axis=0))>np.pi).sum()+(abs(np.diff(wrapped,axis=1))>np.pi).sum())
 return centered,dict(self_circular_origin_rad=origin,unwrapped_mask_mean_rad=mean,branch_jumps_before_unwrap=jumps,
  exp_i_unwrap_equivalence_max=phase_equivalence,mask_pixels=int(mask.sum()))

def frc_from_halves(a,b,pixel_nm):
 f=e.calculate_frc(a,b,pixel_nm);cuts={};arrays={}
 for key,width in [('raw',1),('ma3',3)]:
  y,v=e.smooth(f['signed'],f['valid'],width);c=e.cutoff_from_curve(f['freq_cycles_per_um'],y,f['halfbit_nominal'],v)
  cuts[key]={**c,'public_status':e.public_status(c['status'])};arrays['frc_'+key]=y;arrays['frc_'+key+'_valid']=v
 arrays.update(frc_frequency=f['freq_cycles_per_um'],threshold=f['halfbit_nominal'],frc_valid=arrays['frc_ma3_valid'])
 return f,cuts,arrays

def phase_metrics(p,gt,mask):
 g,error=e.gt_metrics(np.exp(1j*p),np.exp(1j*gt),mask)
 display=e.aligned_display(p,gt,mask)
 g['phase_pearson_r']=float(np.corrcoef(display[mask],gt[mask])[0,1]);g['gt_phase_std_rad']=float(gt[mask].std());g['recon_phase_std_rad']=float(p[mask].std())
 return g,error,display
