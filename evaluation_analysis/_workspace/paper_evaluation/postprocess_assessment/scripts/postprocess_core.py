"""Pure read-only source/phase-box/ROI helpers. Import never runs an evaluation."""
from pathlib import Path
import sys, os, json
sys.dont_write_bytecode = True
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np
import h5py
from scipy.ndimage import convolve1d, minimum_filter1d
from scipy.sparse import csr_matrix
HERE = Path(__file__).resolve().parents[1]
FINAL = HERE.parent
sys.path.insert(0, str(FINAL/'scripts'))
import evaluate_final as e
sys.path.insert(0, str(FINAL/'controls_and_averages/scripts'))
import evaluate_averages as avg
L_UM = 1.16


def kernel(pixel_um):
    h = int(np.ceil(L_UM/(2*pixel_um)+.5))
    j = np.arange(-h, h+1)
    w = np.maximum(0, np.minimum(L_UM/2, (j+.5)*pixel_um)-np.maximum(-L_UM/2, (j-.5)*pixel_um))/L_UM
    positive = w > 1e-13
    w = w[positive]
    assert np.allclose(w, w[::-1], atol=1e-12) and abs(w.sum()-1)<1e-10 and len(w)%2==1
    return w/w.sum()


def box(phase, pixel_um):
    w = kernel(pixel_um)
    return convolve1d(convolve1d(np.asarray(phase, float), w, axis=0, mode='constant', cval=0), w, axis=1, mode='constant', cval=0)


def box_support(valid, pixel_um):
    n = len(kernel(pixel_um))
    return minimum_filter1d(minimum_filter1d(np.asarray(valid, np.uint8), n, axis=0, mode='constant', cval=0), n, axis=1, mode='constant', cval=0).astype(bool)


def resample(a, wx, wz):
    """Sparse separable sums avoid the prior NumPy matmul warning path."""
    return np.asarray(csr_matrix(wx).dot(csr_matrix(wz).dot(a).T).T)


def support_resample(valid, wx, wz):
    bx = (abs(wx)>0).astype(float); bz = (abs(wz)>0).astype(float)
    count = resample(np.asarray(valid, float), bx, bz)
    needed = bz.sum(axis=1)[:, None]*bx.sum(axis=1)[None, :]
    return count >= needed-.1


def load_state(path, halo_um=3.2):
    """Saved object_crop plus original-canvas halo, physical axes in micrometres."""
    path = Path(path)
    before = path.stat()
    with h5py.File(path, 'r') as h:
        xall=h['object_x_m'][:]*1e6; zall=h['object_z_m'][:]*1e6
        xc=h['object_crop_x_m'][:]*1e6; zc=h['object_crop_z_m'][:]*1e6
        dx=float(np.median(np.diff(xall))); dz=float(np.median(np.diff(zall)))
        assert abs(dx-dz)<1e-9
        ix=int(np.argmin(abs(xall-xc[0]))); iz=int(np.argmin(abs(zall-zc[0])))
        margin=int(np.ceil(halo_um/dx))+2
        x0=max(0,ix-margin);x1=min(len(xall),ix+len(xc)+margin)
        z0=max(0,iz-margin);z1=min(len(zall),iz+len(zc)+margin)
        unit=h['object_real'][z0:z1,x0:x1].astype(float)+1j*h['object_imag'][z0:z1,x0:x1].astype(float)
        valid=np.isfinite(unit)&(abs(unit)>1e-20)
        unit=unit/np.maximum(abs(unit),1e-30)
        im=h['illumination_map'][:];illum=im[z0:z1,x0:x1].astype(float)/max(float(im.max()),1e-30)
        attrs={k:(v.item() if isinstance(v,np.generic) else v.decode() if isinstance(v,bytes) else v)for k,v in h.attrs.items() if np.ndim(v)==0}
    mask=valid&(illum>=.25)
    if not mask.any():mask=valid
    if not mask.any():raise ValueError('No finite nonzero saved complex phase')
    phase,unwrap=avg.unwrap_self(np.angle(unit),mask)
    after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    return dict(path=str(path),x_um=xall[x0:x1],z_um=zall[z0:z1],pixel_um=dx,unit=unit,phase=phase,valid=valid,illumination=illum,
                crop=(slice(iz-z0,iz-z0+len(zc)),slice(ix-x0,ix-x0+len(xc))),attrs=attrs,unwrap=unwrap,
                source_stat=dict(bytes=before.st_size,mtime_ns=before.st_mtime_ns),original_shape=(len(zall),len(xall)))


def save_native(state, destination):
    """Whole saved object_crop output, not a central analysis ROI or canvas padding."""
    sl=state['crop'];p=box(state['phase'],state['pixel_um']);supported=box_support(state['valid'],state['pixel_um'])
    Path(destination).parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination,before_phase=state['phase'][sl].astype(np.float32),processed_phase=p[sl].astype(np.float32),x_um=state['x_um'][sl[1]],z_um=state['z_um'][sl[0]],
                        mask=supported[sl],illumination=state['illumination'][sl].astype(np.float32),pixel_nm=state['pixel_um']*1000,
                        kernel_weights=kernel(state['pixel_um']),source_path=state['path'],physical_box_side_um=L_UM,
                        artifact_scope='full saved object_crop; original canvas halo used; computational padding excluded',
                        storage_dtype='float32 derived phase; all evaluation arithmetic float64')
    return dict(path=str(destination),source_path=state['path'],shape=list(p[sl].shape),pixel_nm=state['pixel_um']*1000,
                kernel_weights=kernel(state['pixel_um']).tolist(),kernel_sum=float(kernel(state['pixel_um']).sum()),
                coverage=float(supported[sl].mean()),source_stat=state['source_stat'],**state['unwrap'])


def prepare_roi(states, gt_path=None, forward_config_path=None, sampling='matched116', n=146, center=(0.,0.)):
    """states={'full':load_state(...), 'half1':..., 'half2':...}; GT is optional.

    Returns arrays containing before/after full and available halves, original
    and box GT, paired masks, physical axes and separate eligibility booleans.
    No phase registration, shift fit, contrast fit, FRC or metric is performed.
    """
    source=states.get('full',next(iter(states.values())))
    dx=.116 if sampling=='matched116'else source['pixel_um']
    if sampling!='matched116':
        cx=source['x_um'][np.argmin(abs(source['x_um']-center[0]))] if n%2 else center[0]
        cz=source['z_um'][np.argmin(abs(source['z_um']-center[1]))] if n%2 else center[1]
    else:cx,cz=center
    pad=len(kernel(dx))//2+1
    gx=cx+(np.arange(n+2*pad)-(n-1)/2-pad)*dx
    gz=cz+(np.arange(n+2*pad)-(n-1)/2-pad)*dx
    sl=(slice(pad,pad+n),slice(pad,pad+n));raw={};processed={};supports=[];gt=None;gtvalid=None;illum=None
    for role,state in states.items():
        if sampling=='matched116':
            wx=e.weights(state['x_um'],gx);wz=e.weights(state['z_um'],gz)
            unit=resample(state['unit'],wx,wz);valid=support_resample(state['valid'],wx,wz)
            il=resample(state['illumination'],wx,wz)
            phase,unwrap=avg.unwrap_self(np.angle(unit),valid&(il>=.25))
        else:
            ix=int(np.argmin(abs(state['x_um']-gx[0])));iz=int(np.argmin(abs(state['z_um']-gz[0])))
            if ix+len(gx)>len(state['x_um']) or iz+len(gz)>len(state['z_um']):raise ValueError('Native source lacks declared ROI and full box halo')
            if abs(state['x_um'][ix]-gx[0])>1e-7 or abs(state['z_um'][iz]-gz[0])>1e-7:raise ValueError('Native ROI does not lie on unchanged original grid')
            native_sl=(slice(iz,iz+len(gz)),slice(ix,ix+len(gx)))
            phase=state['phase'][native_sl];valid=state['valid'][native_sl];il=state['illumination'][native_sl]
        raw[role]=phase[sl];processed[role]=box(phase,dx)[sl];supports.append(box_support(valid,dx)[sl])
        if state is source:
            illum=il[sl]
            if gt_path and forward_config_path and Path(gt_path).exists() and Path(forward_config_path).exists():
                truth=e.load_truth(gt_path,state['x_um']*1e-6,state['z_um']*1e-6,forward_config_path)
                if sampling=='matched116':
                    tu=resample(np.exp(1j*np.nan_to_num(truth['phase'],nan=0)),wx,wz)
                    gtvalid=support_resample(truth['valid'],wx,wz)
                    gp=e.phasefield(tu)[0]
                else:
                    gtvalid=truth['valid'][native_sl];gp=e.phasefield(np.exp(1j*np.nan_to_num(truth['phase'][native_sl],nan=0)))[0]
                gt=gp[sl];gtfiltered=box(gp,dx)[sl];gt_filtered_valid=box_support(gtvalid,dx)[sl];gtvalid=gtvalid[sl]
    support=np.logical_and.reduce(supports);base_mask=(illum>=.25)&support
    result=dict(x_um=gx[pad:pad+n],z_um=gz[pad:pad+n],pixel_nm=np.array(dx*1000),illumination=illum,
                source_support=support,frc_mask=base_mask,frc_eligible=np.array(support.all()and base_mask.mean()>=.9),
                gt_phase=gt if gt is not None else np.full((n,n),np.nan),
                gt_filtered=gtfiltered if gt is not None else np.full((n,n),np.nan))
    result['mask']=base_mask&gtvalid if gt is not None else np.zeros((n,n),bool)
    result['mask_secondary']=result['mask']&gt_filtered_valid if gt is not None else np.zeros((n,n),bool)
    for role in raw:
        ownmean=float(raw[role][base_mask].mean())if base_mask.any()else float(raw[role].mean())
        result[role+'_before_unaligned']=raw[role]-ownmean
        result[role+'_after_unaligned']=processed[role]-ownmean
        result[role+'_before']=raw[role]-ownmean;result[role+'_after']=processed[role]-ownmean
    return result


def phase_metrics(phase, truth, mask):
    mask=np.asarray(mask,bool)&np.isfinite(phase)&np.isfinite(truth)
    if mask.sum()<8:return None,np.full(phase.shape,np.nan),phase
    g,error,display=avg.phase_metrics(phase,truth,mask)
    p=display[mask]-display[mask].mean();t=truth[mask]-truth[mask].mean()
    g['contrast_transfer_diagnostic']=float(np.dot(p,t)/np.dot(t,t))if np.dot(t,t)>1e-20 else None
    gradmask=minimum_filter1d(minimum_filter1d(mask.astype(np.uint8),3,axis=0,mode='constant'),3,axis=1,mode='constant').astype(bool)
    if gradmask.sum()>=8:
        pg=np.concatenate([x[gradmask]for x in np.gradient(display)]);tg=np.concatenate([x[gradmask]for x in np.gradient(truth)])
        g['gradient_correlation']=float(np.corrcoef(pg,tg)[0,1]);g['gradient_transfer_diagnostic']=float(np.dot(pg,tg)/np.dot(tg,tg))if np.dot(tg,tg)>1e-20 else None
    return g,error,display


def raw_frc(a,b,pixel_nm,eligible=True,common_band=True):
    fraction=.99*float(pixel_nm)/116 if common_band else .99
    f=e.calculate_frc(a,b,float(pixel_nm),nyquist_fraction=fraction)
    valid=f['valid'].copy()
    if not eligible:valid[:]=False
    c=e.cutoff_from_curve(f['freq_cycles_per_um'],f['signed'],f['halfbit_nominal'],valid)
    c['public_status']=e.public_status(c['status'])if eligible else'not_evaluable'
    return f,c,valid
