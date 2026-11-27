# Copied from evaluation_analysis/local_frc_study/20260923-064349/scripts/study_io.py
"""Read-only raw reconstruction loading and fixed, geometry-based ROI definitions."""
from pathlib import Path
import hashlib,json
import h5py
import numpy as np
from scipy.ndimage import gaussian_filter, fourier_shift
from skimage.registration import phase_cross_correlation
from skimage.restoration import unwrap_phase

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def native_slice(axis, first, count):
    start=int(np.argmin(abs(axis-first)))
    if not np.isclose(axis[start],first,rtol=0,atol=1e-12):raise ValueError('Native grid origin mismatch')
    return slice(start,start+count)

def load_triplet(run):
    """Common intersection of original illumination crops; no intensity-dependent ROI."""
    axes={}
    for role in ('full','even','odd'):
        with h5py.File(run[role]['path'],'r') as h:
            axes[role]=(h['object_crop_x_m'][:],h['object_crop_z_m'][:])
    x,z=axes['full'];dx=float(np.median(np.diff(x)))
    lo=max(a[0][0] for a in axes.values());hi=min(a[0][-1] for a in axes.values())
    zl=max(a[1][0] for a in axes.values());zh=min(a[1][-1] for a in axes.values())
    x=x[(x>=lo-1e-12)&(x<=hi+1e-12)];z=z[(z>=zl-1e-12)&(z<=zh+1e-12)]
    result={};sources=[]
    for role in ('full','even','odd'):
        spec=run[role];p=Path(spec['path'])
        with h5py.File(p,'r') as h:
            xx=h['object_x_m'][:];zz=h['object_z_m'][:]
            sx=native_slice(xx,x[0],len(x));sz=native_slice(zz,z[0],len(z))
            assert np.allclose(xx[sx],x,atol=1e-12,rtol=0)
            assert np.allclose(zz[sz],z,atol=1e-12,rtol=0)
            if spec['read_kind']=='h5_final':
                obj=h['object_real'][sz,sx].astype(float)+1j*h['object_imag'][sz,sx].astype(float)
            else:
                with np.load(spec['read_path']) as n:
                    obj=n['object_real'][sz,sx].astype(float)+1j*n['object_imag'][sz,sx].astype(float)
            result[role]=obj
            if role=='full':
                illumination=h['illumination_map'][sz,sx].astype(float)
                illumination/=illumination.max()
                scan_x=float(np.mean(h['position_tx_nom_m'][:]))*1e6
                scan_z=float(np.mean(h['position_tz_nom_m'][:]))*1e6
        sources.append(dict(role=role,path=str(p),read_path=spec['read_path'],iteration=run['common_iteration'],
                            bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns))
    assert abs(np.median(np.diff(z))/dx-1)<1e-8
    return dict(objects=result,x_m=x,z_m=z,pixel_nm=dx*1e9,illumination=illumination,
                scan_center_um=(scan_x,scan_z),sources=sources)

def phase_input(obj,mask):
    """One global circular phase; deterministic unwrapping if measured branch jumps exist."""
    offset=float(np.angle(np.mean(obj[mask]/np.maximum(abs(obj[mask]),1e-30))))
    aligned=obj*np.exp(-1j*offset);p=np.angle(aligned)
    ex=mask[:,1:]&mask[:,:-1];ez=mask[1:,:]&mask[:-1,:]
    jumps=int(np.sum((abs(np.diff(p,axis=1))>np.pi)&ex)+np.sum((abs(np.diff(p,axis=0))>np.pi)&ez))
    edges=int(ex.sum()+ez.sum())
    # Rule frozen before FRC: any measured branch jump within the valid field.
    if jumps:p=np.asarray(unwrap_phase(p,wrap_around=False,rng=0),float)
    p-=float(np.mean(p[mask]))
    return p,aligned,dict(circular_offset_rad=offset,branch_jump_edges=jumps,valid_neighbor_edges=edges,
                          branch_jump_fraction=jumps/max(edges,1),unwrap_applied=bool(jumps))

def prepare(data):
    mask=data['illumination']>=.25;phase={};objects={};meta={}
    for k,obj in data['objects'].items():phase[k],objects[k],meta[k]=phase_input(obj,mask)
    # Optional controlled sensitivity: one low-frequency whole-field shift, no GT.
    shape=phase['even'].shape;w=np.outer(np.hanning(shape[0]),np.hanning(shape[1]))
    def reg(a,b):
        aa=gaussian_filter(a,2);bb=gaussian_filter(b,2)
        aa=(aa-np.mean(aa[mask]))*mask*w;bb=(bb-np.mean(bb[mask]))*mask*w
        shift,err,phase_diff=phase_cross_correlation(aa,bb,upsample_factor=50,normalization=None)
        return np.asarray(shift,float)
    phase_shift=reg(phase['even'],phase['odd']);amp_shift=reg(abs(objects['even']),abs(objects['odd']))
    accept=bool(np.linalg.norm(phase_shift)<=1 and np.linalg.norm(phase_shift-amp_shift)<=.5)
    used=phase_shift if accept else np.zeros(2)
    moved=np.fft.ifftn(fourier_shift(np.fft.fftn(objects['odd']),used)) if accept else objects['odd'].copy()
    # One relative affine phase gauge estimated over the common field, not per ROI.
    rel=objects['even']*np.conj(moved);diff=np.angle(rel)
    diff=np.asarray(unwrap_phase(diff,wrap_around=False,rng=0),float)
    X,Z=np.meshgrid(data['x_m']*1e6,data['z_m']*1e6)
    weights=np.sqrt(np.maximum(data['illumination'][mask],0))
    design=np.column_stack([np.ones(mask.sum()),X[mask],Z[mask]])
    coeff=np.linalg.lstsq(design*weights[:,None],diff[mask]*weights,rcond=None)[0]
    adjusted=moved*np.exp(1j*(coeff[0]+coeff[1]*X+coeff[2]*Z))
    alignedphase,_,alignedmeta=phase_input(adjusted,mask)
    # For complex FRC, align a single constant inter-half phase; retain spatial error.
    complex_delta=float(np.angle(np.sum(objects['even'][mask]*np.conj(objects['odd'][mask]))))
    complex_odd=objects['odd']*np.exp(1j*complex_delta)
    return dict(phase=phase,objects=objects,aligned_odd_phase=alignedphase,complex_odd=complex_odd,
                metadata=dict(channels=meta,registration=dict(phase_shift_zx_px=phase_shift.tolist(),
                    amplitude_shift_zx_px=amp_shift.tolist(),shift_accepted=accept,applied_shift_zx_px=used.tolist(),
                    relative_affine_coeff_const_x_z_rad=coeff.tolist(),aligned_phase=alignedmeta),
                    complex_relative_constant_rad=complex_delta))

def fixed_rois(run,data):
    x=data['x_m']*1e6;z=data['z_m']*1e6;centers=[]
    cx,cz=data['scan_center_um']
    centers.append(('C','scan_center',cx,cz,None,(210,140,298)))
    if run.get('n_star'):
        radius=float(run['n_star'])*.930/(2*np.pi)
        sx=float(run['star_center_x_um']);sz=float(run['star_center_z_um'])
        for k,t in enumerate(np.arange(22.5,360,45)):
            centers.append((f'R{k}','star_930',sx+radius*np.cos(np.deg2rad(t)),sz+radius*np.sin(np.deg2rad(t)),float(t),(210,140)))
    result=[]
    for label,family,cx,cz,angle,sizes in centers:
        ix=int(np.argmin(abs(x-cx)));iz=int(np.argmin(abs(z-cz)))
        for n in sizes:
            ix0=ix-n//2;iz0=iz-n//2;ix1=ix0+n;iz1=iz0+n
            inside=bool(ix0>=0 and iz0>=0 and ix1<=len(x) and iz1<=len(z))
            row=dict(roi_id=f'{label}_{n}',family=family,size_px=n,requested_x_um=float(cx),requested_z_um=float(cz),angle_deg=angle,
                x_start=ix0,x_stop=ix1,z_start=iz0,z_stop=iz1,inside_common_grid=inside,side_um=n*data['pixel_nm']*.001,
                coverage25=None,eligible=False,status='outside_common_grid')
            if inside:
                roi=data['illumination'][iz0:iz1,ix0:ix1];coverage=float((roi>=.25).mean())
                row.update(center_x_um=float((x[ix0]+x[ix1-1])/2),center_z_um=float((z[iz0]+z[iz1-1])/2),
                           coverage25=coverage,eligible=coverage>=.90,status='eligible' if coverage>=.90 else 'illumination_below_90pct')
            result.append(row)
    return result

def crop(a,roi):return a[roi['z_start']:roi['z_stop'],roi['x_start']:roi['x_stop']]
