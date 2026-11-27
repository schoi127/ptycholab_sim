# Copied from evaluation_analysis/local_frc_study/20260923-064349/scripts/frc_core.py
"""Frozen, pure NumPy local FRC protocol; no reconstruction or data loading.

Phase input uses a signed real cross-spectrum, not an absolute correlation.
Complex-object input is supported as a separately labelled sensitivity. Input
sign, registration, and ROI selection are caller responsibilities. This module
never flips/conjugates images or selects an ROI to improve a result.
"""
from functools import lru_cache
import numpy as np

VERSION = 'local-frc/1.0.0'

def smooth3(a):
    a=np.asarray(a,float);ok=np.isfinite(a)
    return np.convolve(np.where(ok,a,0),np.ones(3),'same')/np.maximum(np.convolve(ok.astype(float),np.ones(3),'same'),1)

def halfbit(n):
    n=np.asarray(n,float);s=(np.sqrt(2)-1)/2;c=2*np.sqrt(s)
    with np.errstate(divide='ignore',invalid='ignore'):
        out=(s+(1+c)/np.sqrt(n))/(1+s+c/np.sqrt(n))
    return np.where(n>0,out,np.nan)

def window_1d(n,kind='hann',alpha=.25):
    if kind=='hann':return np.hanning(n)
    if kind in ('none','rectangular'):return np.ones(n)
    if kind!='tukey':raise ValueError(f'Unknown window: {kind}')
    x=np.linspace(0,1,n);w=np.ones(n)
    if alpha<=0:return w
    if alpha>=1:return np.hanning(n)
    left=x<alpha/2;right=x>1-alpha/2
    w[left]=.5*(1+np.cos(np.pi*(2*x[left]/alpha-1)))
    w[right]=.5*(1+np.cos(np.pi*(2*x[right]/alpha-2/alpha+1)))
    return w

@lru_cache(maxsize=32)
def _geometry(n,pixel_nm,nbins,nyquist_fraction):
    dx_um=float(pixel_nm)*.001
    q=np.fft.fftfreq(n,dx_um);radial=np.hypot(q[:,None],q[None,:])
    edges=np.linspace(0,nyquist_fraction/(2*dx_um),nbins+1)
    ridx=np.searchsorted(edges,radial.ravel(),side='right')-1
    keep=(ridx>=0)&(ridx<nbins);ri=ridx[keep]
    count=np.bincount(ri,minlength=nbins)
    return dict(edges=edges,freq=(edges[1:]+edges[:-1])/2,keep=keep,ri=ri,count=count)

def _cross_freq(f,d,j):
    return float(f[j-1]+(f[j]-f[j-1])*d[j-1]/(d[j-1]-d[j]))

def cutoff_from_curve(freq,y,threshold,valid,consecutive=3):
    """First supported signal segment, then first sustained downcrossing.

    Three consecutive valid above-threshold bins establish signal. A cutoff
    requires a preceding above/equal bin and three consecutive valid below
    bins, connected to that first signal segment without an invalid gap.
    Endpoint censoring is reported only when its last three bins are valid,
    above threshold, and connected to the supported start. All candidates
    and reentries are retained even when they are not the primary cutoff.
    """
    f=np.asarray(freq,float);y=np.asarray(y,float);t=np.asarray(threshold,float)
    valid=np.asarray(valid,bool)&np.isfinite(f)&np.isfinite(y)&np.isfinite(t)&(f>0)
    if not (f.shape==y.shape==t.shape==valid.shape):raise ValueError('Curve shapes differ')
    d=y-t;ids=np.flatnonzero(valid);n=len(f);k=int(consecutive)
    if k<1:raise ValueError('consecutive must be >=1')
    starts=[j for j in range(n-k+1) if valid[j:j+k].all() and (d[j:j+k]>0).all()]
    start=starts[0] if starts else None
    downs=[];ups=[]
    for j in range(1,n):
        if not valid[j-1:j+1].all():continue
        down=d[j-1]>=0 and d[j]<0
        up=d[j-1]<=0 and d[j]>0
        if not (down or up):continue
        sustained=bool(j+k<=n and valid[j:j+k].all() and ((d[j:j+k]<0).all() if down else (d[j:j+k]>0).all()))
        connected=bool(start is not None and j>=start+k and valid[start:j+k].all())
        fc=_cross_freq(f,d,j)
        row=dict(first_new_side_bin=j,previous_bin=j-1,frequency_cycles_per_um=fc,full_period_nm=1000/fc,
                 sustained=sustained,after_supported_start=bool(start is not None and j>=start+k),connected_to_first_supported_segment=connected)
        (downs if down else ups).append(row)
    accepted=[x for x in downs if x['sustained'] and x['connected_to_first_supported_segment']]
    chosen=accepted[0] if accepted else None
    last=int(ids[-1]) if len(ids) else None
    endpoint_ok=bool(start is not None and last is not None and last>=start+k-1 and
                     last-k+1>=0 and valid[last-k+1:last+1].all() and (d[last-k+1:last+1]>0).all() and valid[start:last+1].all())
    if len(ids)==0:status='insufficient_support'
    elif not (d[ids]>0).any():status='all_below'
    elif start is None:status='no_sustained_signal'
    elif chosen is not None:status='valid_cutoff'
    elif endpoint_ok:status='bound'
    else:status='no_sustained_crossing'
    # A bound is an endpoint-support statement about this curve, not a claim
    # that the underlying object has a physically validated finer resolution.
    later=[x for x in ups if chosen is not None and x['first_new_side_bin']>chosen['first_new_side_bin']]
    return dict(status=status,cutoff_frequency_cycles_per_um=chosen['frequency_cycles_per_um'] if chosen else None,
                full_period_nm=chosen['full_period_nm'] if chosen else None,
                half_pitch_nm=chosen['full_period_nm']/2 if chosen else None,
                bound_full_period_nm=float(1000/f[last]) if status=='bound' else None,
                bound_direction='finer_than_endpoint_under_FRC_assumptions' if status=='bound' else None,
                supported_start_bin=start,supported_start_frequency_cycles_per_um=float(f[start]) if start is not None else None,
                first_valid_bin=int(ids[0]) if len(ids) else None,last_valid_bin=last,valid_bin_count=len(ids),
                last_three_valid_above=endpoint_ok,downcrossing_candidates=downs,upcrossing_candidates=ups,reentries_after_primary_cutoff=later,
                nonmonotonic_after_cutoff=bool(later),sustained_reentry_after_cutoff=any(x['sustained'] for x in later),
                rule='first 3 contiguous valid above; first connected downcrossing with 3 contiguous valid below; no peak optimization')

def target_ring_summary(r,target_nm=930.0):
    q=1000/float(target_nm);e=r['ring_edges_cycles_per_um'];j=int(np.searchsorted(e,q,side='right')-1)
    if j<0 or j>=len(r['freq_cycles_per_um']):return dict(target_full_period_nm=float(target_nm),target_frequency_cycles_per_um=q,status='outside_computed_band')
    lo,hi=j-1,j+2;neighborhood=list(range(max(0,lo),min(len(r['signed']),hi)))
    nv=bool(lo>=0 and hi<=len(r['signed']) and r['valid'][lo:hi].all())
    s=r['signed'];tn=r['halfbit_nominal'];ts=r['halfbit_symmetry']
    return dict(target_full_period_nm=float(target_nm),target_frequency_cycles_per_um=q,status='valid' if r['valid'][j] else 'insufficient_ring_samples',
                bin_index=j,ring_low_cycles_per_um=float(e[j]),ring_high_cycles_per_um=float(e[j+1]),
                bin_center_cycles_per_um=float(r['freq_cycles_per_um'][j]),bin_center_full_period_nm=float(r['full_period_nm'][j]),
                nominal_ring_count=int(r['ring_count'][j]),frc_signed=float(s[j]),frc_signed_smooth3=float(r['signed_smooth3'][j]),
                halfbit_nominal=float(tn[j]),halfbit_symmetry=float(ts[j]),margin_nominal=float(s[j]-tn[j]),margin_symmetry=float(s[j]-ts[j]),
                neighborhood_bins=neighborhood,neighborhood_valid=nv,neighborhood_above_nominal=bool(nv and (s[lo:hi]>tn[lo:hi]).all()),
                neighborhood_above_symmetry=bool(nv and (s[lo:hi]>ts[lo:hi]).all()),
                neighborhood_min_margin_nominal=float(np.min(s[lo:hi]-tn[lo:hi])) if nv else None,
                neighborhood_min_margin_symmetry=float(np.min(s[lo:hi]-ts[lo:hi])) if nv else None,
                note='Unsmoothed primary value in edge-containing ring; adjacent-bin support is reported separately; no target interpolation')

def calculate_frc(a,b,pixel_nm,window='hann',nbins=65,nyquist_fraction=.99,min_ring_pixels=32,ignore_first_bins=2,tukey_alpha=.25,threshold_count='nominal'):
    """Return arrays, CSV-friendly ring rows, and complete cutoff diagnostics.

    a and b must be finite equal-sized squares (real phase or complex object).
    Each square's own mean is subtracted BEFORE the same separable window.
    No outside-ROI masking, padding, phase conjugation, normalization to truth,
    image rotation, or registration occurs here. Frequencies are cycles/um.
    """
    a=np.asarray(a);b=np.asarray(b)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[0]!=a.shape[1]:raise ValueError('Inputs must be equal square 2D arrays')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError('Inputs must be finite')
    if pixel_nm<=0 or nbins<3 or not 0<nyquist_fraction<=1:raise ValueError('Invalid physical sampling or rings')
    if threshold_count not in ('nominal','symmetry'):raise ValueError('threshold_count must be nominal or symmetry')
    dtype=np.complex128 if np.iscomplexobj(a) or np.iscomplexobj(b) else np.float64
    a=a.astype(dtype,copy=False);b=b.astype(dtype,copy=False);n=a.shape[0]
    g=_geometry(n,float(pixel_nm),int(nbins),float(nyquist_fraction));w1=window_1d(n,window,tukey_alpha);w=w1[:,None]*w1[None,:]
    A=np.fft.fft2((a-a.mean())*w).ravel()[g['keep']];B=np.fft.fft2((b-b.mean())*w).ravel()[g['keep']]
    cross=A*np.conj(B);ri=g['ri'];cnt=g['count']
    re=np.bincount(ri,weights=cross.real,minlength=nbins);im=np.bincount(ri,weights=cross.imag,minlength=nbins)
    p1=np.bincount(ri,weights=abs(A)**2,minlength=nbins);p2=np.bincount(ri,weights=abs(B)**2,minlength=nbins);den=np.sqrt(p1*p2)
    with np.errstate(invalid='ignore',divide='ignore'):
        signed=re/den;mag=np.hypot(re,im)/den
    valid=(cnt>=int(min_ring_pixels))&np.isfinite(signed)&(den>0);valid[:int(ignore_first_bins)]=False
    # Raw curves remain visible even for invalid bins; validity explicitly
    # determines inference. Smoothing averages finite raw curves, not zeros.
    sm=smooth3(signed);tn=halfbit(cnt);ts=halfbit(cnt/2)
    r=dict(version=VERSION,input_shape=list(a.shape),input_representation='complex_object' if dtype==np.complex128 else 'real_phase',pixel_nm=float(pixel_nm),roi_side_um=n*pixel_nm*.001,
           window=window,tukey_alpha=tukey_alpha if window=='tukey' else None,nbins=nbins,nyquist_fraction=nyquist_fraction,
           mean_a_real=float(a.mean().real),mean_a_imag=float(a.mean().imag),mean_b_real=float(b.mean().real),mean_b_imag=float(b.mean().imag),
           freq_cycles_per_um=g['freq'].copy(),full_period_nm=1000/g['freq'],ring_edges_cycles_per_um=g['edges'].copy(),ring_count=cnt.copy(),
           signed=signed,signed_smooth3=sm,magnitude=mag,halfbit_nominal=tn,halfbit_symmetry=ts,valid=valid,
           real_cross_sum=re,imag_cross_sum=im,power_a_sum=p1,power_b_sum=p2,denominator=den,
           threshold_count=threshold_count,primary=cutoff_from_curve(g['freq'],signed,tn if threshold_count=='nominal' else ts,valid),
           smooth3_aux=cutoff_from_curve(g['freq'],sm,tn,valid),symmetry_sensitivity=cutoff_from_curve(g['freq'],signed,ts,valid),
           symmetry_note='n/2 is a phase-image conjugate-symmetry sensitivity, not a complete Hann/mask effective-sample correction; complex input need not have Hermitian symmetry')
    r['target_930']=target_ring_summary(r)
    r['ring_rows']=[dict(bin_index=j,frequency_cycles_per_um=float(g['freq'][j]),full_period_nm=float(1000/g['freq'][j]),half_pitch_nm=float(500/g['freq'][j]),
                         ring_low_cycles_per_um=float(g['edges'][j]),ring_high_cycles_per_um=float(g['edges'][j+1]),nominal_ring_count=int(cnt[j]),valid=bool(valid[j]),
                         signed=float(signed[j]),signed_smooth3=float(sm[j]),magnitude=float(mag[j]),halfbit_nominal=float(tn[j]),halfbit_symmetry=float(ts[j]),
                         margin_nominal=float(signed[j]-tn[j]),margin_symmetry=float(signed[j]-ts[j]),
                         real_cross_sum=float(re[j]),imag_cross_sum=float(im[j]),power_a_sum=float(p1[j]),power_b_sum=float(p2[j]),denominator=float(den[j])) for j in range(nbins)]
    return r
