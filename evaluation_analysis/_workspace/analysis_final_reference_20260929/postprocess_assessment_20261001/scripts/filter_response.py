#!/usr/bin/env python3
"""Analytic discrete response of the fixed postprocessing operator, not a forward simulation."""
from pathlib import Path
import os, json, csv
os.environ.setdefault('MPLCONFIGDIR','/tmp/ptycho_ma116_mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
L=1.16
def box_weights(dx):
    radius=int(np.ceil(L/(2*dx)+.5))
    offsets=np.arange(-radius,radius+1)
    w=np.maximum(0,np.minimum((offsets+.5)*dx,L/2)-np.maximum((offsets-.5)*dx,-L/2))/L
    take=w>1e-14
    return offsets[take],w[take]

def response(f,theta,dx):
    offsets,w=box_weights(dx)
    x=offsets*dx
    hx=np.sum(w*np.cos(2*np.pi*np.asarray(f)[...,None]*np.cos(theta)*x),axis=-1)
    hy=np.sum(w*np.cos(2*np.pi*np.asarray(f)[...,None]*np.sin(theta)*x),axis=-1)
    return hx*hy

rows=[];weights=[];fig,axs=plt.subplots(1,2,figsize=(11.5,4),layout='constrained')
for dx,label,style in [(.116,'116 nm','-'),(.05701225091028409,'57.012 nm','--')]:
    j,w=box_weights(dx)
    assert abs(w.sum()-1)<1e-12 and abs(np.sum(j*w))<1e-12
    for a,b in zip(j,w):weights.append(dict(pixel_nm=dx*1000,offset=int(a),weight=float(b)))
    f=np.linspace(0,.99/(2*.116),1001)
    for a,theta,color in [('axis',0,'#227a9d'),('diagonal',np.pi/4,'#ac6638')]:
        h=response(f,theta,dx)
        axs[0].plot(f,h,c=color,ls=style,label=f'{label} · {a}')
        axs[1].plot(f,abs(h),c=color,ls=style,label=f'{label} · {a}')
        for ff,hh in zip(f,h):rows.append(dict(kind='curve',pixel_nm=dx*1000,direction=a,
            frequency_cycles_per_um=float(ff),period_nm=1000/ff if ff else '',signed_response=float(hh),amplitude_response=float(abs(hh))))
        for period in [930,419.1670751457379]:
            hh=float(response(1000/period,theta,dx))
            rows.append(dict(kind='reference',pixel_nm=dx*1000,direction=a,
                frequency_cycles_per_um=1000/period,period_nm=period,signed_response=hh,amplitude_response=abs(hh)))
for i,ax in enumerate(axs):
    ax.axhline(0,color='.4',lw=.6)
    ax.axvline(1/L,c='.4',ls=':',lw=.8)
    ax.axvline(1000/930,c='#7c5688',ls=':',label='930 nm reference')
    ax.axvline(1000/419.1670751457379,c='#898321',ls=':',label='Legacy 419.2 nm reference')
    ax.set(xlabel='Spatial frequency (cycles/µm)',ylabel='Signed phase transfer'if i==0 else'Amplitude transfer',
        xlim=(0,f[-1]),ylim=(-.28,1.03)if i==0 else(0,1.03),title='Centered square average · 1.16 µm per side')
    ax.grid(alpha=.15);ax.text(-.1,1.04,f'({chr(97+i)})',transform=ax.transAxes,fontweight='bold')
    ax.legend(fontsize=7,loc='upper right')
fig.savefig(ROOT/'figures_supp/Filter_transfer_response.png',dpi=300,bbox_inches='tight')
fig.savefig(ROOT/'figures_supp/Filter_transfer_response.pdf',bbox_inches='tight')
plt.close(fig)
for name,data in [('filter_response.csv',rows),('filter_weights.csv',weights)]:
    with (ROOT/'tables'/name).open('w',newline='')as f:
        out=csv.DictWriter(f,fieldnames=list(data[0]));out.writeheader();out.writerows(data)
summary=dict(square_side_um=L,first_axis_zero_cycles_per_um=1/L,
    first_diagonal_zero_cycles_per_um=np.sqrt(2)/L,
    interpretation='Directional attenuation and sidelobes of the fixed postprocessing filter; not a resolution threshold or optical forward model.',
    centering='Pixel-area overlap yields a symmetric zero-centroid stencil. No fitted translation.',
    references=[r for r in rows if r['kind']=='reference'])
(ROOT/'reports/FILTER_RESPONSE.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
