#!/usr/bin/env python3
"""Independent S2/S3 spectral validation from saved HDF5; no forward or retrieval."""
from pathlib import Path
import os,csv,json,sys
os.environ.setdefault('MPLCONFIGDIR','/tmp/ptycho_ma116_mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import postprocess_core as c
ROOT=Path(__file__).resolve().parents[1]
csvread=lambda p:list(csv.DictReader(p.open()))
def csvwrite(path,rows):
    with path.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def ring_index(f,period):
    return int(np.searchsorted(f['ring_edges_cycles_per_um'],1000/period)-1)

def main():
    manifest=[r for r in csvread(ROOT/'tables/reconstruction_input_inventory.csv') if r['dataset']in('S2','S3')and r['arm']=='A']
    (ROOT/'arrays_diagnostic').mkdir(exist_ok=True)
    store={};curve_rows=[];targets=[]
    for r in manifest:
        dataset=r['dataset'];seed=int(r['seed']);path=ROOT/'arrays_diagnostic'/f'{dataset}_seed{seed}.npz'
        if path.exists():
            with np.load(path)as z:a={k:z[k]for k in z.files}
        else:
            states={role:c.load_state(r[role+'_path'])for role in ['full','half1','half2']}
            a=c.prepare_roi(states,r['gt_path'],r['forward_config_path'])
            np.savez_compressed(path,**a)
        result={}
        for arm in ['before','after']:
            f,cut,v=c.raw_frc(a['half1_'+arm],a['half2_'+arm],116,bool(a['frc_eligible']))
            gt=c.e.calculate_frc(a['full_'+arm],a['gt_phase'],116)
            errors=[]
            for half in ['half1','half2']:
                _,err,_=c.phase_metrics(a[half+'_'+arm],a['gt_phase'],a['mask'])
                errors.append(err)
            residual=c.e.calculate_frc(errors[0],errors[1],116)
            result[arm]=dict(frc=f,cutoff=cut,valid=v,gt=gt,residual=residual)
        store[(dataset,seed)]=result
        for arm in ['before','after']:
            item=result[arm]; f=item['frc'];g=item['gt'];res=item['residual']
            for j in range(len(f['signed'])):
                before_power=result['before']['gt']['power_a_sum'][j]
                power=g['power_a_sum'][j]
                curve_rows.append(dict(dataset=dataset,seed=seed,processing=arm,bin_index=j,
                    frequency_cycles_per_um=float(f['freq_cycles_per_um'][j]),period_nm=float(f['full_period_nm'][j]),
                    raw_half_FRC=float(f['signed'][j]),halfbit=float(f['halfbit_nominal'][j]),valid=bool(item['valid'][j]),
                    full_GT_signed_correlation=float(g['signed'][j]),half_error_signed_correlation=float(res['signed'][j]),
                    full_ring_power=float(power),original_GT_ring_power=float(g['power_b_sum'][j]),
                    full_power_fraction_of_baseline=float(power/before_power)if before_power>0 else np.nan))
        print(dataset,seed,'spectra complete',flush=True)
    groups=[];summary=[]
    specs=[('S2',[1,2,3],'all3'),('S3',[2,4,5],'selected3'),('S3',[1,2,3,4,5],'all5')]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(3,3,figsize=(13,11),layout='constrained')
    for gi,(ds,seeds,label)in enumerate(specs):
        values=[store[(ds,s)]for s in seeds];base=values[0]['before']['frc'];freq=base['freq_cycles_per_um'];t=base['halfbit_nominal'];cuts={}
        for arm,color in [('before','#267e9c'),('after','#b16a39')]:
            valid=np.logical_and.reduce([v[arm]['valid']for v in values])
            yy=np.array([v[arm]['frc']['signed']for v in values]);mu=yy.mean(axis=0);sd=yy.std(axis=0,ddof=1)
            cuts[arm]=c.e.cutoff_from_curve(freq,mu,t,valid)
            cc=np.array([v[arm]['gt']['signed']for v in values]);cm=cc.mean(axis=0);cs=cc.std(axis=0,ddof=1)
            for j in range(65):
                groups.append(dict(dataset=ds,group=label,seeds=','.join(map(str,seeds)),processing=arm,bin_index=j,
                    frequency_cycles_per_um=float(freq[j]),FRC_mean=float(mu[j]),FRC_sample_sd=float(sd[j]),halfbit=float(t[j]),valid=bool(valid[j]),
                    full_GT_signed_mean=float(cm[j]),full_GT_signed_sample_sd=float(cs[j])))
            axs[gi,0].plot(freq,np.where(valid,mu,np.nan),c=color,label=arm,linewidth=1.7)
            axs[gi,0].fill_between(freq,np.where(valid,mu-sd,np.nan),np.where(valid,mu+sd,np.nan),color=color,alpha=.13)
            axs[gi,1].plot(freq,np.where(valid,cm,np.nan),c=color,label=arm,linewidth=1.7)
            axs[gi,1].fill_between(freq,np.where(valid,cm-cs,np.nan),np.where(valid,cm+cs,np.nan),color=color,alpha=.13)
        ratios=np.array([v['after']['gt']['power_a_sum']/v['before']['gt']['power_a_sum']for v in values])
        for rr in ratios:axs[gi,2].semilogy(freq,rr,color='#758795',alpha=.45,linewidth=.8)
        axs[gi,2].semilogy(freq,np.median(ratios,axis=0),c='#263d51',label='Seed median',linewidth=1.6)
        axs[gi,2].axhline(1,c='.45',ls='--',lw=.8,label='Unchanged power')
        axs[gi,0].plot(freq,t,c='.15',ls='--',label='Nominal half-bit')
        for j,ax in enumerate(axs[gi]):
            ax.axvline(1000/930,c='#915578',ls=':',lw=1,label='930 nm reference')
            ax.grid(alpha=.15);ax.set(xlim=(0,freq[-1]),xlabel='Spatial frequency (cycles/µm)')
            ax.set_title(f'{ds} {label} · '+['raw half FRC','full versus original GT','full-image power: after / before'][j])
            ax.text(-.12,1.07,f'({chr(97+gi*3+j)})',transform=ax.transAxes,fontweight='bold')
            if j<2:ax.axhline(0,c='.6',lw=.7);ax.set_ylim(-1.05,1.05)
            ax.set_ylabel(['Signed FRC','Signed spectral correlation','Ring power ratio'][j])
            ax.legend(loc='lower left'if j<2 else'upper right',fontsize=7,framealpha=1,facecolor='white')
        summary.append(dict(dataset=ds,group=label,seeds=seeds,cutoffs=cuts))
        refs=[('legacy419',419.1670751457379),('benchmark930',930)]
        for arm in ['before','after']:
            if cuts[arm]['full_period_nm']is not None:refs.append(('group_'+arm+'_crossing',cuts[arm]['full_period_nm']))
        for reference,period in refs:
            j=ring_index(base,period)
            if not 0<=j<65:continue
            for seed,v in zip(seeds,values):
                for arm in ['before','after']:
                    f=v[arm]['gt'];res=v[arm]['residual']
                    targets.append(dict(dataset=ds,group=label,seed=seed,processing=arm,reference=reference,
                        reference_period_nm=period,actual_ring_period_nm=float(f['full_period_nm'][j]),bin_index=j,
                        raw_half_FRC=float(v[arm]['frc']['signed'][j]),full_GT_signed_correlation=float(f['signed'][j]),
                        half_error_signed_correlation=float(res['signed'][j]),
                        full_power_fraction_of_baseline=float(f['power_a_sum'][j]/v['before']['gt']['power_a_sum'][j])))
    fig.savefig(ROOT/'figures_supp/S2_S3_spectral_validation.png',dpi=300,bbox_inches='tight')
    fig.savefig(ROOT/'figures_supp/S2_S3_spectral_validation.pdf',bbox_inches='tight');plt.close(fig)
    csvwrite(ROOT/'tables/spectral_validation_curves.csv',curve_rows)
    csvwrite(ROOT/'tables/spectral_validation_group_curves.csv',groups)
    csvwrite(ROOT/'tables/spectral_validation_targets.csv',targets)
    c.e.writejson(ROOT/'reports/SPECTRAL_VALIDATION.json',dict(groups=summary,
        interpretation='No GT half-bit cutoff or GT resolution is assigned. Raw GT spectral correlation and power retention validate the half-data FRC interpretation.',
        inputs='Existing S2/S3 A reconstructions, same postprocess_core fixed protocol; not additional independent observations.',
        residual='Circular half-to-GT phase errors after one constant each; no per-frequency alignment or gain fit.'))
    print('Spectral validation complete.',flush=True)
if __name__=='__main__':main()
