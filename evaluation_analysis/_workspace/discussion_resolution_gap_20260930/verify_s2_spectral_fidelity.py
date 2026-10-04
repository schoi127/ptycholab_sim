"""Post-analysis only: re-read saved original S2 H5, verify spectral fidelity.

No reconstruction or forward routines are executed. No previous file is
modified. All phase alignment is a single global constant. The diagnostic
residual cross spectrum uses unwrapped phase errors, with no spatial fitting.
"""
from pathlib import Path
import sys,os,json,csv
sys.dont_write_bytecode=True
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
ROOT=Path(os.environ.get('PTYCHO_PAPER_ROOT',Path(__file__).resolve().parents[2]))
FINAL=ROOT/'_workspace/analysis_final_reference_20260929'
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(FINAL/'scripts'))
import evaluate_final as e
import numpy as np
from frc_core import _geometry
inventory=json.loads((e.LEGACY/'metadata/run_inventory.json').read_text())['runs']
runs=[r for r in inventory if r['scope']=='primary_c03' and r['run_id'].startswith('cc_S2_offset_d120_mid/')]
grid=(np.arange(146)-72.5)*.116
rows=[];summaries=[];qa=[];source_stats={};halves=[];gtcurves=[];residualcurves=[]
for run in runs:
 seed=e.label(run)[1]
 for path in [run[k]['path'] for k in ('full','even','odd')]+[run['truth_path'],run['forward_config']]:
  p=Path(path);source_stats[path]=(p.stat().st_size,p.stat().st_mtime_ns)
 d=e.load_triplet(run)
 truth=e.load_truth(run['truth_path'],d['x_m'],d['z_m'],run['forward_config'])
 assert truth['valid'].all()
 wx=e.weights(d['x_m']*1e6,grid);wz=e.weights(d['z_m']*1e6,grid)
 def resamp(unit):
  # Explicit non-BLAS sum avoids platform floating-point warning flags.
  return np.einsum('ij,kj->ik',np.einsum('ij,jk->ik',wz,unit,optimize=False),wx,optimize=False)
 units={role:resamp(obj/np.maximum(abs(obj),1e-30)) for role,obj in d['objects'].items()}
 tu=resamp(np.exp(1j*truth['phase']));gt=e.phasefield(tu)[0]
 mask=resamp(d['illumination'])>=.25
 phase={role:e.aligned_display(e.phasefield(u)[0],gt,mask) for role,u in units.items()}
 with np.load(FINAL/f'arrays/S2_seed{seed}.npz') as old:
  for role,key in [('full','full_phase'),('even','half1_phase'),('odd','half2_phase')]:
   delta=float(np.max(abs(phase[role]-old[key])))
   assert delta<1e-9
   qa.append(dict(seed=seed,check=key,maximum_difference=delta,passed=True))
 f=e.calculate_frc(phase['even'],phase['odd'],116.)
 gf=e.calculate_frc(phase['full'],gt,116.)
 errs={role:phase[role]-gt for role in phase}
 assert all(np.max(abs(v))<np.pi for v in errs.values()),'Unwrapped residual not equal circular residual.'
 ef=e.calculate_frc(errs['even'],errs['odd'],116.)
 y,valid=e.smooth(f['signed'],f['valid'],3)
 cut=e.cutoff_from_curve(f['freq_cycles_per_um'],y,f['halfbit_nominal'],valid)
 error,_=e.gt_metrics(units['full'],tu,mask)
 # Exact ring-wise additive cross-spectrum decomposition, not a fitted model.
 geom=_geometry(146,116.,65,.99);w=np.outer(np.hanning(146),np.hanning(146))
 def fft(a):return np.fft.fft2((a-a.mean())*w).ravel()[geom['keep']]
 A=fft(phase['even']);B=fft(phase['odd']);G=fft(gt);E1=A-G;E2=B-G
 def rings(a):return np.bincount(geom['ri'],weights=a.real,minlength=65)
 D=np.sqrt(rings(abs(A)**2)*rings(abs(B)**2))
 terms=[rings(abs(G)**2)/D,rings(G*np.conj(E2))/D,rings(E1*np.conj(G))/D,rings(E1*np.conj(E2))/D]
 assert np.max(abs(sum(terms)-f['signed']))<1e-12
 target=[]
 for period in (930.,419.1670751457379):
  j=int(np.searchsorted(f['ring_edges_cycles_per_um'],1000/period)-1)
  target.append(dict(requested_period_nm=period,bin_index=j,ring_center_period_nm=float(f['full_period_nm'][j]),
                     half_FRC_raw=float(f['signed'][j]),half_FRC_ma3=float(y[j]),
                     GT_full_signed_correlation=float(gf['signed'][j]),
                     half_error_signed_correlation=float(ef['signed'][j]),
                     gt_power_over_cross_denominator=float(terms[0][j]),
                     GT_error2_cross_over_denominator=float(terms[1][j]),
                     error1_GT_cross_over_denominator=float(terms[2][j]),
                     error1_error2_cross_over_denominator=float(terms[3][j])))
 summaries.append(dict(seed=seed,frc_ma3_nm=cut['full_period_nm'],rmse_circ_rad=error['rmse_circ_rad'],
                       mae_circ_rad=error['mae_circ_rad'],max_unwrapped_error_rad=max(float(np.max(abs(v))) for v in errs.values()),targets=target))
 for j in range(65):
  rows.append(dict(seed=seed,bin_index=j,frequency_cycles_per_um=float(f['freq_cycles_per_um'][j]),
                   half_FRC_raw=float(f['signed'][j]),half_FRC_ma3=e.serial(y[j]) if valid[j] else None,valid_ma3=bool(valid[j]),
                   GT_full_signed_correlation=float(gf['signed'][j]),half_error_signed_correlation=float(ef['signed'][j]),
                   halfbit=float(f['halfbit_nominal'][j]),GT_power_contribution=float(terms[0][j]),
                   GT_error2_contribution=float(terms[1][j]),error1_GT_contribution=float(terms[2][j]),
                   error1_error2_contribution=float(terms[3][j])))
 halves.append((f,y,valid));gtcurves.append(gf['signed']);residualcurves.append(ef['signed'])
 print('seed',seed,json.dumps(summaries[-1]),flush=True)
f=halves[0][0];valid=np.logical_and.reduce([v[2] for v in halves]);yy=np.stack([v[1] for v in halves])
mu=np.full(65,np.nan);sd=mu.copy();mu[valid]=yy[:,valid].mean(axis=0);sd[valid]=yy[:,valid].std(axis=0,ddof=1)
c=e.cutoff_from_curve(f['freq_cycles_per_um'],mu,f['halfbit_nominal'],valid)
for path,before in source_stats.items():
 p=Path(path);assert before==(p.stat().st_size,p.stat().st_mtime_ns)
 qa.append(dict(check='source_unchanged',path=path,passed=True))
e.csvwrite(OUT/'s2_spectral_fidelity_curves.csv',rows)
e.writejson(OUT/'s2_original_verification.json',dict(summaries=summaries,seed_curve_mean_crossing=c,qa=qa,
 note='GT correlation and residual-error correlation are diagnostics; no half-bit threshold or resolution is assigned to either.'))
np.savez_compressed(OUT/'s2_spectral_fidelity_plot_data.npz',frequency=f['freq_cycles_per_um'],half_seed_curves=yy,half_curve_mean=mu,half_curve_sd=sd,valid=valid,GT_curves=np.array(gtcurves),error_curves=np.array(residualcurves),halfbit=f['halfbit_nominal'])
print('mean curve',c['full_period_nm'],'all QA passed',len(qa),flush=True)
