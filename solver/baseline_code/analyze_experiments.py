#!/usr/bin/env python3
import numpy as np,pandas as pd,json
from pathlib import Path
root=Path(__file__).resolve().parent.parent; data=root/'data'
main=pd.read_csv(data/'main_18pairs_theta50_optimized.csv')
held=pd.read_csv(data/'heldout6_theta50_optimized.csv')
cold=pd.read_csv(data/'cold_online_heldout6_raw.csv')

def paired_stats(d,mark='total_charged_cpu'):
  p=d.pivot_table(index=['case','seed'],columns=['screen','local_solver'],values=[mark,'remaining_error_ratio'])
  t0=p[mark]['diagonal']['chord'];t1=p[mark]['two-step']['newton'];e0=p['remaining_error_ratio']['diagonal']['chord'];e1=p['remaining_error_ratio']['two-step']['newton']
  pair=pd.DataFrame({'case':[a for a,b in t0.index], 'seed':[b for a,b in t0.index], 'cpu_cheaper':t0.values,'cpu_baseline':t1.values,'saved_fraction':1-t0.values/t1.values,'error_cheaper':e0.values,'error_baseline':e1.values,'delta_error':e0.values-e1.values})
  mat=pair.groupby('case').agg({'saved_fraction':'mean','delta_error':'mean','cpu_cheaper':'mean','cpu_baseline':'mean'})
  rng=np.random.default_rng(20261125);bs=np.mean(mat.saved_fraction.values[rng.integers(0,len(mat),size=(20000,len(mat)))],axis=1)
  return dict(npairs=len(pair),nmaterials=len(mat),time_cheap=float(t0.mean()),time_baseline=float(t1.mean()),saving_material_mean=float(mat.saved_fraction.mean()),saving_ci95=np.quantile(bs,[.025,.975]).tolist(),wins=int((t0<t1).sum()),mean_error_cheap=float(e0.mean()),mean_error_baseline=float(e1.mean()),mean_error_delta=float((e0-e1).mean()),max_error_worsening=float((e0-e1).max()),per_material=mat.reset_index().to_dict('records'))

stats={'main':paired_stats(main),'heldout':paired_stats(held)}
# Independent cold timing: 3 repeats reduced to median of 6 material units.
pivot=cold.groupby(['case','method']).cpu.median().unstack()
saving=1-pivot.cheap/pivot.reference
rng=np.random.default_rng(20261125)
bs=np.mean(saving.values[rng.integers(0,len(saving),size=(20000,len(saving)))],axis=1)
stats['cold']={'materials':len(pivot),'repeats':3,'mean_paired_saving':float(saving.mean()),'ci95':np.quantile(bs,[.025,.975]).tolist(),'all_wins':int(sum(saving>0)),'cpu_mean_cheap':float(pivot.cheap.mean()),'cpu_mean_reference':float(pivot.reference.mean()),'per_material':pivot.assign(saving_fraction=saving).reset_index().to_dict('records')}
stats['validation']={'n':len(held),'coverage':int((held.measured_local_relative<=held.local_stress_cert+1e-12).sum()),'max_observed_local_relative':float(held.measured_local_relative.max()),'max_local_cert':float(held.local_stress_cert.max()),'max_cert_ratio':float(held.post_interval_ratio.max()),'min_cert_ratio':float(held.post_interval_ratio.min()),'full_interval_lower_zero':int((held.post_interval_lower<=1e-14).sum())}
stats['mechanism']={'screen_time_full':float(main[(main.screen=='two-step')&(main.local_solver=='newton')].screen_cpu.mean()),'screen_time_diagonal':float(main[(main.screen=='diagonal')&(main.local_solver=='chord')].screen_cpu.mean()),'local_cpu_reference':float(main[(main.screen=='two-step')&(main.local_solver=='newton')].local_solve_cpu.mean()),'local_cpu_chord':float(main[(main.screen=='two-step')&(main.local_solver=='chord')].local_solve_cpu.mean()),'mean_local_upd':float(main[(main.screen=='diagonal')&(main.local_solver=='chord')].local_updates.mean()),'mean_local_LU_chord':float(main[(main.screen=='diagonal')&(main.local_solver=='chord')].local_lu.mean()),'mean_local_LU_newton':float(main[(main.screen=='diagonal')&(main.local_solver=='newton')].local_lu.mean())}
for fn in ['sensitivity_theta25_optimized.csv','sensitivity_theta75_optimized.csv']:
 d=pd.read_csv(data/fn)
 stats[fn]=paired_stats(d)

out=data/'quantitative_summary.json';out.write_text(json.dumps(stats,indent=2,ensure_ascii=False))
for tag in ['main','heldout','cold','mechanism','validation','sensitivity_theta25_optimized.csv','sensitivity_theta75_optimized.csv']:
 x=stats[tag];print('\n',tag)
 for k,v in x.items():
  if k!='per_material':print(k,v)
