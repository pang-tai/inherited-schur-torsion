from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).resolve().parent/'certified_results_dense'
d=pd.read_csv(p/'results.csv')
cols=['dof','band','probe','online_cpu','cpu','iters','cert_rel']
d.groupby('method')[cols].mean().to_csv(p/'method_summary_recomputed.csv')
d.groupby(['shape','method'])[['dof','band','probe','online_cpu']].mean().to_csv(p/'geometry_summary_recomputed.csv')
a=d.groupby(['shape','case','method'])[['band','probe','online_cpu','dof']].mean().reset_index();rng=np.random.default_rng(12345);out=[]
for m,b in [('Density','DirectUniform'),('DWR_band','DirectUniform'),('Density','DirectInterface'),('DWR_band','DirectInterface'),('Density','DWR_band'),('CertifiedLow','DirectLow'),('OneNewton','KAN16_P2')]:
 for metric in ['band','probe','online_cpu','dof']:
  q=a.pivot(index=['shape','case'],columns='method',values=metric);v=q[m]-q[b];groups=[g.to_numpy() for _,g in v.groupby(level=0)];boot=np.concatenate([g[rng.integers(0,len(g),size=(10000,len(g)))] for g in groups],axis=1).mean(axis=1);lo,hi=np.quantile(boot,[.025,.975]);out.append(dict(method=m,baseline=b,metric=metric,mean=v.mean(),lo=lo,hi=hi,wins=int((v<0).sum()),n=len(v)))
pd.DataFrame(out).to_csv(p/'paired_bootstrap_recomputed.csv',index=False)
