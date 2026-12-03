import numpy as np,pandas as pd
from pathlib import Path
P=Path(__file__).parent/'mixed_results'; d=pd.read_csv(P/'directions.csv');s=pd.read_csv(P/'staleness.csv');c=pd.read_csv(P/'compatibility.csv');cost=pd.read_csv(P/'cost.csv');assert len(d)==864 and len(s)==324 and len(cost)==6
keys=['seed','pool','shape','case','h'];d['delta_all_pp']=100*(d.stress_all_after-d.stress_all_before);d['delta_target_pp']=100*(d.stress_after-d.stress_before);d['after_all_pct']=100*d.stress_all_after;d['before_all_pct']=100*d.stress_all_before
raw=d[d.method=='raw'][keys+['delta_all_pp','delta_target_pp']].rename(columns={'delta_all_pp':'raw_delta_all','delta_target_pp':'raw_delta_target'});d=d.merge(raw,on=keys,validate='many_to_one');d['paired_all_pp']=d.delta_all_pp-d.raw_delta_all;d['paired_target_pp']=d.delta_target_pp-d.raw_delta_target
rng=np.random.default_rng(2411);res=[]
for (h,method),g in d.groupby(['h','method']):
 for shape in ['all',0,1,2]:
  v=g if shape=='all' else g[g['shape']==shape];v=v.groupby(['shape','case'])[['delta_all_pp','delta_target_pp','paired_all_pp','paired_target_pp','after_all_pct','before_all_pct']].mean().reset_index();b=[]
  for _,a in v.groupby('shape'):
   q=a.paired_all_pp.to_numpy();b.append(q[rng.integers(0,len(q),(10000,len(q)))].mean(1))
  lo,hi=np.quantile(np.mean(b,axis=0),[.025,.975]);res.append(dict(h=h,method=method,shape=shape,n_material=len(v),**v.select_dtypes('number').drop(columns=['shape','case']).mean().to_dict(),ci_lo=lo,ci_hi=hi,wins=int((v.paired_all_pp<0).sum())))
pd.DataFrame(res).to_csv(P/'summary.csv',index=False)
d.groupby(['seed','h','method'])[['delta_all_pp','delta_target_pp','paired_all_pp','paired_target_pp']].mean().to_csv(P/'seed_summary.csv')
s['delta_all_pp']=100*(s.stress_all_after-s.stress_all_before);s['delta_target_pp']=100*(s.stress_after-s.stress_before);s.groupby(['seed','step','method'])[['cos_cached','raw_slope','true_implicit_slope','delta_all_pp','delta_target_pp']].mean().to_csv(P/'stale_summary.csv')
cost['extra_all_ratio']=(cost.raw6_s+cost.implicit6_s)/cost.raw4_s;cost['extra_twin_ratio']=(cost.raw6_s+cost.implicit2_s)/cost.raw4_s;cost.to_csv(P/'cost_ratios.csv',index=False)
print('Overall');print(pd.DataFrame(res).query('shape=="all"').round(4).to_string(index=False));print('Geometry h=.005');print(pd.DataFrame(res).query('h==.005 and shape!="all"')[['method','shape','delta_all_pp','delta_target_pp','paired_all_pp','ci_lo','ci_hi']].round(3).to_string(index=False));print('compatibility');print(c.query('method=="compatible"').round(3).to_string(index=False));print('staleness');print(pd.read_csv(P/'stale_summary.csv').round(3).to_string(index=False));print('cost median',cost.median(numeric_only=True).to_dict())
