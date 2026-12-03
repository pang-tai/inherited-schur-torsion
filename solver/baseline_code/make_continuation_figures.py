from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent.parent; out=root/'figures';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'figure.dpi':150,'savefig.dpi':260})
cold=pd.read_csv(root/'data/cold_online_heldout6_raw.csv');med=cold.groupby(['case','method']).cpu.median().unstack()
fig,ax=plt.subplots(figsize=(6.25,3.25));xx=np.arange(len(med));w=.35
ax.bar(xx-w/2,med['cheap'],width=w,label='Diagonal screening + reusable local tangent')
ax.bar(xx+w/2,med['reference'],width=w,label='Two global tangents + local Newton')
ax.set_xticks(xx);ax.set_xticklabels([s.replace('new_g','').replace('_','–') for s in med.index]);ax.set_ylabel('Complete online process CPU (s)');ax.set_xlabel('Held-out material field');ax.legend(frameon=False,loc='upper left');ax.set_ylim(0,max(med.max())*1.13)
fig.tight_layout();fig.savefig(out/'fig6_heldout_cold_cpu.png');plt.close(fig)

held=pd.read_csv(root/'data/heldout6_theta50_optimized.csv');base=held[(held.screen=='two-step')&(held.local_solver=='newton')].set_index('case');alt=held[(held.screen=='diagonal')&(held.local_solver=='chord')].set_index('case')
fig,ax=plt.subplots(figsize=(5.5,3.5));ax.scatter(base.total_charged_cpu,base.remaining_error_ratio,marker='o',label='Two-step + local Newton');ax.scatter(alt.total_charged_cpu,alt.remaining_error_ratio,marker='s',label='Low-cost + local chord')
for case in base.index:
 ax.plot([alt.loc[case,'total_charged_cpu'],base.loc[case,'total_charged_cpu']],[alt.loc[case,'remaining_error_ratio'],base.loc[case,'remaining_error_ratio']],alpha=.45,lw=.7)
ax.set_xlabel('Charged online process CPU (s)');ax.set_ylabel('Remaining interlevel stress-error ratio');ax.legend(frameon=False);fig.tight_layout();fig.savefig(out/'fig7_heldout_accuracy_cpu.png');plt.close(fig)

fig,ax=plt.subplots(figsize=(5.4,3.3));c=held.local_stress_cert.values;t=held.measured_local_relative.values
ax.scatter(c,t,s=16,alpha=.70,label='Independent converged local-space check (36 runs)')
a=np.geomspace(min(t.min(),c.min())*.75,max(t.max(),c.max())*1.25,60)
ax.plot(a,a,ls='--',lw=1,label='Equality')
ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Certified relative local stress-error bound');ax.set_ylabel('Observed relative local stress error');ax.legend(frameon=False,loc='upper left');fig.tight_layout();fig.savefig(out/'fig8_local_certificate_validation.png');plt.close(fig)
print('figures generated:',*[p.name for p in out.glob('*.png')])
