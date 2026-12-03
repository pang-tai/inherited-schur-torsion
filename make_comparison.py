"""Plot audited material-level timings, effectivities and actual errors."""
import os
os.environ.setdefault("MPLBACKEND","Agg")
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from argparse import ArgumentParser

parser = ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True, help="A new output directory")
output = parser.parse_args().out
output.mkdir(parents=True)

base=Path(__file__).resolve().parent
run=pd.read_csv(base/"data/main/runs.csv")
ok=run[(run.status=="ok") & (run.audit_status=="ok") &
       (run.interval_covered.astype(str)=="True") &
       (run.certificate_covers.astype(str)=="True") &
       (run.quadratic_covers.astype(str)=="True")].copy()
if ok.empty:
    raise SystemExit("No audited main runs available")
keys=["case","nt","eps","method","dof"]
metrics=["cpu","effectivity","actual_relative_error","rss_bytes"]
complete=ok.groupby(keys).filter(lambda g: len(g)==4)
plot=complete.groupby(keys,as_index=False)[metrics].median()
plot.to_csv(output/"material_medians.csv",index=False)
mpl.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"svg.fonttype":"none",
                     "font.size":8,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(2,3,figsize=(8.0,4.7),layout="constrained")
styles={"schur":("#1f5a78","o","Schur"),"chord":("#826d26","s","Chord"),
        "newton":("#a24d58","^","Newton"),"block_pcg":("#3d795d","D","Block PCG")}
for i, eps in enumerate((.005,.001)):
    sub=plot[plot.eps==eps]
    for j,(metric,label) in enumerate(zip(metrics,("Process CPU (s)","Bound / reference error","Actual relative error"))):
        ax=axes[i,j]
        for method,(color,mark,title) in styles.items():
            part=sub[sub.method==method].sort_values("dof")
            valid=part[part[metric]>0]
            ax.scatter(valid.dof,valid[metric],color=color,marker=mark,s=16,alpha=.74,
                       label=title if i==j==0 else None,linewidths=0)
        ax.set(xlabel="Full cubic DOFs",ylabel=label,yscale="log",xscale="log")
        ax.grid(which="major",axis="y",alpha=.18)
        ax.set_title(f"({chr(97+3*i+j)})  Target {eps:g}",loc="left")
for ax in axes[:,2]:
    eps=.005 if ax is axes[0,2] else .001
    ax.axhline(eps,color=".5",linewidth=.7,linestyle="--",zorder=0)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="outside upper center",frameon=False,ncol=4)
for ext in ("pdf","png"):
    fig.savefig(output/f"certified_comparison.{ext}",dpi=220)
