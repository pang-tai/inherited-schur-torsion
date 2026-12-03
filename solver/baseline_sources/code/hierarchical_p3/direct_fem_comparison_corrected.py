#!/usr/bin/env python3
"""Direct FEM baselines, post-corrected physical P3 gradient; no neural overhead.
Selection DOF targets are offline matched from density method. Validation ref does not enter marks.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import json,time
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from nested_enriched_tangent import NestedBubbleFEM, MultiCurvedP2, PACKAGE_ROOT, distance_to_interface
from hierarchical_p3_audit import HierarchicalP3FEM
from adaptive_p3_kan_budget_sweep_corrected import select, normerr
HERE=Path(__file__).resolve().parent

def compare_one(case,p,targets):
    shape=int(round(float(p[6]))); nt=16 if shape==2 else 12
    t0=time.process_time()
    M=MultiCurvedP2(p,nt,1);P2=NestedBubbleFEM(M,nq=8,nmodes=0)
    h0,meta_h=P2.solve(rtol=2e-11)
    direct_p2_cpu=time.process_time()-t0
    t0=time.process_time()
    FULL=HierarchicalP3FEM(M,nq=8)
    full0,meta_f=FULL.solve(rtol=2e-11)
    direct_p3_cpu=time.process_time()-t0
    band=distance_to_interface(P2.points.reshape(-1,2),p).reshape(P2.ne,-1)<=.1
    upad=np.r_[h0,np.zeros(FULL.ndof-P2.ndof)]
    fullsp=normerr(FULL,upad,FULL,full0,band)
    t0=time.process_time()
    cent=M.p1.xy[M.p1.tri].mean(axis=1)
    distances=distance_to_interface(cent,p)
    base_mark_cpu=time.process_time()-t0
    rows=[]
    for (seed,theta,target) in targets:
        t=time.process_time()
        marked=select(FULL,-distances,int(target))
        FEM=HierarchicalP3FEM(M,nq=8,marked=marked)
        initial=np.r_[h0,np.zeros(FEM.ndof-P2.ndof)]
        ul,ml=FEM.solve(initial,rtol=2e-10)
        local_cpu=time.process_time()-t
        err=normerr(FEM,ul,FULL,full0,band)
        rows.append(dict(case=case,seed=seed,theta=theta,shape=shape,target_added_dof=int(target),
                         actual_added_dof=int(FEM.ndof-P2.ndof),
                         remaining_error_ratio=err/max(fullsp,1e-30),
                         direct_p2_cpu=direct_p2_cpu,
                         direct_p3_cpu=direct_p3_cpu,
                         local_cpu=local_cpu,
                         full_direct_local_cpu=direct_p2_cpu+base_mark_cpu+local_cpu,
                         full_p3_direct_relres=meta_f['relres'],
                         local_relres=ml['relres']))
    return rows

def main():
    mets=pd.read_csv(PACKAGE_ROOT/'certified_results_dense/materials.csv')
    dat=pd.read_csv(HERE/'adaptive_p3_kan_budget_sweep_corrected.csv')
    base=dat[dat.strategy=='Stress-density']
    rows=[]
    with threadpool_limits(limits=1):
        for shape in range(3):
            for _,r in mets[mets['shape']==shape].head(2).iterrows():
                case=r['case'];p=np.asarray(json.loads(r['params']),float)
                targ=[(int(x.seed),float(x.theta),int(x.added_dof)) for _,x in base[base.case==case].iterrows()]
                rows+=compare_one(case,p,targ)
                pd.DataFrame(rows).to_csv(HERE/'direct_fem_comparison_corrected.csv',index=False)
                print('DONE',case,'N',len(rows),flush=True)
    x=pd.DataFrame(rows)
    print(x.groupby('theta')[['remaining_error_ratio','full_direct_local_cpu','direct_p3_cpu']].agg(['mean','median']).round(5).to_string(),flush=True)
if __name__=='__main__':main()
