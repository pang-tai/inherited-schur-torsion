#!/usr/bin/env python3
"""Actual independent online branch timing (no offline P3 reference in timed path).
A preassigned added-DOF budget is read from the offline matching manifest.
Alternating run order and three repeats per material; one frozen KAN seed.
"""
from __future__ import annotations
import os,sys,argparse,json,time
from pathlib import Path
for s in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[s]='1'
import numpy as np,pandas as pd,torch
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from economical_enrichment_benchmark import (MultiCurvedP2,NestedBubbleFEM,HierarchicalP3FEM,distance_to_interface,
 tg,p2t,basis_grad,select,screening,highcost_screening,newton,local_solve,PACKAGE_ROOT)

def run_branch(p,model,method,target):
    t0=time.process_time()
    shape=int(round(float(p[6])));nt=16 if shape==2 else 12
    M=MultiCurvedP2(p,nt,1);H0=NestedBubbleFEM(M,nq=8,nmodes=0)
    band=distance_to_interface(H0.points.reshape(-1,2),p).reshape(H0.ne,-1)<=.10
    beta,sc,_=p2t.get_alpha(model,p)
    mq=float(tg.C.qfield(p).mean());up=tg.net_output(model,p,M.xy,mq,False).detach().numpy()
    B,_=basis_grad(M.xy,p,mode='signed',width=.75)
    A16=np.column_stack([up[M.free],(B/sc[1:,None]).T[M.free]]);v=A16@beta
    v=newton(H0,v);v=newton(H0,v)
    HF=HierarchicalP3FEM(M,nq=8)
    if method=='cheap':
        z,score,_=screening(HF,v,band,'diagonal')
        solver='chord'
    elif method=='reference':
        z,score,_=highcost_screening(HF,v,band)
        solver='newton'
    else:raise ValueError(method)
    marked=select(HF,score,int(target))
    FE=HierarchicalP3FEM(M,nq=8,marked=marked)
    x0=np.r_[v,np.zeros(FE.ndof-H0.ndof)]
    FE._cached_band=band
    x,meta=local_solve(FE,x0,solver,eps_local=.005)
    return dict(cpu=time.process_time()-t0,added_dof=FE.ndof-H0.ndof,certified=meta['certified'],
                local_relative_certificate=meta['local_relative_certificate'],updates=meta['updates'],nlu=meta['nlu'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--targets',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--seed',type=int,default=115)
    args=ap.parse_args()
    raw=pd.read_csv(args.targets)
    raw=raw[(raw.screen=='two-step')&(raw.local_solver=='newton')&(raw.seed==args.seed)]
    target={str(r.case):int(r.matched_target_dof) for _,r in raw.iterrows()}
    mats=pd.read_csv(PACKAGE_ROOT/'certified_results_dense/materials.csv')
    mod=tg.gs.DualKAN().double()
    mod.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{args.seed}.pt',map_location='cpu',weights_only=True));mod.eval()
    rows=[]
    with threadpool_limits(limits=1):
        for case,k in target.items():
            r=mats[mats.case==case].iloc[0]
            p=np.asarray(json.loads(r.params),float)
            for rep in range(args.repeats):
                order=['cheap','reference'] if rep%2==0 else ['reference','cheap']
                for method in order:
                    meta=run_branch(p,mod,method,k)
                    rows.append(dict(case=case,shape=int(r['shape']),seed=args.seed,repeat=rep,method=method,
                                     target_added_dof=k,**meta))
                pd.DataFrame(rows).to_csv(args.out,index=False)
                print(case,rep,[(z['method'],round(z['cpu'],3)) for z in rows[-2:]],flush=True)
    x=pd.DataFrame(rows)
    print('MATERIAL MEDIAN\n',x.groupby(['case','method']).cpu.median().unstack().to_string(),flush=True)
    print('method means medians\n',x.groupby('method').cpu.agg(['mean','median']),flush=True)
if __name__=='__main__':main()
