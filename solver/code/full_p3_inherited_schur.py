#!/usr/bin/env python3
"""Certified full-P3 chord solver with inherited coarse tangent factorization.

The P2 Newton step's final factorization K_h(x_ref) is reused as the active
P2 block of K_H(x_ref).  All cubic edge/bubble modes are handled through the
inactive Schur complement.  The same block solve supplies a computable upper
bound for the full-P3 residual dual norm; no full-P3 sparse LU is used online.
"""
from __future__ import annotations
import os,sys,json,time,argparse
from types import SimpleNamespace
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd,torch
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent;BASE=HERE.parent/'baseline_code';sys.path.insert(0,str(BASE))
from economical_enrichment_benchmark import (MultiCurvedP2,NestedBubbleFEM,HierarchicalP3FEM,
 distance_to_interface,tg,p2t,basis_grad,newton,PACKAGE_ROOT)
from full_p3_schur_reusable_tangent import (element_tangent_matrices,assemble_blocks,CertifiedBlockSchur,
 solve_schur_chord,solve_full_newton,solve_full_chord)
from scipy.sparse.linalg import splu

def coarse_two_steps_retain_factor(H0,x):
    """Two P2 Newton steps; retain K_h(x_ref) factor from the second step."""
    x=x.copy();t=time.process_time();x_ref=None;lu_ref=None;K_ref=None;backtracks=0
    for k in range(2):
        E,r,K=H0.evaluate(x,True);lu=splu(K.tocsc())
        if k==1:x_ref=x.copy();lu_ref=lu;K_ref=K
        p=lu.solve(r);slope=float(r@p);a=1.
        for bt in range(40):
            En,_=H0.evaluate(x-a*p,False)
            if En<=E-1e-4*a*slope+1e-14:break
            a*=.5;backtracks+=1
        else:raise RuntimeError('coarse Armijo failure')
        x-=a*p
    return x,x_ref,lu_ref,K_ref,dict(cpu=time.process_time()-t,backtracks=backtracks)

def prepare(case,p,seed,mesh_nt=None, *, nq=8, delta=.10, initial="kan"):
    sh=int(round(p[6]));nt=mesh_nt if mesh_nt is not None else (16 if sh==2 else 12)
    t=time.process_time();M=MultiCurvedP2(p,nt,1);H0=NestedBubbleFEM(M,nq=nq,nmodes=0)
    band=distance_to_interface(H0.points.reshape(-1,2),p).reshape(H0.ne,-1)<=delta
    if initial == "zero":
        xinit=np.zeros(H0.ndof)
    else:
        model=tg.gs.DualKAN().double();model.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt',map_location='cpu',weights_only=True));model.eval()
        beta,sc,_=p2t.get_alpha(model,p);mq=float(tg.C.qfield(p).mean());up=tg.net_output(model,p,M.xy,mq,False).detach().numpy();B,_=basis_grad(M.xy,p,mode='signed',width=.75)
        A16=np.column_stack([up[M.free],(B/sc[1:,None]).T[M.free]]);xinit=A16@beta
    prep_net_mesh=time.process_time()-t
    x2,xref,lu_ref,K_ref,coarse_meta=coarse_two_steps_retain_factor(H0,xinit)
    t_hf=time.process_time();HF=HierarchicalP3FEM(M,nq=nq);prep_net_mesh+=time.process_time()-t_hf
    x0=np.r_[x2,np.zeros(HF.ndof-H0.ndof)];xref_full=np.r_[xref,np.zeros(HF.ndof-H0.ndof)]
    return M,H0,HF,band,x0,xref_full,lu_ref,K_ref,prep_net_mesh,coarse_meta

def run_case(case,p,seed,eps=5e-3,mesh_nt=None,repeats=3,eta=.1,maxit=600):
    M,H0,HF,band,x0,xref_full,lu_ref,K_ref,prep_net,coarse_meta=prepare(case,p,seed,mesh_nt)
    # Full-P3 and coarse certificates share the same inherited tangent constant.
    _,c0=element_tangent_matrices(HF,xref_full)
    rh=H0.evaluate(x0[:H0.ndof],False)[1]
    b_h=np.sqrt(max(c0*float(rh@lu_ref.solve(rh)),0.)/H0.qmin)
    # Offline reference equilibrium, excluded from all timings.
    uh_star,coarse_ref=H0.solve(rtol=2e-11);uH,refmeta=HF.solve(x0,rtol=2e-11)
    if not coarse_ref["converged"] or not refmeta["converged"]:
        raise RuntimeError("Offline reference did not converge")
    baseP2=np.r_[uh_star,np.zeros(HF.ndof-H0.ndof)]
    # The active set is exactly P2: its tangent factorization is inherited from the second P2 Newton step.
    # Active P2 restriction is a lightweight DOF view; never rebuild a local P3 FE instance.
    t_fl=time.process_time()
    active_dofs=np.concatenate((H0.dofs,-np.ones((H0.ne,4),dtype=int)),axis=1)
    FL=SimpleNamespace(dofs=active_dofs,ndof=H0.ndof)
    fl_setup_cpu=time.process_time()-t_fl
    assert FL.ndof==H0.ndof
    rows=[]
    for rep in range(repeats):
        order=['schur','newton','chord'] if rep%2==0 else ['chord','newton','schur']
        for method in order:
            if method=='schur':
                solver=CertifiedBlockSchur(HF,FL,xref_full,eta=eta,maxit=maxit,lower_mode='actual',preconditioner='fullL',inherited_lu=lu_ref,inherited_Aaa=K_ref)
                # Verify inherited active block is exactly the P2 tangent used in the coarse step.
                # Strict independent active-block restriction check (offline QA only, not charged).
                Kfull_QA=HF.evaluate(xref_full,True)[2].tocsr()
                Ka_check=Kfull_QA[solver.active_idx,:][:,solver.active_idx]
                diff=(Ka_check-K_ref).tocoo();maxdiff=float(np.max(np.abs(diff.data))) if diff.nnz else 0.
                if maxdiff>2e-8:raise RuntimeError(f'inherited active tangent mismatch {maxdiff}')
                if not solver.inherited_factor or solver.lu_a is not lu_ref:
                    raise RuntimeError('Active tangent factor was not actually inherited')
                t=time.process_time();xs,ms=solve_schur_chord(HF,solver,x0,band,eps=eps);solve_cpu=time.process_time()-t
                setup=fl_setup_cpu+solver.block_assembly_cpu+solver.factor_prec_cpu+solver.factor_active_cpu
                branch=setup+solve_cpu
                K0full=HF.evaluate(xref_full,True)[2].tocsc();luK0=splu(K0full);rf=HF.evaluate(xs,False)[1]
                exact_dual=float(rf@luK0.solve(rf));exact_B=np.sqrt(max(c0*exact_dual,0.)/HF.qmin)
                if ms['B']+1e-9<exact_B:raise RuntimeError(f'Schur upper bound failed: {ms["B"]} < {exact_B}')
                out=dict(x=xs,exact_B=exact_B,branch_cpu=branch,setup_cpu=setup,solve_cpu=solve_cpu,iterations=ms['iterations'],
                    pcg_total=ms['pcg_total'],certificate=ms['certificate'],B=ms['B'],
                    block_assembly_cpu=solver.block_assembly_cpu,preconditioner_factor_cpu=solver.factor_prec_cpu,local_fe_setup_cpu=fl_setup_cpu,
                    active_factor_reused=True,active_tangent_diff=maxdiff)
            elif method=='newton':
                t=time.process_time();xn,mn=solve_full_newton(HF,x0,band,eps=eps,xref=xref_full);branch=time.process_time()-t
                out=dict(x=xn,exact_B=np.nan,branch_cpu=branch,setup_cpu=np.nan,solve_cpu=mn['cpu'],iterations=mn['iterations'],
                    pcg_total=0,certificate=mn['certificate'],B=mn['B'],block_assembly_cpu=np.nan,
                    preconditioner_factor_cpu=np.nan,active_factor_reused=False,active_tangent_diff=np.nan)
            else:
                t=time.process_time();xc,mc=solve_full_chord(HF,x0,band,eps=eps,xref=xref_full);branch=time.process_time()-t
                out=dict(x=xc,exact_B=np.nan,branch_cpu=branch,setup_cpu=np.nan,solve_cpu=mc['cpu'],iterations=mc['iterations'],
                    pcg_total=0,certificate=mc['certificate'],B=mc['B'],block_assembly_cpu=np.nan,
                    preconditioner_factor_cpu=np.nan,active_factor_reused=False,active_tangent_diff=np.nan)
            out.update(method=method,repeat=rep);rows.append(out)
    final=[]
    for method in ('schur','newton','chord'):
        q=[r for r in rows if r['method']==method];x=q[-1]['x'];B=q[-1]['B'];eta_h=HF.stress_norm(x0-x,band)
        lo=max(0.,eta_h-B-b_h);hi=eta_h+B+b_h;true=HF.stress_norm(baseP2-uH,band)
        branch=float(np.median([r['branch_cpu'] for r in q]));charged=prep_net+coarse_meta['cpu']+branch
        if method=='schur':charged+=0. # no additional P2 tangent factorization; it is included in coarse_meta
        final.append(dict(case=case,shape=int(round(p[6])),seed=seed,mesh_nt=mesh_nt or (16 if int(round(p[6]))==2 else 12),
            full_p3_dof=HF.ndof,p2_dof=H0.ndof,method=method,repeats=repeats,prep_net_mesh_cpu=prep_net,
            coarse_two_step_cpu=coarse_meta['cpu'],branch_cpu=branch,charged_total_cpu=charged,
            schur_setup_cpu=float(np.median([r['setup_cpu'] for r in q if np.isfinite(r['setup_cpu'])])) if method=='schur' else np.nan,
            block_assembly_cpu=float(np.median([r['block_assembly_cpu'] for r in q if np.isfinite(r['block_assembly_cpu'])])) if method=='schur' else np.nan,
            preconditioner_factor_cpu=float(np.median([r['preconditioner_factor_cpu'] for r in q if np.isfinite(r['preconditioner_factor_cpu'])])) if method=='schur' else np.nan,
            nonlinear_iterations=float(np.median([r['iterations'] for r in q])),pcg_iterations=float(np.median([r['pcg_total'] for r in q])),
            relative_stress_certificate=q[-1]['certificate'],full_p3_residual_bound=B,coarse_algebraic_bound=b_h,
            interlevel_estimator=eta_h,interlevel_lower=lo,interlevel_upper=hi,interlevel_width=hi-lo,
            true_interlevel_error=true,interlevel_covered=lo-1e-10<=true<=hi+1e-10,
            error_to_full_p3_reference=HF.stress_norm(x-uH,band),exact_residual_certificate_B=q[-1].get('exact_B',np.nan),reference_cpu_offline=refmeta['cpu_s'],
            inherited_active_factorization=(method=='schur'),active_tangent_maxdiff=q[-1].get('active_tangent_diff',np.nan),local_fe_setup_cpu=fl_setup_cpu if method=='schur' else np.nan))
    return final

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--offset',type=int,default=2);ap.add_argument('--materials-per-shape',type=int,default=2)
    ap.add_argument('--only-case',default='');ap.add_argument('--seed',type=int,default=115);ap.add_argument('--mesh-nt',type=int,default=0)
    ap.add_argument('--eps',type=float,default=5e-3);ap.add_argument('--eta',type=float,default=.1);ap.add_argument('--maxit',type=int,default=600)
    ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--out',required=True);a=ap.parse_args()
    mats=pd.read_csv(PACKAGE_ROOT/'certified_results_dense/materials.csv');rows=[]
    with threadpool_limits(limits=1):
      for sh in range(3):
        for _,r in mats[mats['shape']==sh].iloc[a.offset:a.offset+a.materials_per_shape].iterrows():
          case=str(r.case)
          if a.only_case and case!=a.only_case:continue
          p=np.asarray(json.loads(r.params),float);rr=run_case(case,p,a.seed,a.eps,a.mesh_nt or None,a.repeats,a.eta,a.maxit)
          rows.extend(rr);pd.DataFrame(rows).to_csv(a.out,index=False)
          print(case,[(x['method'],round(x['charged_total_cpu'],3),x['nonlinear_iterations'],x['pcg_iterations'],round(x['relative_stress_certificate'],5),round(x['interlevel_width'],6),x['interlevel_covered']) for x in rr],flush=True)
    print(pd.DataFrame(rows).groupby('method')[['charged_total_cpu','branch_cpu','pcg_iterations','error_to_full_p3_reference','interlevel_width','interlevel_covered']].mean().round(6))
if __name__=='__main__':main()
