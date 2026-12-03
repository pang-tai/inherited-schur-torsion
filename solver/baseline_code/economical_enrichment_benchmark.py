#!/usr/bin/env python3
"""Independent, real FEM benchmark: inexpensive P3 stress screening + one-factor local solves.
Original P2-P3 two-sided theorem is unchanged. Screenings are candidate selectors ONLY.
All comparisons use the exact same P2 nonlinear iterate and phase-fitted curved geometry.
Reference full-P3 solution is OFFLINE and not charged to online methods.
"""
from __future__ import annotations
import os,sys, argparse,time,json
from pathlib import Path
for s in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[s]='1'
import numpy as np,pandas as pd,torch
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
SRC=Path(os.environ.get('IKAN_HIER_CODE', str(HERE.parent/'baseline_sources/code/hierarchical_p3')))
if 'IKAN_PACKAGE_ROOT' not in os.environ:
    os.environ['IKAN_PACKAGE_ROOT']=str(SRC/'InterfaceKAN_Certified_Tangent_Adaptive_Package')
sys.path.insert(0,str(SRC))
from nested_enriched_tangent import MultiCurvedP2,NestedBubbleFEM,distance_to_interface,cert_bound,PACKAGE_ROOT
from hierarchical_p3_audit import HierarchicalP3FEM
from adaptive_p3_kan_budget_sweep_corrected import tg,p2t,basis_grad,newton,normerr,budget,select

def stress_density(FE,z,band):
    s=FE.stress_field(z)
    return np.sum(FE.weights*band*np.sum(s*s,axis=-1),axis=1)

def screening(FE,v,band,kind):
    """No full-space sparse tangent assembly, no full P3 LU factorization.
    Patch uses a 4x4 local enriched tangent for each curved element.
    Both ignore P2-enrichment coupling and are not certified approximations.
    """
    start=time.process_time(); n0=FE.np2
    trial=np.r_[v,np.zeros(FE.ndof-n0)]
    _,r=FE.evaluate(trial,False)
    loc=FE._local_values(trial)
    g=np.einsum('ei,eqic->eqc',loc,FE.D)
    rho=np.linalg.norm(g,axis=2);q=FE.q;ll=FE.lam
    H=(q+ll*q*q*rho)[:,:,None,None]*np.eye(2)[None,None]
    H+=(ll*q*q/np.maximum(rho,1e-14))[:,:,None,None]*g[:,:,:,None]*g[:,:,None,:]
    D=FE.D[:,:,6:,:];w=FE.weights
    z=np.zeros(FE.ndof)
    if kind=='diagonal':
        local_diag=np.einsum('eq,eqia,eqab,eqib->ei',w,D,H,D,optimize=True)
        out=np.zeros(FE.ndof)
        ij=FE.dofs[:,6:];valid=ij>=0
        np.add.at(out,ij[valid],local_diag[valid])
        z[n0:]=r[n0:]/np.maximum(out[n0:],1e-20)
    elif kind=='patch':
        # Additive element-block Schwarz; residual partition by number of incident patches.
        K=np.einsum('eq,eqia,eqab,eqjb->eij',w,D,H,D,optimize=True)
        ij=FE.dofs[:,6:];valid=ij>=0
        cnt=np.bincount(ij[valid],minlength=FE.ndof).astype(float)
        rp=np.zeros(ij.shape)
        rp[valid]=r[ij[valid]]/np.maximum(cnt[ij[valid]],1.)
        # All element-local modes are active in the full P3 screening map.
        zl=np.linalg.solve(K,rp[...,None]).squeeze(-1)
        np.add.at(z,ij[valid],zl[valid])
        z[n0:]/=np.maximum(cnt[n0:],1.)
    else:raise ValueError(kind)
    return z,stress_density(FE,z,band),time.process_time()-start

def highcost_screening(FE,v,band):
    t=time.process_time();vv=np.r_[v,np.zeros(FE.ndof-FE.np2)]
    _,r,K=FE.evaluate(vv,True);z1=splu(K.tocsc()).solve(r);vv1=vv-z1
    _,r1,K1=FE.evaluate(vv1,True);z2=splu(K1.tocsc()).solve(r1)
    z=z1+z2
    return z,stress_density(FE,z,band),time.process_time()-t

def full_embed(local_fe,full_fe,x):
    vf=np.zeros(full_fe.ndof);valid=local_fe.dofs>=0
    vf[full_fe.dofs[valid]]=x[local_fe.dofs[valid]]
    return vf

def local_solve(FE,x0,method,rtol=2e-10,maxiter=36,eps_local=.005):
    """Two optimized comparable solvers, identical first tangent and stop rule.

    Assemble/refactorize a later Newton tangent ONLY if the initial-factor
    certificate has failed at the current iterate. This prevents an artificial
    timing advantage from an unnecessary Hessian assembly at termination.
    """
    start=time.process_time();x=x0.copy();nlu=1
    f0=max(np.linalg.norm(FE.evaluate(np.zeros(FE.ndof),False)[1]),1e-14)
    E0,r0,K0=FE.evaluate(x,True)
    lu0=splu(K0.tocsc())
    loc=FE._local_values(x0);g=np.einsum('ei,eqic->eqc',loc,FE.D)
    strain=np.linalg.norm(g,axis=2)
    c0=float(np.max(1.+2.*FE.lam*FE.q*strain))
    hist=[];nback=0;cert_bound_local=np.nan;cert_ratio=np.nan
    for it in range(maxiter+1):
        if it==0: E,r=E0,r0
        else: E,r=FE.evaluate(x,False)
        rel=np.linalg.norm(r)/f0;hist.append(float(rel))
        rr0=lu0.solve(r)
        cert_bound_local=float(np.sqrt(max(c0*float(r@rr0)/FE.qmin,0.)))
        stress=FE.stress_norm(x,FE._cached_band)
        cert_ratio=cert_bound_local/max(stress-cert_bound_local,1e-30)
        if eps_local is not None:
            stop=(stress>cert_bound_local and cert_ratio<=eps_local)
        else: stop=rel<=rtol
        if stop:break
        if method=='newton' and it>0:
            _,_,K=FE.evaluate(x,True)
            lu=splu(K.tocsc());nlu+=1
        else:lu=lu0
        z=lu.solve(r);rz=float(r@z);a=1.
        for k in range(35):
            en,_=FE.evaluate(x-a*z,False)
            if en<=E-1e-4*a*rz+1e-14:break
            a*=.5;nback+=1
        else: raise RuntimeError('Armijo did not accept local step')
        x-=a*z
    else: raise RuntimeError('iteration cap reached')
    cpu=time.process_time()-start
    rfinal=FE.evaluate(x,False)[1]
    return x,dict(cpu=cpu,updates=it,nlu=nlu,backtracks=nback,relres=float(np.linalg.norm(rfinal)/f0),
                  certified=bool(stop),local_bound=cert_bound_local,local_relative_certificate=cert_ratio,history=hist)

def one_case(case,p,model,seed,screen_types=('diagonal','patch','two-step'),theta=.5,local_solvers=('newton','chord'),eps_local=.005,audit_local_truth=False):
    sh=int(round(float(p[6])));nt=16 if sh==2 else 12
    setup_start=time.process_time();M=MultiCurvedP2(p,nt,1);H0=NestedBubbleFEM(M,nq=8,nmodes=0)
    setup_cpu=time.process_time()-setup_start
    band=distance_to_interface(H0.points.reshape(-1,2),p).reshape(H0.ne,-1)<=.10
    t=time.process_time();beta,sc,_=p2t.get_alpha(model,p)
    mq=float(tg.C.qfield(p).mean());up=tg.net_output(model,p,M.xy,mq,False).detach().numpy();B,_=basis_grad(M.xy,p,mode='signed',width=.75)
    A16=np.column_stack([up[M.free],(B/sc[1:,None]).T[M.free]])
    v=A16@beta;projection_cpu=time.process_time()-t
    t=time.process_time();v=newton(H0,v);v=newton(H0,v);coarse_cpu=time.process_time()-t
    build=time.process_time();HF=HierarchicalP3FEM(M,nq=8);full_build_cpu=time.process_time()-build
    # Offline reference (never charged). Independent local error and native residual check.
    uh,_=H0.solve(rtol=2e-11)
    uH,metaH=HF.solve(np.r_[uh,np.zeros(HF.ndof-H0.ndof)],rtol=2e-11)
    base=np.r_[v,np.zeros(HF.ndof-H0.ndof)]
    baseline_error=normerr(HF,base,HF,uH,band)
    true_sp=normerr(HF,np.r_[uh,np.zeros(HF.ndof-H0.ndof)],HF,uH,band)
    # One full-A_H factor is reused for ALL final interlevel audit intervals, not charged
    # as part of the cheap algorithm, unless explicitly in full-certification mode.
    rh=H0.evaluate(v,False)[1]
    b_h=cert_bound(H0,rh,splu(H0.stiffness_zero()))
    cent=M.p1.xy[M.p1.tri].mean(axis=1)
    dist=distance_to_interface(cent,p)
    scores={}
    for kind in screen_types:
        if kind=='two-step': scores[kind]=highcost_screening(HF,v,band)
        else: scores[kind]=screening(HF,v,band,kind)
    # The fully coupled two-step estimator defines the *offline matching budget*.
    # A cheap-screening online implementation receives this fixed target as input;
    # no full-estimator information is used to rank cells.
    gold_scores=scores['two-step'][1]
    gold_order=np.argsort(gold_scores)[::-1]
    gold_k=int(np.searchsorted(np.cumsum(gold_scores[gold_order]),theta*max(np.sum(gold_scores),1e-30))+1)
    gold_mark=gold_order[:gold_k]; matched_budget=budget(HF,gold_mark)[0]
    # Reusable A_H factorization is NOT charged to screening; optional final
    # certification pays its actual one-time setup and residual-dual solve.
    tc=time.process_time(); luA=splu(HF.stiffness_zero());factor_A_cpu=time.process_time()-tc
    rows=[]
    for kind,(z,score,scr_cpu) in scores.items():
        order=np.argsort(score)[::-1]
        if kind=='two-step':marked=gold_mark
        else:marked=select(HF,score,int(matched_budget))
        dofs,_,_=budget(HF,marked)
        for method in local_solvers:
            build=time.process_time();FE=HierarchicalP3FEM(M,nq=8,marked=marked);local_build=time.process_time()-build
            x0=np.r_[v,np.zeros(FE.ndof-H0.ndof)]
            FE._cached_band=band
            ul,met=local_solve(FE,x0,method,eps_local=eps_local)
            ufull=full_embed(FE,HF,ul)
            echeck=abs(FE.evaluate(ul,False)[0]-HF.evaluate(ufull,False)[0])
            if echeck>2e-8:raise RuntimeError('active-space energy restriction mismatch '+str(echeck))
            err=normerr(HF,ufull,HF,uH,band)
            measured_local_relative=np.nan
            if audit_local_truth:
                ulocal_ref,_=FE.solve(ul,rtol=2e-11)
                measured_local_relative=FE.stress_norm(ul-ulocal_ref,band)/max(FE.stress_norm(ulocal_ref,band),1e-30)
            # Correction-independent theorem, unchanged:
            # ||S(Pu_h*-u_H*)|| in [max(0, eta-B_H-b_h), eta+B_H+b_h].
            tc=time.process_time(); rpost=HF.evaluate(ufull,False)[1]
            Bglobal=cert_bound(HF,rpost,luA)
            corr=base-ufull;eta=HF.stress_norm(corr,band)
            delta=Bglobal+b_h; lo=max(0.,eta-delta);hi=eta+delta
            certify_incremental_cpu=time.process_time()-tc
            local_certificate_ratio=delta/max(eta,1e-30)
            certified_coverage=(lo-1e-10<=true_sp<=hi+1e-10)
            rows.append(dict(case=case,shape=sh,seed=seed,theta=theta,screen=kind,local_solver=method,
               coarse_dof=H0.ndof,full_p3_dof=HF.ndof,added_dof=dofs,matched_target_dof=matched_budget,
               local_dof=FE.ndof,marked_cells=len(marked),screen_cpu=scr_cpu,full_basis_build_cpu=full_build_cpu,
               local_build_cpu=local_build,local_solve_cpu=met['cpu'],local_lu=met['nlu'],local_updates=met['updates'],
               local_backtracks=met['backtracks'],local_relres=met['relres'],local_certified=met['certified'],local_stress_cert=met['local_relative_certificate'],measured_local_relative=measured_local_relative,
               projection_cpu=projection_cpu,coarse_cpu=coarse_cpu,setup_cpu=setup_cpu,
               total_charged_cpu=setup_cpu+projection_cpu+coarse_cpu+full_build_cpu+scr_cpu+local_build+met['cpu'],
               strict_cert_cpu=factor_A_cpu+certify_incremental_cpu,
               certified_total_cpu=setup_cpu+projection_cpu+coarse_cpu+full_build_cpu+scr_cpu+local_build+met['cpu']+factor_A_cpu+certify_incremental_cpu,
               full_residual_bound=Bglobal,coarse_bound=b_h,post_interval_lower=lo,post_interval_upper=hi,
               interval_coverage=certified_coverage,post_interval_ratio=local_certificate_ratio,
               certifiable_sharp=local_certificate_ratio<=.2,
               remaining_error_ratio=err/max(baseline_error,1e-30),
               true_p2p3_stress=true_sp,unreported_reference_cpu=metaH['cpu_s'],
               active_restriction_energy_abs=echeck))
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--audit-local-truth',action='store_true');ap.add_argument('--seeds',nargs='+',type=int,default=[115]);ap.add_argument('--materials-per-shape',type=int,default=2)
    ap.add_argument('--offset',type=int,default=0);ap.add_argument('--only-case',default='');ap.add_argument('--theta',type=float,default=.5);ap.add_argument('--eps-local',type=float,default=.005);ap.add_argument('--out',default='economical_enrichment_raw.csv')
    ap.add_argument('--screen',nargs='+',default=['diagonal','patch','two-step']);ap.add_argument('--solver',nargs='+',default=['newton','chord'])
    args=ap.parse_args()
    mats=pd.read_csv(PACKAGE_ROOT/'certified_results_dense/materials.csv');selected=[]
    for sh in range(3):
        for _,r in mats[mats['shape']==sh].iloc[args.offset:args.offset+args.materials_per_shape].iterrows():selected.append((r['case'],np.asarray(json.loads(r['params']),float)))
    models={}
    for seed in args.seeds:
        m=tg.gs.DualKAN().double()
        m.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt',map_location='cpu',weights_only=True));m.eval();models[seed]=m
    output=Path(args.out);output.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    with threadpool_limits(limits=1):
        for case,p in selected:
            for seed in args.seeds:
                if args.only_case and case!=args.only_case:continue
                t0=time.process_time()
                v=one_case(case,p,models[seed],seed,tuple(args.screen),args.theta,tuple(args.solver),args.eps_local,args.audit_local_truth)
                rows.extend(v);pd.DataFrame(rows).to_csv(output,index=False)
                print('DONE',case,seed,'time',round(time.process_time()-t0,2),'s', 'n',len(rows),flush=True)
    d=pd.DataFrame(rows)
    print(d.groupby(['screen','local_solver'])[['added_dof','remaining_error_ratio','total_charged_cpu','local_solve_cpu','screen_cpu','local_lu','local_updates','post_interval_ratio','strict_cert_cpu']].agg(['mean','median']).round(5).to_string(),flush=True)
if __name__=='__main__':main()
