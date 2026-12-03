#!/usr/bin/env python3
"""Full-P3 certified reusable-tangent solver via an inactive Schur complement.

The fixed reference tangent K0=K_H(v0) is split into active/inactive modes.
Only K0_aa is factored. The inactive Schur system is solved by PCG with a
local-Schur preconditioner and a certified residual correction. The same
active factorization is reused for all nonlinear chord steps and certificates.
"""
from __future__ import annotations
import os,sys,json,time,argparse
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd,torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent;BASE=HERE.parent/'baseline_code';sys.path.insert(0,str(BASE))
from economical_enrichment_benchmark import (MultiCurvedP2,NestedBubbleFEM,HierarchicalP3FEM,
 distance_to_interface,tg,p2t,basis_grad,select,screening,newton,PACKAGE_ROOT)
from nested_enriched_tangent import shape_p2,shape_bubbles

def embed_index(local,full):
    idx=-np.ones(local.ndof,dtype=int);ok=local.dofs>=0;idx[local.dofs[ok]]=full.dofs[ok]
    assert (idx>=0).all() and len(np.unique(idx))==len(idx)
    return idx

def element_tangent_matrices(FE,xref):
    loc=FE._local_values(xref);g=np.einsum('ei,eqic->eqc',loc,FE.D);rho=np.linalg.norm(g,axis=2)
    q=FE.q;lam=FE.lam
    H=(q+lam*q*q*rho)[:,:,None,None]*np.eye(2)[None,None,:,:]
    H+=(lam*q*q/np.maximum(rho,1e-14))[:,:,None,None]*g[:,:,:,None]*g[:,:,None,:]
    Ke=np.einsum('eq,eqia,eqab,eqjb->eij',FE.weights,FE.D,H,FE.D,optimize=True)
    c0=float(np.max(1.+2.*lam*q*rho))
    return Ke,c0

def reference_local_schur(FE, inactive_bits):
    """Reference-element Schur matrix for one inactive cubic-mode pattern."""
    lam=FE.lam_ref;Gp=shape_p2(lam)[1];DL=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
    pairs=((0,1),(1,2),(2,0));Ge=np.empty((len(lam),3,2))
    for k,(i,j) in enumerate(pairs):
        a=lam[:,i];b=lam[:,j]
        Ge[:,k]=27*(b*(2*a-b))[:,None]*DL[i]+27*(a*(a-2*b))[:,None]*DL[j]
    Gb=shape_bubbles(lam,1)[1]
    G=np.concatenate([Gp,Ge,Gb],axis=1)
    Kref=np.einsum('q,qic,qjc->ij',FE.wref,G,G,optimize=True)
    ii=6+np.asarray(inactive_bits,int)
    ia=np.array([1,2,3,4,5]+[j for j in range(6,10) if j not in ii],int)
    Kaa=Kref[np.ix_(ia,ia)];Kai=Kref[np.ix_(ia,ii)];Kii=Kref[np.ix_(ii,ii)]
    X=np.linalg.solve(Kaa,Kai);S=Kii-Kai.T@X;S=.5*(S+S.T)
    eig=np.linalg.eigvalsh(S)
    return S,float(eig[0])

def assemble_blocks(FE,FL,xref_full,lower_mode='reference'):
    """Assemble exact K0 blocks and a certified lower preconditioner L >= D.

    In reference mode, the local Schur lower bound is obtained from a
    reference-element Schur matrix and a quadrature-point metric lower bound.
    This avoids per-element dense Schur factorizations.
    """
    active_idx=embed_index(FL,FE);mask=np.zeros(FE.ndof,bool);mask[active_idx]=True
    inactive_ids=np.flatnonzero(~mask);invmap=-np.ones(FE.ndof,int);invmap[inactive_ids]=np.arange(len(inactive_ids))
    na=FL.ndof;ni=len(inactive_ids);Ke_all,c0=element_tangent_matrices(FE,xref_full)
    full_inactive=invmap[FE.dofs]
    full_inactive[FE.dofs<0]=-1
    cmask=(FL.dofs[:,:,None]>=0)&(full_inactive[:,None,:]>=0)
    ce,ci,cj=np.nonzero(cmask)
    C=coo_matrix((Ke_all[ce,ci,cj],(FL.dofs[ce,ci],full_inactive[ce,cj])),shape=(na,ni)).tocsr();C.sum_duplicates()
    imask=(full_inactive[:,:,None]>=0)&(full_inactive[:,None,:]>=0)
    ae,ai,aj=np.nonzero(imask)
    Aii=coo_matrix((Ke_all[ae,ai,aj],(full_inactive[ae,ai],full_inactive[ae,aj])),shape=(ni,ni)).tocsr();Aii.sum_duplicates()
    inactive_cubic=(FE.dofs[:,6:10]>=0)&(FL.dofs[:,6:10]<0)
    codes=inactive_cubic.astype(np.int8)@np.array([1,2,4,8],dtype=np.int8)
    Lr=[];Lc=[];Lv=[];D=np.zeros(ni);Pdiag=np.zeros(ni);lmins=[]
    if lower_mode=='reference':
        # Quadrature-defined metric lower bound: K_T(x0) >= alpha_T K_ref.
        pts=FE.M.xy[FE.M.tri];Gp=shape_p2(FE.lam_ref)[1]
        J=np.einsum('eic,qir->eqcr',pts,Gp);det=np.linalg.det(J);inv=np.linalg.inv(J)
        Tmap=np.zeros_like(inv);Tmap[...,0,:]=FE.M.kappa*inv[...,0,:];Tmap[...,1,:]=inv[...,1,:]
        smin=np.linalg.svd(Tmap,compute_uv=False)[...,-1]
        alpha=FE.q[:,0]*np.min(det*smin*smin,axis=1)
        ref_cache={}
        for code in np.unique(codes):
            if code==0:continue
            bits=[j for j in range(4) if code&(1<<j)]
            Sref,lmin=reference_local_schur(FE,bits);ref_cache[int(code)]=(Sref,lmin)
            eids=np.flatnonzero(codes==code);ii=6+np.asarray(bits,int)
            gids=FE.dofs[eids[:,None],ii[None,:]];gmap=invmap[gids]
            signs=FE.Nedge_sign[eids]
            fullsign=np.column_stack([np.ones((len(eids),6)),signs,np.ones(len(eids))])
            si=fullsign[:,ii]
            Ss=alpha[eids,None,None]*Sref[None,:,:]*si[:,:,None]*si[:,None,:]
            lam=alpha[eids]*lmin
            for j in range(len(ii)):
                np.add.at(D,gmap[:,j],lam);np.add.at(Pdiag,gmap[:,j],alpha[eids]*np.diag(Sref)[j])
            Lr.append(np.broadcast_to(gmap[:,:,None],Ss.shape).ravel())
            Lc.append(np.broadcast_to(gmap[:,None,:],Ss.shape).ravel())
            Lv.append(Ss.ravel());lmins.append(lam)
    elif lower_mode=='actual':
        for code in np.unique(codes):
            if code==0:continue
            eids=np.flatnonzero(codes==code);bits=np.array([j for j in range(4) if code&(1<<j)],int);ii=6+bits
            ia=np.array([1,2,3,4,5]+[j for j in range(6,10) if j not in ii],int);Ke=Ke_all[eids]
            Kaa=Ke[:,ia][:,:,ia];Kai=Ke[:,ia][:,:,ii];Kii=Ke[:,ii][:,:,ii]
            X=np.linalg.solve(Kaa,Kai);S=Kii-np.swapaxes(Kai,1,2)@X;S=.5*(S+np.swapaxes(S,1,2))
            eig=np.linalg.eigvalsh(S);lam=eig[:,0]-2e-11*np.maximum(np.linalg.norm(S,axis=(1,2)),1.)
            gids=FE.dofs[eids[:,None],ii[None,:]];gmap=invmap[gids]
            for j in range(len(ii)):
                np.add.at(D,gmap[:,j],lam);np.add.at(Pdiag,gmap[:,j],S[:,j,j])
            Lr.append(np.broadcast_to(gmap[:,:,None],S.shape).ravel());Lc.append(np.broadcast_to(gmap[:,None,:],S.shape).ravel());Lv.append(S.ravel());lmins.append(lam)
    else:raise ValueError(lower_mode)
    if Lr:
        L=coo_matrix((np.concatenate(Lv),(np.concatenate(Lr),np.concatenate(Lc))),shape=(ni,ni)).tocsr();L.sum_duplicates()
        lmins=np.concatenate(lmins)
    else:L=coo_matrix((ni,ni)).tocsr();lmins=np.array([])
    if ni and np.any(D<=0):raise RuntimeError('nonpositive Schur lower diagonal')
    return active_idx,inactive_ids,C,Aii,L,D,Pdiag,lmins,c0

class CertifiedBlockSchur:
    def __init__(self,FE,FL,xref_full,eta=.1,maxit=300,lower_mode='actual',preconditioner='fullL',inherited_lu=None,inherited_Aaa=None):
        self.FE=FE;self.FL=FL;self.eta=eta;self.maxit=maxit
        t=time.process_time();self.active_idx,self.inactive_ids,self.C,self.Aii,self.L,self.D,self.Pdiag,self.lmins,self.c0=assemble_blocks(FE,FL,xref_full,lower_mode);self.block_assembly_cpu=time.process_time()-t
        self.preconditioner=preconditioner
        xref_active=xref_full[self.active_idx]
        t=time.process_time()
        if inherited_lu is not None:
            if inherited_Aaa is None: raise ValueError('Inherited factor needs the original SPD active matrix')
            self.Aaa=inherited_Aaa.tocsc(); self.lu_a=inherited_lu
            self.inherited_factor=True
        else:
            _,_,Kaa=FL.evaluate(xref_active,True);self.Aaa=Kaa.tocsc();self.lu_a=splu(self.Aaa)
            self.inherited_factor=False
        self.factor_active_cpu=time.process_time()-t
        t=time.process_time();self.lu_L=splu(self.L.tocsc()) if len(self.inactive_ids) and preconditioner=='fullL' else None;self.factor_prec_cpu=time.process_time()-t
        self.na=FL.ndof;self.ni=len(self.inactive_ids)
    def sigma_mv(self,y):return self.Aii@y-self.C.T@self.lu_a.solve(self.C@y)
    def solve(self,rhs):
        if not np.any(rhs):
            return np.zeros_like(rhs),0.,dict(iterations=0,gap=0.)
        ra=rhs[self.active_idx];ri=rhs[self.inactive_ids];xa0=self.lu_a.solve(ra);active=float(ra@xa0)
        if not self.ni:
            p=np.zeros(self.FE.ndof);p[self.active_idx]=xa0
            return p,self.c0*active,dict(iterations=0,gap=0.,q_lower=0.,q_upper=0.,slope=float(rhs@p),pAp=active)
        d=ri-self.C.T@xa0;y=np.zeros_like(d);r=d.copy();z=(self.lu_L.solve(r) if self.preconditioner=='fullL' else r/self.Pdiag);pdir=z.copy();rz=float(r@z)
        for k in range(self.maxit+1):
            Sy=self.sigma_mv(y);s=d-Sy;gap=max(float(s@self.lu_L.solve(s)),0.) if self.lu_L is not None else max(float(np.sum(s*s/self.D)),0.)
            qlower=2*float(d@y)-float(y@Sy);qupper=max(qlower+gap,0.)
            xa=xa0-self.lu_a.solve(self.C@y);p=np.zeros(self.FE.ndof);p[self.active_idx]=xa;p[self.inactive_ids]=y
            slope=float(rhs@p);pAp=slope-float(y@s)
            if pAp>0 and gap<=self.eta*self.eta*pAp:
                return p,self.c0*(active+qupper),dict(iterations=k,gap=gap,q_lower=qlower,q_upper=qupper,
                    slope=slope,pAp=pAp,schur_relres=float(np.linalg.norm(s)/max(np.linalg.norm(d),1e-300)))
            if k==self.maxit:break
            Sp=self.sigma_mv(pdir);den=float(pdir@Sp)
            if den<=0:raise RuntimeError(f'non-SPD Schur operator {den}')
            alpha=rz/den;y+=alpha*pdir;r-=alpha*Sp;z=(self.lu_L.solve(r) if self.preconditioner=='fullL' else r/self.Pdiag);rznew=float(r@z)
            beta=rznew/max(rz,1e-300);pdir=z+beta*pdir;rz=rznew
        raise RuntimeError('certified Schur solve failed to meet inexactness condition')

def armijo(FE,x,p,E,slope):
    a=1.
    for bt in range(40):
        En,_=FE.evaluate(x-a*p,False)
        if En<=E-1e-4*a*slope+1e-14:return a,bt
        a*=.5
    raise RuntimeError('Armijo failed')

def solve_schur_chord(FE,solver,x0,band,eps=5e-3,maxit=50):
    if not np.any(band):
        raise ValueError("Empty stress band")
    t=time.process_time();x=x0.copy();hist=[];backs=0;pcg_total=0
    for it in range(maxit+1):
        E,r=FE.evaluate(x,False);p,dualub,sm=solver.solve(r);pcg_total+=sm['iterations']
        B=np.sqrt(max(dualub,0.)/FE.qmin);stress=FE.stress_norm(x,band);ratio=B/max(stress-B,1e-30)
        hist.append(dict(iter=it,stress=stress,B=B,ratio=ratio,pcg=sm['iterations'],gap=sm['gap']))
        if stress>B and ratio<=eps:
            return x,dict(cpu=time.process_time()-t,iterations=it,pcg_total=pcg_total,backtracks=backs,
                certificate=ratio,B=B,stress=stress,history=hist)
        if it==maxit:break
        slope=float(r@p)
        if slope<=0:raise RuntimeError('Schur direction not descending')
        a,bt=armijo(FE,x,p,E,slope);backs+=bt;x-=a*p
    raise RuntimeError(f'Schur chord failed; last={hist[-1]}')

def solve_full_newton(FE,x0,band,eps=5e-3,maxit=40,xref=None):
    """Full-space Newton; certificate uses the same inherited K0 as Schur/chord."""
    t=time.process_time();x=x0.copy();xref=x0 if xref is None else xref
    Kref=FE.evaluate(xref,True)[2];lu_ref=splu(Kref.tocsc());_,c0=element_tangent_matrices(FE,xref)
    nlu=1;backs=0
    for it in range(maxit+1):
        E,r,K=FE.evaluate(x,True);B=np.sqrt(max(c0*float(r@lu_ref.solve(r)),0.)/FE.qmin);stress=FE.stress_norm(x,band);ratio=B/max(stress-B,1e-30)
        if stress>B and ratio<=eps:return x,dict(cpu=time.process_time()-t,iterations=it,nlu=nlu,certificate=ratio,B=B,stress=stress,backtracks=backs)
        if it==maxit:break
        lu=splu(K.tocsc());nlu+=1;p=lu.solve(r);slope=float(r@p);a,bt=armijo(FE,x,p,E,slope);backs+=bt;x-=a*p
    raise RuntimeError('Newton failed')

def solve_full_chord(FE,x0,band,eps=5e-3,maxit=80,xref=None):
    """Full-P3 fixed-tangent chord using the same reference state as Schur."""
    t=time.process_time();x=x0.copy();xref=x0 if xref is None else xref
    K0=FE.evaluate(xref,True)[2];lu=splu(K0.tocsc());_,c0=element_tangent_matrices(FE,xref);backs=0
    for it in range(maxit+1):
        E,r=FE.evaluate(x,False);B=np.sqrt(max(c0*float(r@lu.solve(r)),0.)/FE.qmin);stress=FE.stress_norm(x,band);ratio=B/max(stress-B,1e-30)
        if stress>B and ratio<=eps:return x,dict(cpu=time.process_time()-t,iterations=it,nlu=1,certificate=ratio,B=B,stress=stress,backtracks=backs)
        if it==maxit:break
        p=lu.solve(r);slope=float(r@p);a,bt=armijo(FE,x,p,E,slope);backs+=bt;x-=a*p
    raise RuntimeError('full chord failed')

def prepare(case,p,seed,mesh_nt=None):
    sh=int(round(p[6]));nt=mesh_nt if mesh_nt is not None else (16 if sh==2 else 12);t=time.process_time()
    M=MultiCurvedP2(p,nt,1);H0=NestedBubbleFEM(M,nq=8,nmodes=0);band=distance_to_interface(H0.points.reshape(-1,2),p).reshape(H0.ne,-1)<=.10
    model=tg.gs.DualKAN().double();model.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt',map_location='cpu',weights_only=True));model.eval()
    beta,sc,_=p2t.get_alpha(model,p);mq=float(tg.C.qfield(p).mean());up=tg.net_output(model,p,M.xy,mq,False).detach().numpy();B,_=basis_grad(M.xy,p,mode='signed',width=.75)
    A16=np.column_stack([up[M.free],(B/sc[1:,None]).T[M.free]]);v=A16@beta;v=newton(H0,v);v=newton(H0,v)
    prep=time.process_time()-t;HF=HierarchicalP3FEM(M,nq=8);x0=np.r_[v,np.zeros(HF.ndof-H0.ndof)]
    return M,H0,HF,band,v,x0,prep

def run_case(case,p,seed,budgets,eps=5e-3,mesh_nt=None,repeats=3,lower_mode='actual',preconditioner='fullL'):
    M,H0,HF,band,v,x0,prep=prepare(case,p,seed,mesh_nt);_,scores,screen_cpu=screening(HF,v,band,'diagonal')
    # Offline references are excluded from all online charges.
    uh_star,_=H0.solve(rtol=2e-11);uH,refmeta=HF.solve(x0,rtol=2e-11)
    baseP2=np.r_[uh_star,np.zeros(HF.ndof-H0.ndof)]
    lu_h=splu(H0.stiffness_zero());rh=H0.evaluate(v,False)[1]
    b_h=np.sqrt(max(float(rh@lu_h.solve(rh)),0.)/H0.qmin)
    rows=[]
    for budget in budgets:
        marked=(np.array([],dtype=int) if int(budget)==0 else select(HF,scores,int(budget)));FL=HierarchicalP3FEM(M,nq=8,marked=marked)
        rec=[]
        for rep in range(repeats):
            order=['schur','newton','chord'] if rep%2==0 else ['chord','newton','schur']
            for method in order:
                if method=='schur':
                    solver=CertifiedBlockSchur(HF,FL,x0,eta=.1,maxit=1000,lower_mode=lower_mode,preconditioner=preconditioner)
                    setup=solver.block_assembly_cpu+solver.factor_active_cpu+solver.factor_prec_cpu
                    t=time.process_time();xs,ms=solve_schur_chord(HF,solver,x0,band,eps=eps);solve_cpu=time.process_time()-t
                    branch=setup+solve_cpu; out=dict(x=xs,branch_cpu=branch,setup_cpu=setup,solve_cpu=solve_cpu,
                        iterations=ms['iterations'],pcg_total=ms['pcg_total'],certificate=ms['certificate'],B=ms['B'],
                        active_factor_cpu=solver.factor_active_cpu,block_assembly_cpu=solver.block_assembly_cpu,prec_factor_cpu=solver.factor_prec_cpu)
                elif method=='newton':
                    t=time.process_time();xn,mn=solve_full_newton(HF,x0,band,eps=eps);branch=time.process_time()-t
                    out=dict(x=xn,branch_cpu=branch,setup_cpu=np.nan,solve_cpu=mn['cpu'],iterations=mn['iterations'],
                        pcg_total=0,certificate=mn['certificate'],B=mn['B'],active_factor_cpu=np.nan,block_assembly_cpu=np.nan,prec_factor_cpu=np.nan)
                else:
                    t=time.process_time();xc,mc=solve_full_chord(HF,x0,band,eps=eps);branch=time.process_time()-t
                    out=dict(x=xc,branch_cpu=branch,setup_cpu=np.nan,solve_cpu=mc['cpu'],iterations=mc['iterations'],
                        pcg_total=0,certificate=mc['certificate'],B=mc['B'],active_factor_cpu=np.nan,block_assembly_cpu=np.nan,prec_factor_cpu=np.nan)
                out.update(method=method,repeat=rep);rec.append(out)
        # Material-wise median timings; all repeats are paired by the same mesh and initial state.
        for method in ('schur','newton','chord'):
            q=[r for r in rec if r['method']==method]
            x=q[-1]['x'];B=q[-1]['B'];cert=q[-1]['certificate']
            err=HF.stress_norm(x-uH,band)
            eta=HF.stress_norm(baseP2-x,band);lo=max(0.,eta-B-b_h);hi=eta+B+b_h
            cpu=float(np.median([r['branch_cpu'] for r in q]))
            row=dict(case=case,shape=int(round(p[6])),seed=seed,budget=budget,method=method,full_dof=HF.ndof,
                active_dof=FL.ndof,inactive_dof=HF.ndof-FL.ndof,added_dof=FL.ndof-H0.ndof,repeats=repeats,
                prep_cpu=prep,screen_cpu=screen_cpu if method=='schur' else 0.,branch_cpu=cpu,
                charged_total_cpu=prep+(screen_cpu if method=='schur' else 0.)+cpu,
                setup_cpu=float(np.median([r['setup_cpu'] for r in q if np.isfinite(r['setup_cpu'])])) if method=='schur' else np.nan,
                solve_cpu=float(np.median([r['solve_cpu'] for r in q])),
                active_factor_cpu=float(np.median([r['active_factor_cpu'] for r in q if np.isfinite(r['active_factor_cpu'])])) if method=='schur' else np.nan,
                block_assembly_cpu=float(np.median([r['block_assembly_cpu'] for r in q if np.isfinite(r['block_assembly_cpu'])])) if method=='schur' else np.nan,
                preconditioner_factor_cpu=float(np.median([r['prec_factor_cpu'] for r in q if np.isfinite(r['prec_factor_cpu'])])) if method=='schur' else np.nan,
                nonlinear_iterations=float(np.median([r['iterations'] for r in q])),
                total_pcg_iterations=float(np.median([r['pcg_total'] for r in q])),
                stress_error_to_fullP3_reference=err,certificate_relative=cert,fullP3_residual_stress_bound=B,
                coarse_algebraic_bound=b_h,interlevel_estimator=eta,interlevel_lower=lo,interlevel_upper=hi,
                interlevel_width=hi-lo,interlevel_true=HF.stress_norm(baseP2-uH,band),interlevel_covered=lo-1e-10<=HF.stress_norm(baseP2-uH,band)<=hi+1e-10,
                reference_cpu_offline=refmeta['cpu_s'])
            rows.append(row)
        print(case,budget,[(r['method'],round(r['charged_total_cpu'],3),r['nonlinear_iterations'],round(r['certificate_relative'],5),round(r['interlevel_width'],6)) for r in rows[-3:]],flush=True)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--offset',type=int,default=2);ap.add_argument('--materials-per-shape',type=int,default=1);ap.add_argument('--seed',type=int,default=115)
    ap.add_argument('--budgets',type=int,nargs='+',default=[50,100,200,400]);ap.add_argument('--eps',type=float,default=5e-3);ap.add_argument('--mesh-nt',type=int,default=0);ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--lower-mode',choices=['actual','reference'],default='actual');ap.add_argument('--preconditioner',choices=['fullL','diagL'],default='fullL');ap.add_argument('--only-case',default='');ap.add_argument('--out',required=True);a=ap.parse_args()
    mats=pd.read_csv(PACKAGE_ROOT/'certified_results_dense/materials.csv');rows=[]
    with threadpool_limits(limits=1):
      for sh in range(3):
        for _,r in mats[mats['shape']==sh].iloc[a.offset:a.offset+a.materials_per_shape].iterrows():
          case=str(r.case);p=np.asarray(json.loads(r.params),float)
          if a.only_case and case!=a.only_case:continue
          rr=run_case(case,p,a.seed,a.budgets,a.eps,a.mesh_nt or None,a.repeats,a.lower_mode,a.preconditioner);rows.extend(rr);pd.DataFrame(rows).to_csv(a.out,index=False)
    print(pd.DataFrame(rows).groupby(['budget','method'])[['charged_total_cpu','stress_error_to_fullP3_reference','certificate_relative','interlevel_width','total_pcg_iterations']].mean().round(6))
if __name__=='__main__':main()
