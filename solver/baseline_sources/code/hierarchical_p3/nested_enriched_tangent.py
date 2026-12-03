#!/usr/bin/env python3
"""Nested P2+bubble nonlinear tangent estimator audit for InterfaceKAN torsion.

This is a new controlled finite-element experiment.  The geometry and P2 mesh
come from the archived MultiCurvedP2 implementation.  All nested spaces use
one common Duffy quadrature rule on the same curved P2 elements, so the
quadrature-defined energy on a subspace is exactly the restriction of the
energy on the enriched space.

Spaces:
  V_h  : curved P2
  V_H  : P2 + one cubic interior bubble per element
  V_H2 : P2 + cubic bubble + two quartic interior bubbles per element

The experiment audits (i) coarse algebraic error, (ii) P2-to-enriched spatial
error, (iii) tangent approximation, (iv) two-sided certificate, (v) local
capture, and (vi) an empirical saturation ratio.  It does not claim a
continuum error bound or prove saturation.
"""
from __future__ import annotations
import os, sys, time, json, argparse
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu, spsolve
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
# The source archive stores the geometry helper and curved P2 dependency in
# parallel trees.  Add their exact archived locations without editing them.
PACKAGE_ROOT=Path(os.environ.get('IKAN_PACKAGE_ROOT', str(HERE/'source_archive/InterfaceKAN_Certified_Tangent_Adaptive_Package')))
if not PACKAGE_ROOT.exists():
    PACKAGE_ROOT=Path('/mnt/data/ikan_sources/extracted_cert/InterfaceKAN_Certified_Tangent_Adaptive_Package')
ARCH=PACKAGE_ROOT/'unpacked/InterfaceKAN_NonlinearTangent_ResidualStress_20261124/InterfaceKAN_NonlinearTangent_ResidualStress_20261124'
SRC=ARCH/'source_bundle/InterfaceKAN_MixedGradient/source/InterfaceKAN_Matched_Geometry_Study_20261024'
P2SRC=ARCH/'source_bundle/InterfaceKAN_MixedGradient/p2_source'
CP2=SRC/'legacy/InterfaceKAN_Research/dependencies/Interface_KAN_P2_Optimized_20261024'
# The archived P2 module expects geometry_fem.py and its legacy curved-P2
# dependency below p2_source. Restore these exact source links if absent.
import shutil
_expected=P2SRC/'InterfaceKAN_Matched_Geometry_Study_20261024'
_expected.mkdir(parents=True,exist_ok=True)
if not (_expected/'geometry_fem.py').exists(): shutil.copy2(SRC/'geometry_fem.py',_expected/'geometry_fem.py')
_legacy_src=SRC/'legacy'
_legacy_dst=_expected/'legacy'
if _legacy_src.exists() and not _legacy_dst.exists(): shutil.copytree(_legacy_src,_legacy_dst)
CP2=SRC/'legacy/InterfaceKAN_Research/dependencies/Interface_KAN_P2_Optimized_20261024'
for pth in [str(SRC),str(P2SRC),str(CP2)]:
    if pth not in sys.path: sys.path.insert(0,pth)
from fitted_multigeometry_p2 import MultiCurvedP2
from geometry_fem import level_np

DL=np.array([[-1.,-1.],[1.,0.],[0.,1.]])

def duffy_rule(nq:int):
    x,w=np.polynomial.legendre.leggauss(nq)
    x=(x+1.)/2.; w=w/2.
    pts=[]; weights=[]
    for i,a in enumerate(x):
        for j,b in enumerate(x):
            r=a; s=(1.-a)*b
            pts.append([1.-r-s,r,s])
            weights.append(w[i]*w[j]*(1.-a))
    return np.asarray(pts),np.asarray(weights)

def shape_p2(lam):
    n=len(lam); N=np.empty((n,6)); G=np.empty((n,6,2))
    for k in range(3):
        N[:,k]=lam[:,k]*(2*lam[:,k]-1)
        G[:,k]=(4*lam[:,k]-1)[:,None]*DL[k]
    for j,(i,k) in enumerate(((0,1),(1,2),(2,0)),3):
        N[:,j]=4*lam[:,i]*lam[:,k]
        G[:,j]=4*(lam[:,i,None]*DL[k]+lam[:,k,None]*DL[i])
    return N,G

def shape_bubbles(lam, nmodes):
    """Hierarchical interior bubbles b times P_{m}(lambda_0-lambda_1,lambda_1-lambda_2)."""
    if nmodes==0: return np.zeros((len(lam),0)),np.zeros((len(lam),0,2))
    l0,l1,l2=lam.T
    b=27*l0*l1*l2
    gb=27*(l1*l2)[:,None]*DL[0]+27*(l0*l2)[:,None]*DL[1]+27*(l0*l1)[:,None]*DL[2]
    x=l0-l1; y=l1-l2
    gx=DL[0]-DL[1]; gy=DL[1]-DL[2]
    # Nested polynomial sets: dimensions 1, 3, 6, 10 (P0--P3 factors).
    powers=[(0,0),(1,0),(0,1),(2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3)]
    Ns=[]; Gs=[]
    for a,c in powers[:nmodes]:
        xa=np.ones_like(x) if a==0 else x**a
        yc=np.ones_like(y) if c==0 else y**c
        f=xa*yc
        df=np.zeros((len(lam),2))
        if a: df += (a*(x**(a-1))*yc)[:,None]*gx
        if c: df += (c*xa*(y**(c-1)))[:,None]*gy
        Ns.append(b*f)
        Gs.append(gb*f[:,None]+b[:,None]*df)
    return np.column_stack(Ns),np.stack(Gs,axis=1)

class NestedBubbleFEM:
    def __init__(self, mesh, nq=8, nmodes=0):
        self.M=mesh; self.nq=nq; self.nmodes=nmodes
        self.lam_ref,self.wref=duffy_rule(nq)
        self.Np,self.Gp=shape_p2(self.lam_ref)
        self.Nb,self.Gb=shape_bubbles(self.lam_ref,nmodes)
        self.N=np.column_stack([self.Np,self.Nb])
        # Isoparametric map is always the original curved P2 map.
        pts=mesh.xy[mesh.tri]
        J=np.einsum('eic, qir -> eqcr',pts,self.Gp)
        det=np.linalg.det(J)
        if np.min(det)<=0: raise ValueError(f'nonpositive curved Jacobian: {np.min(det)}')
        inv=np.linalg.inv(J)
        gradp=np.einsum('qir,eqrc->eqic',self.Gp,inv)
        gradb=np.einsum('qir,eqrc->eqic',self.Gb,inv)
        grad=np.concatenate([gradp,gradb],axis=2)
        D=grad.copy(); D[:,:,:,0]*=mesh.kappa
        self.D=D
        self.weights=det*self.wref[None,:]
        self.points=np.einsum('qi,eic->eqc',self.Np,pts)
        self.ne=len(mesh.tri); self.np2=mesh.numfree; self.ndof=self.np2+self.ne*nmodes
        self.dofs=np.full((self.ne,6+nmodes),-1,dtype=int)
        self.dofs[:,:6]=mesh.index
        if nmodes:
            self.dofs[:,6:]=self.np2+np.arange(self.ne*nmodes).reshape(self.ne,nmodes)
        self.valid=self.dofs>=0
        self.q=mesh.q[:,None]
        self.lam=float(mesh.p[4])
        self.qmin=float(np.min(mesh.q))
        self._A=None
    def _local_values(self,x):
        loc=np.zeros(self.dofs.shape)
        loc[self.valid]=x[self.dofs[self.valid]]
        return loc
    def evaluate(self,x, need_hess=True):
        loc=self._local_values(x)
        disp=np.einsum('ei,qi->eq',loc,self.N)
        g=np.einsum('ei,eqic->eqc',loc,self.D)
        rho=np.linalg.norm(g,axis=2)
        q=self.q
        coef=q+self.lam*q*q*rho
        energy=float(np.sum(self.weights*(.5*q*rho*rho+(self.lam/3)*q*q*rho**3-2*disp)))
        flux=coef[:,:,None]*g
        lr=np.einsum('eq,eqc,eqic->ei',self.weights,flux,self.D)-np.einsum('eq,qi->ei',2*self.weights,self.N)
        rr=np.zeros(self.ndof)
        np.add.at(rr,self.dofs[self.valid],lr[self.valid])
        if not need_hess: return energy,rr
        H=coef[:,:,None,None]*np.eye(2)[None,None,:,:]
        fac=(self.lam*q*q/np.maximum(rho,1e-14))[:,:,None,None]
        H=H+fac*g[:,:,:,None]*g[:,:,None,:]
        lh=np.einsum('eq,eqia,eqab,eqjb->eij',self.weights,self.D,H,self.D)
        rows=np.broadcast_to(self.dofs[:,:,None],lh.shape)
        cols=np.broadcast_to(self.dofs[:,None,:],lh.shape)
        mask=(rows>=0)&(cols>=0)
        K=coo_matrix((lh[mask],(rows[mask],cols[mask])),shape=(self.ndof,self.ndof)).tocsr()
        return energy,rr,K
    def stiffness_zero(self):
        if self._A is None:
            self._A=self.evaluate(np.zeros(self.ndof),True)[2].tocsc()
        return self._A
    def stress_field(self,x):
        loc=self._local_values(x)
        g=np.einsum('ei,eqic->eqc',loc,self.D)
        return np.stack([g[:,:,1],-g[:,:,0]],axis=-1)
    def stress_norm(self,x,band):
        s=self.stress_field(x)
        return float(np.sqrt(np.sum(self.weights[band]*np.sum(s[band]**2,axis=-1))))
    def solve(self,x0=None,rtol=2e-10,maxiter=30):
        x=np.zeros(self.ndof) if x0 is None else np.asarray(x0,float).copy()
        fref=max(np.linalg.norm(self.evaluate(np.zeros(self.ndof),False)[1]),1e-14)
        hist=[]; t0=time.process_time()
        for it in range(maxiter):
            E,r,K=self.evaluate(x,True); rel=np.linalg.norm(r)/fref; hist.append(rel)
            if rel<=rtol: break
            lu=splu(K.tocsc()); z=lu.solve(r); rz=float(r@z); a=1.
            for _ in range(30):
                En,_=self.evaluate(x-a*z,False)
                if En<=E-1e-4*a*rz+1e-14: break
                a*=.5
            else: raise RuntimeError(f'Armijo failed at relres={rel:.3e}')
            x-=a*z
        E,r=self.evaluate(x,False); rel=np.linalg.norm(r)/fref
        return x,dict(converged=bool(rel<=rtol),relres=float(rel),iters=len(hist)-1,cpu_s=time.process_time()-t0,energy=E,history=hist)

def distance_to_interface(points,p):
    x=points[:,0]; y=points[:,1]; h=1e-5
    f=level_np(x,y,p)
    gx=(level_np(x+h,y,p)-level_np(x-h,y,p))/(2*h)
    gy=(level_np(x,y+h,p)-level_np(x,y-h,p))/(2*h)
    return np.abs(f)/np.maximum(np.sqrt(gx*gx+gy*gy),1e-12)

def cert_bound(FE,r,A_lu):
    val=float(r@A_lu.solve(r))
    return float(np.sqrt(max(val,0.)/FE.qmin))

def _audit_enriched_level(FE, uh_exact, v_h, band, b_alg, level_name, theta_mark=.5):
    n0=len(uh_exact)
    vH=np.r_[v_h,np.zeros(FE.ndof-n0)]
    E,r,K=FE.evaluate(vH,True)
    z=splu(K.tocsc()).solve(r)
    vplus=vH-z
    _,rplus=FE.evaluate(vplus,False)
    luA=splu(FE.stiffness_zero())
    Bsp=cert_bound(FE,rplus,luA)
    eta=FE.stress_norm(z,band)
    uH,solve_meta=FE.solve(np.r_[uh_exact,np.zeros(FE.ndof-n0)],rtol=2e-11)
    e_sp=np.r_[uh_exact,np.zeros(FE.ndof-n0)]-uH
    E_sp=FE.stress_norm(e_sp,band)
    lo=max(0.,eta-Bsp-b_alg); hi=eta+Bsp+b_alg
    covered=(lo-1e-10<=E_sp<=hi+1e-10)
    s_eta=FE.stress_field(z); s_true=FE.stress_field(e_sp)
    etaT2=np.sum(FE.weights*band*np.sum(s_eta*s_eta,axis=-1),axis=1)
    trueT2=np.sum(FE.weights*band*np.sum(s_true*s_true,axis=-1),axis=1)
    total_eta=float(np.sqrt(etaT2.sum())); total_bound=Bsp+b_alg
    order=np.argsort(etaT2)[::-1]; csum=np.cumsum(etaT2[order])
    n10=max(1,int(np.ceil(.10*FE.ne)))
    share10=float(etaT2[order[:n10]].sum()/max(etaT2.sum(),1e-30))
    capture10=float(trueT2[order[:n10]].sum()/max(trueT2.sum(),1e-30))
    lb10=(max(0.,np.sqrt(share10)*total_eta-total_bound)/max(total_eta+total_bound,1e-30))**2
    nmark=int(np.searchsorted(csum,theta_mark*max(etaT2.sum(),1e-30))+1)
    marked=order[:nmark]
    mark_share=float(etaT2[marked].sum()/max(etaT2.sum(),1e-30))
    mark_capture=float(trueT2[marked].sum()/max(trueT2.sum(),1e-30))
    lbmark=(max(0.,np.sqrt(mark_share)*total_eta-total_bound)/max(total_eta+total_bound,1e-30))**2
    active=trueT2>1e-18*max(trueT2.max(),1e-30)
    corr=float(spearmanr(etaT2[active],trueT2[active]).statistic) if active.sum()>2 else np.nan
    disc=FE.stress_norm(z-e_sp,band)/max(E_sp,1e-30)
    cos=float(np.sum(FE.weights[band]*np.sum(s_eta[band]*s_true[band],axis=-1))/max(eta*E_sp,1e-30))
    return dict(level=level_name,ndof=FE.ndof,relres=solve_meta['relres'],spatial_error=E_sp,
      tangent_norm=eta,tangent_relative_discrepancy=disc,tangent_cosine=cos,effectivity=eta/max(E_sp,1e-30),
      B_sp=Bsp,b_alg=b_alg,interval_lower=lo,interval_upper=hi,interval_width=hi-lo,interval_covered=covered,
      local_density_rank_corr=corr,top10_indicator_share=share10,top10_true_capture=capture10,top10_certified_lower=lb10,
      doerfler_theta=theta_mark,marked_elements=nmark,marked_indicator_share=mark_share,
      marked_true_capture=mark_capture,marked_certified_lower=lbmark,solve_cpu=solve_meta['cpu_s'],
      indicator_density=etaT2,true_density=trueT2,tangent_vector=z,true_spatial_vector=e_sp)

def one_case(case,p,nq=8,ntheta=None,red=1,perturb=1e-2,theta_mark=.5):
    shape=int(round(float(p[6])))
    nt=ntheta if ntheta is not None else (16 if shape==2 else 12)
    M=MultiCurvedP2(p,nt,red)
    levels=[0,1,3,6,10]
    FEs={m:NestedBubbleFEM(M,nq=nq,nmodes=m) for m in levels}
    H0=FEs[0]
    # Check exact restriction of the common quadrature-defined energy for all levels.
    rng=np.random.default_rng(20261124+shape)
    xrand=rng.normal(size=H0.ndof)*.02
    restrict=[]
    for m in levels[1:]:
        FE=FEs[m]; xemb=np.r_[xrand,np.zeros(FE.ndof-H0.ndof)]
        E0,r0=H0.evaluate(xrand,False); E1,r1=FE.evaluate(xemb,False)
        restrict.append(dict(level=m,energy_rel=abs(E1-E0)/max(abs(E0),1.),
          residual_rel=float(np.linalg.norm(r1[:H0.ndof]-r0)/max(np.linalg.norm(r0),1.))))
    # Solve each nested equilibrium sequentially.
    solutions={}; metas={}
    xprev=None
    for m in levels:
        FE=FEs[m]
        if m==0: x0=None
        else: x0=np.r_[xprev,np.zeros(FE.ndof-len(xprev))]
        sol,meta=FE.solve(x0,rtol=2e-11)
        solutions[m]=sol; metas[m]=meta; xprev=sol
    # All levels use the same physical quadrature points.
    pts=H0.points.reshape(-1,2)
    d=distance_to_interface(pts,p).reshape(H0.ne,-1)
    band=d<=.10
    # Interlevel stress increments; these are not assumed to be monotone.
    increments=[]
    for ma,mb in zip(levels[:-1],levels[1:]):
        FA,FB=FEs[ma],FEs[mb]
        xa=solutions[ma]; xb=solutions[mb]
        xa_emb=np.r_[xa,np.zeros(FB.ndof-len(xa))]
        inc=FB.stress_norm(xa_emb-xb,band)
        increments.append(dict(from_level=ma,to_level=mb,incremental_stress=inc,
          cpu_to_level=metas[mb]['cpu_s']))
    # Controlled coarse algebraic perturbation.  The exact coarse solution is
    # known only for audit; the estimator receives v_h, not u_h^*.
    A0=H0.stiffness_zero(); luA0=splu(A0)
    direction=luA0.solve(rng.normal(size=H0.ndof))
    nrm=np.sqrt(max(float(direction@(A0@direction)),1e-30)); direction/=nrm
    v_h=solutions[0].copy()
    if perturb>0:
        base_stress=H0.stress_norm(direction,band)
        target=perturb*max(FEs[1].stress_norm(np.r_[solutions[0],np.zeros(FEs[1].ndof-H0.ndof)]-solutions[1],band),1e-10)
        v_h += target*direction/max(base_stress,1e-12)
    r_h=H0.evaluate(v_h,False)[1]
    b_alg=cert_bound(H0,r_h,luA0)
    # Audit tangent estimator in every enrichment level.
    estimator_rows=[]
    for m in levels[1:]:
        row=_audit_enriched_level(FEs[m],solutions[0],v_h,band,b_alg,f'P2+bubble{m}',theta_mark)
        row.update(case=case,shape=shape,nq=nq,ntheta=nt,nelem=H0.ne,coarse_ndof=H0.ndof,
          perturbation_scale=perturb,coarse_relres=metas[0]['relres'])
        # Arrays are retained only for local postprocessing, not CSV.
        estimator_rows.append(row)
    # Full coupled tangent vs bubble-block-only approximation at the first level.
    FE=FEs[1]; vH=np.r_[v_h,np.zeros(FE.ndof-H0.ndof)]
    _,r,K=FE.evaluate(vH,True)
    zfull=splu(K.tocsc()).solve(r)
    Kbb=K[H0.ndof:,H0.ndof:].tocsc(); zb=spsolve(Kbb,r[H0.ndof:])
    zblock=np.r_[np.zeros(H0.ndof),zb]
    e01=np.r_[solutions[0],np.zeros(FE.ndof-H0.ndof)]-solutions[1]
    E01=FE.stress_norm(e01,band)
    block_err=FE.stress_norm(zblock-e01,band)/max(E01,1e-30)
    full_err=FE.stress_norm(zfull-e01,band)/max(E01,1e-30)
    for row in estimator_rows:
        row.pop('indicator_density',None); row.pop('true_density',None)
        row.pop('tangent_vector',None); row.pop('true_spatial_vector',None)
    return dict(case=case,shape=shape,ntheta=nt,red=red,nq=nq,nelem=H0.ne,
      coarse_ndof=H0.ndof,coarse_relres=metas[0]['relres'],
      H1_ndof=FEs[1].ndof,H2_ndof=FEs[3].ndof,H3_ndof=FEs[6].ndof,H4_ndof=FEs[10].ndof,
      H1_relres=metas[1]['relres'],H2_relres=metas[3]['relres'],H3_relres=metas[6]['relres'],H4_relres=metas[10]['relres'],
      restriction_energy_rel_max=max(x['energy_rel'] for x in restrict),
      restriction_residual_rel_max=max(x['residual_rel'] for x in restrict),
      b_alg=b_alg,perturbation_scale=perturb,full_tangent_rel_error_H1=full_err,
      bubble_block_rel_error_H1=block_err,
      level_energy=[dict(level=m,energy=FEs[m].evaluate(solutions[m],False)[0],cpu=metas[m]['cpu_s']) for m in levels],
      interlevel=increments,estimators=estimator_rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--nq',type=int,default=8)
    ap.add_argument('--perturb',type=float,default=1e-2)
    ap.add_argument('--cases-per-geometry',type=int,default=2)
    ap.add_argument('--out',type=str,default=str(HERE/'results_nq8'))
    args=ap.parse_args()
    data_path=PACKAGE_ROOT/'certified_results_dense/materials.csv'
    mats=pd.read_csv(data_path)
    selected=[]
    for sh in range(3):
        for _,row in mats[mats['shape']==sh].head(args.cases_per_geometry).iterrows():
            selected.append((row['case'],np.asarray(json.loads(row['params']),float)))
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    case_rows=[]; estimator_rows=[]; increment_rows=[]; energy_rows=[]
    with threadpool_limits(limits=1):
        for case,p in selected:
            print('RUN',case,'shape',int(p[6]),'nq',args.nq,flush=True)
            row=one_case(case,p,nq=args.nq,perturb=args.perturb)
            case_rows.append({k:v for k,v in row.items() if k not in ['estimators','interlevel','level_energy']})
            estimator_rows.extend(row['estimators'])
            increment_rows.extend([dict(case=case,shape=int(p[6]),**x) for x in row['interlevel']])
            energy_rows.extend([dict(case=case,shape=int(p[6]),**x) for x in row['level_energy']])
            pd.DataFrame(case_rows).to_csv(out/'nested_enriched_case_summary.csv',index=False)
            pd.DataFrame(estimator_rows).to_csv(out/'nested_enriched_estimator_audit.csv',index=False)
            pd.DataFrame(increment_rows).to_csv(out/'nested_enriched_interlevel_increments.csv',index=False)
            pd.DataFrame(energy_rows).to_csv(out/'nested_enriched_energy_levels.csv',index=False)
            print('  ndof',row['coarse_ndof'],row['H1_ndof'],row['H2_ndof'],row['H3_ndof'],row['H4_ndof'],
                  'restrict',row['restriction_energy_rel_max'],row['restriction_residual_rel_max'],
                  'full-vs-block',row['full_tangent_rel_error_H1'],row['bubble_block_rel_error_H1'],flush=True)
            print('  estimator levels',[(x['level'],round(x['tangent_relative_discrepancy'],4),round(x['tangent_cosine'],6),x['interval_covered']) for x in row['estimators']],flush=True)
            print('  increments',[(x['from_level'],x['to_level'],round(x['incremental_stress'],6)) for x in row['interlevel']],flush=True)
    est=pd.DataFrame(estimator_rows)
    if len(est):
        sm=est.groupby('level').agg({c:['mean','min','max'] for c in ['tangent_relative_discrepancy','tangent_cosine','effectivity','B_sp','b_alg','interval_covered','local_density_rank_corr','top10_true_capture','top10_certified_lower','marked_true_capture','marked_certified_lower','interval_width']}).reset_index()
        sm.to_csv(out/'nested_enriched_level_summary.csv',index=False)
    print('\nCASE SUMMARY\n',pd.DataFrame(case_rows).to_string(index=False),flush=True)
    print('\nESTIMATOR SUMMARY\n',est.groupby('level')[['tangent_relative_discrepancy','tangent_cosine','effectivity','interval_covered','local_density_rank_corr','top10_true_capture','marked_true_capture']].mean().to_string(),flush=True)
    print('\nINCREMENTS\n',pd.DataFrame(increment_rows).groupby(['from_level','to_level'])['incremental_stress'].agg(['mean','min','max']).to_string(),flush=True)

if __name__=='__main__':
    main()
