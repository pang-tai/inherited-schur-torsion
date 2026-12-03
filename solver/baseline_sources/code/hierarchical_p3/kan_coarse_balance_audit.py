#!/usr/bin/env python3
"""KAN16 -> coarse-P2 Newton -> enriched-space tangent estimator audit."""
import os,sys,time,json,importlib.util
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np,pandas as pd,torch
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
from nested_enriched_tangent import ARCH, PACKAGE_ROOT

ROOT=ARCH/'scripts'
SRC=ARCH/'source_bundle/InterfaceKAN_MixedGradient/source/InterfaceKAN_Matched_Geometry_Study_20261024'
P2SRC=ARCH/'source_bundle/InterfaceKAN_MixedGradient/p2_source'
CP2=SRC/'legacy/InterfaceKAN_Research/dependencies/Interface_KAN_P2_Optimized_20261024'
for p in [SRC,P2SRC,CP2]:
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from fitted_multigeometry_p2 import MultiCurvedP2
from variational_basis import basis_grad
from nested_enriched_tangent import NestedBubbleFEM, distance_to_interface, cert_bound, ARCH, PACKAGE_ROOT
from hierarchical_p3_audit import HierarchicalP3FEM

def loadmod(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m

tg=loadmod('tgkan',ROOT/'InterfaceKAN_TangentGoal_Gradient_20261124.py')
p2t=loadmod('p2tkan',ROOT/'InterfaceKAN_P2TangentTransfer_20261124.py')
torch.set_num_threads(1)

def coarse_newton_step(FE,x):
    E,r,K=FE.evaluate(x,True)
    z=splu(K.tocsc()).solve(r);rz=float(r@z);a=1.
    for _ in range(30):
        En,_=FE.evaluate(x-a*z,False)
        if En<=E-1e-4*a*rz+1e-14:break
        a*=.5
    if a<1e-9: raise RuntimeError('coarse Armijo failure')
    return x-a*z,a,float(np.linalg.norm(r))

def run_case(case,p,seed=115,nq=8,ntheta=None,max_coarse_steps=5):
    shape=int(round(float(p[6]))); nt=ntheta if ntheta is not None else (16 if shape==2 else 12)
    M=MultiCurvedP2(p,nt,1)
    H0=NestedBubbleFEM(M,nq=nq,nmodes=0)
    H1=HierarchicalP3FEM(M,nq=nq)
    # Exact discrete coarse and enriched equilibria are used only for validation.
    uh,sh=H0.solve(rtol=2e-11)
    uH,sH=H1.solve(np.r_[uh,np.zeros(H1.ndof-H0.ndof)],rtol=2e-11)
    pts=H0.points.reshape(-1,2); band=distance_to_interface(pts,p).reshape(H0.ne,-1)<=.10
    e_sp=np.r_[uh,np.zeros(H1.ndof-H0.ndof)]-uH
    E_sp=H1.stress_norm(e_sp,band)
    A0=H0.stiffness_zero();A1=H1.stiffness_zero();luA0=splu(A0);luA1=splu(A1)
    # Original frozen InterfaceKAN seed and original 16D energy projection.
    model=tg.gs.DualKAN().double()
    ck=tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt'
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));model.eval()
    beta,sc,proj=p2t.get_alpha(model,p)
    meanq=float(tg.C.qfield(p).mean())
    up=tg.net_output(model,p,M.xy,meanq,False).detach().numpy()
    B,_=basis_grad(M.xy,p,mode='signed',width=.75)
    A16=np.column_stack([up[M.free],(B/sc[1:,None]).T[M.free]])
    v=A16@beta
    rows=[]
    for j in range(max_coarse_steps+1):
        rh=H0.evaluate(v,False)[1]
        b_alg=cert_bound(H0,rh,luA0)
        vH=np.r_[v,np.zeros(H1.ndof-H0.ndof)]
        _,r,K=H1.evaluate(vH,True)
        z=splu(K.tocsc()).solve(r)
        vplus=vH-z
        _,rp,Kp=H1.evaluate(vplus,True)
        Bsp=cert_bound(H1,rp,luA1)
        eta=H1.stress_norm(z,band)
        lo=max(0.,eta-Bsp-b_alg);hi=eta+Bsp+b_alg
        covered=lo-1e-10<=E_sp<=hi+1e-10
        # A second enriched Newton correction sharpens the residual certificate.
        z2=splu(Kp.tocsc()).solve(rp)
        vplus2=vplus-z2
        _,rp2=H1.evaluate(vplus2,False)
        Bsp2=cert_bound(H1,rp2,luA1)
        ztot=z+z2; eta2=H1.stress_norm(ztot,band)
        lo2=max(0.,eta2-Bsp2-b_alg);hi2=eta2+Bsp2+b_alg
        covered2=lo2-1e-10<=E_sp<=hi2+1e-10
        # Vector decomposition: (v_h-u_H*)=(v_h-u_h*)+(u_h*-u_H*).
        e_alg=np.r_[v-uh,np.zeros(H1.ndof-H0.ndof)]
        e_total=vH-uH
        decomp=H1.stress_field(e_total)-H1.stress_field(e_alg)-H1.stress_field(e_sp)
        decomp_rel=float(np.sqrt(np.sum(H1.weights[band]*np.sum(decomp[band]**2,axis=-1)))/max(H1.stress_norm(e_total,band),1e-30))
        alg_stress=H1.stress_norm(e_alg,band); total_stress=H1.stress_norm(e_total,band)
        # Local indicator/capture for the accumulated two-step tangent correction.
        stot=H1.stress_field(ztot); strue=H1.stress_field(e_sp)
        etaT2=np.sum(H1.weights*band*np.sum(stot*stot,axis=-1),axis=1)
        trueT2=np.sum(H1.weights*band*np.sum(strue*strue,axis=-1),axis=1)
        order=np.argsort(etaT2)[::-1]; n10=max(1,int(np.ceil(.10*H1.ne)))
        top10_share=float(etaT2[order[:n10]].sum()/max(etaT2.sum(),1e-30))
        top10_capture=float(trueT2[order[:n10]].sum()/max(trueT2.sum(),1e-30))
        cum=np.cumsum(etaT2[order]); nmark=int(np.searchsorted(cum,.5*max(etaT2.sum(),1e-30))+1); marked=order[:nmark]
        mark_share=float(etaT2[marked].sum()/max(etaT2.sum(),1e-30))
        mark_capture=float(trueT2[marked].sum()/max(trueT2.sum(),1e-30))
        total_eta2=float(np.sqrt(etaT2.sum())); total_bound2=Bsp2+b_alg
        mark_lower=(max(0.,np.sqrt(mark_share)*total_eta2-total_bound2)/max(total_eta2+total_bound2,1e-30))**2
        rows.append(dict(case=case,shape=shape,seed=seed,coarse_newton_updates=j,
          coarse_residual_rel=float(np.linalg.norm(rh)/max(np.linalg.norm(H0.evaluate(np.zeros(H0.ndof),False)[1]),1e-30)),
          algebraic_certificate=b_alg,spatial_true_error=E_sp,algebraic_to_spatial_ratio=b_alg/max(E_sp,1e-30),
          algebraic_stress_norm=alg_stress,total_error_stress_norm=total_stress,
          tangent_estimator_norm=eta,post_tangent_certificate=Bsp,post_certificate_to_estimator=Bsp/max(eta,1e-30),
          interval_lower=lo,interval_upper=hi,interval_width=hi-lo,interval_covered=covered,
          estimator_effectivity=eta/max(E_sp,1e-30),estimator_rel_discrepancy=H1.stress_norm(z-e_sp,band)/max(E_sp,1e-30),
          estimator_cosine=float(np.sum(H1.weights[band]*np.sum(H1.stress_field(z)[band]*H1.stress_field(e_sp)[band],axis=-1))/max(eta*E_sp,1e-30)),
          two_step_tangent_norm=eta2,two_step_post_certificate=Bsp2,two_step_certificate_to_estimator=Bsp2/max(eta2,1e-30),
          two_step_interval_lower=lo2,two_step_interval_upper=hi2,two_step_interval_width=hi2-lo2,two_step_interval_covered=covered2,
          two_step_effectivity=eta2/max(E_sp,1e-30),two_step_rel_discrepancy=H1.stress_norm(ztot-e_sp,band)/max(E_sp,1e-30),
          two_step_cosine=float(np.sum(H1.weights[band]*np.sum(H1.stress_field(ztot)[band]*H1.stress_field(e_sp)[band],axis=-1))/max(eta2*E_sp,1e-30)),
          two_step_top10_true_capture=top10_capture,two_step_top10_indicator_share=top10_share,
          two_step_dorfler_marked_elements=nmark,two_step_dorfler_true_capture=mark_capture,two_step_dorfler_certified_lower=mark_lower,
          error_decomposition_relative=decomp_rel,coarse_newton_alpha=np.nan,coarse_dof=H0.ndof,enriched_dof=H1.ndof,
          coarse_solve_relres=sh['relres'],enriched_solve_relres=sH['relres'],
          projection_initial_energy=getattr(proj,'fun',np.nan)))
        if j<max_coarse_steps:
            vnew,alpha,_=coarse_newton_step(H0,v)
            rows[-1]['coarse_newton_alpha']=alpha
            v=vnew
    return rows

def main():
    mats=pd.read_csv(str(PACKAGE_ROOT/'certified_results_dense/materials.csv'))
    selected=[]
    for sh in range(3):
        for _,mr in mats[mats['shape']==sh].head(2).iterrows():
            selected.append((mr['case'],np.asarray(json.loads(mr['params']),float)))
    rows=[]
    with threadpool_limits(limits=1):
        for case,p in selected:
            for seed in [115,116,117]:
                print('RUN',case,'seed',seed,flush=True)
                rr=run_case(case,p,seed=seed)
                rows.extend(rr)
                pd.DataFrame(rows).to_csv(HERE/'results_kan_balance.csv',index=False)
                print([(x['coarse_newton_updates'],round(x['algebraic_to_spatial_ratio'],3),round(x['post_certificate_to_estimator'],3),x['interval_covered']) for x in rr],flush=True)
    df=pd.DataFrame(rows)
    summ=df.groupby('coarse_newton_updates').agg({c:['mean','min','max'] for c in ['coarse_residual_rel','algebraic_certificate','algebraic_to_spatial_ratio','post_certificate_to_estimator','interval_width','interval_covered','estimator_effectivity','estimator_rel_discrepancy','estimator_cosine','error_decomposition_relative','two_step_effectivity','two_step_rel_discrepancy','two_step_cosine','two_step_interval_covered','two_step_dorfler_true_capture','two_step_dorfler_certified_lower']})
    summ.to_csv(HERE/'results_kan_balance_summary.csv')
    print(summ.to_string(),flush=True)
if __name__=='__main__':main()
