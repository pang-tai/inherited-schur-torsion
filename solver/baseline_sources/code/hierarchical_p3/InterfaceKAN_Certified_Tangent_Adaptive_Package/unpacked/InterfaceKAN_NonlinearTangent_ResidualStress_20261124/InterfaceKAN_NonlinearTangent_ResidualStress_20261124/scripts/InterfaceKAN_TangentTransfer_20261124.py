import os, sys, time, json, math
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np, pandas as pd, torch
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]/'source_bundle'/'InterfaceKAN_MixedGradient'
SRC=ROOT/'source/InterfaceKAN_Matched_Geometry_Study_20261024'
P2SRC=ROOT/'p2_source'
CP2=SRC/'legacy/InterfaceKAN_Research/dependencies/Interface_KAN_P2_Optimized_20261024'
sys.path.insert(0,str(SRC)); sys.path.insert(0,str(P2SRC)); sys.path.insert(0,str(CP2)); sys.path.insert(0,str(CP2.parent/'Interface_KAN_LocalProjection_20261024/Interface_KAN_Verified_Stress'))
import geometry_study as gs
from geometry_fem import CutQ1, level_np
from fitted_multigeometry_p2 import MultiCurvedP2, _geometry
from evaluate_reference import stresses
from variational_basis import fit_reduced, basis_grad

torch.set_num_threads(1)
OUT=Path(__file__).resolve().parents[1]/'results'/'InterfaceKAN_TangentTransfer_20261124_results'; OUT.mkdir(exist_ok=True)
MESHES=[(17,13),(33,25),(49,37)]
SEEDS=[112,113,114]


def xy(M): return np.column_stack([M.X.ravel(),M.Y.ravel()])
def t64(a): return torch.as_tensor(a,dtype=torch.float64)

def eval_model(model,p,z,meanq):
    zt=t64(z).requires_grad_(True)
    pp=t64(np.repeat(np.asarray(p)[None,:],len(z),axis=0))
    mm=t64(np.full(len(z),meanq))
    u=model(zt,pp,mm)
    g=torch.autograd.grad(u.sum(),zt)[0]
    return u.detach().cpu().numpy(),g.detach().cpu().numpy()

def probes_and_weights(p, ntheta=96, distances=(.014,.028)):
    curves=_geometry(p,ntheta)
    Z=[]; side=[]; iface=[]; dist=[]; w=[]; theta_id=[]
    # Arc-length weights, normalized to equal total weight per interface, side and distance.
    for k,line in enumerate(curves):
        h=1e-6
        gf=np.column_stack([
            (level_np(line[:,0]+h,line[:,1],p)-level_np(line[:,0]-h,line[:,1],p))/(2*h),
            (level_np(line[:,0],line[:,1]+h,p)-level_np(line[:,0],line[:,1]-h,p))/(2*h)])
        nn=gf/np.maximum(np.linalg.norm(gf,axis=1)[:,None],1e-14)
        prev=np.roll(line,1,axis=0); nex=np.roll(line,-1,axis=0)
        ds=.5*(np.linalg.norm(line-prev,axis=1)+np.linalg.norm(nex-line,axis=1))
        ds=ds/ds.sum()/len(curves)
        for sg in (-1,1):
            for dd in distances:
                zz=line+sg*dd*nn
                ph=level_np(zz[:,0],zz[:,1],p)
                valid=(ph*sg>0)&(np.max(np.abs(zz),axis=1)<.97)
                for i in np.where(valid)[0]:
                    Z.append(zz[i]); side.append('inclusion' if sg<0 else 'matrix')
                    iface.append(k);dist.append(dd);w.append(ds[i]/(2*len(distances)))
                    theta_id.append(i)
    return np.asarray(Z),np.asarray(side,object),np.asarray(iface,int),np.asarray(dist,float),np.asarray(w,float),np.asarray(theta_id,int)

def make_cases():
    cases=[]
    for shape in range(3):
        got=0; seed=20261126+shape*971; attempt=0
        while got<4 and attempt<30:
            pp=gs.generate(1,shape,seed+attempt,OOD=True)[0]
            try:
                # quick geometry / P2 construction validity check
                _=MultiCurvedP2(pp,24,2)
                cases.append((shape,got,pp)); got+=1
            except Exception as e:
                print('SKIP_CASE',shape,seed+attempt,type(e).__name__,str(e)[:100],flush=True)
            attempt+=1
        if got<4: raise RuntimeError(f'could not make 4 valid cases for shape {shape}')
    return cases

def stress_vec_from_grad(g): return stresses(np.asarray(g,float))

def eval_cont_corrected(model,p,coeff,Z,meanq):
    u,g=eval_model(model,p,Z,meanq)
    B,G=basis_grad(Z,p,mode='signed',width=.75)
    uc=coeff[0]*u + coeff[1:]@B
    gc=coeff[0]*g + np.einsum('k,knc->nc',coeff[1:],G)
    return uc,stress_vec_from_grad(gc)

def q1_stress(M,field,Z):
    _,g=M.interp(np.asarray(field).reshape(M.nx,M.ny),Z)
    return stress_vec_from_grad(g)

def weighted_norm(x,w):
    # x shape (nprobe,2), w sums to one
    return float(np.sqrt(np.sum(w[:,None]*np.asarray(x)**2)))

def weighted_cos(a,b,w):
    aa=np.asarray(a);bb=np.asarray(b);num=np.sum(w[:,None]*aa*bb)
    den=weighted_norm(aa,w)*weighted_norm(bb,w)
    return float(num/den) if den>0 else np.nan

def run():
    cases=make_cases()
    print('CASES',[(s,i,np.round(p,4).tolist()) for s,i,p in cases],flush=True)
    # Reuse exact model checkpoints from the previous mixed-gradient audit.
    models={}
    for seed in SEEDS:
        model=gs.DualKAN().double()
        ck=SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt'
        model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
        model.eval(); assert gs.parameters(model)==7191
        models[seed]=model
    meta=[]; rows=[]; p2rows=[]; timrows=[]; decomp=[]
    for shape,ci,p in cases:
        case=f'g{shape}_c{ci}'
        print('\nCASE',case,'p=',p,flush=True)
        Z,side,iface,dist,wprobe,thetaid=probes_and_weights(p)
        # Independent P2 reference; use a higher mesh for a subset as a sensitivity audit.
        t0=time.process_time(); P2=MultiCurvedP2(p,24,2); up2,st2=P2.solve(rtol=2e-9); p2time=time.process_time()-t0
        _,g2=P2.value_gradient(up2,Z); tau2=stress_vec_from_grad(g2)
        meta.append(dict(case=case,shape=shape,case_index=ci,p2_relres=st2['relres'],p2_iters=st2['iters'],p2_seconds=st2['seconds'],n_p2_dof=P2.numfree,nprobe=len(Z)))
        if ci<2:
            t0=time.process_time(); P232=MultiCurvedP2(p,32,2); up232,st232=P232.solve(rtol=2e-9)
            _,g232=P232.value_gradient(up232,Z); tau232=stress_vec_from_grad(g232)
            p2gap=weighted_norm(tau232-tau2,wprobe)/max(weighted_norm(tau232,wprobe),1e-30)
            p2rows.append(dict(case=case,shape=shape,p2_24_relres=st2['relres'],p2_32_relres=st232['relres'],p2_24_32_stress_gap=p2gap,p2_32_dof=P232.numfree,seconds=time.process_time()-t0))
        # mesh-by-mesh Q1 reference and tangent transfer
        for nx,ny in MESHES:
            M=CutQ1(nx,ny,nsub=2)
            xyn=xy(M); q=M.qfield(p); lam=float(p[4]); meanq=float(q.mean())
            # Q1 equilibrium reference in exactly this discrete space
            t0=time.process_time(); uref,stq=M.solve(p,rtol=2e-10); q1time=time.process_time()-t0
            uref_flat=uref.ravel(); tau_qref=q1_stress(M,uref,Z)
            for seed,model in models.items():
                # Original 16D correction is fitted on the manuscript's 17x13 coarse grid only.
                C=CutQ1(17,13,nsub=2); xyc=xy(C); qmean_c=float(C.qfield(p).mean())
                predc,_=eval_model(model,p,xyc,qmean_c)
                tproj=time.process_time(); coeff,projstat=fit_reduced(C,p,predc,'signed',.75,maxiter=120); projtime=time.process_time()-tproj
                predM,_=eval_model(model,p,xyn,meanq)
                Bm,_=basis_grad(xyn,p,mode='signed',width=.75)
                vfull=(coeff[0]*predM + coeff[1:]@Bm).reshape(M.nx,M.ny)
                vfree=vfull.ravel()[M.free]
                # residual and exact nonlinear tangent at the projected KAN field
                tlin=time.process_time(); energy,r,K=M.residual(vfree,q,lam,True); z=spsolve(K,r); lintime=time.process_time()-tlin
                zfull=np.zeros(M.n);zfull[M.free]=z; zgrid=zfull.reshape(M.nx,M.ny)
                e_q1=vfree-uref_flat[M.free]
                egrid=np.zeros(M.n);egrid[M.free]=e_q1;egrid=egrid.reshape(M.nx,M.ny)
                tau_v_q1=q1_stress(M,vfull,Z)
                tau_e_q1=q1_stress(M,egrid,Z)
                tau_z=q1_stress(M,zgrid,Z)
                # continuous KAN + 16D field, and its interpolation gap
                _,tau_cont=eval_cont_corrected(model,p,coeff,Z,qmean_c)
                # Decompose continuous-to-P2 error into interpolation + discrete equilibrium + Q1/P2 gap.
                e_cont_p2=tau_cont-tau2
                e_cont_q1=tau_cont-tau_v_q1
                e_q1_equil=tau_v_q1-tau_qref
                e_q1_p2=tau_qref-tau2
                closure=e_cont_q1+e_q1_equil+e_q1_p2
                closure_rel=weighted_norm(closure-e_cont_p2,wprobe)/max(weighted_norm(e_cont_p2,wprobe),1e-30)
                # Newton correction diagnostics: Q1 current field minus z should approach Q1 equilibrium.
                tau_v_minus_z=tau_v_q1-tau_z
                actual_q1=weighted_norm(e_q1_equil,wprobe)
                est_q1=weighted_norm(tau_z,wprobe)
                trans_rel=weighted_norm(tau_z-e_q1_equil,wprobe)/max(actual_q1,1e-30)
                trans_cos=weighted_cos(tau_z,e_q1_equil,wprobe)
                p2err=weighted_norm(e_cont_p2,wprobe)
                p2est=weighted_norm(tau_z,wprobe)
                p2cos=weighted_cos(tau_z,e_cont_p2,wprobe)
                corrected_p2=weighted_norm(tau_cont-tau_z-tau2,wprobe)
                # global residual norm and local transfer estimate
                rows.append(dict(case=case,shape=shape,seed=seed,nx=nx,ny=ny,energy=energy,
                    residual_norm=float(np.linalg.norm(r)),q1_relres=stq['relative_residual'],
                    q1_newton_iters=stq['iterations'],q1_s=q1time,projection_s=projtime,
                    tangent_s=lintime,projection_success=projstat['success'],projection_iters=projstat['iterations'],
                    transfer_rel_error_q1=trans_rel,transfer_cos_q1=trans_cos,
                    q1_error_stress=actual_q1,est_stress_norm=est_q1,
                    p2_stress_error_continuous=p2err,est_vs_p2_cos=p2cos,
                    est_over_p2_norm=p2est/max(p2err,1e-30),
                    p2_error_after_est_correction=corrected_p2,
                    p2_error_after_est_ratio=corrected_p2/max(p2err,1e-30),
                    interpolation_gap=weighted_norm(e_cont_q1,wprobe),
                    q1_p2_discretization_gap=weighted_norm(e_q1_p2,wprobe),
                    q1_equilibrium_component=actual_q1,
                    decomposition_closure_rel=closure_rel,
                    eta=est_q1**2,meanq=meanq,lambda_=lam,contrast=float(p[3]),
                    probes=len(Z),projection_energy_drop=projstat['energy_drop']))
                # Save per stratum transfer and P2 comparison.
                for ii in sorted(set(iface.tolist())):
                    for ss in ['inclusion','matrix']:
                        mask=(iface==ii)&(side==ss)
                        if mask.sum()<4: continue
                        for dd in sorted(set(dist.tolist())):
                            mm=mask & np.isclose(dist,dd)
                            if mm.sum()<4: continue
                            ww=wprobe[mm];ww=ww/ww.sum()
                            rows[-1].setdefault('dummy',0)
                            p2rows.append(dict(case=case,shape=shape,seed=seed,nx=nx,ny=ny,interface_id=ii,side=ss,distance=dd,
                                q1_transfer_rel=weighted_norm((tau_z-tau_e_q1)[mm],ww)/max(weighted_norm(tau_e_q1[mm],ww),1e-30),
                                q1_transfer_cos=weighted_cos(tau_z[mm],tau_e_q1[mm],ww),
                                p2_actual_error=weighted_norm(e_cont_p2[mm],ww),
                                p2_estimate=weighted_norm(tau_z[mm],ww),
                                p2_est_cos=weighted_cos(tau_z[mm],e_cont_p2[mm],ww),
                                p2_corrected_error=weighted_norm((tau_cont-tau_z-tau2)[mm],ww),
                                interpolation_gap=weighted_norm(e_cont_q1[mm],ww),
                                q1_p2_gap=weighted_norm(e_q1_p2[mm],ww)))
                print('  mesh',nx,ny,'seed',seed,'q1trans',round(trans_rel,3),'p2err',round(p2err,4),'ratio',round(corrected_p2/max(p2err,1e-30),3),'times',round(projtime,3),round(lintime,3),flush=True)
    pd.DataFrame(meta).to_csv(OUT/'p2_meta.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'transfer_summary.csv',index=False)
    pd.DataFrame(p2rows).to_csv(OUT/'transfer_by_stratum_and_mesh.csv',index=False)
    print('SAVED',OUT,flush=True)

if __name__=='__main__': run()
