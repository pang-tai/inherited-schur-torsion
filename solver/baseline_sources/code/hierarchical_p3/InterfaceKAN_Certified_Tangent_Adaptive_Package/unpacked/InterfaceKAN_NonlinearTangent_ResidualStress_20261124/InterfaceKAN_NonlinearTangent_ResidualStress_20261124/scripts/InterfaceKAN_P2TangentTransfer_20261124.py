import os,sys,time,math
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd,torch
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from torch.nn.utils import parameters_to_vector
P=str(Path(__file__).resolve().with_name('InterfaceKAN_TangentGoal_Gradient_20261124.py'))
import importlib.util
sp=importlib.util.spec_from_file_location('tg',P);tg=importlib.util.module_from_spec(sp);sp.loader.exec_module(tg)
from fitted_multigeometry_p2 import MultiCurvedP2
from evaluate_reference import stresses
from variational_basis import fit_reduced,basis_grad
OUT=Path(__file__).resolve().parents[1]/'results'/'InterfaceKAN_P2TangentTransfer_20261124_results';OUT.mkdir(exist_ok=True)
SEEDS=[115,116,117]

def p2_stress_matrix(M,Z):
    if M._finder is None:
        import matplotlib.tri as mtri
        tri=mtri.Triangulation(M.p1.xy[:,0],M.p1.xy[:,1],M.p1.tri)
        M._finder=tri.get_trifinder()
    z=np.asarray(Z,float);ids=np.asarray(M._finder(z[:,0],z[:,1]))
    if (ids<0).any():raise ValueError('probe outside P2 base mesh')
    xyz=M.xy[M.tri[ids]]
    a=xyz[:,1]-xyz[:,0];b=xyz[:,2]-xyz[:,0];v=z-xyz[:,0]
    det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    r=(v[:,0]*b[:,1]-v[:,1]*b[:,0])/det
    s=(a[:,0]*v[:,1]-a[:,1]*v[:,0])/det
    dl=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
    for _ in range(9):
        l=np.stack([1-r-s,r,s],axis=1)
        dNN=np.stack([(4*l[:,k]-1)[:,None]*dl[k] for k in range(3)]+[4*(l[:,i,None]*dl[j]+l[:,j,None]*dl[i]) for i,j in ((0,1),(1,2),(2,0))],axis=1)
        cur=np.einsum('ni,nic->nc',np.column_stack([l[:,k]*(2*l[:,k]-1) for k in range(3)]+[4*l[:,i]*l[:,j] for i,j in ((0,1),(1,2),(2,0))]),xyz)
        jac=np.einsum('nic,nir->ncr',xyz,dNN)
        delta=np.linalg.solve(jac,(z-cur)[...,None])[...,0]
        r+=delta[:,0];s+=delta[:,1]
        if np.max(abs(delta))<1e-12:break
    l=np.stack([1-r-s,r,s],axis=1)
    dNN=np.stack([(4*l[:,k]-1)[:,None]*dl[k] for k in range(3)]+[4*(l[:,i,None]*dl[j]+l[:,j,None]*dl[i]) for i,j in ((0,1),(1,2),(2,0))],axis=1)
    jac=np.einsum('nic,nir->ncr',xyz,dNN);inv=np.linalg.inv(jac)
    grads=np.einsum('nir,nrc->nic',dNN,inv)
    gids=M.tri[ids];fids=M.free_map[gids]
    rows=[];cols=[];vals=[]
    for k in range(len(z)):
        for j in range(6):
            col=int(fids[k,j])
            if col>=0:
                rows.extend([2*k,2*k+1]);cols.extend([col,col]);vals.extend([float(grads[k,j,1]),float(-M.kappa*grads[k,j,0])])
    return coo_matrix((vals,(rows,cols)),shape=(2*len(z),M.numfree)).tocsr()

def p2_third_contraction(M,p,u,y,z):
    uall=M.values(u);yall=M.values(y);zall=M.values(z)
    ue=uall[M.tri];ye=yall[M.tri];ze=zall[M.tri]
    g=np.einsum('ei,ekic->ekc',ue,M.D)
    hy=np.einsum('ei,ekic->ekc',ye,M.D)
    hz=np.einsum('ei,ekic->ekc',ze,M.D)
    rho=np.sqrt(np.sum(g*g,axis=2)+1e-24)
    gy=np.sum(g*hy,axis=2);gz=np.sum(g*hz,axis=2);yz=np.sum(hy*hz,axis=2)
    qf=M.q[:,None];lam=float(p[4])
    t=(lam*qf*qf)[...,None]*(g/rho[...,None]*yz[...,None]+(hz*gy[...,None]+hy*gz[...,None])/rho[...,None]-g*(gy*gz/rho**3)[...,None])
    local=np.einsum('ek,ekd,ekid->ei',M.weights,t,M.D)
    idx=M.index
    return np.bincount(idx[idx>=0],weights=local[idx>=0],minlength=M.numfree)

def weighted_norm(x,w):return float(np.sqrt(np.sum(w[:,None]*np.asarray(x)**2)))
def weighted_cos(a,b,w):
    den=weighted_norm(a,w)*weighted_norm(b,w)
    return float(np.sum(w[:,None]*a*b)/den) if den>0 else np.nan

def get_alpha(model,p):
    C=tg.C;xc=tg.xy(C);meanq=float(C.qfield(p).mean())
    u=tg.net_output(model,p,xc,meanq,False).detach().numpy()
    coeff,st=fit_reduced(C,p,u,'signed',.75,maxiter=120)
    B,G=basis_grad(xc,p,mode='signed',width=.75)
    sc=np.ones(16);q=C.qfield(p)
    for k in range(15):
        full=np.zeros(C.n);full[:]=B[k]
        gr=np.einsum('ei,qid->eqd',full[C.elem],C.D)
        sc[k+1]=max(float(np.sqrt(np.sum(C.w[None,:]*q*np.sum(gr*gr,axis=2)))),1e-6)
    beta=coeff*sc
    return beta,sc,st

def main():
    cases=[]
    for sh in range(3):
        for j,p in enumerate(tg.gs.generate(4,sh,20261128+971*sh,OOD=True)):
            cases.append((f'g{sh}_{j}',sh,p))
    models={}
    for seed in SEEDS:
        m=tg.gs.DualKAN().double();m.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt',map_location='cpu',weights_only=True));m.eval();models[seed]=m
    rows=[];meta=[];timing=[];per=[]
    for case,sh,p in cases:
        print('CASE',case,flush=True)
        Z,side,iface,dist,w=tg.probes_and_weights(p)
        high=MultiCurvedP2(p,24,2);uh,sth=high.solve(rtol=2e-9);_,gh=high.value_gradient(uh,Z);tauh=stresses(gh)
        gap32=np.nan;rel32=np.nan
        if int(case.rsplit('_',1)[1])<2:
            high32=MultiCurvedP2(p,32,2);u32,s32=high32.solve(rtol=2e-9);_,g32=high32.value_gradient(u32,Z);t32=stresses(g32)
            gap32=weighted_norm(t32-tauh,w)/max(weighted_norm(t32,w),1e-30);rel32=s32['relres']
        meta.append(dict(case=case,shape=sh,p2_high_relres=sth['relres'],p2_high_dof=high.numfree,p2_32_relres=rel32,p2_24_32_gap=gap32))
        for nt,rf in [(12,1),(16,1)]:
            t0=time.process_time();M=MultiCurvedP2(p,nt,rf);mesh_t=time.process_time()-t0
            S=p2_stress_matrix(M,Z);w2=np.repeat(w,2)
            # S operator audit against P2.value_gradient
            test=np.random.default_rng(123+sh).normal(size=M.numfree)
            _,gt=M.value_gradient(test,Z);errS=np.linalg.norm(S@test-np.column_stack([gt[:,1],-M.kappa*gt[:,0]]).reshape(-1))/max(np.linalg.norm(S@test),1e-30)
            # coarse tangent-space exact nonlinear reference
            ustar,stq=M.solve(rtol=2e-9);_,gstar=M.value_gradient(ustar,Z);taustar=stresses(gstar)
            for seed,model in models.items():
                beta,sc,proj=get_alpha(model,p)
                meanq=float(tg.C.qfield(p).mean())
                up=tg.net_output(model,p,M.xy,meanq,False).detach().numpy()
                B,_=basis_grad(M.xy,p,mode='signed',width=.75)
                vnodes=beta[0]*up+beta[1:]@(B/sc[1:,None])
                v=vnodes[M.free]
                E,r,K=M.energy_grad_hessian(v,True)
                t0=time.process_time();z=spsolve(K,r);solve_t=time.process_time()-t0
                Sz=(S@z).reshape(-1,2)
                _,gv=M.value_gradient(v,Z);tauv=stresses(gv)
                _,gz=M.value_gradient(z,Z);tauz=stresses(gz)
                e_q= tauv-taustar
                transfer_rel=weighted_norm(tauz-e_q,w)/max(weighted_norm(e_q,w),1e-30)
                transfer_cos=weighted_cos(tauz,e_q,w)
                # Continuous corrected KAN stress
                _,gnet=tg.net_output(model,p,Z,meanq,True)
                _,G=basis_grad(Z,p,mode='signed',width=.75)
                taucont=stresses(beta[0]*gnet.detach().numpy()+np.einsum('k,knc->nc',beta[1:],G/sc[1:,None,None]))
                actual=taucont-tauh
                interpolation=taucont-tauv
                coarse_high=taustar-tauh
                est_full=interpolation+tauz
                full_rel=weighted_norm(est_full-actual,w)/max(weighted_norm(actual,w),1e-30)
                full_cos=weighted_cos(est_full,actual,w)
                after=weighted_norm(taucont-est_full-tauh,w)/max(weighted_norm(actual,w),1e-30)
                after_old=weighted_norm(taucont-tauz-tauh,w)/max(weighted_norm(actual,w),1e-30)
                row=dict(case=case,shape=sh,seed=seed,ntheta=nt,refinements=rf,dof=M.numfree,
                    p2_high_error=weighted_norm(actual,w),p2_high_norm=weighted_norm(tauh,w),
                    same_p2_transfer_rel=transfer_rel,same_p2_transfer_cos=transfer_cos,
                    same_p2_error_norm=weighted_norm(e_q,w),tangent_est_norm=weighted_norm(tauz,w),
                    interpolation_gap=weighted_norm(interpolation,w),coarse_high_p2_gap=weighted_norm(coarse_high,w),
                    full_est_rel_error=full_rel,full_est_cos=full_cos,full_est_norm=weighted_norm(est_full,w),
                    p2_error_after_full_est_ratio=after,p2_error_after_tangent_only_ratio=after_old,
                    S_matrix_rel_error=errS,p2_coarse_solve_res=stq['relres'],p2_tangent_res_norm=float(np.linalg.norm(r)),
                    p2_tangent_solve_s=solve_t,projection_energy=proj['fun'] if 'fun' in proj else np.nan)
                rows.append(row)
                for ii in sorted(set(iface.tolist())):
                    for ss in ['inclusion','matrix']:
                        mm=(iface==ii)&(side==ss)
                        if mm.sum()<4:continue
                        ww=w[mm];ww=ww/ww.sum()
                        per.append(dict(case=case,shape=sh,seed=seed,ntheta=nt,interface_id=ii,side=ss,
                            actual=weighted_norm(actual[mm],ww),est_full=weighted_norm(est_full[mm],ww),
                            full_rel=weighted_norm(est_full[mm]-actual[mm],ww)/max(weighted_norm(actual[mm],ww),1e-30),
                            full_cos=weighted_cos(est_full[mm],actual[mm],ww),
                            after=weighted_norm((taucont-est_full-tauh)[mm],ww)/max(weighted_norm(actual[mm],ww),1e-30)))
                print('  ',nt,seed,'dof',M.numfree,'transfer',round(transfer_rel,4),'full_rel',round(full_rel,3),'after',round(after,3),'mesh_t',round(mesh_t,3),'solve_t',round(solve_t,4),flush=True)
    pd.DataFrame(meta).to_csv(OUT/'p2_reference_meta.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'p2_tangent_transfer.csv',index=False)
    pd.DataFrame(per).to_csv(OUT/'p2_tangent_by_phase.csv',index=False)
    print('DONE',OUT,flush=True)
if __name__=='__main__':main()
