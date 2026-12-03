import os, sys, time, importlib.util, json
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np, pandas as pd, torch
from scipy.sparse.linalg import spsolve
from scipy.linalg import solve as dense_solve
ROOT=Path(__file__).resolve().parent / Path('unpacked/InterfaceKAN_NonlinearTangent_ResidualStress_20261124/InterfaceKAN_NonlinearTangent_ResidualStress_20261124')
sp=importlib.util.spec_from_file_location('tg',ROOT/'scripts'/'InterfaceKAN_TangentGoal_Gradient_20261124.py')
tg=importlib.util.module_from_spec(sp); sp.loader.exec_module(tg)
gs=tg.gs
from fitted_multigeometry_p2 import MultiCurvedP2
from evaluate_reference import stresses
from variational_basis import basis_grad
sp2=importlib.util.spec_from_file_location('p2t',ROOT/'scripts'/'InterfaceKAN_P2TangentTransfer_20261124.py')
p2t=importlib.util.module_from_spec(sp2); sp2.loader.exec_module(p2t)
p2_stress_matrix=p2t.p2_stress_matrix; get_alpha=p2t.get_alpha
from curved_p2_fem import NREF, GREF, QP

DL=np.array([[-1.,-1.],[1.,0.],[0.,1.]])

def ref_shape(r,s):
    l=np.array([1-r-s,r,s],float)
    N=np.array([l[k]*(2*l[k]-1) for k in range(3)]+[4*l[0]*l[1],4*l[1]*l[2],4*l[2]*l[0]])
    G=np.array([(4*l[k]-1)*DL[k] for k in range(3)]+[4*(l[0]*DL[1]+l[1]*DL[0]),4*(l[1]*DL[2]+l[2]*DL[1]),4*(l[2]*DL[0]+l[0]*DL[2])])
    H=np.array([4*np.outer(DL[k],DL[k]) for k in range(3)]+[4*(np.outer(DL[0],DL[1])+np.outer(DL[1],DL[0])),4*(np.outer(DL[1],DL[2])+np.outer(DL[2],DL[1])),4*(np.outer(DL[2],DL[0])+np.outer(DL[0],DL[2]))])
    return N,G,H

# Precompute P2 shape Hessians at volume quadrature points.
HREF=np.stack([ref_shape(r,s)[2] for r,s in QP[:,1:]],axis=0)

def local_weak_residual(M,u):
    uall=M.values(u); ue=uall[M.tri]
    g=np.einsum('ei,ekic->ekc',ue,M.D)
    rho=np.linalg.norm(g,axis=2); q=M.q[:,None]; lam=float(M.p[4])
    flux=(q+lam*q*q*rho)[:,:,None]*g
    loc=np.einsum('ek,ekc,ekic->ei',M.weights,flux,M.D)-np.einsum('ek,ki->ei',2*M.weights,NREF)
    return loc

def strong_residual_indicator(M,u):
    """P2 element residual + conormal-flux jump estimator (H1 residual norm)."""
    uall=M.values(u); ue=uall[M.tri]; pts=M.xy[M.tri]
    # Isoparametric Jacobian and inverse at quadrature points.
    J=np.einsum('eic,kir->ekcr',pts,GREF)
    inv=np.linalg.inv(J)
    gref=np.einsum('ei,kir->ekr',ue,GREF)
    gx=np.einsum('ekr,ekrc->ekc',gref,inv)
    Hmap=np.einsum('eic,kirs->ekcrs',pts,HREF)
    Hu=np.einsum('ei,kirs->ekrs',ue,HREF)
    Hcorr=Hu-np.einsum('ekc,ekcrs->ekrs',gx,Hmap)
    Hx=np.einsum('ekrc,ekrs,eksd->ekcd',inv,Hcorr,inv)
    gd=gx.copy(); gd[:,:,0]*=M.kappa
    rho=np.linalg.norm(gd,axis=2); q=M.q[:,None]; lam=float(M.p[4])
    coef=q+lam*q*q*rho
    Hc=coef[:,:,None,None]*np.eye(2)[None,None,:,:]
    Hc += (lam*q*q/np.maximum(rho,1e-14))[:,:,None,None]*gd[:,:,:,None]*gd[:,:,None,:]
    Hc[rho<1e-14]=np.broadcast_to((q+lam*q*q*rho)[:,:,None,None]*np.eye(2)[None,None,:,:],Hc.shape)[rho<1e-14]
    C=Hc.copy(); C[:,:,0,0]*=M.kappa**2; C[:,:,0,1]*=M.kappa; C[:,:,1,0]*=M.kappa
    div=C[:,:,0,0]*Hx[:,:,0,0]+2*C[:,:,0,1]*Hx[:,:,0,1]+C[:,:,1,1]*Hx[:,:,1,1]
    volres=2.0+div
    # element diameters based on the corner vertices
    base=M.p1.tri; xy=M.p1.xy
    verts=xy[base]
    hT=np.maximum.reduce([np.linalg.norm(verts[:,0]-verts[:,1],axis=1),np.linalg.norm(verts[:,1]-verts[:,2],axis=1),np.linalg.norm(verts[:,2]-verts[:,0],axis=1)])
    eta2=hT*hT*np.sum(M.weights*volres**2,axis=1)
    # Build edge adjacency from base triangles. P2 edge local order: 01,12,20.
    edge_occ={}
    local_edges=[(0,1),(1,2),(2,0)]
    for e,tri in enumerate(base):
        for le,(a,b) in enumerate(local_edges):
            va,vb=int(tri[a]),int(tri[b]); key=tuple(sorted((va,vb)))
            orient=1 if va==key[0] else -1
            edge_occ.setdefault(key,[]).append((e,le,orient))
    tt=np.array([0.1127016653792583,0.5,0.8872983346207417])
    ww=np.array([5/18,4/9,5/18])
    for key,occ in edge_occ.items():
        if len(occ)!=2: continue
        (e1,l1,o1),(e2,l2,o2)=occ
        jump2=0.0; length=0.0
        for t,wq in zip(tt,ww):
            vals=[]
            tangent=None; normal=None; dsdt=None
            for e,le,ori in ((e1,l1,o1),(e2,l2,o2)):
                tl=t if ori==1 else 1-t
                if le==0: r,s=tl,0.; dxi=np.array([1.,0.])*ori
                elif le==1: r,s=1-tl,tl; dxi=np.array([-1.,1.])*ori
                else: r,s=0.,1-tl; dxi=np.array([0.,-1.])*ori
                N,G,H=ref_shape(r,s)
                xe=M.xy[M.tri[e]]
                Je=xe.T@G
                ge=ue[e]@G@np.linalg.inv(Je)
                gde=np.array([M.kappa*ge[0],ge[1]])
                rh=np.linalg.norm(gde); qv=M.q[e]; co=qv+lam*qv*qv*rh
                fg=co*gde; fluxp=np.array([M.kappa*fg[0],fg[1]])
                tan=Je@dxi
                if tangent is None:
                    tangent=tan; dsdt=np.linalg.norm(tan); normal=np.array([tan[1],-tan[0]])/max(dsdt,1e-30)
                vals.append(fluxp)
            jmp=float((vals[0]-vals[1])@normal)
            jump2 += wq*jmp*jmp*dsdt
            length += wq*dsdt
        hE=max(np.linalg.norm(M.xy[key[0]]-M.xy[key[1]]),length)
        val=hE*jump2
        eta2[e1]+=0.5*val; eta2[e2]+=0.5*val
    return np.sqrt(np.maximum(eta2,0)), dict(volume_l2=float(np.sqrt(np.sum(M.weights*volres**2))), jump_count=sum(len(v)==2 for v in edge_occ.values()), eta_global=float(np.sqrt(np.sum(eta2))))

def goal_indicator(M,u,S,wprobe):
    E,r,K=M.energy_grad_hessian(u,True)
    t0=time.process_time(); from scipy.sparse.linalg import splu
    lu=splu(K.tocsc()); z=lu.solve(r)
    W2=np.repeat(wprobe,2); Sz=S@z
    eta2=float(np.dot(W2*Sz,Sz))
    rhs=S.T@(W2*Sz); psi=lu.solve(rhs)
    loc=local_weak_residual(M,u); idx=M.index
    c=np.zeros(M.elements); node_goal=np.zeros(M.numfree); node_res=np.zeros(M.numfree)
    for e in range(M.elements):
        free=idx[e]>=0
        locfree=loc[e,free]; ids=idx[e,free]
        c[e]=float(locfree@psi[ids])
        if len(ids):
            node_goal[ids]+=np.abs(locfree*psi[ids])/6
            node_res[ids]+=np.abs(locfree)/6
    return dict(E=E,r=r,K=K,z=z,psi=psi,eta2=eta2,c=c,node_goal=node_goal,node_res=node_res,
                identity_error=abs(c.sum()-eta2)/max(abs(eta2),1e-30),cpu_s=time.process_time()-t0)

def reduced_minimize(M,A,c0,maxiter=40):
    c=c0.copy(); t0=time.process_time(); E0=M.energy_grad_hessian(A@c)[0]
    for it in range(maxiter):
        u=A@c; E,r,K=M.energy_grad_hessian(u,True); g=A.T@r
        if np.linalg.norm(g) <= 1e-9*max(1.,np.linalg.norm(A.T@r)): break
        H=A.T@(K@A)
        try: step=dense_solve(H,-g,assume_a='pos')
        except Exception: step=np.linalg.solve(H,-g)
        dot=float(g@step); alpha=1.
        for ls in range(25):
            En=M.energy_grad_hessian(A@(c+alpha*step))[0]
            if En <= E+1e-4*alpha*dot+1e-13: break
            alpha*=.5
        if alpha<1e-8: break
        c += alpha*step
        if np.linalg.norm(alpha*step) <= 1e-10*max(1.,np.linalg.norm(c)): break
    u=A@c; E,r,K=M.energy_grad_hessian(u,True)
    return u, dict(E0=E0,E=E,energy_drop=E0-E,stationarity=float(np.linalg.norm(A.T@r)),iters=it+1,cpu_s=time.process_time()-t0,dim=A.shape[1])

def distance_to_interface(points,p):
    h=1e-5; x=points[:,0]; y=points[:,1]
    F=tg.gs.level_np(x,y,p)
    gx=(tg.gs.level_np(x+h,y,p)-tg.gs.level_np(x-h,y,p))/(2*h)
    gy=(tg.gs.level_np(x,y+h,p)-tg.gs.level_np(x,y-h,p))/(2*h)
    return np.abs(F)/np.maximum(np.sqrt(gx*gx+gy*gy),1e-12)

def run_one(case,shape,p,seed=115,budgets=(16,32,64)):
    tm=time.process_time(); M=MultiCurvedP2(p,12,1); mesh_t=time.process_time()-tm
    # Original network and 16D projection.
    model=gs.DualKAN().double(); model.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt',map_location='cpu',weights_only=True)); model.eval()
    t0=time.process_time(); beta,sc,proj=get_alpha(model,p); proj_t=time.process_time()-t0
    meanq=float(tg.C.qfield(p).mean()); up=tg.net_output(model,p,M.xy,meanq,False).detach().numpy()
    B,_=basis_grad(M.xy,p,mode='signed',width=.75)
    A16=np.column_stack([up[M.free],(B/sc[1:,None]).T[M.free]])
    u0=A16@beta
    # Probe target used in prior work.
    Z,side,iface,dist,w=tg.probes_and_weights(p); Sprobe=p2_stress_matrix(M,Z)
    # Band target: all P2 quadrature points within physical distance delta.
    Pts=M.points.reshape(-1,2); dpt=distance_to_interface(Pts,p); delta=.10
    mb=dpt<=delta; Zb=Pts[mb]; wb=M.weights.reshape(-1)[mb]
    Sband=p2_stress_matrix(M,Zb)
    t0=time.process_time(); gi=goal_indicator(M,u0,Sband,wb); goal_t=time.process_time()-t0
    eta_res, resmeta=strong_residual_indicator(M,u0)
    # High P2 reference and exact band/probe errors.
    t0=time.process_time(); High=MultiCurvedP2(p,24,2); uh,stH=High.solve(rtol=2e-9); high_t=time.process_time()-t0
    _,gHprobe=High.value_gradient(uh,Z); tauHprobe=stresses(gHprobe)
    _,g0probe=M.value_gradient(u0,Z); tau0probe=stresses(g0probe)
    probe_err0=np.sqrt(np.sum(w[:,None]*(tau0probe-tauHprobe)**2))
    # Band error evaluated at low-mesh quadrature points.
    uall=M.values(u0); gd0=np.einsum('ei,ekic->ekc',uall[M.tri],M.D)
    tau0q=np.stack([gd0[:,:,1],-gd0[:,:,0]],axis=-1).reshape(-1,2)[mb]
    _,gHq=High.value_gradient(uh,Zb); tauHq=stresses(gHq)
    band_err0=float(np.sqrt(np.sum(wb[:,None]*(tau0q-tauHq)**2)))
    # Local per-element band error contributions.
    eT2=np.zeros(M.elements); eflat=np.sum((tau0q-tauHq)**2,axis=1)*wb
    qel=np.repeat(np.arange(M.elements),M.weights.shape[1])[mb]
    np.add.at(eT2,qel,eflat)
    # DWR element and residual indicator correlations.
    c=gi['c']; abs_c=np.abs(c); res2=eta_res**2
    from scipy.stats import spearmanr
    corr_dwr=spearmanr(abs_c,eT2).statistic if np.std(abs_c)>0 and np.std(eT2)>0 else np.nan
    corr_res=spearmanr(res2,eT2).statistic if np.std(res2)>0 and np.std(eT2)>0 else np.nan
    # Same-space exact low P2 solve for estimator audit.
    t0=time.process_time(); ustar,stL=M.solve(rtol=2e-9); low_solve_t=time.process_time()-t0
    _,gstar=M.value_gradient(ustar,Zb); taustar=stresses(gstar)
    _,gbase=M.value_gradient(u0,Zb); taubase=stresses(gbase)
    same_space_err=float(np.sqrt(np.sum(wb[:,None]*(taubase-taustar)**2)))
    eta_band=float(np.sqrt(gi['eta2']))
    # Local enrichment budgets: DWR nodes first, equal-DOF residual/proximity/random controls.
    xyfree=M.xy[M.free]; dnode=distance_to_interface(xyfree,p)
    methods_out=[]
    for budget in budgets:
        scores={
            'DWR':gi['node_goal'],
            'Residual':np.zeros(M.numfree),
            'Interface':1/(dnode+1e-4),
            'Random':np.random.default_rng(7000+seed+budget+shape).random(M.numfree)
        }
        # distribute residual indicator to free nodes of each element
        for e in range(M.elements):
            ids=M.index[e]; ids=ids[ids>=0]
            if len(ids): scores['Residual'][ids]+=res2[e]/6
        for name,score in scores.items():
            ids=np.argsort(score)[-budget:]
            A=np.column_stack([A16,np.eye(M.numfree)[:,ids]])
            c0=np.r_[beta,np.zeros(len(ids))]
            ue,meta=reduced_minimize(M,A,c0)
            _,gq=M.value_gradient(ue,Zb); tauq=stresses(gq)
            eband=float(np.sqrt(np.sum(wb[:,None]*(tauq-tauHq)**2)))
            _,gp=M.value_gradient(ue,Z); taup=stresses(gp)
            eprobe=float(np.sqrt(np.sum(w[:,None]*(taup-tauHprobe)**2)))
            methods_out.append(dict(case=case,shape=shape,seed=seed,method=name,budget=budget,nfree=M.numfree,
                band_error=eband,band_ratio=eband/max(band_err0,1e-30),probe_error=eprobe,probe_ratio=eprobe/max(probe_err0,1e-30),
                energy_drop=meta['energy_drop'],stationarity=meta['stationarity'],iters=meta['iters'],reduced_dim=meta['dim'],enrich_cpu_s=meta['cpu_s']))
    return dict(case=case,shape=shape,seed=seed,nfree=M.numfree,elements=M.elements,mesh_cpu_s=mesh_t,projection_cpu_s=proj_t,
        goal_indicator_cpu_s=goal_t,goal_identity_rel=gi['identity_error'],eta_band=eta_band,same_space_band_error=same_space_err,
        eta_res_global=resmeta['eta_global'],volume_res_l2=resmeta['volume_l2'],jump_count=resmeta['jump_count'],
        band_error_base=band_err0,probe_error_base=probe_err0,high_cpu_s=high_t,low_p2_solve_cpu_s=low_solve_t,
        high_relres=stH['relres'],low_relres=stL['relres'],corr_dwr_eT2=corr_dwr,corr_res_eT2=corr_res,
        dwr_top10_share=float(np.sort(abs_c)[-max(1,int(.1*len(abs_c))):].sum()/max(abs_c.sum(),1e-30)),
        residual_top10_share=float(np.sort(res2)[-max(1,int(.1*len(res2))):].sum()/max(res2.sum(),1e-30)),
        adapt_results=methods_out)

def main():
    # 24 previously used OOD development materials: two cohorts, not a final test set.
    cases=[]
    for seed0 in [20261128,20261129]:
        for sh in range(3):
            for j,p in enumerate(gs.generate(4,sh,seed0+971*sh,OOD=True)):
                cases.append((f'g{sh}_cohort{seed0}_{j}',sh,p))
    rows=[]; ad=[]
    for ic,(case,shape,p) in enumerate(cases):
        for seed in [115,116,117]:
            print('RUN',ic+1,'/',len(cases),case,'seed',seed,flush=True)
            out=run_one(case,shape,p,seed)
            ad.extend(out.pop('adapt_results'))
            rows.append(out)
            pd.DataFrame(rows).to_csv(str(Path(__file__).resolve().parent)+'/adaptive_dev_summary_partial.csv',index=False)
            pd.DataFrame(ad).to_csv(str(Path(__file__).resolve().parent)+'/adaptive_dev_methods_partial.csv',index=False)
            print('  band',round(out['band_error_base'],5),'eta',round(out['eta_band'],5),'dwr corr',round(out['corr_dwr_eT2'],3),'res corr',round(out['corr_res_eT2'],3),'cpu high',round(out['high_cpu_s'],3),flush=True)
    pd.DataFrame(rows).to_csv(str(Path(__file__).resolve().parent)+'/adaptive_dev_summary.csv',index=False)
    pd.DataFrame(ad).to_csv(str(Path(__file__).resolve().parent)+'/adaptive_dev_methods.csv',index=False)
    print('DONE')
if __name__=='__main__': main()

# Vectorized implementation used for the production audit.
def strong_residual_indicator_fast(M,u):
    uall=M.values(u); ue=uall[M.tri]; pts=M.xy[M.tri]
    J=np.einsum('eic,kir->ekcr',pts,GREF); inv=np.linalg.inv(J)
    gref=np.einsum('ei,kir->ekr',ue,GREF); gx=np.einsum('ekr,ekrc->ekc',gref,inv)
    Hmap=np.einsum('eic,kirs->ekcrs',pts,HREF); Hu=np.einsum('ei,kirs->ekrs',ue,HREF)
    Hcorr=Hu-np.einsum('ekc,ekcrs->ekrs',gx,Hmap)
    Hx=np.einsum('ekrc,ekrs,eksd->ekcd',inv,Hcorr,inv)
    gd=gx.copy(); gd[:,:,0]*=M.kappa
    rho=np.linalg.norm(gd,axis=2); q=M.q[:,None]; lam=float(M.p[4])
    coef=q+lam*q*q*rho
    Hc=coef[:,:,None,None]*np.eye(2)[None,None,:,:]
    fac=(lam*q*q/np.maximum(rho,1e-14))[:,:,None,None]
    Hc += fac*gd[:,:,:,None]*gd[:,:,None,:]
    C=Hc.copy(); C[:,:,0,0]*=M.kappa**2; C[:,:,0,1]*=M.kappa; C[:,:,1,0]*=M.kappa
    div=C[:,:,0,0]*Hx[:,:,0,0]+2*C[:,:,0,1]*Hx[:,:,0,1]+C[:,:,1,1]*Hx[:,:,1,1]
    volres=2.0+div
    base=M.p1.tri; xy=M.p1.xy; verts=xy[base]
    hT=np.maximum.reduce([np.linalg.norm(verts[:,0]-verts[:,1],axis=1),np.linalg.norm(verts[:,1]-verts[:,2],axis=1),np.linalg.norm(verts[:,2]-verts[:,0],axis=1)])
    eta2=hT*hT*np.sum(M.weights*volres**2,axis=1)
    # Interior edge adjacency arrays.
    edge_occ={}; local_edges=((0,1),(1,2),(2,0))
    for e,tri in enumerate(base):
        for le,(a,b) in enumerate(local_edges):
            va,vb=int(tri[a]),int(tri[b]); key=tuple(sorted((va,vb))); ori=1 if va==key[0] else -1
            edge_occ.setdefault(key,[]).append((e,le,ori))
    rec=[]
    for key,occ in edge_occ.items():
        if len(occ)==2:
            (e1,l1,o1),(e2,l2,o2)=occ
            rec.append((key,e1,l1,o1,e2,l2,o2))
    keys=np.array([x[0] for x in rec],int); e1=np.array([x[1] for x in rec],int); l1=np.array([x[2] for x in rec],int); o1=np.array([x[3] for x in rec],float)
    e2=np.array([x[4] for x in rec],int); l2=np.array([x[5] for x in rec],int); o2=np.array([x[6] for x in rec],float)
    tt=np.array([0.1127016653792583,0.5,0.8872983346207417]); ww=np.array([5/18,4/9,5/18])
    jump2=np.zeros(len(rec)); edge_len=np.zeros(len(rec))
    def edge_flux(eids,les,oris,t,need_tangent=False):
        tl=np.where(oris>0,t,1-t)
        r=np.where(les==0,tl,np.where(les==1,1-tl,0.0))
        s=np.where(les==0,0.0,np.where(les==1,tl,1-tl))
        N,G,H=ref_shape(0.,0.)
        # vectorized P2 reference gradients at (r,s)
        bary=np.column_stack([1-r-s,r,s])
        Gv=np.stack([(4*bary[:,k]-1)[:,None]*DL[k] for k in range(3)]+[
            4*(bary[:,0,None]*DL[1]+bary[:,1,None]*DL[0]),
            4*(bary[:,1,None]*DL[2]+bary[:,2,None]*DL[1]),
            4*(bary[:,2,None]*DL[0]+bary[:,0,None]*DL[2])],axis=1)
        xe=M.xy[M.tri[eids]]; Je=np.einsum('eic,eir->ecr',xe,Gv)
        inve=np.linalg.inv(Je); ue_loc=ue[eids]
        grefe=np.einsum('ei,eir->er',ue_loc,Gv); gxe=np.einsum('er,erc->ec',grefe,inve)
        gde=np.column_stack([M.kappa*gxe[:,0],gxe[:,1]])
        rh=np.linalg.norm(gde,axis=1); qv=M.q[eids]; co=qv+lam*qv*qv*rh
        fg=co[:,None]*gde; fluxp=np.column_stack([M.kappa*fg[:,0],fg[:,1]])
        if not need_tangent: return fluxp
        dxi=np.zeros((len(eids),2))
        dxi[les==0]=np.array([1.,0.]); dxi[les==1]=np.array([-1.,1.]); dxi[les==2]=np.array([0.,-1.])
        dxi*=oris[:,None]
        tangent=np.einsum('ecr,er->ec',Je,dxi)
        return fluxp,tangent
    for t,wq in zip(tt,ww):
        f1,tan=edge_flux(e1,l1,o1,t,True); f2=edge_flux(e2,l2,o2,t,False)
        ds=np.linalg.norm(tan,axis=1); normal=np.column_stack([tan[:,1],-tan[:,0]])/np.maximum(ds[:,None],1e-30)
        jmp=np.sum((f1-f2)*normal,axis=1)
        jump2+=wq*jmp*jmp*ds; edge_len+=wq*ds
    chord=np.linalg.norm(M.xy[keys[:,0]]-M.xy[keys[:,1]],axis=1)
    hE=np.maximum(chord,edge_len); val=hE*jump2
    np.add.at(eta2,e1,.5*val); np.add.at(eta2,e2,.5*val)
    return np.sqrt(np.maximum(eta2,0)),dict(volume_l2=float(np.sqrt(np.sum(M.weights*volres**2))),jump_count=len(rec),eta_global=float(np.sqrt(np.sum(eta2))))

def goal_indicator_fast(M,u,S,wprobe):
    from scipy.sparse.linalg import splu
    E,r,K=M.energy_grad_hessian(u,True); lu=splu(K.tocsc()); z=lu.solve(r)
    W2=np.repeat(wprobe,2); Sz=S@z; eta2=float(np.dot(W2*Sz,Sz))
    psi=lu.solve(S.T@(W2*Sz)); loc=local_weak_residual(M,u); idx=M.index
    psiloc=np.zeros_like(loc); valid=idx>=0; psiloc[valid]=psi[idx[valid]]
    contrib=loc*psiloc; c=contrib.sum(axis=1)
    node_goal=np.zeros(M.numfree); node_res=np.zeros(M.numfree)
    np.add.at(node_goal,idx[valid],np.abs(contrib[valid])/6)
    np.add.at(node_res,idx[valid],np.abs(loc[valid])/6)
    return dict(E=E,r=r,K=K,z=z,psi=psi,eta2=eta2,c=c,node_goal=node_goal,node_res=node_res,
                identity_error=abs(c.sum()-eta2)/max(abs(eta2),1e-30))

class ReducedP2Objective:
    def __init__(self,M,A):
        self.M=M; self.A=A; self.dim=A.shape[1]
        Afull=np.zeros((M.n,self.dim)); Afull[M.free]=A
        self.Ae=Afull[M.tri]
        self.GA=np.einsum('eid,eqic->eqdc',self.Ae,M.D)
        self.load=2*np.einsum('eq,qi,eid->d',M.weights,NREF,self.Ae)
    def eval(self,c,need_hess=True):
        M=self.M; ue=np.einsum('eid,d->ei',self.Ae,c)
        gd=np.einsum('eqdc,d->eqc',self.GA,c); rho=np.linalg.norm(gd,axis=2)
        q=M.q[:,None]; lam=float(M.p[4]); disp=np.einsum('ei,ki->ek',ue,NREF)
        E=float(np.sum(M.weights*(.5*q*rho**2+lam/3*q*q*rho**3-2*disp)))
        flux=(q+lam*q*q*rho)[:,:,None]*gd
        g=np.einsum('eq,eqc,eqdc->d',M.weights,flux,self.GA)-self.load
        if not need_hess:return E,g
        Hc=(q+lam*q*q*rho)[:,:,None,None]*np.eye(2)[None,None,:,:]
        Hc+=(lam*q*q/np.maximum(rho,1e-14))[:,:,None,None]*gd[:,:,:,None]*gd[:,:,None,:]
        H=np.einsum('eq,eqdc,eqca,eqfa->df',M.weights,self.GA,Hc,self.GA)
        return E,g,H

def reduced_minimize_fast(M,A,c0,maxiter=40):
    obj=ReducedP2Objective(M,A); c=c0.copy(); t0=time.process_time(); E0=obj.eval(c,False)[0]
    for it in range(maxiter):
        E,g,H=obj.eval(c,True)
        if np.linalg.norm(g)<=1e-9*max(1.,np.linalg.norm(c)): break
        step=dense_solve(H,-g,assume_a='pos'); dot=float(g@step); alpha=1.
        for ls in range(25):
            En=obj.eval(c+alpha*step,False)[0]
            if En<=E+1e-4*alpha*dot+1e-13: break
            alpha*=.5
        if alpha<1e-8: break
        c+=alpha*step
        if np.linalg.norm(alpha*step)<=1e-10*max(1.,np.linalg.norm(c)): break
    E,g,H=obj.eval(c,True)
    return A@c,dict(E0=E0,E=E,energy_drop=E0-E,stationarity=float(np.linalg.norm(g)),iters=it+1,cpu_s=time.process_time()-t0,dim=A.shape[1])

class ReducedP2ObjectiveBLAS:
    def __init__(self,M,A):
        self.M=M; self.A=A; self.dim=A.shape[1]
        Afull=np.zeros((M.n,self.dim)); Afull[M.free]=A
        self.Ae=Afull[M.tri]
        GD=np.einsum('eid,eqic->eqdc',self.Ae,M.D)
        self.Gx=GD[:,:,:,0].reshape(-1,self.dim); self.Gy=GD[:,:,:,1].reshape(-1,self.dim)
        self.w=M.weights.ravel(); self.q=np.broadcast_to(M.q[:,None],M.weights.shape).ravel(); self.lam=float(M.p[4])
        self.load=2*np.einsum('eq,qi,eid->d',M.weights,NREF,self.Ae)
        self.N=NREF
    def eval(self,c,need_hess=True):
        M=self.M
        gx=self.Gx@c; gy=self.Gy@c; rho=np.sqrt(gx*gx+gy*gy)
        coef=self.q+self.lam*self.q*self.q*rho
        fluxx=coef*gx; fluxy=coef*gy
        ue=np.einsum('eid,d->ei',self.Ae,c); disp=np.einsum('ei,qi->eq',ue,self.N).ravel()
        E=float(np.sum(self.w*(.5*self.q*rho*rho+self.lam/3*self.q*self.q*rho**3-2*disp)))
        g=self.Gx.T@(self.w*fluxx)+self.Gy.T@(self.w*fluxy)-self.load
        if not need_hess:return E,g
        fac=self.lam*self.q*self.q/np.maximum(rho,1e-14)
        h00=coef+fac*gx*gx; h01=fac*gx*gy; h11=coef+fac*gy*gy
        wg00=self.w*h00; wg01=self.w*h01; wg11=self.w*h11
        H=self.Gx.T@(wg00[:,None]*self.Gx)+self.Gx.T@(wg01[:,None]*self.Gy)+self.Gy.T@(wg01[:,None]*self.Gx)+self.Gy.T@(wg11[:,None]*self.Gy)
        return E,g,H

def reduced_minimize_blas(M,A,c0,maxiter=40):
    obj=ReducedP2ObjectiveBLAS(M,A); c=c0.copy(); t0=time.process_time(); E0=obj.eval(c,False)[0]
    for it in range(maxiter):
        E,g,H=obj.eval(c,True)
        if np.linalg.norm(g)<=1e-9*max(1.,np.linalg.norm(c)): break
        step=dense_solve(H,-g,assume_a='pos'); dot=float(g@step); alpha=1.
        for ls in range(25):
            En=obj.eval(c+alpha*step,False)[0]
            if En<=E+1e-4*alpha*dot+1e-13: break
            alpha*=.5
        if alpha<1e-8: break
        c+=alpha*step
        if np.linalg.norm(alpha*step)<=1e-10*max(1.,np.linalg.norm(c)): break
    E,g,H=obj.eval(c,True)
    return A@c,dict(E0=E0,E=E,energy_drop=E0-E,stationarity=float(np.linalg.norm(g)),iters=it+1,cpu_s=time.process_time()-t0,dim=A.shape[1])

def goal_indicator_grouped(M,u,Sband,wb,points,p,delta=.10,ntheta=256):
    """Interface/phase-grouped DWR contributions for the band stress norm."""
    from scipy.spatial import cKDTree
    from scipy.sparse.linalg import splu
    curves=__import__('fitted_multigeometry_p2')._geometry(p,ntheta)
    dists=np.column_stack([cKDTree(curve).query(points,k=1)[0] for curve in curves])
    iface=np.argmin(dists,axis=1)
    F=tg.gs.level_np(points[:,0],points[:,1],p)
    side=(F>=0).astype(int) # 0 inclusion, 1 matrix
    groups=sorted(set(zip(iface.tolist(),side.tolist())))
    E,r,K=M.energy_grad_hessian(u,True); lu=splu(K.tocsc()); z=lu.solve(r)
    loc=local_weak_residual(M,u); idx=M.index; valid=idx>=0
    cgroups=[]; etas=[]; labels=[]
    for ii,ss in groups:
        pm=(iface==ii)&(side==ss)
        if pm.sum()<4: continue
        point_ids=np.where(pm)[0]
        rows=np.column_stack([2*point_ids,2*point_ids+1]).ravel()
        Sg=Sband[rows,:]; wg=wb[pm]; W2=np.repeat(wg,2)
        Sgz=Sg@z; eta2=float(np.dot(W2*Sgz,Sgz))
        psi=lu.solve(Sg.T@(W2*Sgz))
        psiloc=np.zeros_like(loc); psiloc[valid]=psi[idx[valid]]
        cg=np.sum(loc*psiloc,axis=1)
        cgroups.append(cg); etas.append(eta2); labels.append((ii,'inclusion' if ss==0 else 'matrix',int(pm.sum())))
    cgroups=np.asarray(cgroups); etas=np.asarray(etas)
    cglobal=cgroups.sum(axis=0)
    node_score=np.zeros(M.numfree)
    # Sum absolute target-group contributions before nodal distribution.
    cell_score=np.sum(np.abs(cgroups),axis=0)
    for e in range(M.elements):
        ids=idx[e]; ids=ids[ids>=0]
        if len(ids): node_score[ids]+=cell_score[e]/6
    return dict(z=z,cgroups=cgroups,etas=etas,labels=labels,cglobal=cglobal,
                cell_score=cell_score,node_score=node_score,
                group_identity_rel=np.max(np.abs(cgroups.sum(axis=1)-etas)/np.maximum(np.abs(etas),1e-30)),
                global_identity_rel=abs(cglobal.sum()-etas.sum())/max(etas.sum(),1e-30))

def bubble_basis_data(M,A16,marked_elements):
    marked=np.asarray(marked_elements,int); ne=M.elements; nq=M.weights.shape[1]; nb=len(marked)
    Afull=np.zeros((M.n,16)); Afull[M.free]=A16
    Ae=Afull[M.tri]
    Phi=np.zeros((ne,nq,16+nb)); G=np.zeros((ne,nq,16+nb,2))
    Phi[:,:,:16]=np.einsum('eid,qi->eqd',Ae,NREF)
    G[:,:,:16]=np.einsum('eid,eqic->eqdc',Ae,M.D)
    # P2 isoparametric Jacobian at quadrature points.
    pts=M.xy[M.tri]; J=np.einsum('eic,kir->ekcr',pts,GREF); inv=np.linalg.inv(J)
    l=QP
    # cubic element bubble and reference gradient
    dld=np.broadcast_to(DL[None,:,:],(nq,3,2))
    b=27*l[:,0]*l[:,1]*l[:,2]
    db=27*(l[:,1,None]*l[:,2,None]*dld[:,0]+l[:,0,None]*l[:,2,None]*dld[:,1]+l[:,0,None]*l[:,1,None]*dld[:,2])
    dbx=np.einsum('q r,eqrc->eqc',db,inv)
    dbd=dbx.copy(); dbd[:,:,0]*=M.kappa
    for j,e in enumerate(marked):
        Phi[e,:,16+j]=b
        G[e,:,16+j,:]=dbd[e]
    return Phi,G,marked

def bubble_reduced_minimize(M,A16,beta,marked,maxiter=40):
    Phi,G,marked=bubble_basis_data(M,A16,marked)
    Phi=Phi.reshape(-1,Phi.shape[-1]); G=G.reshape(-1,G.shape[2],2)
    Gx=G[:,:,0]; Gy=G[:,:,1]
    w=M.weights.ravel(); q=np.broadcast_to(M.q[:,None],M.weights.shape).ravel(); lam=float(M.p[4])
    load=2*(Phi.T@w)
    c=np.r_[beta,np.zeros(len(marked))]; t0=time.process_time()
    def ev(c,hes=True):
        u=Phi@c; gx=Gx@c; gy=Gy@c; rho=np.sqrt(gx*gx+gy*gy); co=q+lam*q*q*rho
        E=float(np.sum(w*(.5*q*rho*rho+lam/3*q*q*rho**3-2*u)))
        fx=co*gx; fy=co*gy
        grad=Gx.T@(w*fx)+Gy.T@(w*fy)-load
        if not hes:return E,grad
        fac=lam*q*q/np.maximum(rho,1e-14)
        h00=co+fac*gx*gx; h01=fac*gx*gy; h11=co+fac*gy*gy
        H=Gx.T@((w*h00)[:,None]*Gx)+Gx.T@((w*h01)[:,None]*Gy)+Gy.T@((w*h01)[:,None]*Gx)+Gy.T@((w*h11)[:,None]*Gy)
        return E,grad,H
    E0=ev(c,False)[0]
    for it in range(maxiter):
        E,g,H=ev(c,True)
        if np.linalg.norm(g)<=1e-9*max(1.,np.linalg.norm(c)):break
        step=dense_solve(H,-g,assume_a='pos'); dot=float(g@step); a=1.
        for ls in range(25):
            En=ev(c+a*step,False)[0]
            if En<=E+1e-4*a*dot+1e-13:break
            a*=.5
        if a<1e-8:break
        c+=a*step
        if np.linalg.norm(a*step)<=1e-10*max(1.,np.linalg.norm(c)):break
    E,g,H=ev(c,True)
    # Return quadrature stress for all elements and coefficients.
    u=Phi@c; gx=Gx@c; gy=Gy@c; tau=np.column_stack([gy,-gx])
    return tau,c,dict(E0=E0,E=E,energy_drop=E0-E,stationarity=float(np.linalg.norm(g)),iters=it+1,cpu_s=time.process_time()-t0,dim=len(c),marked=len(marked))

def build_local_patch_modes(M,K,r,marked_elements,ring=1):
    """One local Newton mode per marked cell, supported on the interior of its vertex patch."""
    base=M.p1.tri; ne=M.elements
    # Element adjacency by shared vertices.
    v2e={}
    for e,tri in enumerate(base):
        for v in tri: v2e.setdefault(int(v),set()).add(e)
    modes=[]; meta=[]
    for e0 in marked_elements:
        patch={int(e0)}
        frontier={int(e0)}
        for _ in range(ring):
            nxt=set()
            for e in frontier:
                for v in base[e]: nxt.update(v2e[int(v)])
            nxt-=patch; patch|=nxt; frontier=nxt
        patch=np.array(sorted(patch),int)
        # Count patch edges and collect P2 boundary DOFs.
        edge_count={}; edge_info={}
        local_edges=((0,1,3),(1,2,4),(2,0,5))
        for ee in patch:
            tri=base[ee]
            for a,b,midloc in local_edges:
                va,vb=int(tri[a]),int(tri[b]); key=tuple(sorted((va,vb)))
                edge_count[key]=edge_count.get(key,0)+1
                edge_info[key]=int(M.tri[ee,midloc])
        bnodes=set()
        for key,cnt in edge_count.items():
            if cnt==1:
                bnodes.update(key); bnodes.add(edge_info[key])
        pnodes=np.unique(M.tri[patch].ravel())
        pfree=M.free_map[pnodes]; pfree=pfree[pfree>=0]
        bfree=M.free_map[np.array(sorted(bnodes),int)]; bfree=bfree[bfree>=0]
        interior=np.setdiff1d(pfree,bfree,assume_unique=False)
        if len(interior)<2 and ring<2:
            # A second ring supplies a nontrivial patch interior on small P2 meshes.
            return build_local_patch_modes(M,K,r,marked_elements,ring=2)
        if len(interior)==0: continue
        Kii=K[interior][:,interior].tocsc()
        try: di=np.linalg.solve(Kii.toarray(),r[interior])
        except Exception:
            from scipy.sparse.linalg import spsolve
            di=spsolve(Kii,r[interior])
        d=np.zeros(M.numfree);d[interior]=di
        kn=float(np.sqrt(max(d@(K@d),1e-30)))
        d/=kn
        modes.append(d);meta.append(dict(cell=int(e0),patch_elements=len(patch),patch_interior_dofs=len(interior),ring=ring))
    if not modes:return np.zeros((M.numfree,0)),meta
    D=np.column_stack(modes)
    # Remove dependent patch modes using a rank-revealing SVD.
    U,s,Vt=np.linalg.svd(D,full_matrices=False)
    keep=s>max(s.max()*1e-8,1e-12)
    return U[:,keep],meta

def build_local_patch_primal_adjoint_modes(M,K,r,b,marked_elements,ring=2):
    base=M.p1.tri;v2e={}
    for e,tri in enumerate(base):
        for v in tri:v2e.setdefault(int(v),set()).add(e)
    local_edges=((0,1,3),(1,2,4),(2,0,5))
    primal=[];adjoint=[];meta=[]
    for e0 in marked_elements:
        patch={int(e0)};frontier={int(e0)}
        for _ in range(ring):
            nxt=set()
            for e in frontier:
                for v in base[e]:nxt.update(v2e[int(v)])
            nxt-=patch;patch|=nxt;frontier=nxt
        patch=np.array(sorted(patch),int);edge_count={};edge_info={}
        for ee in patch:
            tri=base[ee]
            for a,bb,midloc in local_edges:
                va,vb=int(tri[a]),int(tri[bb]);key=tuple(sorted((va,vb)))
                edge_count[key]=edge_count.get(key,0)+1;edge_info[key]=int(M.tri[ee,midloc])
        bnodes=set()
        for key,cnt in edge_count.items():
            if cnt==1:bnodes.update(key);bnodes.add(edge_info[key])
        pnodes=np.unique(M.tri[patch].ravel());pfree=M.free_map[pnodes];pfree=pfree[pfree>=0]
        bfree=M.free_map[np.array(sorted(bnodes),int)];bfree=bfree[bfree>=0]
        interior=np.setdiff1d(pfree,bfree,assume_unique=False)
        if len(interior)<2 and ring<2:
            return build_local_patch_primal_adjoint_modes(M,K,r,b,marked_elements,ring=2)
        if len(interior)==0:continue
        Kii=K[interior][:,interior].tocsc()
        from scipy.sparse.linalg import spsolve
        dp=spsolve(Kii,r[interior]); da=spsolve(Kii,b[interior])
        vp=np.zeros(M.numfree);va=np.zeros(M.numfree);vp[interior]=dp;va[interior]=da
        npn=float(np.sqrt(max(vp@(K@vp),1e-30)));nan=float(np.sqrt(max(va@(K@va),1e-30)))
        vp/=npn;va/=nan
        primal.append(vp);adjoint.append(va);meta.append(dict(cell=int(e0),patch_elements=len(patch),patch_interior_dofs=len(interior)))
    def korth(D):
        if not D:return np.zeros((M.numfree,0))
        D=np.column_stack(D);G=D.T@(K@D);G=(G+G.T)/2
        ev,V=np.linalg.eigh(G);keep=ev>max(ev.max()*1e-8,1e-12)
        return D@V[:,keep]/np.sqrt(ev[keep])[None,:]
    return korth(primal),korth(adjoint),meta
