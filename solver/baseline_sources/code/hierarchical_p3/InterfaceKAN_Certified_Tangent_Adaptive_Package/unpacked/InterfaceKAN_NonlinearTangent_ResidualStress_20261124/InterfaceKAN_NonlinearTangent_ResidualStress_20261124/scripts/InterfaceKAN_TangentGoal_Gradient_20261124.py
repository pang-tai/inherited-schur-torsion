import os, sys, time, json, math, shutil
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np, pandas as pd, torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from torch.nn.utils import parameters_to_vector, vector_to_parameters

ROOT=Path(__file__).resolve().parents[1]/'source_bundle'/'InterfaceKAN_MixedGradient'
SRC=ROOT/'source/InterfaceKAN_Matched_Geometry_Study_20261024'
P2SRC=ROOT/'p2_source'
CP2=SRC/'legacy/InterfaceKAN_Research/dependencies/Interface_KAN_P2_Optimized_20261024'
sys.path.insert(0,str(SRC));sys.path.insert(0,str(P2SRC));sys.path.insert(0,str(CP2));sys.path.insert(0,str(CP2.parent/'Interface_KAN_LocalProjection_20261024/Interface_KAN_Verified_Stress'))
import geometry_study as gs
from geometry_fem import CutQ1
from fitted_multigeometry_p2 import MultiCurvedP2,_geometry
from evaluate_reference import stresses
from variational_basis import fit_reduced,basis_grad

torch.set_num_threads(1)
OUT=Path(__file__).resolve().parents[1]/'results'/'InterfaceKAN_TangentGoal_Gradient_20261124_results';OUT.mkdir(exist_ok=True)
C=CutQ1(17,13,nsub=2);F=CutQ1(49,37,nsub=2)
SEEDS=[115,116,117]
TRAIN_IDS=np.r_[0:4,30:34,60:64]


def xy(M):return np.column_stack([M.X.ravel(),M.Y.ravel()])
def T(a):return torch.as_tensor(a,dtype=torch.float64)

def net_output(model,p,z,meanq,grad=False):
    zt=T(z).requires_grad_(grad)
    pp=T(np.repeat(np.asarray(p)[None,:],len(z),axis=0))
    mm=T(np.full(len(z),meanq))
    u=model(zt,pp,mm)
    if grad:
        g=torch.autograd.grad(u.sum(),zt)[0]
        return u,g
    return u

def probes_and_weights(p,ntheta=96,distances=(.014,.028)):
    curves=_geometry(p,ntheta);Z=[];side=[];iface=[];dist=[];weights=[]
    for k,line in enumerate(curves):
        h=1e-6
        gf=np.column_stack([
          (gs.level_np(line[:,0]+h,line[:,1],p)-gs.level_np(line[:,0]-h,line[:,1],p))/(2*h),
          (gs.level_np(line[:,0],line[:,1]+h,p)-gs.level_np(line[:,0],line[:,1]-h,p))/(2*h)])
        nn=gf/np.maximum(np.linalg.norm(gf,axis=1)[:,None],1e-14)
        ds=.5*(np.linalg.norm(line-np.roll(line,1,axis=0),axis=1)+np.linalg.norm(np.roll(line,-1,axis=0)-line,axis=1))
        ds=ds/ds.sum()/len(curves)
        for sg in (-1,1):
          for dd in distances:
            zz=line+sg*dd*nn;ph=gs.level_np(zz[:,0],zz[:,1],p)
            valid=(ph*sg>0)&(np.max(np.abs(zz),axis=1)<.97)
            for i in np.where(valid)[0]:
              Z.append(zz[i]);side.append('inclusion' if sg<0 else 'matrix');iface.append(k);dist.append(dd);weights.append(ds[i]/(2*len(distances)))
    return np.asarray(Z),np.asarray(side,object),np.asarray(iface,int),np.asarray(dist,float),np.asarray(weights,float)

def build_stress_matrix(M,Z):
    nx,ny=M.nx,M.ny;dx=M.xs[1]-M.xs[0];dy=M.ys[1]-M.ys[0]
    rows=[];cols=[];vals=[]
    for k,(x,y) in enumerate(np.asarray(Z)):
        i=int(np.clip(np.searchsorted(M.xs,x)-1,0,nx-2));j=int(np.clip(np.searchsorted(M.ys,y)-1,0,ny-2))
        rx=(x-M.xs[i])/dx;ry=(y-M.ys[j])/dy
        nodes=[i*ny+j,(i+1)*ny+j,(i+1)*ny+j+1,i*ny+j+1]
        dnx=np.array([-(1-ry),(1-ry),ry,-ry])/dx
        dny=np.array([-(1-rx),-rx,rx,(1-rx)])/dy
        for node,vx,vy in zip(nodes,dnx,dny):
            col=M.map[node]
            if col>=0:
                rows.extend([2*k,2*k+1]);cols.extend([int(col),int(col)]);vals.extend([float(vy),float(-.3*vx)])
    S=coo_matrix((vals,(rows,cols)),shape=(2*len(Z),len(M.free))).tocsr()
    return S

def basis_scaled(M,p):
    B,G=basis_grad(xy(M),p,mode='signed',width=.75)
    scales=np.ones(16)
    q=M.qfield(p)
    for k in range(15):
        # energy norm of the k-th basis function under the same discrete quadrature
        full=np.zeros(M.n);full[:]=B[k]
        grad=np.einsum('ei,qid->eqd',full[M.elem],M.D)
        scales[k+1]=max(float(np.sqrt(np.sum(M.w[None,:]*q*np.sum(grad*grad,axis=2)))),1e-6)
    return B.T/scales[1:][None,:],scales

def project(model,p):
    xc=xy(C);q=C.qfield(p);lam=float(p[4]);meanq=float(q.mean())
    ucT=net_output(model,p,xc,meanq,False);uc=ucT.detach().numpy()
    Bc,sc=basis_scaled(C,p)
    A=np.column_stack([uc[C.free],Bc[C.free]])
    # L-BFGS-B initial point from the manuscript's original reduced solver.
    coeff0,st0=fit_reduced(C,p,uc,'signed',.75,maxiter=120)
    beta=coeff0*sc
    for it in range(30):
        v=A@beta;E,r,K=C.residual(v,q,lam,True);g=A.T@r
        if np.linalg.norm(g)<2e-10:break
        H=A.T@(K@A)
        step=np.linalg.solve(H,-g);a=1.
        while a>1e-9:
            En=C.residual(A@(beta+a*step),q,lam)[0]
            if En<=E+1e-4*a*(g@step)+1e-14:break
            a*=.5
        if a<=1e-9:break
        beta+=a*step
    E,r,K=C.residual(A@beta,q,lam,True)
    return beta,A,ucT,q,K,r,sc,dict(initial=st0,stationarity=np.linalg.norm(A.T@r),iters=it+1)

def corrected_values(model,p,beta,sc,M):
    q=M.qfield(p);meanq=float(C.qfield(p).mean());xx=xy(M)
    uT=net_output(model,p,xx,meanq,False);u=uT.detach().numpy()
    B,_=basis_grad(xx,p,mode='signed',width=.75);Bs=B.T/sc[1:][None,:]
    AM=np.column_stack([u[M.free],Bs[M.free]])
    v=AM@beta
    return uT,AM,v

def tangent_goal_u(M,p,u_free,S,wprobe,need_grad=True):
    q=M.qfield(p);lam=float(p[4]);E,r,K=M.residual(u_free,q,lam,True)
    z=spsolve(K,r)
    w2=np.repeat(np.asarray(wprobe,float),2)
    Sz=S@z
    eta=.5*float(np.dot(w2,Sz*Sz))
    out=dict(eta=eta,rnorm=float(np.linalg.norm(r)),znorm=float(np.linalg.norm(z)),K_nnz=int(K.nnz))
    if not need_grad:return eta,z,out
    Cz=S.T@(w2*Sz)
    y=spsolve(K,Cz)
    # Third derivative contraction T[y,z,:] assembled elementwise.
    uall=np.zeros(M.n);uall[M.free]=u_free
    yall=np.zeros(M.n);yall[M.free]=y
    zall=np.zeros(M.n);zall[M.free]=z
    ue=uall[M.elem];ye=yall[M.elem];ze=zall[M.elem]
    g=np.einsum('ei,qid->eqd',ue,M.D)
    hy=np.einsum('ei,qid->eqd',ye,M.D)
    hz=np.einsum('ei,qid->eqd',ze,M.D)
    rho=np.sqrt(np.sum(g*g,axis=2)+1e-24)
    gy=np.sum(g*hy,axis=2);gz=np.sum(g*hz,axis=2);yz=np.sum(hy*hz,axis=2)
    qf=M.qfield(p);lam=float(p[4])
    t=(lam*qf*qf)[...,None]*(
        (g/ rho[...,None])*yz[...,None]
        +(hz*gy[...,None]+hy*gz[...,None])/rho[...,None]
        -(g*(gy*gz/rho**3)[...,None]))
    local=np.einsum('q,eqd,qid->ei',M.w,t,M.D)
    idx=M.index
    Tvec=np.bincount(idx[idx>=0],weights=local[idx>=0],minlength=len(M.free))
    grad_u=Cz-Tvec
    out.update(Ksolve_y_relres=float(np.linalg.norm(K@y-Cz)/max(np.linalg.norm(Cz),1e-30)),third_norm=float(np.linalg.norm(Tvec)))
    return eta,z,out,grad_u

def eta_value_for_model(model,p,M,S,wprobe):
    beta,A,ucT,qc,Kc,rc,sc,pr=project(model,p)
    uMT,AM,v=corrected_values(model,p,beta,sc,M)
    eta,z,st=tangent_goal_u(M,p,v,S,wprobe,False)
    return eta,st

def objective_grads_for_material(model,p,M,S,wprobe):
    params=list(model.parameters());xc=xy(C);q=C.qfield(p);lam=float(p[4]);meanq=float(q.mean())
    # Build coarse network graph and projection.
    ucT=net_output(model,p,xc,meanq,False);uc=ucT.detach().numpy()
    Bc,sc=basis_scaled(C,p);A=np.column_stack([uc[C.free],Bc[C.free]])
    coeff0,st0=fit_reduced(C,p,uc,'signed',.75,maxiter=120);beta=coeff0*sc
    for it in range(30):
        E,rc,Kc=C.residual(A@beta,q,lam,True);F=A.T@rc
        if np.linalg.norm(F)<2e-10:break
        H=A.T@(Kc@A);step=np.linalg.solve(H,-F);a=1.
        while a>1e-9:
            En=C.residual(A@(beta+a*step),q,lam)[0]
            if En<=E+1e-4*a*(F@step)+1e-14:break
            a*=.5
        if a<=1e-9:break
        beta+=a*step
    E,rc,Kc=C.residual(A@beta,q,lam,True);Halpha=A.T@(Kc@A)
    # Raw weak-residual gradient on the same training materials.
    raw_u=2*(Kc@rc)/float(C.f@C.f)
    raw_full=np.zeros(C.n);raw_full[C.free]=raw_u
    graw=torch.autograd.grad(ucT,params,grad_outputs=T(raw_full),retain_graph=True)
    graw=torch.cat([x.detach().reshape(-1) for x in graw])
    # Fine target graph and tangent goal gradient.
    uMT,AM,v=corrected_values(model,p,beta,sc,M)
    eta,z,st,gu=tangent_goal_u(M,p,v,S,wprobe,True)
    za=np.linalg.solve(Halpha,AM.T@gu)
    coarse_adj=-(rc*za[0]+beta[0]*(Kc@(A@za)))
    coarse_full=np.zeros(C.n);coarse_full[C.free]=coarse_adj
    fine_adj=beta[0]*gu
    fine_full=np.zeros(M.n);fine_full[M.free]=fine_adj
    gparts=torch.autograd.grad((ucT,uMT),params,grad_outputs=(T(coarse_full),T(fine_full)))
    geta=torch.cat([x.detach().reshape(-1) for x in gparts])
    rawloss=float(rc@rc/(C.f@C.f))
    info=dict(st); info.update(rawloss=rawloss,projection_stationarity=float(np.linalg.norm(A.T@rc)),
      projection_iters=it+1,alpha0=float(beta[0]),Halpha_cond=float(np.linalg.cond(Halpha)))
    return graw,geta,info

def eval_p2_cases(model,cases):
    rows=[];refs={}
    for case,shape,p in cases:
        print('P2_REF',case,flush=True)
        Z,side,iface,dist,w=probes_and_weights(p)
        ref=MultiCurvedP2(p,24,2);up,stat=ref.solve(rtol=2e-9)
        _,gr=ref.value_gradient(up,Z);taur=stresses(gr)
        refs[case]=(Z,side,iface,dist,w,taur,stat)
        rows.append(dict(case=case,shape=shape,p2_relres=stat['relres'],p2_iters=stat['iters'],p2_dof=ref.numfree))
    return refs,rows

def stress_error(model,p,coeff,sc,Z,w,taur):
    meanq=float(C.qfield(p).mean());_,g=net_output(model,p,Z,meanq,True)
    B,G=basis_grad(Z,p,mode='signed',width=.75);Bs=B/sc[1:,None]
    gc=coeff[0]*g.detach().numpy()+np.einsum('k,knc->nc',coeff[1:],G/sc[1:,None,None])
    tau=stresses(gc);return float(np.sqrt(np.sum(w[:,None]*(tau-taur)**2))/max(np.sqrt(np.sum(w[:,None]*taur**2)),1e-30))

def train_baselines():
    dsnp=np.load(SRC/'geometry_dataset.npz')
    ds={'train':(dsnp['train_p'],dsnp['train_u']),'val':(dsnp['val_p'],dsnp['val_u'])}
    for seed in SEEDS:
        ck=SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt'
        if ck.exists():
            print('EXISTS checkpoint',seed,flush=True);continue
        print('TRAIN baseline',seed,flush=True)
        model,tr,log=gs.train(C,ds,'KAN_weakPINN',seed,steps=1100,lr=.002,batch_fields=4)
        pd.DataFrame(log).to_csv(OUT/f'baseline_curve_{seed}.csv',index=False)
        (OUT/f'baseline_{seed}.json').write_text(json.dumps(tr,indent=2))
        shutil.copy2(ck,OUT/f'KAN_weakPINN_{seed}.pt')

def run():
    train_baselines()
    dsnp=np.load(SRC/'geometry_dataset.npz');trainp=dsnp['train_p'][TRAIN_IDS]
    # Fresh OOD development cohort, not used to construct gradients.
    cases=[]
    for shape in range(3):
        for j,p in enumerate(gs.generate(4,shape,seed=20261128+shape*971,OOD=True)):
            case=f'newOOD_g{shape}_{j}';cases.append((case,shape,p))
    meta=[]
    # Create P2 references once; only used for evaluation.
    refs={}
    for case,shape,p in cases:
        print('P2_REF',case,flush=True)
        Z,side,iface,dist,w=probes_and_weights(p)
        P2=MultiCurvedP2(p,24,2);u2,st=P2.solve(rtol=2e-9);_,g2=P2.value_gradient(u2,Z);tau2=stresses(g2)
        refs[case]=(Z,side,iface,dist,w,tau2,st)
        meta.append(dict(case=case,shape=shape,p2_relres=st['relres'],p2_iters=st['iters'],p2_dof=P2.numfree))
    pd.DataFrame(meta).to_csv(OUT/'p2_meta.csv',index=False)
    M=F;all_dirs=[];gradrows=[];timings=[];fdrows=[];trainrows=[]
    for seed in SEEDS:
        model=gs.DualKAN().double();ck=SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt'
        model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));model.eval();base=parameters_to_vector(model.parameters()).detach().clone()
        print('\nSEED',seed,flush=True)
        t0=time.process_time();g0s=[];g1s=[];obj=[]
        # 12 material training pool, 4 per geometry.
        for j,p in enumerate(trainp):
            print('  TRAIN_GRAD',seed,j,flush=True)
            Z,side,iface,dist,w=probes_and_weights(p)
            S=build_stress_matrix(M,Z)
            a,b,st=objective_grads_for_material(model,p,M,S,w)
            g0s.append(a);g1s.append(b);obj.append(st)
            gradrows.append(dict(seed=seed,train_index=int(TRAIN_IDS[j]),shape=int(p[6]),**st,
                raw_grad_norm=float(a.norm()),goal_grad_norm=float(b.norm()),cos_raw_goal=float(torch.dot(a,b)/(a.norm()*b.norm()))))
        g0=torch.stack(g0s).mean(0);g1=torch.stack(g1s).mean(0)
        c=float(torch.dot(g0,g1)/(g0.norm()*g1.norm()))
        a=g0/g0.norm();b=g1/g1.norm();omega=max(.25,min(1.,.1-c))
        dirs={'Raw':-a,'TangentGoal':-b,'Compatible':-(a+omega*b)/(a+omega*b).norm()}
        gradtime=time.process_time()-t0
        for nm,d in dirs.items():
            gradrows.append(dict(seed=seed,train_index=-1,shape=-1,method=nm,eta=np.mean([x['eta'] for x in obj]),
                rawloss=np.mean([x['rawloss'] for x in obj]),cos_raw_goal=c,omega=omega,
                raw_slope=float((g0/g0.norm())@d),goal_slope=float((g1/g1.norm())@d),
                raw_grad_norm=float(g0.norm()),goal_grad_norm=float(g1.norm()),gradient_batch_cpu_s=gradtime))
        # finite-difference audit for the average tangent objective, random normalized parameter direction
        rng=np.random.default_rng(20261124+seed);dr=torch.as_tensor(rng.normal(size=base.numel()),dtype=torch.float64);dr=dr/dr.norm()
        fd_eps=2e-5
        fd_trainp=trainp[[0,4,8]]
        def mean_eta_at(v):
            vector_to_parameters(v.clone(),model.parameters()); vals=[]
            for p in fd_trainp:
                Z,_,_,_,w=probes_and_weights(p);S=build_stress_matrix(M,Z);eta,_=eta_value_for_model(model,p,M,S,w);vals.append(eta)
            return float(np.mean(vals))
        eta0=mean_eta_at(base);etaP=mean_eta_at(base+fd_eps*dr);etaM=mean_eta_at(base-fd_eps*dr)
        fd=(etaP-etaM)/(2*fd_eps);ad=float(g1@dr)
        fdrows.append(dict(seed=seed,eta_three_geometry=eta0,fd=fd,adjoint=ad,relative_error=abs(fd-ad)/max(abs(fd),abs(ad),1e-20),eps=fd_eps,n_fd_materials=len(fd_trainp)))
        vector_to_parameters(base.clone(),model.parameters())
        # OOD baseline and independent direction trials
        starts={}
        for case,shape,p in cases:
            Z,side,iface,dist,w,tau2,st=refs[case]
            beta,A,ucT,qc,Kc,rc,sc,pr=project(model,p)
            starts[case]=stress_error(model,p,beta,sc,Z,w,tau2)
            trainrows.append(dict(seed=seed,case=case,shape=shape,method='baseline',stress_error=starts[case]))
        for nm,d in dirs.items():
            for h in [0.001,0.005]:
                vector_to_parameters((base+h*d).clone(),model.parameters())
                for case,shape,p in cases:
                    Z,side,iface,dist,w,tau2,st=refs[case]
                    beta,A,ucT,qc,Kc,rc,sc,pr=project(model,p)
                    err=stress_error(model,p,beta,sc,Z,w,tau2)
                    all_dirs.append(dict(seed=seed,case=case,shape=shape,method=nm,h=h,
                        stress_before=starts[case],stress_after=err,delta_pp=100*(err-starts[case])))
                print('  DIR',nm,'h',h,'done',flush=True)
        vector_to_parameters(base.clone(),model.parameters())
        # store seed checkpoint copy
        torch.save(model.state_dict(),OUT/f'KAN_weakPINN_{seed}_baseline.pt')
    pd.DataFrame(gradrows).to_csv(OUT/'gradient_diagnostics.csv',index=False)
    pd.DataFrame(fdrows).to_csv(OUT/'gradient_fd.csv',index=False)
    pd.DataFrame(all_dirs).to_csv(OUT/'ood_direction_trials.csv',index=False)
    pd.DataFrame(trainrows).to_csv(OUT/'ood_baseline.csv',index=False)
    print('DONE',OUT,flush=True)

if __name__=='__main__':run()
