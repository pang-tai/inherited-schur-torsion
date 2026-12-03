import os,sys,time,math
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd,torch
from pathlib import Path
from scipy.sparse.linalg import spsolve
from torch.nn.utils import parameters_to_vector,vector_to_parameters
P=str(Path(__file__).resolve().with_name('InterfaceKAN_TangentGoal_Gradient_20261124.py'))
import importlib.util
sp=importlib.util.spec_from_file_location('tg',P);tg=importlib.util.module_from_spec(sp);sp.loader.exec_module(tg)
Q=str(Path(__file__).resolve().with_name('InterfaceKAN_P2TangentTransfer_20261124.py'))
sp2=importlib.util.spec_from_file_location('p2tt',Q);p2tt=importlib.util.module_from_spec(sp2);sp2.loader.exec_module(p2tt)
from fitted_multigeometry_p2 import MultiCurvedP2
from variational_basis import basis_grad
from evaluate_reference import stresses

OUT=Path(__file__).resolve().parents[1]/'results'/'InterfaceKAN_P2GoalGradient_20261124_results';OUT.mkdir(exist_ok=True)
SEEDS=[115,116,117]
TRAIN_IDS=np.r_[0:4,30:34,60:64]

need_grad_flag=True
def p2_goal_value_and_grad(model,p,P2,Z,S,w):
    # Coarse CutQ1 projection, with exact stationarity refinement.
    beta,Ac,ucT,qc,Kc,rc,sc,proj=tg.project(model,p)
    # P2 nodal corrected field, with differentiable network output.
    meanq=float(tg.C.qfield(p).mean())
    uPT=tg.net_output(model,p,P2.xy,meanq,False)
    uP=uPT.detach().numpy()
    BP,_=basis_grad(P2.xy,p,mode='signed',width=.75)
    BP=BP.T/sc[1:][None,:]
    AP=np.column_stack([uP[P2.free],BP[P2.free]])
    v=AP@beta
    E,r,K=P2.energy_grad_hessian(v,True)
    z=spsolve(K,r)
    Sz=(S@z).reshape(-1,2)
    # Continuous KAN+16D stress on the same physical probe points.
    uZT=tg.net_output(model,p,Z,meanq,False)
    zcoords=None
    # Re-evaluate probe outputs with spatial graph for exact mixed derivatives.
    zcoords=tg.T(Z).requires_grad_(True)
    pp=tg.T(np.repeat(np.asarray(p)[None,:],len(Z),axis=0))
    mm=tg.T(np.full(len(Z),meanq))
    uprobe=model(zcoords,pp,mm)
    gprobe=torch.autograd.grad(uprobe.sum(),zcoords,create_graph=True)[0]
    gnp=gprobe.detach().numpy()
    BZ,GZ=basis_grad(Z,p,mode='signed',width=.75)
    GB=GZ/sc[1:,None,None]
    tau_net=stresses(gnp)
    tau_basis=np.stack([stresses(GB[k]) for k in range(15)],axis=0)
    tau_cont=beta[0]*tau_net+np.einsum('k,knc->nc',beta[1:],tau_basis)
    tau_p=(S@v).reshape(-1,2)
    delta=tau_cont-tau_p+Sz
    eta=.5*float(np.sum(w[:,None]*delta*delta))
    if not need_grad_flag:
        return eta,dict(beta=beta,projection=proj,eta=eta,residual_norm=np.linalg.norm(r),z_norm=np.linalg.norm(z),delta_norm=tg_weighted_norm(delta,w))
    # Differentiate z=K(v)^(-1)R(v): dz=dv-K^{-1}(dK)z.
    w2=np.repeat(w,2)
    Cz=S.T@(w2*delta.reshape(-1))
    y=spsolve(K,Cz)
    Tvec=p2tt.p2_third_contraction(P2,p,v,y,z)
    qP=-Tvec
    # Direct derivative of continuous stress with respect to the 16 coefficients.
    qbeta=np.empty(16)
    qbeta[0]=float(np.sum(w[:,None]*delta*tau_net))
    for k in range(15):qbeta[k+1]=float(np.sum(w[:,None]*delta*tau_basis[k]))
    # Add the dependence of the P2 nodal field on the 16D coefficients.
    qbeta += AP.T@qP
    Halpha=Ac.T@(Kc@Ac)
    za=np.linalg.solve(Halpha,qbeta)
    coarse_adj=-(rc*za[0]+beta[0]*(Kc@(Ac@za)))
    coarse_full=np.zeros(tg.C.n);coarse_full[tg.C.free]=coarse_adj
    p2_full=np.zeros(P2.n);p2_full[P2.free]=beta[0]*qP
    # d tau / d grad(u) = [[0,1],[-kappa,0]].
    grad_g=np.column_stack([-0.3*w*delta[:,1],w*delta[:,0]])*beta[0]
    params=list(model.parameters())
    parts=torch.autograd.grad((ucT,uPT,gprobe),params,
        grad_outputs=(tg.T(coarse_full),tg.T(p2_full),tg.T(grad_g)))
    grad=torch.cat([a.detach().reshape(-1) for a in parts])
    info=dict(eta=eta,residual_norm=float(np.linalg.norm(r)),z_norm=float(np.linalg.norm(z)),
        delta_norm=tg_weighted_norm(delta,w),projection_stationarity=float(np.linalg.norm(Ac.T@rc)),
        Halpha_cond=float(np.linalg.cond(Halpha)),adjoint_relres=float(np.linalg.norm(K@y-Cz)/max(np.linalg.norm(Cz),1e-30)),
        grad_norm=float(grad.norm()),third_norm=float(np.linalg.norm(Tvec)),
        tangent_dof=P2.numfree,projection_iters=proj['iters'])
    return eta,grad,info

# Set a flag without adding a positional argument to the function call above.
need_grad_flag=True

def tg_weighted_norm(x,w):return float(np.sqrt(np.sum(w[:,None]*np.asarray(x)**2)))

def p2_goal_value(model,p,P2,Z,S,w):
    global need_grad_flag
    need_grad_flag=False
    try:return p2_goal_value_and_grad(model,p,P2,Z,S,w)
    finally:need_grad_flag=True

def make_model(seed):
    m=tg.gs.DualKAN().double();m.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt',map_location='cpu',weights_only=True));m.eval();return m

def finite_difference_one():
    rows=[];ds=np.load(tg.SRC/'geometry_dataset.npz');p=ds['train_p'][0]
    for seed in SEEDS:
        model=make_model(seed);Z,_,_,_,w=tg.probes_and_weights(p);P2=MultiCurvedP2(p,12,1);S=p2tt.p2_stress_matrix(P2,Z)
        eta,g,info=p2_goal_value_and_grad(model,p,P2,Z,S,w)
        base=parameters_to_vector(model.parameters()).detach().clone();rng=np.random.default_rng(5500+seed);d=torch.as_tensor(rng.normal(size=base.numel()),dtype=torch.float64);d/=d.norm()
        for eps in [1e-4,3e-5,1e-5]:
            vector_to_parameters((base+eps*d).clone(),model.parameters());ep=p2_goal_value(model,p,P2,Z,S,w)[0]
            vector_to_parameters((base-eps*d).clone(),model.parameters());em=p2_goal_value(model,p,P2,Z,S,w)[0]
            fd=(ep-em)/(2*eps);ad=float(g@d)
            rows.append(dict(seed=seed,eps=eps,eta=eta,fd=fd,adjoint=ad,relative_error=abs(fd-ad)/max(abs(fd),abs(ad),1e-20)))
        vector_to_parameters(base.clone(),model.parameters())
        print('FD seed',seed,rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'gradient_fd_single.csv',index=False)

def run():
    finite_difference_one()
    ds=np.load(tg.SRC/'geometry_dataset.npz');trainp=ds['train_p'][TRAIN_IDS]
    cases=[]
    for sh in range(3):
        for j,p in enumerate(tg.gs.generate(4,sh,20261129+971*sh,OOD=True)):
            cases.append((f'g{sh}_{j}',sh,p))
    # P2 reference independent of the tangent mesh.
    refs={};metas=[]
    for case,sh,p in cases:
        print('P2REF',case,flush=True);Z,side,iface,dist,w=tg.probes_and_weights(p)
        hi=MultiCurvedP2(p,24,2);uh,st=hi.solve(rtol=2e-9);_,gh=hi.value_gradient(uh,Z);tauh=stresses(gh)
        refs[case]=(Z,side,iface,dist,w,tauh)
        metas.append(dict(case=case,shape=sh,p2_relres=st['relres'],p2_dof=hi.numfree))
    pd.DataFrame(metas).to_csv(OUT/'p2_meta.csv',index=False)
    allrows=[];grrows=[];timrows=[]
    for seed in SEEDS:
        model=make_model(seed);base=parameters_to_vector(model.parameters()).detach().clone();g0s=[];gts=[];obj=[]
        t0=time.process_time()
        for j,p in enumerate(trainp):
            Z,_,_,_,w=tg.probes_and_weights(p);P2=MultiCurvedP2(p,12,1);S=p2tt.p2_stress_matrix(P2,Z)
            eta,gt,info=p2_goal_value_and_grad(model,p,P2,Z,S,w)
            # raw coarse gradient from same projection
            beta,Ac,ucT,qc,Kc,rc,sc,proj=tg.project(model,p)
            raw_u=2*(Kc@rc)/float(tg.C.f@tg.C.f);raw_full=np.zeros(tg.C.n);raw_full[tg.C.free]=raw_u
            gg=torch.autograd.grad(ucT,list(model.parameters()),grad_outputs=tg.T(raw_full))
            g0=torch.cat([x.detach().reshape(-1) for x in gg])
            g0s.append(g0);gts.append(gt);obj.append(eta)
            grrows.append(dict(seed=seed,train_idx=int(TRAIN_IDS[j]),shape=int(p[6]),**info,raw_grad_norm=float(g0.norm()),cos_raw_goal=float(torch.dot(g0,gt)/(g0.norm()*gt.norm()))))
            print('  TRAIN',seed,j,'eta',round(eta,7),'cos',round(grrows[-1]['cos_raw_goal'],3),flush=True)
        g0=torch.stack(g0s).mean(0);gt=torch.stack(gts).mean(0);c=float(torch.dot(g0,gt)/(g0.norm()*gt.norm()));a=g0/g0.norm();b=gt/gt.norm();omega=max(.25,min(1.,.1-c))
        dirs={'Raw':-a,'P2TangentGoal':-b,'Compatible':-(a+omega*b)/(a+omega*b).norm()}
        gradtime=time.process_time()-t0
        for name,d in dirs.items():grrows.append(dict(seed=seed,train_idx=-1,shape=-1,method=name,eta_mean=float(np.mean(obj)),cos_raw_goal=c,omega=omega,raw_slope=float(a@d),goal_slope=float(b@d),grad_batch_cpu_s=gradtime))
        for case,sh,p in cases:
            Z,side,iface,dist,w,tauh=refs[case]
            # baseline 16D continuous stress
            beta,Ac,ucT,qc,Kc,rc,sc,proj=tg.project(model,p)
            meanq=float(tg.C.qfield(p).mean());uZ,gZ=tg.net_output(model,p,Z,meanq,True)
            _,GZ=basis_grad(Z,p,mode='signed',width=.75)
            tau0=stresses(beta[0]*gZ.detach().numpy()+np.einsum('k,knc->nc',beta[1:],GZ/sc[1:,None,None]))
            e0=tg_weighted_norm(tau0-tauh,w)/max(tg_weighted_norm(tauh,w),1e-30)
            for name,d in dirs.items():
                for h in [.001,.005]:
                    vector_to_parameters((base+h*d).clone(),model.parameters())
                    beta1,_,_,_,_,_,sc1,_=tg.project(model,p)
                    uZ1,gZ1=tg.net_output(model,p,Z,meanq,True)
                    _,GZ1=basis_grad(Z,p,mode='signed',width=.75)
                    tau1=stresses(beta1[0]*gZ1.detach().numpy()+np.einsum('k,knc->nc',beta1[1:],GZ1/sc1[1:,None,None]))
                    e1=tg_weighted_norm(tau1-tauh,w)/max(tg_weighted_norm(tauh,w),1e-30)
                    allrows.append(dict(seed=seed,case=case,shape=sh,method=name,h=h,stress_before=e0,stress_after=e1,delta_pp=100*(e1-e0)))
            vector_to_parameters(base.clone(),model.parameters())
        print('SEED DONE',seed,flush=True)
    pd.DataFrame(grrows).to_csv(OUT/'gradient_diagnostics.csv',index=False)
    pd.DataFrame(allrows).to_csv(OUT/'ood_direction_trials.csv',index=False)
    print('DONE',OUT,flush=True)
if __name__=='__main__':run()
