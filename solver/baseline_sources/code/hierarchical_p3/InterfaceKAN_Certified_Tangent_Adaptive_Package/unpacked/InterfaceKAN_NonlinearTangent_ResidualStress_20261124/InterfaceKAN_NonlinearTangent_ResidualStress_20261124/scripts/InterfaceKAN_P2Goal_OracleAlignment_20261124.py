import os,sys,time
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd,torch
from pathlib import Path
from torch.nn.utils import parameters_to_vector
P=str(Path(__file__).resolve().with_name('InterfaceKAN_TangentGoal_Gradient_20261124.py'))
import importlib.util
sp=importlib.util.spec_from_file_location('tg',P);tg=importlib.util.module_from_spec(sp);sp.loader.exec_module(tg)
Q=str(Path(__file__).resolve().with_name('InterfaceKAN_P2TangentTransfer_20261124.py'))
sp2=importlib.util.spec_from_file_location('p2tt',Q);p2tt=importlib.util.module_from_spec(sp2);sp2.loader.exec_module(p2tt)
R=str(Path(__file__).resolve().with_name('InterfaceKAN_P2GoalGradient_20261124.py'))
sp3=importlib.util.spec_from_file_location('p2g',R);p2g=importlib.util.module_from_spec(sp3);sp3.loader.exec_module(p2g)
from fitted_multigeometry_p2 import MultiCurvedP2
from variational_basis import basis_grad
from evaluate_reference import stresses
OUT=Path(__file__).resolve().parents[1]/'results'/'InterfaceKAN_P2Goal_OracleAlignment_20261124_results';OUT.mkdir(exist_ok=True)
SEEDS=[115,116,117]
TRAIN_IDS=np.arange(90)

def true_p2_grad(model,p,Z,w,tau_ref):
    beta,Ac,ucT,qc,Kc,rc,sc,proj=tg.project(model,p)
    meanq=float(tg.C.qfield(p).mean())
    zcoords=tg.T(Z).requires_grad_(True)
    pp=tg.T(np.repeat(np.asarray(p)[None,:],len(Z),axis=0));mm=tg.T(np.full(len(Z),meanq))
    up=model(zcoords,pp,mm);gprobe=torch.autograd.grad(up.sum(),zcoords,create_graph=True)[0]
    gnp=gprobe.detach().numpy()
    _,G=basis_grad(Z,p,mode='signed',width=.75);GB=G/sc[1:,None,None]
    tau_net=stresses(gnp);tau_basis=np.stack([stresses(GB[k]) for k in range(15)],axis=0)
    tau=beta[0]*tau_net+np.einsum('k,knc->nc',beta[1:],tau_basis)
    delta=tau-tau_ref
    J=.5*float(np.sum(w[:,None]*delta*delta))
    qbeta=np.empty(16);qbeta[0]=np.sum(w[:,None]*delta*tau_net)
    for k in range(15):qbeta[k+1]=np.sum(w[:,None]*delta*tau_basis[k])
    Halpha=Ac.T@(Kc@Ac);za=np.linalg.solve(Halpha,qbeta)
    coarse_adj=-(rc*za[0]+beta[0]*(Kc@(Ac@za)))
    coarse_full=np.zeros(tg.C.n);coarse_full[tg.C.free]=coarse_adj
    grad_g=np.column_stack([-.3*w*delta[:,1],w*delta[:,0]])*beta[0]
    parts=torch.autograd.grad((ucT,gprobe),list(model.parameters()),grad_outputs=(tg.T(coarse_full),tg.T(grad_g)))
    grad=torch.cat([x.detach().reshape(-1) for x in parts])
    return J,grad

def main():
    ds=np.load(tg.SRC/'geometry_dataset.npz');trainp=ds['train_p'][TRAIN_IDS]
    cases=[]
    for sh in range(3):
        for j,p in enumerate(tg.gs.generate(4,sh,20261129+971*sh,OOD=True)):
            cases.append((f'g{sh}_{j}',sh,p))
    allrows=[];summ=[]
    for seed in SEEDS:
        model=tg.gs.DualKAN().double();model.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt',map_location='cpu',weights_only=True));model.eval()
        base=parameters_to_vector(model.parameters()).detach().clone()
        g0s=[];gts=[];t0=time.process_time()
        for j,p in enumerate(trainp):
            if j%10==0: print('TRAIN',seed,j,flush=True)
            Z,_,_,_,w=tg.probes_and_weights(p);P2=MultiCurvedP2(p,12,1);S=p2tt.p2_stress_matrix(P2,Z)
            eta,gt,info=p2g.p2_goal_value_and_grad(model,p,P2,Z,S,w)
            beta,Ac,ucT,qc,Kc,rc,sc,proj=tg.project(model,p)
            raw_u=2*(Kc@rc)/float(tg.C.f@tg.C.f);raw_full=np.zeros(tg.C.n);raw_full[tg.C.free]=raw_u
            parts=torch.autograd.grad(ucT,list(model.parameters()),grad_outputs=tg.T(raw_full))
            g0=torch.cat([x.detach().reshape(-1) for x in parts]);g0s.append(g0);gts.append(gt)
        g0=torch.stack(g0s).mean(0);gt=torch.stack(gts).mean(0)
        train_time=time.process_time()-t0
        print('TRAIN_GRAD_DONE',seed,'time',train_time,'cos',float(torch.dot(g0,gt)/(g0.norm()*gt.norm())),flush=True)
        for case,sh,p in cases:
            Z,_,_,_,w=tg.probes_and_weights(p)
            high=MultiCurvedP2(p,24,2);uh,st=high.solve(rtol=2e-9);_,gh=high.value_gradient(uh,Z);tau_ref=stresses(gh)
            tangent=MultiCurvedP2(p,12,1);S=p2tt.p2_stress_matrix(tangent,Z)
            Jest,gest,info=p2g.p2_goal_value_and_grad(model,p,tangent,Z,S,w)
            Jtrue,gtrue=true_p2_grad(model,p,Z,w,tau_ref)
            cos_same=float(torch.dot(gest,gtrue)/(gest.norm()*gtrue.norm()))
            cos_train_est=float(torch.dot(gt,gtrue)/(gt.norm()*gtrue.norm()))
            cos_train_raw=float(torch.dot(g0,gtrue)/(g0.norm()*gtrue.norm()))
            allrows.append(dict(seed=seed,case=case,shape=sh,J_est=Jest,J_true=Jtrue,
                cos_est_vs_true_same_material=cos_same,cos_train_goal_vs_true_ood=cos_train_est,
                cos_train_raw_vs_true_ood=cos_train_raw,p2_relres=st['relres']))
            print('  OOD',seed,case,'cos same',round(cos_same,3),'trainGoal',round(cos_train_est,3),'trainRaw',round(cos_train_raw,3),flush=True)
        summ.append(dict(seed=seed,train_goal_raw_cos=float(torch.dot(g0,gt)/(g0.norm()*gt.norm())),
            train_gradient_cpu_s=train_time,train_goal_norm=float(gt.norm()),train_raw_norm=float(g0.norm())))
        torch.save({'raw':g0,'goal':gt},OUT/f'train_gradients_{seed}.pt')
    pd.DataFrame(allrows).to_csv(OUT/'oracle_alignment.csv',index=False)
    pd.DataFrame(summ).to_csv(OUT/'training_gradient_summary.csv',index=False)
    print('DONE',OUT,flush=True)
if __name__=='__main__':main()
