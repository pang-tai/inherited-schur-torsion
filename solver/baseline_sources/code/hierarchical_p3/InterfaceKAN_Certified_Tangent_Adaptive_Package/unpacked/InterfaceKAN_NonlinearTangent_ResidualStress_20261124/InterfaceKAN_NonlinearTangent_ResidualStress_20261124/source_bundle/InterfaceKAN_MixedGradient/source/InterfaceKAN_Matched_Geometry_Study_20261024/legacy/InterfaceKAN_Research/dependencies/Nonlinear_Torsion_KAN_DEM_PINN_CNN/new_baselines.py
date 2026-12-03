"""New DEM/PINN/CNN comparisons for nonlinear heterogeneous torsion.

Runs all models with ADAM only; no cubic parameter regularization.
DEM is a supervised-label-free, amortized *discrete energy minimization* network.
PINN is an amortized *discrete weak-form residual* network, with an FEM-assembled
nodal force balance loss (not a strong-form continuous collocation PINN).
CNN is a supervised fully convolutional field-prediction network.
All use identical material instances to original KAN/MLP and matched training
seed list, Adam steps, learning rate, and hardware/torch thread count.
Validation labels select checkpoints for all (explicitly disclosed).
Reproduce: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python new_baselines.py
"""
import argparse, copy, csv, json, math, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fe_solver import Q1
from experiment import KAN, point_features, boundary_mask, metrics, ray_correct
BASE=Path(__file__).resolve().parent

class FullyConvCNN(nn.Module):
    """Compact translation-equivariant 2D-CNN, 9 input channels, ~4k weights.
    Resolution-dependent receptive field; not a resolution-invariant operator.
    """
    def __init__(self,channels=12):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(9,channels,3,padding=1),nn.Tanh(),
            nn.Conv2d(channels,channels,3,padding=1),nn.Tanh(),
            nn.Conv2d(channels,channels,3,padding=1),nn.Tanh(),
            nn.Conv2d(channels,1,1))
    def forward(self,x):return self.net(x).squeeze(1)

class TorchQ1:
    def __init__(self,mesh):
        self.n=mesh.n
        self.elem=torch.tensor(mesh.elem,dtype=torch.long)
        self.elem_flat=self.elem.reshape(-1)
        self.B=torch.tensor(mesh.B,dtype=torch.float32)
        self.DB=self.B.clone();self.DB[:,:,0]*=mesh.kappa
        self.weight=torch.tensor(mesh.domain_weights,dtype=torch.float32)
        self.mass_grad=torch.tensor(mesh.mass_grad,dtype=torch.float32).reshape(mesh.ng,4)
        self.free=torch.tensor(mesh.free,dtype=torch.long)
        self.f=torch.tensor(mesh.f_free,dtype=torch.float32)
        self.f2=(self.f**2).sum()
        self.area=mesh.area;self.kappa=mesh.kappa
    def evaluate(self,u,q,lam,residual=False):
        B=u.shape[0]
        ue=u[:,self.elem]
        strain=torch.einsum('bec,qcd->beqd',ue,self.DB)
        rho=torch.sqrt((strain*strain).sum(-1)+1.e-24)
        qg=q[:,:,None]
        val=(self.area*(.5*qg*rho.square()+lam[:,None,None]/3.*qg.square()*rho**3)).sum((1,2))
        energy=val-(u*self.weight[None,:]).sum(dim=1)
        if not residual:return energy
        stress=(qg+lam[:,None,None]*qg.square()*rho)[...,None]*strain
        local=self.area*torch.einsum('beqd,qcd->bec',stress,self.DB)
        local=local+self.mass_grad[None,:,:]
        nodal=torch.zeros((B,self.n),dtype=u.dtype,device=u.device)
        nodal=nodal.scatter_add(1,self.elem_flat[None,:].expand(B,-1),local.reshape(B,-1))
        residual=nodal[:,self.free]
        return energy,(residual*residual).sum(dim=1)/(self.f2+1.e-24)

def get_arrays(ds,mesh,key):
    ps=ds[f'{key}_p'];U=ds[f'{key}_u']
    X=np.stack([point_features(mesh,p,True).reshape(mesh.nx,mesh.ny,9).transpose(2,0,1) for p in ps])
    scales=np.array([mesh.coeff(p).mean() for p in ps],np.float32)
    q=np.stack([mesh.coeff(p) for p in ps]).astype(np.float32)
    return (torch.tensor(X),torch.tensor(scales),torch.tensor(q),torch.tensor(ps[:,4].astype(np.float32)),
            torch.tensor(U.astype(np.float32)),ps,U)

def field_prediction(net,name,X,mesh,scales,mask):
    if name=='CNN': z=net(X)
    else:
        x=X.permute(0,2,3,1).reshape(-1,9)
        z=net(x).reshape(-1,mesh.nx,mesh.ny)
    return z*mask[None,:,:]/scales[:,None,None]

def test(net,name,mesh,ds,split):
    net.eval(); X,ss,qs,ll,u,ps,U=get_arrays(ds,mesh,split)
    with torch.no_grad(): v=field_prediction(net,name,X,mesh,ss,torch.tensor(boundary_mask(mesh).reshape(mesh.nx,mesh.ny))).numpy()
    per=[]
    for i,(p,truth,pred) in enumerate(zip(ps,U,v)):
        pred=pred.astype(np.float64)
        raw=metrics(mesh,p,truth,pred)
        corrected,a,de=ray_correct(mesh,pred,p)
        ray=metrics(mesh,p,truth,corrected)
        per.append([i,*raw,*ray,a,de])
    return per

def run(args):
    torch.set_num_threads(1)
    if args.seed_threads:torch.set_num_interop_threads(1)
    dataset=np.load(BASE/'dataset_q1.npz'); mesh=Q1(17,13,.30)
    data={s:get_arrays(dataset,mesh,s) for s in ('train','validation')}
    mask=torch.tensor(boundary_mask(mesh).reshape(mesh.nx,mesh.ny))
    Q=TorchQ1(mesh)
    methods=['DEM_KAN','PINN_KAN','CNN']
    fields=[];stats=[];curves=[]
    for name in methods:
        for seed in args.seeds:
            torch.manual_seed(seed)
            net=FullyConvCNN() if name=='CNN' else KAN(9,20,3)
            nparam=sum(p.numel() for p in net.parameters())
            optimizer=torch.optim.Adam(net.parameters(),lr=args.lr)
            XX,SS,QQ,LL,YY,_,_=data['train']
            XV,SV,QV,LV,YV,_,_=data['validation']
            best=1e100;bestweights=None;bstep=None
            tick=time.perf_counter()
            for i in range(args.steps):
                idx=torch.randint(len(XX),(args.batch_fields,))
                vp=field_prediction(net,'CNN' if name=='CNN' else 'KAN',XX[idx],mesh,SS[idx],mask)
                if name=='CNN':
                    target=YY[idx]*SS[idx,None,None]
                    z=vp*SS[idx,None,None]
                    loss=(z-target).square().mean()
                else:
                    vb=vp.reshape(args.batch_fields,-1)
                    if name=='DEM_KAN':
                        ee=Q.evaluate(vb,QQ[idx],LL[idx])
                        # multiplying by mean(q) preserves invariance across global material scales
                        loss=(SS[idx]*ee).mean()
                    else:
                        _,rr=Q.evaluate(vb,QQ[idx],LL[idx],residual=True)
                        loss=rr.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),10.)
                optimizer.step()
                if i==0 or (i+1)%100==0:
                    with torch.no_grad():
                        zv=field_prediction(net,'CNN' if name=='CNN' else 'KAN',XV,mesh,SV,mask)
                        val=float(((zv-YV)*SV[:,None,None]).square().mean().item())
                    if val<best:best=val;bestweights=copy.deepcopy(net.state_dict());bstep=i+1
                    curves.append([name,seed,i+1,float(loss.detach()),val])
            seconds=time.perf_counter()-tick
            if bestweights is None:raise ValueError('No checkpoint')
            net.load_state_dict(bestweights)
            torch.save(net.state_dict(),BASE/f'{name}_seed{seed}.pt')
            print(f'FINISHED {name} seed {seed} train {seconds:.3f}s checkpt {bstep} objective {best:.5g}',flush=True)
            stats.append([name,seed,nparam,args.steps,args.batch_fields,seconds,bstep,best])
            for spl in ('iid','contrast_ood','nonlinear_ood','combined_ood'):
                per=test(net,'CNN' if name=='CNN' else 'KAN',mesh,dataset,spl)
                fields.extend([[name,seed,spl,*q] for q in per])
    with open(BASE/'new_baseline_fields.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','seed','split','case','raw_L2','raw_H1','raw_torque','raw_residual','ray_L2','ray_H1','ray_torque','ray_residual','alpha','energy_change']);w.writerows(fields)
    with open(BASE/'new_baseline_train.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','seed','parameters','Adam_steps','batch_fields','seconds','best_checkpoint_step','validation_scaled_MSE']);w.writerows(stats)
    with open(BASE/'new_baseline_curves.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','seed','step','training_objective','validation_scaled_MSE']);w.writerows(curves)
    import pandas as pd
    df=pd.DataFrame(fields,columns=['model','seed','split','case','raw_L2','raw_H1','raw_torque','raw_residual','ray_L2','ray_H1','ray_torque','ray_residual','alpha','energy_change'])
    ordered=['iid','contrast_ood','nonlinear_ood','combined_ood'];out=[]
    for name in methods:
      for spl in ordered:
        sub=df[(df.model==name)&(df.split==spl)]
        seedmeans=sub.groupby('seed')[['raw_L2','raw_H1','raw_torque','raw_residual','ray_L2','ray_H1','ray_torque','ray_residual']].mean()
        mean=seedmeans.mean();std=seedmeans.std(ddof=1)
        out.append([name,spl,*mean.tolist(),*std.tolist()])
    cols=['model','split']+[col+'_mean' for col in ('raw_L2','raw_H1','raw_torque','raw_residual','ray_L2','ray_H1','ray_torque','ray_residual')]+[col+'_seedSD' for col in ('raw_L2','raw_H1','raw_torque','raw_residual','ray_L2','ray_H1','ray_torque','ray_residual')]
    pd.DataFrame(out,columns=cols).to_csv(BASE/'new_baseline_summary.csv',index=False)
    summary={'data_source':'Dataset originally created with experiment.py; no new test samples drawn','new_methods':methods,'seeds':args.seeds,'Adam_steps':args.steps,'Adam_lr':args.lr,'fields_per_step':args.batch_fields,
             'DEM':'discrete Q1 complementary energy loss; no training labels; validation targets used for checkpoint selection',
             'PINN':'weak-form discrete Q1 nodal equilibrium residual minimization; NOT a strong-form point-collocation PINN; no training labels; validation targets used for checkpoint selection',
             'CNN':'supervised compact 2D convolutional network with nine input spatial channels and hard Dirichlet boundary mask',
             'note':'DEM, weak-form PINN and CNN have different training objectives and per-step costs. Baselines are methodology prototypes, not exhaustive optimized SOTA.'}
    (BASE/'new_baseline_manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(pd.DataFrame(out,columns=cols)[['model','split','raw_L2_mean','ray_L2_mean','ray_torque_mean','ray_residual_mean']].to_string(index=False),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--steps',type=int,default=1000);a.add_argument('--batch-fields',type=int,default=6);a.add_argument('--lr',type=float,default=.004);a.add_argument('--seeds',type=int,nargs='+',default=[100,101,102]);a.add_argument('--seed-threads',action='store_true');run(a.parse_args())
