"""Independent nonlinear-heterogeneous-torsion Adam experiment.
Finite-element reference: internally assembled Q1, 2x2 Gauss, damped Newton.
All neural training uses torch.optim.Adam; NO cubic regularization or second-order neural optimization.
Reproduce: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py
"""
import os, time, json, csv, copy, argparse, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# portable reuse of the FEM implementation; included independently in package.
from fe_solver import Q1, KANLayer

HERE=Path(__file__).resolve().parent

def gen_params(n,mode,seed):
    r=np.random.default_rng(seed)
    a=[]
    for _ in range(n):
        cx=r.uniform(-.30,.30); cy=r.uniform(-.25,.25); rad=r.uniform(.34,.56)
        contrast=r.uniform(1.15,1.8); lam=r.uniform(.15,1.1)
        if mode in ('contrast_ood','combined_ood'):
            contrast=r.uniform(1.90,2.45)
            cx=r.uniform(.28,.48)*r.choice([-1,1]);cy=r.uniform(.20,.37)*r.choice([-1,1])
            rad=r.uniform(.29,.43)
        if mode in ('nonlinear_ood','combined_ood'):
            lam=r.uniform(1.3,2.1)
        scale=r.uniform(.72,1.35)
        a.append([cx,cy,rad,contrast,lam,scale])
    return np.array(a)

class KAN(nn.Module):
    def __init__(self, d=9, width=20, k=3):
        super().__init__()
        self.l1=KANLayer(d,width,k); self.l2=KANLayer(width,width,k); self.l3=KANLayer(width,1,k)
    def forward(self,x):
        return self.l3(torch.tanh(self.l2(torch.tanh(self.l1(x))))).squeeze(-1)

class MLP(nn.Module):
    def __init__(self,d=9,width=60):
        super().__init__()
        self.seq=nn.Sequential(nn.Linear(d,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
    def forward(self,x):return self.seq(x).squeeze(-1)

def point_features(mesh,p,interface=True):
    xx=mesh.X.ravel(); yy=mesh.Y.ravel()
    cx,cy,rad,contrast,lam,scale=p
    vals=[xx,yy]+[np.full_like(xx,z) for z in (cx,cy,rad,contrast,lam)]
    if interface:
        rho=np.sqrt(((xx-cx)/rad)**2+((yy-cy)/(.72*rad))**2)
        signed=np.clip(rho-1,-2,2)
        local=1. + (1./contrast-1.)/(1.+np.exp(np.clip(signed/.10,-30,30)))
        vals.extend([signed,local])
    return np.stack(vals,axis=1).astype(np.float32)

def boundary_mask(mesh):return ((1-mesh.X.ravel()**2)*(1-mesh.Y.ravel()**2)).astype(np.float32)

def build_dataset(mesh,ps,us,interface):
    mask=boundary_mask(mesh)
    features=np.concatenate([point_features(mesh,p,interface) for p in ps])
    masks=np.tile(mask,len(ps))
    mvals=np.array([mesh.coeff(p).mean() for p in ps])
    values=np.concatenate([u.ravel()*m for u,m in zip(us,mvals)]).astype(np.float32)
    return torch.tensor(features),torch.tensor(masks),torch.tensor(values),mvals

def ray_correct(mesh,u,p):
    q=mesh.coeff(p);lam=p[4]
    ue=u.ravel()[mesh.elem]
    du=np.einsum('ec,qcd->eqd',ue,mesh.B)
    grad=np.stack([mesh.kappa*du[:,:,0],du[:,:,1]],axis=-1)
    rho=np.linalg.norm(grad,axis=-1)
    A=mesh.area*np.sum(q[:,None]*rho**2)
    B=mesh.area*np.sum(lam*q[:,None]**2*rho**3)
    L=float(np.dot(mesh.domain_weights,u.ravel()))
    if L<=0:alpha=.2
    else:alpha=2*L/(A+np.sqrt(A*A+4*B*L)) if A>0 else 1.
    alpha=float(np.clip(alpha,.2,5.))
    e1=mesh.evaluate(u.ravel()[mesh.free],q,lam,jac=False)
    e2=mesh.evaluate((alpha*u.ravel())[mesh.free],q,lam,jac=False)
    if e2>e1+1.e-10:raise AssertionError('Ray correction increased energy')
    return alpha*u,alpha,float(e2-e1)

def metrics(mesh,p,u,v):
    # u truth and v prediction fields at identical nodes
    ef=np.linalg.norm(v-u)/max(np.linalg.norm(u),1e-14)
    # Q1 gradient norm, with identical Gauss points
    gu=np.einsum('ec,qcd->eqd',u.ravel()[mesh.elem],mesh.B)
    gv=np.einsum('ec,qcd->eqd',v.ravel()[mesh.elem],mesh.B)
    gd=np.stack([mesh.kappa*(gv[:,:,0]-gu[:,:,0]),gv[:,:,1]-gu[:,:,1]],axis=-1)
    gr=np.stack([mesh.kappa*gu[:,:,0],gu[:,:,1]],axis=-1)
    gh=np.linalg.norm(gd)/max(np.linalg.norm(gr),1e-14)
    tu=np.dot(mesh.domain_weights,u.ravel());tv=np.dot(mesh.domain_weights,v.ravel())
    et=abs(tv-tu)/max(abs(tu),1e-14)
    q=mesh.coeff(p)
    _,g=mesh.evaluate(v.ravel()[mesh.free],q,p[4],jac=True)
    res=np.linalg.norm(g)/np.linalg.norm(mesh.f_free)
    return np.array([ef,gh,et,res])

@torch.no_grad()
def predict_all(net,mesh,ps,us,interface,ray=True):
    out=[]; vals=[];alphas=[];energy=[]
    d=boundary_mask(mesh)
    for p,u in zip(ps,us):
        feats=torch.tensor(point_features(mesh,p,interface))
        amp=net(feats).numpy()*d / mesh.coeff(p).mean()
        v=amp.reshape(mesh.nx,mesh.ny)
        vals.append(metrics(mesh,p,u,v))
        if ray:
            vc,a,de=ray_correct(mesh,v,p)
            out.append(metrics(mesh,p,u,vc));alphas.append(a);energy.append(de)
    return np.stack(vals),np.stack(out),np.array(alphas),np.array(energy)

def train(net,mesh,ptr,utr,pval,uval,interface,seed,nsteps=1200,lr=0.004):
    torch.manual_seed(seed)
    X,M,Y,_=build_dataset(mesh,ptr,utr,interface)
    XX,MM,YY,_=build_dataset(mesh,pval,uval,interface)
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    best=np.inf;weights=None; curve=[]; t0=time.perf_counter()
    n=len(X)
    for it in range(nsteps):
        idx=torch.randint(n,(min(1536,n),))
        pred=net(X[idx])*M[idx]
        loss=((pred-Y[idx])**2).mean()
        opt.zero_grad();loss.backward();opt.step()
        if (it+1)%100==0 or it==0:
            with torch.no_grad():
                predv=net(XX)*MM
                vloss=float(torch.mean((predv-YY)**2))
                trloss=float(torch.mean((net(X[:4000])*M[:4000]-Y[:4000])**2))
            curve.append([it+1,trloss,vloss])
            if vloss<best:best=vloss;weights=copy.deepcopy(net.state_dict());best_step=it+1
    seconds=time.perf_counter()-t0
    net.load_state_dict(weights)
    return seconds,best_step,curve

def main(args):
    torch.set_num_threads(1)
    mesh=Q1(nx=17,ny=13,kappa=.30)
    splits={'train':gen_params(args.ntrain,'iid',210),'validation':gen_params(args.nval,'iid',211),
            'iid':gen_params(args.ntest,'iid',212),'contrast_ood':gen_params(args.ntest,'contrast_ood',213),
            'nonlinear_ood':gen_params(args.ntest,'nonlinear_ood',214),
            'combined_ood':gen_params(args.ntest,'combined_ood',215)}
    fields={};solve_meta=[]
    tick=time.perf_counter()
    for key,ps in splits.items():
        fields[key]=[]
        for i,p in enumerate(ps):
            u,r,grad=mesh.solve(p)
            if grad>2e-8:raise RuntimeError(f'FEM not converged: {key},{i},grad={grad}')
            fields[key].append(u)
            solve_meta.append([key,i,r.nit,grad,p[3],p[4],p[5]])
        fields[key]=np.array(fields[key])
    refseconds=time.perf_counter()-tick
    with open(HERE/'fem_solver_checks.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['split','index','newton_steps','rel_gradient','contrast','lambda','q_scale']);w.writerows(solve_meta)
    np.savez_compressed(HERE/'dataset_q1.npz', **{f'{k}_p':v for k,v in splits.items()},**{f'{k}_u':v for k,v in fields.items()},x=mesh.xs,y=mesh.ys)
    configs=[('KAN_plain',False,lambda:KAN(7,20,3)),('KAN_interface',True,lambda:KAN(9,20,3)),('MLP_interface',True,lambda:MLP(9,60))]
    results=[];allcurves=[]; percase=[];times=[]
    for name,interface,ctor in configs:
        for seed in args.seeds:
            torch.manual_seed(seed);net=ctor()
            seconds,beststep,curve=train(net,mesh,splits['train'],fields['train'],splits['validation'],fields['validation'],interface,seed,args.steps,args.lr)
            parameters=sum(p.numel() for p in net.parameters())
            times.append([name,seed,parameters,seconds,beststep])
            torch.save(net.state_dict(),HERE/f'{name}_seed{seed}.pt')
            allcurves.extend([[name,seed,*x] for x in curve])
            for split in ['iid','contrast_ood','nonlinear_ood','combined_ood']:
                raw,corr,alpha,de=predict_all(net,mesh,splits[split],fields[split],interface)
                for i,(rr,cc,aa,dd) in enumerate(zip(raw,corr,alpha,de)):
                    percase.append([name,seed,split,i,*rr,*cc,aa,dd])
                results.append([name,seed,split,parameters,seconds,beststep,*raw.mean(axis=0),*corr.mean(axis=0),np.mean(alpha),np.max(de)])
            print('DONE',name,seed,'elapsed',round(seconds,1),flush=True)
    with open(HERE/'training_curves.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','seed','step','train_mse','validation_mse']);w.writerows(allcurves)
    heads=['model','seed','split','parameters','train_seconds','best_step','raw_L2','raw_H1','raw_torque','raw_residual','ray_L2','ray_H1','ray_torque','ray_residual','mean_ray_alpha','max_energy_increase']
    with open(HERE/'seed_results.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(heads);w.writerows(results)
    with open(HERE/'field_results.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','seed','split','field','raw_L2','raw_H1','raw_torque','raw_residual','ray_L2','ray_H1','ray_torque','ray_residual','alpha','energy_change']);w.writerows(percase)
    summary=[]
    for name,_,_ in configs:
        for spl in ['iid','contrast_ood','nonlinear_ood','combined_ood']:
            z=np.array([r[6:14] for r in results if r[0]==name and r[2]==spl])
            row=[name,spl,*z.mean(axis=0),*z.std(axis=0,ddof=1)]
            summary.append(row)
    with open(HERE/'results_summary.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','split']+[h+'_mean' for h in heads[6:14]]+[h+'_seed_SD' for h in heads[6:14]]);w.writerows(summary)
    colors=['C0','C1','C2'];fig,axs=plt.subplots(1,2,figsize=(11,4))
    for i,(name,_,_) in enumerate(configs):
        sub=np.array([[j,np.mean([r[2] for r in allcurves if r[0]==name and r[2]==j]),np.mean([r[4] for r in allcurves if r[0]==name and r[2]==j])] for j in sorted(set(r[2] for r in allcurves if r[0]==name))])
        axs[0].plot(sub[:,0],np.sqrt(sub[:,1]),label=name,color=colors[i]);axs[1].plot(sub[:,0],np.sqrt(sub[:,2]),label=name,color=colors[i])
    for ax,title in zip(axs,['Training RMSE','Validation RMSE']):ax.set_title(title);ax.set_xlabel('Adam steps');ax.set_yscale('log');ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(HERE/'training_comparison.png',dpi=170);plt.close(fig)
    cats=['iid','contrast_ood','nonlinear_ood','combined_ood']
    fig,axs=plt.subplots(1,2,figsize=(11,3.7))
    for j,col in enumerate([2,6]):
        for i,(name,_,_) in enumerate(configs):
            vv=[next(r for r in summary if r[0]==name and r[1]==cat)[col] for cat in cats]
            axs[j].plot(cats,np.array(vv)*100,marker='o',label=name)
        axs[j].set_ylabel('Relative error (%)');axs[j].set_title(['Raw L2 error','Ray-corrected L2 error'][j]);axs[j].tick_params(axis='x',rotation=20);axs[j].grid(alpha=.2);axs[j].legend(fontsize=8)
    fig.tight_layout();fig.savefig(HERE/'generalization.png',dpi=170);plt.close(fig)
    # Independent FEM discretization checks at higher resolution; no labels re-used from training.
    convergence=[]
    pcheck=splits['combined_ood'][:min(6,args.ntest)]
    for nxx,nyy in [(17,13),(33,25),(65,49)]:
        fine=Q1(nxx,nyy,.30)
        for j,p in enumerate(pcheck):
            tick=time.perf_counter();u,r,g=fine.solve(p)
            tor=np.dot(fine.domain_weights,u.ravel())
            convergence.append([j,nxx,nyy,tor,g,r.nit,time.perf_counter()-tick])
    with open(HERE/'mesh_convergence.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['case','nx','ny','torque_integral','rel_gradient','newton_steps','solve_seconds']);w.writerows(convergence)
    # Analytical disk benchmark: phi'(r)=-2r/[q(1+sqrt(1+4lambda r))], normalized geometry.
    disktest=[];rad=np.linspace(0,1,10001)
    for lam in [0,.25,1.,2.]:
        for contrast in [1.,2.]:
            q=np.where(rad<.5,1/contrast,1.)
            t=2*rad/(q*(1+np.sqrt(1+4*lam*rad)))
            phi0=np.trapezoid(t,rad)
            torque=2*np.pi*np.trapezoid(t*rad**2,rad)
            disktest.append([lam,contrast,phi0,torque])
    with open(HERE/'analytic_disk.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['lambda','inner_contrast','phi_center','torque']);w.writerows(disktest)
    manifest={'seed_list':args.seeds,'steps':args.steps,'lr':args.lr,'train_fields':args.ntrain,'validation_fields':args.nval,
              'test_fields_per_group':args.ntest,'reference_mesh':[mesh.nx,mesh.ny],
              'FEM_reference_cost_seconds':refseconds,'Adam_only':True,
              'neural_optimizer':'Adam; checkpoint selected using validation MSE; identical data and steps, model-specific architectures',
              'note':'The label mesh is coarse; fine-mesh convergence is independently reported. This study is an exploratory controlled benchmark, not experimental validation or 3D plasticity.'}
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('SUMMARY')
    for r in summary:print(r[:6])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--ntrain',type=int,default=120);ap.add_argument('--nval',type=int,default=24);ap.add_argument('--ntest',type=int,default=24)
    ap.add_argument('--steps',type=int,default=1000);ap.add_argument('--lr',type=float,default=.004);ap.add_argument('--seeds',type=int,nargs='+',default=[100,101,102])
    main(ap.parse_args())
