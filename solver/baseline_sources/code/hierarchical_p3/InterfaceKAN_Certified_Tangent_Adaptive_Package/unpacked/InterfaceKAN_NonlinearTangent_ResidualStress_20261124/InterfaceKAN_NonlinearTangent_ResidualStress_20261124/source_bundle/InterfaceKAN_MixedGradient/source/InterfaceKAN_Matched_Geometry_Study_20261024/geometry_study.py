"""Exploratory matched-information geometry extension for nonlinear interface torsion.
This is a DISTINCT architecture retrained on ellipse, superellipse, two disjoint inclusions;
not a cross-geometry evaluation of the archived ellipse-only operator.
FEM: independent Q1 with material sampled at subcell Gauss points, mesh refinement check.
No FEM fallback, neural parameter regularization or retraining on the test set.
"""
import os,time,copy,argparse,sys,json
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd,torch
from torch import nn
from scipy.optimize import minimize
from geometry_fem import CutQ1,level_np
from geometry_projection import fit_reduced,continuous_correction,gradient_correction
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'legacy/InterfaceKAN_Research/dependencies/Nonlinear_Torsion_KAN_DEM_PINN_CNN'
sys.path.insert(0,str(BASE))
from experiment import KAN
from new_baselines import TorchQ1
from fe_solver import KANLayer

torch.set_num_threads(1)
# Same physical elliptic model, but implicit-interface family explicitly encoded by shape-type.

def flevel_t(z,p):
 x,y=z[:,0],z[:,1];cx,cy,r=p[:,0],p[:,1],p[:,2]
 ell=torch.sqrt(((x-cx)/r)**2+((y-cy)/(.72*r))**2+1e-14)-1
 sup=(((x-cx)/r)**4+((y-cy)/(.72*r))**4+1e-14)**.25-1
 a=torch.sqrt(((x-(cx-.67*r))/(.63*r))**2+((y-(cy+.055))/(.72*.63*r))**2+1e-14)-1
 b=torch.sqrt(((x-(cx+.67*r))/(.63*r))**2+((y-(cy-.055))/(.72*.63*r))**2+1e-14)-1
 tw=-.012*torch.logaddexp(-a/.012,-b/.012)
 return torch.where(p[:,6]<.5,ell,torch.where(p[:,6]<1.5,sup,tw))

def feats(z,p):
 F=flevel_t(z,p)
 dist=torch.clamp(F,-2,2)
 local=1+(1/p[:,3]-1)*torch.sigmoid(-dist/.1)
 return torch.stack([z[:,0],z[:,1],p[:,0],p[:,1],p[:,2],p[:,3],p[:,4],p[:,6]/2,dist,local],axis=1)

def mask(z):return (1-z[:,0]**2)*(1-z[:,1]**2)
class DualKAN(nn.Module):
 def __init__(self):
  super().__init__()
  self.base=KAN(10,20,3);self.outer=KAN(10,12,2);self.inner=KAN(10,12,2)
 def forward(self,z,p,m):
  F=flevel_t(z,p); h=F/(1+F.abs());w=feats(z,p)
  val=self.base(w)+h*torch.where(F>=0,self.outer(w),self.inner(w))
  return mask(z)*val/m
class CoreMLP(nn.Module):
 def __init__(self,ni,width):
  super().__init__();self.f=nn.Sequential(nn.Linear(ni,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
 def forward(self,x):return self.f(x).squeeze(-1)
class DualMLP(nn.Module):
 def __init__(self,width=61):
  super().__init__();self.base=CoreMLP(10,width);self.outer=CoreMLP(10,width//2);self.inner=CoreMLP(10,width//2)
 def forward(self,z,p,m):
  F=flevel_t(z,p);h=F/(1+F.abs());w=feats(z,p)
  val=self.base(w)+h*torch.where(F>=0,self.outer(w),self.inner(w))
  return mask(z)*val/m

def parameters(k):return sum(p.numel() for p in k.parameters())
def generate(n,shape,seed,OOD=False):
 rng=np.random.default_rng(seed);p=[]
 for _ in range(n):
  cx=rng.uniform(-.20,.20);cy=rng.uniform(-.15,.15);r=rng.uniform(.30,.45)
  c=rng.uniform(1.22,1.85) if not OOD else rng.uniform(2.0,2.6)
  lam=rng.uniform(.25,1.2) if not OOD else rng.uniform(1.7,2.7)
  qscale=rng.uniform(.85,1.2)
  p.append([cx,cy,r,c,lam,qscale,shape])
 return np.array(p)

def dataset(M,ntrain=30,nval=6):
 parts=[];met=[]
 for group,n,ood in [('train',ntrain,False),('val',nval,False),('iid',6,False),('jointOOD',6,True)]:
  plist=[];ulist=[]
  for shape in [0,1,2]:
   ps=generate(n,shape,seed=731010+shape*97+(['train','val','iid','jointOOD'].index(group))*17,OOD=ood)
   for p in ps:
    st=time.perf_counter();u,stat=M.solve(p,rtol=1e-8)
    if not stat['converged']:raise RuntimeError(('failed',p,stat))
    met.append({'split':group,'shape':shape,'newton':stat['iterations'],'solve_s':time.perf_counter()-st,'residual':stat['relative_residual']})
    plist.append(p);ulist.append(u)
  parts.append((group,np.array(plist),np.array(ulist)))
 return dict((group,(p,u)) for group,p,u in parts),met

def net_nodes(model,pt,P,m):
 z=torch.tensor(pt,dtype=torch.float32);p=torch.tensor(P,dtype=torch.float32);mm=torch.tensor(m,dtype=torch.float32)
 return model(z,p,mm)

def train(M,ds,kind,seed,steps=900,lr=.002,batch_fields=4):
 torch.manual_seed(seed)
 model=DualMLP() if kind.startswith('MLP_') else DualKAN()
 trp,tru=ds['train'];vap,vau=ds['val']
 nodes=np.column_stack([M.X.ravel(),M.Y.ravel()]).astype('float32');N=len(nodes)
 def arrays(p,u):
  pp=np.repeat(p,N,axis=0).astype('float32');zz=np.tile(nodes,(len(p),1))
  # physical reference scale mean q (not averaged pointwise at test)
  mm=np.repeat([M.qfield(v).mean() for v in p],N).astype('float32')
  return (torch.tensor(zz),torch.tensor(pp),torch.tensor(mm),torch.tensor(u.ravel().astype('float32')))
 X,P,MM,tar=arrays(trp,tru);XV,PV,MV,tv=arrays(vap,vau)
 xb=X.reshape(-1,N,2);pb=P.reshape(-1,N,7);mb=MM.reshape(-1,N)
 q=torch.tensor(np.array([M.qfield(p) for p in trp]),dtype=torch.float32)
 lam=torch.tensor(trp[:,4],dtype=torch.float32)
 # Differentiable CutQ1 energy and residual; explicit Q1 projection of neural nodal output
 NN=torch.tensor(M.N,dtype=torch.float32)
 DB=torch.tensor(M.D,dtype=torch.float32)
 WW=torch.tensor(M.w,dtype=torch.float32)
 elem=torch.tensor(M.elem,dtype=torch.long)
 idxflat=elem.reshape(-1)
 fldf=torch.tensor(M.fel,dtype=torch.float32)
 free=torch.tensor(M.free,dtype=torch.long)
 normf=torch.tensor(float(np.dot(M.f,M.f)),dtype=torch.float32)
 def physics(u,qq,ll,mode):
  ue=u[:,elem]; val=torch.einsum('bec,qc->beq',ue,NN)
  grad=torch.einsum('bec,qcd->beqd',ue,DB)
  rho=torch.sqrt((grad**2).sum(dim=-1)+1e-22)
  if mode=='DEM':return (WW*(.5*qq*rho**2+(ll[:,None,None]/3)*qq**2*rho**3-2*val)).sum(dim=(1,2))
  stress=(qq+ll[:,None,None]*qq**2*rho)[...,None]*grad
  resloc=torch.einsum('q,beqd,qcd->bec',WW,stress,DB)-fldf[None,:,:]
  force=torch.zeros((u.shape[0],M.n),dtype=u.dtype).scatter_add(1,idxflat.expand(u.shape[0],-1),resloc.reshape(u.shape[0],-1))[:,free]
  return force.square().sum(dim=1)/normf
 opt=torch.optim.Adam(model.parameters(),lr=lr)
 best=1e12;best_w=None;bstep=None;log=[];t0=time.perf_counter()
 for it in range(steps):
  if kind in ('KAN_supervised','MLP_supervised'):
   ids=torch.randint(0,len(X),(1024,));pred=model(X[ids],P[ids],MM[ids]);loss=(pred-tar[ids]).square().mean()
  else:
   ids=torch.randint(0,len(trp),(batch_fields,))
   uu=model(xb[ids].reshape(-1,2),pb[ids].reshape(-1,7),mb[ids].reshape(-1)).reshape(-1,N)
   losses=physics(uu,q[ids],lam[ids],'DEM' if kind=='KAN_DEM' else 'weakPINN')
   loss=(losses*mb[ids,0]).mean() if kind=='KAN_DEM' else losses.mean()
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
  if (it+1)%100==0:
   with torch.no_grad(): v=float(((model(XV,PV,MV)-tv)**2).mean())
   log.append({'kind':kind,'seed':seed,'step':it+1,'train_obj':float(loss.detach()),'val_MSE':v})
   if v<best:best=v;bstep=it+1;best_w=copy.deepcopy(model.state_dict())
 model.load_state_dict(best_w)
 tsec=time.perf_counter()-t0
 path=ROOT/'geometry_checkpoints';path.mkdir(exist_ok=True)
 torch.save(model.state_dict(),path/f'{kind}_{seed}.pt')
 print('GEOM_TRAIN',kind,seed,'params',parameters(model),'sec',round(tsec,2),'best',best,'step',bstep,flush=True)
 return model,dict(kind=kind,seed=seed,parameters=parameters(model),steps=steps,lr=lr,training_s=tsec,best_val_MSE=best,best_step=bstep),log

def stress_points(p):
 cx,cy,r,contrast,lam,qsc,shape=p
 angles=np.linspace(0,2*np.pi,60,endpoint=False)
 def ring(center,rx,ry,shape,rr):
  ct=np.cos(angles);st=np.sin(angles)
  if shape==1:
   a=(abs(ct/rx)**4+abs(st/ry)**4)**(-.25)
  else:a=1/np.sqrt((ct/rx)**2+(st/ry)**2)
  z=np.column_stack([center[0]+a*ct,center[1]+a*st]);return z
 if int(shape)==2:
  lines=[ring((cx-.67*r,cy+.055),.63*r,.72*.63*r,0,r),ring((cx+.67*r,cy-.055),.63*r,.72*.63*r,0,r)]
 else:lines=[ring((cx,cy),r,.72*r,int(shape),r)]
 out=[]
 for line in lines:
  normals=[]
  for x,y in line:
   f1=level_np(x+1e-5,y,p);f2=level_np(x-1e-5,y,p);f3=level_np(x,y+1e-5,p);f4=level_np(x,y-1e-5,p)
   n=np.array([f1-f2,f3-f4]);n=n/max(np.linalg.norm(n),1e-12)
   normals.append(n)
  normals=np.array(normals)
  for dd in (-.08,-.04,.04,.08):out.extend(line+dd*normals)
 Z=np.asarray(out);return Z[np.all(np.abs(Z)<.97,axis=1)]

def eval_pred(net,p,z,m):
 zt=torch.tensor(z,dtype=torch.float32,requires_grad=True)
 P=torch.tensor(np.repeat(p[None,:],len(z),axis=0),dtype=torch.float32)
 mm=torch.tensor(np.full(len(z),m),dtype=torch.float32)
 u=net(zt,P,mm);g=torch.autograd.grad(u.sum(),zt)[0]
 return u.detach().numpy().astype(float),g.detach().numpy().astype(float)

def evaluate_all(M,ds,models,reference_ns=49):
 Mref=CutQ1(reference_ns,int(.75*(reference_ns-1))+1,nsub=3)
 xy=np.column_stack([Mref.X.ravel(),Mref.Y.ravel()])
 out=[];check=[]
 for group in ('iid','jointOOD'):
  for case,p in enumerate(ds[group][0]):
   t0=time.perf_counter();truth,s=Mref.solve(p,rtol=1e-8)
   mid=time.perf_counter()
   stress_z=stress_points(p)
   _,stress_truth=Mref.interp(truth,stress_z)
   # another reference mesh check, NOT certified limit
   if case<2:
    Mplus=CutQ1(65,49,nsub=3);tf,st=Mplus.solve(p);_,gs_plus=Mplus.interp(tf,stress_z)
    check.append({'group':group,'case':case,'shape':int(p[6]),'rel_stress_reference_gap_49_65':float(np.linalg.norm(stress_truth-gs_plus)/np.linalg.norm(gs_plus)),'newton_49':s['relative_residual'],'newton_65':st['relative_residual']})
   truth_flat=truth.ravel();mean_q=M.qfield(p).mean()
   for kind,seed,net in models:
    st=time.perf_counter()
    u,g=eval_pred(net,p,xy,mean_q);u=u.reshape(Mref.nx,Mref.ny)
    stress_zp=eval_pred(net,p,stress_z,mean_q)[1]
    # fit the same 16 auxiliary global-local directions for EVERY model
    zcoarse=np.column_stack([M.X.ravel(),M.Y.ravel()])
    ucoarse=eval_pred(net,p,zcoarse,mean_q)[0].reshape(M.nx,M.ny)
    coeff,ps=fit_reduced(M,p,ucoarse)
    corr_u=coeff[0]*u.ravel()+continuous_correction(xy,p,coeff)
    corr_stress=coeff[0]*stress_zp+gradient_correction(stress_z,p,coeff)
    for mode,pred,stp in [('raw',u.ravel(),stress_zp),('16D',corr_u,corr_stress)]:
     L2=np.linalg.norm(pred-truth.ravel())/np.linalg.norm(truth)
     et=abs(np.sum(pred)-np.sum(truth))/abs(np.sum(truth))
     ep=np.linalg.norm(stp-stress_truth)/np.linalg.norm(stress_truth)
     out.append({'group':group,'case':case,'shape':int(p[6]),'seed':seed,'kind':kind,'correction':mode,'L2':L2,'torque_nodal_proxy':et,'interface_stress':ep,'neural_pred_s':time.perf_counter()-st,'projection_s':ps['online_projection_s'] if mode=='16D' else 0.,'energy_drop':ps['energy_drop'] if mode=='16D' else 0.,'fem_ref_s':mid-t0,'qscale':p[5],'contrast':p[3],'lambda':p[4],'mesh_ref':reference_ns})
    print('GEO_EVAL',group,case,kind,seed,'16D_L2',round(L2,4),'16D_stress',round(ep,4),flush=True)
 pd.DataFrame(out).to_csv(ROOT/'geometry_holdout.csv',index=False)
 pd.DataFrame(check).to_csv(ROOT/'geometry_reference_gap.csv',index=False)
 return out,check

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=900);ap.add_argument('--ntrain',type=int,default=30);ap.add_argument('--nval',type=int,default=6);ap.add_argument('--seeds',type=int,nargs='+',default=[100,101]);ap.add_argument('--reference',type=int,default=49);ap.add_argument('--only-data',action='store_true');aa=ap.parse_args()
 M=CutQ1(17,13,nsub=2);ds,checks=dataset(M,aa.ntrain,aa.nval)
 pd.DataFrame(checks).to_csv(ROOT/'geometry_training_fem.csv',index=False)
 np.savez_compressed(ROOT/'geometry_dataset.npz',**{key+'_p':p for key,(p,u) in ds.items()},**{key+'_u':u for key,(p,u) in ds.items()})
 if aa.only_data:quit()
 models=[];trs=[];curves=[]
 for kind in ['KAN_supervised','KAN_DEM','KAN_weakPINN','MLP_supervised']:
  for seed in aa.seeds:
   mod,tr,cc=train(M,ds,kind,seed,aa.steps);models.append((kind,seed,mod));trs.append(tr);curves+=cc
 pd.DataFrame(trs).to_csv(ROOT/'geometry_training.csv',index=False)
 pd.DataFrame(curves).to_csv(ROOT/'geometry_learning_curves.csv',index=False)
 evaluate_all(M,ds,models,aa.reference)
 print('COUNTS',[(k,parameters(m)) for k,s,m in models if s==aa.seeds[0]],flush=True)
