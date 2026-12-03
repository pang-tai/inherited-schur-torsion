import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import time, numpy as np, torch, pandas as pd
from scipy.spatial import cKDTree
from pathlib import Path
import run_directional_residual_p2 as m
from variational_basis import basis_grad
from torch.nn.utils import parameters_to_vector, vector_to_parameters
O=Path(__file__).parent/'implicit_results';O.mkdir(exist_ok=True)
C=m.MCOARSE;F=m.CutQ1(49,37,2);torch.set_num_threads(1)
def xy(M):return np.column_stack([M.X.ravel(),M.Y.ravel()])
def tensor(x):return torch.as_tensor(x,dtype=torch.float64)
class Case:
 def __init__(self,p,ref=False):
  self.p=p;self.lam=float(p[4]);self.mean=float(C.qfield(p).mean());self.cq=C.qfield(p);self.fq=F.qfield(p)
  self.xc=xy(C);self.xf=xy(F);self.bc=basis_grad(self.xc,p)[0].T[C.free].copy();self.bf=basis_grad(self.xf,p)[0].T[F.free].copy()
  e=np.zeros((C.n,15));e[C.free]=self.bc;G=np.einsum('eik,qid->eqdk',e[C.elem],C.D); self.sc=np.sqrt(np.einsum('q,eq,eqdk,eqdk->k',C.w,self.cq,G,G));self.bc/=self.sc;self.bf/=self.sc
  pts,ids,ns,sectors,_=m.boundary_geometry(p,512);dist,ii=cKDTree(pts).query(self.xf[F.free]);band=dist<=1/6
  self.mask=band.copy();self.target='interface_band'
  if int(p[6])==2:
   self.mask=band&(m.level_np(*self.xf[F.free].T,p)>=0)&(sectors[ii]=='side_arc');self.target='matrix_side_arc'
  assert self.mask.sum()>3
  if ref:
   R=m.MultiCurvedP2(p,24,2);u,stat=R.solve(rtol=2e-9);self.refres=stat['relres'];self.z,side,iface,sec,d=m.make_probes(p,96,(.014,.028));_,gg=R.value_gradient(u,self.z);self.truth=m.stresses(gg);self.pm=np.isclose(d,.014)
   if int(p[6])==2:self.pm&=(side=='matrix')&(sec=='side_arc')
   self.bg=basis_grad(self.z,p)[1]/self.sc[:,None,None]
 def net(self,model,z,spatial=False):
  zz=tensor(z).requires_grad_(spatial);pp=tensor(np.broadcast_to(self.p,(len(z),7)).copy());mm=tensor(np.full(len(z),self.mean));v=model(zz,pp,mm)
  if spatial:return v,torch.autograd.grad(v.sum(),zz)[0].detach().numpy()
  return v
 def projection(self,uc):
  A=np.column_stack([uc,self.bc]);scale=np.linalg.norm(uc);A[:,0]/=scale; a=np.zeros(16);a[0]=scale
  for it in range(35):
   E,r,H=C.residual(A@a,self.cq,self.lam,True);g=A.T@r;K=A.T@(H@A)
   if np.linalg.norm(g)<1e-11:break
   s=np.linalg.solve(K,-g);t=1.
   while t>1e-8:
    if C.residual(A@(a+t*s),self.cq,self.lam)[0]<=E+1e-4*t*(g@s)+1e-14:break
    t*=.5
   a+=t*s
  E,r,H=C.residual(A@a,self.cq,self.lam,True);g=A.T@r;K=A.T@(H@A);cond=np.linalg.cond(K);a[0]/=scale;A[:,0]*=scale;K=A.T@(H@A)
  return A,a,r,H,K,np.linalg.norm(g),cond,it+1
 def values(self,model,stress=True):
  with torch.no_grad(): uc=self.net(model,self.xc).numpy()[C.free];uf=self.net(model,self.xf).numpy()[F.free]
  A,a,r,H,K,stat,cond,it=self.projection(uc);B=np.column_stack([uf,self.bf]);_,rf=F.residual(B@a,self.fq,self.lam);_,raw=C.residual(uc,self.cq,self.lam)
  w=self.mask.astype(float)*len(F.free)/self.mask.sum()/(F.f@F.f)
  out={'post':float(w@(rf**2)),'raw':float(raw@raw/(C.f@C.f)), 'post_global':float(rf@rf/(F.f@F.f)),'stat':stat,'cond':cond,'iters':it,'alpha0':a[0]}
  if stress:
   _,gp=self.net(model,self.z,True);gc=a[0]*gp+np.einsum('k,knc->nc',a[1:],self.bg);delta=m.stresses(gc)-self.truth
   out['stress']=np.linalg.norm(delta[self.pm])/np.linalg.norm(self.truth[self.pm]);out['stress_all']=np.linalg.norm(delta)/np.linalg.norm(self.truth)
  return out
 def gradients(self,model):
  params=list(model.parameters());t0=time.process_time();ucT=self.net(model,self.xc)[C.free];uc=ucT.detach().numpy();_,r,H=C.residual(uc,self.cq,self.lam,True);raw=torch.autograd.grad(ucT,params,grad_outputs=tensor(2*(H@r)/(C.f@C.f)));rawtime=time.process_time()-t0
  t0=time.process_time();ucT=self.net(model,self.xc)[C.free];ufT=self.net(model,self.xf)[F.free];uc=ucT.detach().numpy();uf=ufT.detach().numpy();t1=time.process_time();A,a,r,H,K,stat,cond,it=self.projection(uc);t2=time.process_time();B=np.column_stack([uf,self.bf]);_,rf,HF=F.residual(B@a,self.fq,self.lam,True);w=self.mask.astype(float)*len(F.free)/self.mask.sum()/(F.f@F.f);v=2*(HF@(w*rf));t3=time.process_time();rhs=B.T@v;z=np.linalg.solve(K,rhs);vc=-(z[0]*r+a[0]*(H@(A@z)));t4=time.process_time()
  full=torch.autograd.grad((ucT,ufT),params,grad_outputs=(tensor(vc),tensor(a[0]*v)),retain_graph=True);t5=time.process_time();frozen=torch.autograd.grad(ufT,params,grad_outputs=tensor(a[0]*v));t6=time.process_time()
  flat=lambda x:torch.cat([g.detach().reshape(-1) for g in x]);return dict(raw=flat(raw),implicit=flat(full),frozen=flat(frozen)),dict(raw_s=rawtime,forward_s=t1-t0,projection_s=t2-t1,fine_tangent_s=t3-t2,adjoint_s=t4-t3,backward_s=t5-t4,implicit_s=t5-t0,frozen_extra_s=t6-t5,stat=stat,cond=cond,alpha0=a[0],iters=it,adjoint_relres=np.linalg.norm(K@z-rhs)/max(np.linalg.norm(rhs),1e-30))
def setv(model,v):
 with torch.no_grad():vector_to_parameters(v.clone(),model.parameters())
def main():
 cases=[];times=[];rows=[];fd=[];transfer=[];meta=[]
 for shape in range(3):
  for i,p in enumerate(m.gs.generate(3,shape,seed=2026112409+shape*971,OOD=True)):
   c=Case(p,True);cases.append((shape,i,c));meta.append(dict(shape=shape,case=i,**{f'p{j}':v for j,v in enumerate(p)},p2_relres=c.refres,mask_count=int(c.mask.sum())))
   print('reference',shape,i,c.refres,flush=True)
 pd.DataFrame(meta).to_csv(O/'cases.csv',index=False)
 for seed in [100,101]:
  model=m.load_model('weakPINN_checkpoint',seed).double();base=parameters_to_vector(model.parameters()).detach().clone()
  # warm up AD and BLAS
  cases[0][2].gradients(model)
  for shape,i,c in cases:
   setv(model,base);start=c.values(model);gs,t=c.gradients(model);times.append(dict(seed=seed,shape=shape,case=i,**t,**{f'norm_{k}':float(v.norm()) for k,v in gs.items()},cos_frozen=float(torch.dot(gs['implicit'],gs['frozen'])/(gs['implicit'].norm()*gs['frozen'].norm()))))
   for name in ['implicit','frozen']:
    d=-gs[name]/gs[name].norm();pred=float(gs['implicit']@d)
    for h in [1e-4,1e-5]:
     setv(model,base+h*d);vp=c.values(model,False)['post'];setv(model,base-h*d);vm=c.values(model,False)['post'];f=(vp-vm)/(2*h);fd.append(dict(seed=seed,shape=shape,case=i,direction=name,h=h,fd=f,adjoint=pred,relative=abs(f-pred)/max(abs(pred),1e-20)))
   for name,g in gs.items():
    d=-g/g.norm()
    for h in [.001,.005]:
     setv(model,base+h*d);end=c.values(model);rows.append(dict(seed=seed,shape=shape,case=i,direction=name,h=h,target=c.target,**{f'{k}_before':start[k] for k in ['raw','post','post_global','stress','stress_all']},**{f'{k}_after':end[k] for k in ['raw','post','post_global','stress','stress_all']}))
   print('local',seed,shape,i,'time',round(t['implicit_s'],3),'cond',round(t['cond'],1),flush=True)
   for name,data in [('local',rows),('timing',times),('fd',fd)]:pd.DataFrame(data).to_csv(O/f'{name}.csv',index=False)
  setv(model,base);ds=np.load(m.SRC/'geometry_dataset.npz'); train=ds['train_p']; idx=np.concatenate([np.where(train[:,6]==s)[0][:2] for s in range(3)]);allg=[]
  for j in idx:
   c=Case(train[j]);g,t=c.gradients(model);allg.append(g)
  for name in ['raw','implicit','frozen']:
   g=torch.stack([a[name] for a in allg]).mean(0);d=-g/g.norm()
   for h in [.001,.005]:
    for shape,i,c in cases:
     setv(model,base);start=c.values(model);setv(model,base+h*d);end=c.values(model);transfer.append(dict(seed=seed,shape=shape,case=i,direction=name,h=h,**{f'{k}_before':start[k] for k in ['raw','post','post_global','stress','stress_all']},**{f'{k}_after':end[k] for k in ['raw','post','post_global','stress','stress_all']}))
   print('transfer',seed,name,flush=True)
  pd.DataFrame(transfer).to_csv(O/'transfer.csv',index=False)
 print('DONE',flush=True)
if __name__=='__main__':main()
