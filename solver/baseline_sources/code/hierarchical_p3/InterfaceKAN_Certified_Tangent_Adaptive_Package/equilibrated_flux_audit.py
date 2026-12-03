"""Continuum functional majorant with exactly divergence-equilibrated flux.
Numerical integrals are quadrature estimates, not interval-certified integrals.
"""
import os,time
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import numpy as np,pandas as pd,torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from numpy.polynomial.legendre import leggauss
from threadpoolctl import threadpool_limits
from certified_adaptive import ROOT,gs,tg,ad,am,base_valid,uniform_valid,init,field,mask,norm,err,solve_cert,stress_at
from curved_quality import shape
OUT=ROOT/'flux_audit';OUT.mkdir(exist_ok=True)

def exact_q(p,points):return p[5]*np.where(gs.level_np(points[...,0],points[...,1],p)<0,1/p[3],1.)
def quantities(M,u,psi=None,rule=0):
 if not rule:
  W=M.weights;G=M.grad;X=M.points
 else:
  a,w=leggauss(rule);a=(a+1)/2;w=w/2;r,s=np.meshgrid(a,a,indexing='ij');rs=np.column_stack([r.ravel(),((1-r)*s).ravel()]);ww=(w[:,None]*w[None,:]*(1-r)).ravel()
  N,D=shape(rs);XYZ=M.xy[M.tri];J=np.einsum('eic,kir->ekcr',XYZ,D);det=np.linalg.det(J);G=np.einsum('kir,ekrc->ekic',D,np.linalg.inv(J));W=det*ww;X=np.einsum('ki,eic->ekc',N,XYZ)
 q=exact_q(M.p,X);G2=G.copy();G2[...,0]*=M.kappa;Du=np.einsum('ei,ekic->ekc',M.values(u)[M.tri],G2);rho=np.linalg.norm(Du,axis=2);F=(q+M.p[4]*q*q*rho)[...,None]*Du;F[...,1]+=2*X[...,1]
 # Q^-1 curl psi = (psi_eta/kappa,-psi_xi)
 C=np.stack([G[...,1]/M.kappa,-G[...,0]],axis=-1)
 if psi is not None:
  defect=F-np.einsum('ei,ekic->ekc',psi[M.tri],C);return float(np.sqrt(np.sum((W/q)*np.sum(defect**2,axis=2))/(M.p[5]/M.p[3])))
 return W/q,F,C

def recover(M,u,rule=8):
 W,F,C=quantities(M,u,rule=rule);K=np.einsum('ek,ekic,ekjc->eij',W,C,C);b=np.einsum('ek,ekic,ekc->ei',W,C,F);n=M.n;I=np.broadcast_to(M.tri[:,:,None],K.shape);J=np.broadcast_to(M.tri[:,None,:],K.shape)
 A=coo_matrix((K.ravel(),(I.ravel(),J.ravel())),shape=(n,n)).tocsc();rhs=np.bincount(M.tri.ravel(),weights=b.ravel(),minlength=n);psi=np.zeros(n);psi[1:]=splu(A[1:,1:]).solve(rhs[1:]);return psi

def main():
 model=gs.DualKAN().double();model.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/'KAN_weakPINN_115.pt',map_location='cpu',weights_only=True));model.eval();torch.set_num_threads(1);rows=[]
 for sh in range(3):
  for j,p in enumerate(gs.generate(6,sh,907241+1009*sh,OOD=True)):
   case=f'new_g{sh}_{j}';md,M,nt=base_valid(p);F,ntf=uniform_valid(p,32,2);uf,st=F.solve(rtol=2e-9);bf=mask(F,p);Z=F.points[bf];w=F.weights[bf];ref=field(F,uf)[bf];scale=norm(ref,w)
   beta,sc,_=ad.get_alpha(model,p);v=init(model,p,M,beta,sc,float(tg.C.qfield(p).mean()));_,r,K=M.energy_grad_hessian(v,True);v1=v-splu(K.tocsc()).solve(r);us,_=M.solve(rtol=2e-9)
   for name,u in [('KAN16_P2',v),('OneNewton',v1),('DirectLow',us)]:
    t=time.process_time();psi=recover(M,u);rec=time.process_time()-t
    b7=quantities(M,u,psi,0);b12=quantities(M,u,psi,12);b24=quantities(M,u,psi,24);observed=err(M,u,Z,w,ref)
    rows.append(dict(case=case,shape=sh,method=name,ntheta=nt,observed_band_rel=observed,majorant7_rel=b7/scale,majorant12_rel=b12/scale,majorant24_rel=b24/scale,effectivity24=b24/max(observed*scale,1e-30),quad_rel_change=abs(b24-b12)/max(b24,1e-30),recovery_cpu=rec))
   pd.DataFrame(rows).to_csv(OUT/'flux_results.csv',index=False);print(case,flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
