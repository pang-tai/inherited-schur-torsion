"""Exactly 16 coefficients (one frozen neural prediction + seven global
and eight local functions); all analytic spatial gradients.
No FEM fallback, no model retraining. The reduced objective uses only
coarse CutQ1 quadrature, not the high-fidelity reference.
"""
import time,numpy as np
from scipy.optimize import minimize
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'InterfaceKAN_Matched_Geometry_Study_20261024'))
from geometry_fem import level_np

def level_grad(z,p):
 x,y=np.asarray(z,float).T;cx,cy,r,chi,lam,sc,shape=np.asarray(p,float)
 def el(ccx,ccy,rx,ry):
  dx=x-ccx;dy=y-ccy;R=np.sqrt((dx/rx)**2+(dy/ry)**2+1e-14)
  return R-1,np.stack([dx/(rx*rx*R),dy/(ry*ry*R)],axis=1)
 if int(round(shape))==0:return el(cx,cy,r,.72*r)
 if int(round(shape))==1:
  X=(x-cx)/r;Y=(y-cy)/(.72*r);S=X**4+Y**4+1e-14
  return S**.25-1,np.stack([X**3/r*S**(-.75),Y**3/(.72*r)*S**(-.75)],axis=1)
 a,da=el(cx-.67*r,cy+.055,.63*r,.72*.63*r)
 b,db=el(cx+.67*r,cy-.055,.63*r,.72*.63*r)
 h=.012;z0=np.maximum(-a/h,-b/h);Ea=np.exp(-a/h-z0);Eb=np.exp(-b/h-z0)
 wa=Ea/(Ea+Eb);F=-h*(z0+np.log(Ea+Eb))
 return F,wa[:,None]*da+(1-wa)[:,None]*db

def basis_grad(z,p,mode='signed',width=.75):
 x,y=np.asarray(z,float).T;F,df=level_grad(z,p)
 d=(1-x*x)*(1-y*y);gd=np.column_stack([-2*x*(1-y*y),-2*y*(1-x*x)])
 g=np.array([np.ones_like(x),x,y,x*y,x*x,y*y,x*x*y,x*y*y])
 gg=np.stack([np.column_stack([np.zeros_like(x),np.zeros_like(y)]),np.column_stack([np.ones_like(x),np.zeros_like(y)]),np.column_stack([np.zeros_like(x),np.ones_like(y)]),np.column_stack([y,x]),np.column_stack([2*x,np.zeros_like(y)]),np.column_stack([np.zeros_like(x),2*y]),np.column_stack([2*x*y,x*x]),np.column_stack([y*y,2*x*y])],axis=0)
 ab=np.abs(F);ex=np.exp(-ab/width);sg=np.sign(F)
 if mode=='signed':
  L=F/(1+ab)*ex;dl=ex*(1/(1+ab)**2 - F/(1+ab)*sg/width)
 elif mode=='abs':
  L=ab*ex;dl=sg*ex*(1-ab/width)
 elif mode=='smooth':
  L=F*ex;dl=ex*(1-ab/width)
 else:raise ValueError(mode)
 BG=d[None,:]*g[:7]
 dBG=gd[None,:,:]*g[:7,:,None]+d[None,:,None]*gg[:7]
 BL=d[None,:]*g*L
 dBL=(gd[None,:,:]*g[:,:,None]+d[None,:,None]*gg)*L[None,:,None]+(d[None,:,None]*g[:,:,None]*dl[None,:,None])*df[None,:,:]
 return np.vstack([BG,BL]),np.concatenate([dBG,dBL],axis=0)

def fit_reduced(M,p,pred,mode='signed',width=.75,maxiter=80):
 xy=np.column_stack([M.X.ravel(),M.Y.ravel()])
 B,_=basis_grad(xy,p,mode,width)
 U=np.vstack([np.asarray(pred).reshape(1,-1),B]);q=M.qfield(p)
 ns=[]
 for a in U:
  ue=a[M.elem]
  g=np.einsum('ei,qic->eqc',ue,M.D)
  ns.append(max(float(np.sqrt(np.sum(M.w[None,:]*q*(g*g).sum(axis=2)))),1e-6))
 ns=np.asarray(ns);ns[0]=1
 A=U[:,M.free]/ns[:,None]
 v0=np.zeros(len(A));v0[0]=1.
 def fun(x):
  val=x@A;e,r=M.residual(val,q,float(p[4]));return e,A@r
 e0=fun(v0)[0];start=time.perf_counter()
 sol=minimize(fun,v0,method='L-BFGS-B',jac=True,options={'maxiter':maxiter,'ftol':1e-12,'gtol':2e-9})
 elapsed=time.perf_counter()-start
 if sol.fun>e0+1e-8:raise AssertionError('reduced energy increased')
 return sol.x/ns,{'time_s':elapsed,'iterations':sol.nit,'energy_drop':e0-sol.fun,'success':sol.success,'normed_dim':len(A)}

def corrected(z,p,pred,gpred,coeff,mode='signed',width=.75):
 B,G=basis_grad(z,p,mode,width)
 u=coeff[0]*pred+coeff[1:]@B
 g=coeff[0]*gpred+np.einsum('k,knc->nc',coeff[1:],G)
 return u,g
