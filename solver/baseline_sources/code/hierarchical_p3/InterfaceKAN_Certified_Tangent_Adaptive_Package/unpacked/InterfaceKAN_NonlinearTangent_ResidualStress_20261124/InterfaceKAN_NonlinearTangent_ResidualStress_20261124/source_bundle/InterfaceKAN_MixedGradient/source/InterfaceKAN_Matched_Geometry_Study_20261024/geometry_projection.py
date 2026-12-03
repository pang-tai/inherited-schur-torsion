"""Reusable global-local nonlinear variational correction, 8+8 trial directions.
Does not solve nonlinear FEM. Uses coarse Q1 quadrature solely to integrate the reduced nonlinear energy.
"""
import numpy as np
from scipy.optimize import minimize
from geometry_fem import level_np

def polys(x,y):
 return np.stack([np.ones_like(x),x,y,x*y,x*x,y*y,x*x*y,x*y*y],axis=0)
def basis(z,p,width=.75):
 x,y=z[:,0],z[:,1];d=(1-x*x)*(1-y*y);F=level_np(x,y,p);g=polys(x,y)
 loc=d*(F/(1+abs(F)))*np.exp(-abs(F)/width)
 return np.concatenate([d*g[:7],loc*g],axis=0)
def fit_reduced(mesh,p,u_nodes,width=.75):
 z=np.column_stack([mesh.X.ravel(),mesh.Y.ravel()]);bb=basis(z,p,width)
 U=np.vstack([u_nodes.ravel()[None,:],bb])
 # normalize by an inexpensive discrete energy-induced seminorm, no FEM solve
 q=mesh.qfield(p);Ufree=U[:,mesh.free]
 norm=[]
 for row in Ufree:
  uu=np.zeros(mesh.n);uu[mesh.free]=row
  ge=np.einsum('ei,qic->eqc',uu[mesh.elem],mesh.D)
  nn=float(np.sqrt(np.sum(mesh.w[None,:]*q*np.sum(ge*ge,axis=2))))
  norm.append(max(nn,1e-6))
 norms=np.array(norm);norms[0]=1.
 A=Ufree/norms[:,None];v0=np.zeros(len(A));v0[0]=1.
 def obj(v):
  uu=v@A; e,g=mesh.residual(uu,q,float(p[4]));return e,A@g
 starting=obj(v0)[0]
 t=__import__('time').perf_counter()
 sol=minimize(obj,v0,method='L-BFGS-B',jac=True,options={'maxiter':95,'gtol':2e-9,'ftol':1e-12})
 elapsed=__import__('time').perf_counter()-t
 assert sol.fun<=starting+1e-8,(starting,sol.fun)
 return sol.x/norms,dict(energy_before=starting,energy_after=float(sol.fun),energy_drop=starting-float(sol.fun),online_projection_s=elapsed,nfev=sol.nfev,optimization_success=sol.success)
def continuous_correction(z,p,coeff):
 return coeff[1:]@basis(z,p)
def gradient_correction(z,p,coeff,eps=1e-5):
 shiftx=np.array([eps,0.]);shifty=np.array([0.,eps]);return np.stack([(continuous_correction(z+shiftx,p,coeff)-continuous_correction(z-shiftx,p,coeff))/(2*eps),(continuous_correction(z+shifty,p,coeff)-continuous_correction(z-shifty,p,coeff))/(2*eps)],axis=1)
