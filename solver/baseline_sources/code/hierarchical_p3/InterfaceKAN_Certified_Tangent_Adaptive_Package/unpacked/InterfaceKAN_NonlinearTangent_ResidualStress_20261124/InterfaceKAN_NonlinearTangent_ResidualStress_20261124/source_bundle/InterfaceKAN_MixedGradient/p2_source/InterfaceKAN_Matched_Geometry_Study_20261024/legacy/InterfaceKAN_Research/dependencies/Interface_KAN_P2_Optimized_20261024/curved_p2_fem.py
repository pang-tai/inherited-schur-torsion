"""Quadratic isoparametric P2 FEM with quadratic arcs fitted to an elliptic interface.
The interface P2 midside nodes lie on the exact ellipse. This approximates the
smooth curve quadratically; it is not an exact conic mapping or proof of
continuum-reference certification. Quadrature is Dunavant degree 5.
"""
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from fitted_fem import FittedP1

# barycentric reference points with triangle weights summing to 1
_a=.470142064105115; _b=.101286507323456
QP=np.array([[1/3,1/3,1/3],[_a,_a,1-2*_a],[_a,1-2*_a,_a],[1-2*_a,_a,_a],[_b,_b,1-2*_b],[_b,1-2*_b,_b],[1-2*_b,_b,_b]])
QW=np.array([.225,*([.132394152788506]*3),*([.125939180544827]*3)])
def reference_basis():
 l=QP;dl=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
 n=np.empty((len(l),6));g=np.empty((len(l),6,2))
 for j in range(3):
  n[:,j]=l[:,j]*(2*l[:,j]-1)
  g[:,j]=(4*l[:,j]-1)[:,None]*dl[j]
 for j,(i,k) in enumerate(((0,1),(1,2),(2,0)),3):
  n[:,j]=4*l[:,i]*l[:,k]
  g[:,j]=4*(l[:,i,None]*dl[k]+l[:,k,None]*dl[i])
 return n,g
NREF,GREF=reference_basis()

class CurvedP2:
 def __init__(self,p,ntheta=48,ninside=4,noutside=7,kappa=.30,aspect=.72,outer_boundary='square'):
  self.p=np.asarray(p,float);self.kappa=kappa;self.aspect=aspect
  self.p1=FittedP1(p,ntheta,ninside,noutside,kappa=kappa,aspect=aspect,outer_boundary=outer_boundary)
  base=self.p1;nv=len(base.xy);tri=base.tri
  all_edges=np.stack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]],axis=1)
  flat=np.sort(all_edges.reshape(-1,2),axis=1)
  edges,back=np.unique(flat,axis=0,return_inverse=True)
  self.edge_ids=back.reshape(-1,3)
  self.tri=np.column_stack([tri, nv+self.edge_ids]);self.n=len(base.xy)+len(edges)
  cx,cy,r=self.p[:3]
  xy=np.vstack([base.xy,(base.xy[edges[:,0]]+base.xy[edges[:,1]])/2])
  def ellipse_radius(x):return np.sqrt(((x[:,0]-cx)/r)**2+((x[:,1]-cy)/(aspect*r))**2)
  radii=ellipse_radius(base.xy);em=(abs(radii[edges]-1)<2e-9).all(axis=1)
  if np.any(em):
   z=xy[nv:][em];f=ellipse_radius(z)
   xy[nv:][em]=np.array([cx,cy])+(z-np.array([cx,cy]))/f[:,None]
  self.curved_edges=int(em.sum())
  bdv=np.arange(nv-base.ntheta,nv)
  onbd=np.isin(edges,bdv).all(axis=1)
  if outer_boundary=='disk' and np.any(onbd):
   mid=xy[nv:][onbd];rr=np.linalg.norm(mid-np.array([cx,cy]),axis=1)
   xy[nv:][onbd]=np.array([cx,cy])+(mid-np.array([cx,cy]))/rr[:,None]
  self.xy=xy
  self.boundary=np.r_[bdv,nv+np.where(onbd)[0]]
  keep=np.ones(self.n,dtype=bool);keep[self.boundary]=False
  self.free=np.where(keep)[0];self.numfree=len(self.free)
  self.free_map=np.full(self.n,-1,dtype=int);self.free_map[self.free]=np.arange(self.numfree)
  self.index=self.free_map[self.tri]
  self.rows=np.broadcast_to(self.index[:,:,None],(len(self.tri),6,6))
  self.cols=np.broadcast_to(self.index[:,None,:],(len(self.tri),6,6))
  self.allowed=(self.rows>=0)&(self.cols>=0)
  self.elements=len(self.tri)
  q=np.asarray(base.q);self.q=q
  pts=xy[self.tri]
  J=np.einsum('eic,kir->ekcr',pts,GREF)
  det=np.linalg.det(J)
  if det.min()<=0:raise ValueError(f'Curved element inverted, min det={det.min()}')
  self.min_det=float(det.min())
  inv=np.linalg.inv(J)
  grad=np.einsum('kir,ekrc->ekic',GREF,inv)
  self.grad=grad
  D=grad.copy();D[:,:,:,0]*=kappa;self.D=D
  self.points=np.einsum('ki,eic->ekc',NREF,pts)
  self.weights=det*QW[None,:]/2
  self.f=self._assemble_load()
  self._finder=None
 def _assemble_load(self):
  vals=2*np.einsum('ek,ki->ei',self.weights,NREF)
  return np.bincount(self.tri.ravel(),weights=vals.ravel(),minlength=self.n)[self.free]
 def values(self,u):
  a=np.zeros(self.n);a[self.free]=u;return a
 def _sparse(self,local):
  return coo_matrix((local[self.allowed],(self.rows[self.allowed],self.cols[self.allowed])),shape=(self.numfree,self.numfree)).tocsr()
 def energy_grad_hessian(self,u,need_hess=False):
  nodal=self.values(u);uel=nodal[self.tri]
  disp=np.einsum('ei,ki->ek',uel,NREF)
  Dfield=np.einsum('ei,ekic->ekc',uel,self.D)
  rho=np.linalg.norm(Dfield,axis=2)
  q=self.q[:,None];lam=self.p[4]
  energy=float(np.sum(self.weights*(.5*q*rho**2+lam/3*q*q*rho**3-2*disp)))
  Jfield=(q+lam*q*q*rho)[:,:,None]*Dfield
  loc=np.einsum('ek,ekc,ekic->ei',self.weights,Jfield,self.D)-np.einsum('ek,ki->ei',2*self.weights,NREF)
  g=np.bincount(self.index[self.index>=0],weights=loc[self.index>=0],minlength=self.numfree)
  if not need_hess:return energy,g
  coef=q+lam*q*q*rho
  hmat=coef[:,:,None,None]*np.eye(2)[None,None,:,:]
  hmat+=(lam*q*q/np.maximum(rho,1e-13))[:,:,None,None]*Dfield[:,:,:,None]*Dfield[:,:,None,:]
  local=np.einsum('ek,ekia,ekab,ekjb->eij',self.weights,self.D,hmat,self.D)
  return energy,g,self._sparse(local)
 def solve(self,rtol=2e-8,maxiter=25):
  start=time.perf_counter();u=np.zeros(self.numfree);ref=max(np.linalg.norm(self.f),1e-15);hist=[]
  for it in range(maxiter):
   e,g,H=self.energy_grad_hessian(u,True);ratio=np.linalg.norm(g)/ref;hist.append(ratio)
   if ratio<rtol:break
   step=spsolve(H,-g);a=1.;dot=g@step
   for _ in range(22):
    trial=u+a*step;en,_=self.energy_grad_hessian(trial)
    if en<=e+1e-4*a*dot:break
    a*=.5
   else:
    if ratio<2e-7:break
    raise RuntimeError(f'line search failed at residual={ratio}')
   u=trial
  e,g=self.energy_grad_hessian(u)
  return u,dict(converged=np.linalg.norm(g)/ref<rtol,relres=float(np.linalg.norm(g)/ref),iters=len(hist)-1,seconds=time.perf_counter()-start,energy=e)
 def value_gradient(self,u,points):
  import matplotlib.tri as mtri
  if self._finder is None:
   p1=self.p1
   self._finder=mtri.Triangulation(p1.xy[:,0],p1.xy[:,1],p1.tri).get_trifinder()
  z=np.asarray(points,float);ids=np.asarray(self._finder(z[:,0],z[:,1]));
  if (ids<0).any():raise ValueError(f'Point outside linear search triangles: {(ids<0).sum()}')
  out=np.empty(len(z));g=np.empty((len(z),2));vn=self.values(u)
  # compute Newton inverse curved map in batches for each requested point
  xyz=self.xy[self.tri[ids]]
  a=xyz[:,1]-xyz[:,0];b=xyz[:,2]-xyz[:,0];v=z-xyz[:,0]
  det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
  r=(v[:,0]*b[:,1]-v[:,1]*b[:,0])/det
  s=(a[:,0]*v[:,1]-a[:,1]*v[:,0])/det
  dl=np.array([[-1,-1],[1,0],[0,1.]])
  for _ in range(9):
   l=np.stack([1-r-s,r,s],axis=1)
   NN=np.column_stack([l[:,k]*(2*l[:,k]-1) for k in range(3)]+[4*l[:,i]*l[:,j] for i,j in ((0,1),(1,2),(2,0))])
   dNN=np.stack([(4*l[:,k]-1)[:,None]*dl[k] for k in range(3)]+[4*(l[:,i,None]*dl[j]+l[:,j,None]*dl[i]) for i,j in ((0,1),(1,2),(2,0))],axis=1)
   cur=np.einsum('ni,nic->nc',NN,xyz);jac=np.einsum('nic,nir->ncr',xyz,dNN)
   delta=np.linalg.solve(jac,(z-cur)[...,None])[...,0]
   r+=delta[:,0];s+=delta[:,1]
   if np.max(abs(delta))<1e-12:break
  inv=np.linalg.inv(jac)
  grads=np.einsum('nir,nrc->nic',dNN,inv)
  vals=vn[self.tri[ids]]
  out=np.sum(NN*vals,axis=1);g=np.einsum('ni,nic->nc',vals,grads)
  return out,g
 def integrated_torque(self,u):
  nodal=self.values(u)
  return float(np.sum(2*self.weights*np.einsum('ei,ki->ek',nodal[self.tri],NREF)))
