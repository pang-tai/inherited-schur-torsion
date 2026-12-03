"""Independent Q1 nonlinear torsion FEM with element-wise subcell Gaussian integration
for ellipse, superellipse and two-interface piecewise-constant materials. No neural solver.
Avoids the single-center material assignment of the original Q1 reference.
This remains Q1 + implicit interface quadrature, NOT a curved fitted P2 reference.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

def level_np(x,y,p):
 cx,cy,r,chi,lam,scale,shape=np.asarray(p,float)
 if int(round(shape))==0:
  return np.sqrt(((x-cx)/r)**2+((y-cy)/(.72*r))**2+1e-14)-1
 if int(round(shape))==1:
  return (((x-cx)/r)**4+((y-cy)/(.72*r))**4+1e-14)**.25-1
 a=np.sqrt(((x-(cx-.67*r))/(.63*r))**2+((y-(cy+.055))/(.72*.63*r))**2+1e-14)-1
 b=np.sqrt(((x-(cx+.67*r))/(.63*r))**2+((y-(cy-.055))/(.72*.63*r))**2+1e-14)-1
 h=.012
 return -h*np.logaddexp(-a/h,-b/h)

class CutQ1:
 def __init__(self,nx=17,ny=13,nsub=2,kappa=.3):
  self.nx,self.ny,self.nsub,self.kappa=nx,ny,nsub,kappa
  self.xs=np.linspace(-1,1,nx);self.ys=np.linspace(-1,1,ny); dx=self.xs[1]-self.xs[0];dy=self.ys[1]-self.ys[0]
  self.X,self.Y=np.meshgrid(self.xs,self.ys,indexing='ij');self.n=nx*ny
  self.elem=np.array([[i*ny+j,(i+1)*ny+j,(i+1)*ny+j+1,i*ny+j+1] for i in range(nx-1) for j in range(ny-1)])
  self.ex=np.array([(self.xs[i]+self.xs[i+1])*.5 for i in range(nx-1) for j in range(ny-1)])
  self.ey=np.array([(self.ys[j]+self.ys[j+1])*.5 for i in range(nx-1) for j in range(ny-1)])
  self.free=np.array([i*ny+j for i in range(1,nx-1) for j in range(1,ny-1)])
  self.map=-np.ones(self.n,dtype=int);self.map[self.free]=np.arange(len(self.free))
  self.index=self.map[self.elem];i=self.index
  self.rows=np.broadcast_to(i[:,:,None],(len(i),4,4));self.cols=np.broadcast_to(i[:,None,:],(len(i),4,4));self.allowed=(self.rows>=0)&(self.cols>=0)
  u=[];wg=[]
  for si in range(nsub):
   for sj in range(nsub):
    for a in [-1/np.sqrt(3),1/np.sqrt(3)]:
     for b in [-1/np.sqrt(3),1/np.sqrt(3)]:
      xi=-1+(2*si+1+a)/nsub;eta=-1+(2*sj+1+b)/nsub
      u.append((xi,eta));wg.append(dx*dy/(4*nsub*nsub))
  self.qp=np.array(u);self.w=np.array(wg);self.nq=len(u)
  xi,eta=self.qp.T
  n=np.stack([(1-xi)*(1-eta),(1+xi)*(1-eta),(1+xi)*(1+eta),(1-xi)*(1+eta)],axis=1)/4
  ddxi=np.stack([-(1-eta),(1-eta),(1+eta),-(1+eta)],axis=1)/4
  ddeta=np.stack([-(1-xi),-(1+xi),(1+xi),(1-xi)],axis=1)/4
  self.N=n;self.D=np.stack([kappa*ddxi*2/dx,ddeta*2/dy],axis=2)
  self.XQ=self.ex[:,None]+xi[None,:]*(dx/2);self.YQ=self.ey[:,None]+eta[None,:]*(dy/2)
  self.fel=2*np.einsum('q,qi->i',self.w,self.N)[None,:]*np.ones((len(i),1))
  self.f=np.bincount(self.index[self.index>=0],weights=self.fel[self.index>=0],minlength=len(self.free))
 def qfield(self,p):
  f=level_np(self.XQ,self.YQ,p)
  return float(p[5])*np.where(f<0,1/float(p[3]),1.0)
 def residual(self,u,q,lam,hessian=False):
  uall=np.zeros(self.n);uall[self.free]=u
  ue=uall[self.elem]
  vals=ue@self.N.T
  g=np.einsum('ei,qic->eqc',ue,self.D)
  r=np.linalg.norm(g,axis=2); s=q+lam*q*q*r
  energy=float(np.sum(self.w[None,:]*(.5*q*r*r+(lam/3)*q*q*r**3-2*vals)))
  gg=np.einsum('q,eqc,qic->ei',self.w,s[...,None]*g,self.D)-self.fel
  d=np.bincount(self.index[self.index>=0],weights=gg[self.index>=0],minlength=len(self.free))
  if not hessian:return energy,d
  I=np.eye(2)[None,None,:,:]
  H=s[:,:,None,None]*I+(lam*q*q/np.maximum(r,1e-14))[:,:,None,None]*g[:,:,:,None]*g[:,:,None,:]
  hloc=np.einsum('q,qia,eqab,qjb->eij',self.w,self.D,H,self.D)
  Hglob=coo_matrix((hloc[self.allowed],(self.rows[self.allowed],self.cols[self.allowed])),shape=(len(self.free),len(self.free))).tocsr()
  return energy,d,Hglob
 def solve(self,p,rtol=1e-8,maxit=25):
  q=self.qfield(p);u=np.zeros(len(self.free));f_norm=np.linalg.norm(self.f)
  for it in range(maxit):
   E,g,H=self.residual(u,q,float(p[4]),True);res=np.linalg.norm(g)/f_norm
   if res<rtol:break
   step=spsolve(H,-g);a=1.;dot=g@step
   while a>1.e-7:
    if self.residual(u+a*step,q,float(p[4]))[0]<=E+1.e-4*a*dot:break
    a/=2
   if a<=1e-7:raise RuntimeError('Newton backtrack failure')
   u+=a*step
  ef,g=self.residual(u,q,float(p[4]));res=np.linalg.norm(g)/f_norm
  field=np.zeros(self.n);field[self.free]=u
  return field.reshape(self.nx,self.ny),{'relative_residual':float(res),'iterations':it+1,'energy':ef,'converged':bool(res<rtol)}
 def interp(self,u,z):
  z=np.asarray(z);ix=np.clip(np.searchsorted(self.xs,z[:,0])-1,0,self.nx-2);iy=np.clip(np.searchsorted(self.ys,z[:,1])-1,0,self.ny-2)
  dx=self.xs[1]-self.xs[0];dy=self.ys[1]-self.ys[0]
  rx=(z[:,0]-self.xs[ix])/dx;ry=(z[:,1]-self.ys[iy])/dy
  e=np.stack([u[ix,iy],u[ix+1,iy],u[ix+1,iy+1],u[ix,iy+1]],axis=1)
  B=np.stack([(1-rx)*(1-ry),rx*(1-ry),rx*ry,(1-rx)*ry],axis=1)
  v=np.sum(e*B,axis=1)
  gx=((e[:,1]-e[:,0])*(1-ry)+(e[:,2]-e[:,3])*ry)/dx
  gy=((e[:,3]-e[:,0])*(1-rx)+(e[:,2]-e[:,1])*rx)/dy
  return v,np.column_stack([gx,gy])

if __name__=='__main__':
 p=np.array([.05,0,.36,2.1,1.8,1.,2]);import time
 for n in (17,33,49):
  M=CutQ1(n,int((n-1)*.75)+1,2);t=time.perf_counter();u,s=M.solve(p)
  print(n,int((n-1)*.75)+1,s,'duration',time.perf_counter()-t)
