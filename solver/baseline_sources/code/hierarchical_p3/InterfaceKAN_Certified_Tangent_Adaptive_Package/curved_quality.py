"""Positive Jacobian test for quadratic triangles and verified inverse-map point location."""
import numpy as np
from scipy.sparse import coo_matrix
from numpy.linalg import det
DL=np.array([[-1.,-1.],[1.,0.],[0.,1.]])

def shape(rs):
 r,s=np.asarray(rs).T;l=np.column_stack([1-r-s,r,s]);N=np.column_stack([l[:,k]*(2*l[:,k]-1) for k in range(3)]+[4*l[:,i]*l[:,j] for i,j in ((0,1),(1,2),(2,0))]);D=np.stack([(4*l[:,k]-1)[:,None]*DL[k] for k in range(3)]+[4*(l[:,i,None]*DL[j]+l[:,j,None]*DL[i]) for i,j in ((0,1),(1,2),(2,0))],axis=1);return N,D

# det of affine Jacobian is a polynomial a+b*r+c*s+d*r*r+e*r*s+f*s*s
Q=np.array([[0.,0.],[1.,0.],[0.,1.],[.5,0.],[.5,.5],[0.,.5]])
_,DQ=shape(Q);r,s=Q.T;V=np.column_stack([np.ones(6),r,s,r*r,r*s,s*s]);VI=np.linalg.inv(V)
def min_jacobian(M):
 xyz=M.xy[M.tri];J=np.einsum('eic,kir->ekcr',xyz,DQ);coef=det(J)@VI.T
 out=[]
 for a,b,c,d,e,f in coef:
  vals=[a,a+b+d,a+c+f]
  for B,C,A in [(b,d,a),(c,f,a),(b-c+e-2*f,d-e+f,a+c+f)]:
   if C>0:
    t=-B/(2*C)
    if 0<t<1:vals.append(A+B*t+C*t*t)
  h=4*d*f-e*e
  if d>0 and h>0:
   r=(-2*f*b+e*c)/h;s=(e*b-2*d*c)/h
   if r>0 and s>0 and r+s<1:vals.append(a+b*r+c*s+d*r*r+e*r*s+f*s*s)
  out.append(min(vals))
 return float(np.min(out))
def validate(M):
 m=min_jacobian(M)
 if m<=0:raise ValueError('inverted adaptive curved P2 element (whole triangle) '+str(m))
 M.whole_min_det=m;return M

def inverse(z,xyz):
 a=xyz[:,1]-xyz[:,0];b=xyz[:,2]-xyz[:,0];v=z-xyz[:,0];d=a[:,0]*b[:,1]-a[:,1]*b[:,0]
 rs=np.column_stack([(v[:,0]*b[:,1]-v[:,1]*b[:,0])/d,(a[:,0]*v[:,1]-a[:,1]*v[:,0])/d])
 for k in range(15):
  N,D=shape(rs);J=np.einsum('nic,nir->ncr',xyz,D);dif=z-np.einsum('ni,nic->nc',N,xyz)
  try:dr=np.linalg.solve(J,dif[...,None])[...,0]
  except np.linalg.LinAlgError:return rs,np.full(len(rs),np.inf),None,None
  rs+=dr
  if np.max(np.abs(dr))<1e-12:break
 N,D=shape(rs);res=np.linalg.norm(z-np.einsum('ni,nic->nc',N,xyz),axis=1);J=np.einsum('nic,nir->ncr',xyz,D)
 return rs,res,N,D

def locate(M,points):
 import matplotlib.tri as mtri
 z=np.asarray(points,float)
 if M._finder is None:M._finder=mtri.Triangulation(M.p1.xy[:,0],M.p1.xy[:,1],M.p1.tri).get_trifinder()
 ids=np.asarray(M._finder(z[:,0],z[:,1])).copy();xyz=M.xy[M.tri];safe=np.maximum(ids,0)
 rs,res,N,D=inverse(z,xyz[safe]);valid=(ids>=0)&(res<=1e-9)&(rs.min(axis=1)>=-1e-9)&(rs.sum(axis=1)<=1+1e-9)
 bad=np.flatnonzero(~valid);nrepaired=len(bad)
 if len(bad):
  # Quadratic Bezier control points bound the curved triangle, unlike Lagrange nodes alone.
  bez=xyz.copy();bez[:,3:]=2*xyz[:,3:]-.5*(xyz[:,[0,1,2]]+xyz[:,[1,2,0]]);lo=bez.min(axis=1)-1e-10;hi=bez.max(axis=1)+1e-10
  for i in bad:
   cand=np.flatnonzero(np.all((z[i]>=lo)&(z[i]<=hi),axis=1));found=False
   for k in cand:
    rr,ee,_,_=inverse(z[i:i+1],xyz[k:k+1]);
    if ee[0]<=1e-9 and rr[0].min()>=-1e-9 and rr[0].sum()<=1+1e-9:
     ids[i]=k;rs[i]=rr[0];found=True;break
   if not found:
    # Safeguarded nonlinear inverse from interior starts for highly anisotropic elements.
    from scipy.optimize import root
    for k in cand:
     def fj(x):
      N,D=shape(np.asarray(x)[None,:]);return (N@xyz[k]-z[i])[0],xyz[k].T@D[0]
     for x0 in ([1/3,1/3],[.05,.05],[.9,.05],[.05,.9],[.45,.45],[.05,.45],[.45,.05]):
      sol=root(fj,np.array(x0),jac=True,tol=1e-11);r0=sol.x
      if np.linalg.norm(fj(r0)[0])<=1e-9 and r0.min()>=-1e-9 and r0.sum()<=1+1e-9:
       ids[i]=k;rs[i]=r0;found=True;break
     if found:break
   if not found:raise ValueError('No curved element containing point '+str(z[i]))
 N,D=shape(rs);J=np.einsum('nic,nir->ncr',xyz[ids],D);G=np.einsum('nir,nrc->nic',D,np.linalg.inv(J))
 return ids,G,nrepaired

def stress_at(M,u,Z):
 # No extrapolation across a curved element.
 if not hasattr(M,'_stress_cache'):M._stress_cache={}
 key=(Z.shape,Z.tobytes())
 if key not in M._stress_cache:M._stress_cache[key]=locate(M,Z)
 ids,G,nrepaired=M._stress_cache[key];g=np.einsum('ni,nic->nc',M.values(u)[M.tri[ids]],G)
 return np.column_stack([g[:,1],-M.kappa*g[:,0]]),nrepaired

def native_stress_matrix(M,band):
 ix=np.repeat(M.index[:,None,:],M.weights.shape[1],axis=1)[band];D=M.D[band];n=len(ix);valid=ix>=0;rr=np.broadcast_to(np.arange(n)[:,None],ix.shape)[valid];cc=ix[valid]
 return coo_matrix((np.r_[D[:,:,1][valid],-D[:,:,0][valid]],(np.r_[2*rr,2*rr+1],np.r_[cc,cc])),shape=(2*n,M.numfree)).tocsr()
