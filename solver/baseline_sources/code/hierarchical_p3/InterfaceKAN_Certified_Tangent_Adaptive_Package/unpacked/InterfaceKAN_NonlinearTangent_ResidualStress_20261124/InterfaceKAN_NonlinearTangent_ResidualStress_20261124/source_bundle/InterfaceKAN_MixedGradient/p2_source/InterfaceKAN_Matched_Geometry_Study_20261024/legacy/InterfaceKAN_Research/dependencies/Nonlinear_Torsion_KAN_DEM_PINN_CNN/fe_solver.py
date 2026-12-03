import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from torch import nn
import torch

class Q1:
    def __init__(self,nx=17,ny=13,kappa=0.30):
        self.nx,self.ny,self.kappa=nx,ny,kappa
        xs=np.linspace(-1,1,nx);ys=np.linspace(-1,1,ny)
        self.xs,self.ys=xs,ys
        self.X,self.Y=np.meshgrid(xs,ys,indexing='ij')
        dx,dy=xs[1]-xs[0],ys[1]-ys[0]
        self.area=dx*dy/4
        self.elem=[];xc=[];yc=[]
        for i in range(nx-1):
            for j in range(ny-1):
                self.elem.append([i*ny+j,(i+1)*ny+j,(i+1)*ny+j+1,i*ny+j+1])
                xc.append((xs[i]+xs[i+1])/2);yc.append((ys[j]+ys[j+1])/2)
        self.elem=np.array(self.elem,dtype=int);self.cx=np.array(xc);self.cy=np.array(yc)
        self.n=nx*ny;self.free=np.array([i*ny+j for i in range(1,nx-1) for j in range(1,ny-1)])
        self.ng=len(self.elem);self.nq=4
        B=[];N=[]
        for a in [-1/np.sqrt(3),1/np.sqrt(3)]:
            for b in [-1/np.sqrt(3),1/np.sqrt(3)]:
                n=np.array([(1-a)*(1-b),(1+a)*(1-b),(1+a)*(1+b),(1-a)*(1+b)])/4
                dds=np.array([-(1-b),(1-b),(1+b),-(1+b)])/4
                ddt=np.array([-(1-a),-(1+a),(1+a),(1-a)])/4
                B.append(np.stack([dds*2/dx,ddt*2/dy],axis=-1));N.append(n)
        self.B=np.array(B);self.N=np.array(N)
        self.idflat=self.elem.reshape(-1)
        self.free_idx=-np.ones(self.n,dtype=int);self.free_idx[self.free]=np.arange(len(self.free))
        self.mass_grad=-2*self.area*np.tile(self.N.sum(axis=0),self.ng)
        self.f_free=np.bincount(self.idflat,weights=self.mass_grad,minlength=self.n)[self.free]
        self.domain_weights=np.zeros(self.n)
        np.add.at(self.domain_weights,self.idflat,-self.mass_grad)

    def coeff(self,p):
        # independent new geometry: eccentric elliptical hardened inclusion
        cx,cy,rad,contrast,lam,scale=map(float,p)
        eccentric=((self.cx-cx)/rad)**2+((self.cy-cy)/(0.72*rad))**2
        q=scale*np.where(eccentric<=1,1/contrast,1.0)
        return q

    def evaluate(self,uf,q,lam,jac=True):
        u=np.zeros(self.n);u[self.free]=uf
        ue=u[self.elem]
        du=np.einsum('ec,qcd->eqd',ue,self.B)
        p=np.stack([self.kappa*du[:,:,0],du[:,:,1]],axis=-1)
        sq=np.sum(p**2,axis=-1);rho=np.sqrt(sq)
        qg=q[:,None]
        val=(0.5*qg*sq+lam*qg**2*rho**3/3)*self.area
        val=val.sum()-np.dot(self.domain_weights,u)
        if not jac:return val
        A=(qg+lam*qg**2*rho)[:,:,None]*p
        dd=np.stack([self.kappa*self.B[:,:,0],self.B[:,:,1]],axis=-1)
        g_el=np.einsum('eqd,qcd->ec',A,dd)*self.area
        g=np.bincount(self.idflat,weights=g_el.reshape(-1)+self.mass_grad,minlength=self.n)
        return val,g[self.free]

    def hessian(self,uf,q,lam):
        u=np.zeros(self.n);u[self.free]=uf
        du=np.einsum('ec,qcd->eqd',u[self.elem],self.B)
        p=np.stack([self.kappa*du[:,:,0],du[:,:,1]],axis=-1)
        rho=np.sqrt((p*p).sum(axis=-1)); qg=q[:,None]
        mat=np.einsum('eq,ij->eqij',qg+lam*qg**2*rho,np.eye(2))
        nz=rho>1e-12
        mat[nz]+=((lam*qg**2)[...,None,None] * np.divide(
            p[:,:,:,None]*p[:,:,None,:],rho[:,:,None,None],out=np.zeros_like(mat),where=rho[:,:,None,None]>1e-12))[nz]
        D=np.stack([self.kappa*self.B[:,:,0],self.B[:,:,1]],axis=-1)
        Hloc=self.area*np.einsum('qia,eqab,qjb->eij',D,mat,D)
        row=np.broadcast_to(self.elem[:,:,None],Hloc.shape).reshape(-1)
        col=np.broadcast_to(self.elem[:,None,:],Hloc.shape).reshape(-1)
        good=(self.free_idx[row]>=0)&(self.free_idx[col]>=0)
        return coo_matrix((Hloc.reshape(-1)[good],
                (self.free_idx[row[good]],self.free_idx[col[good]])),shape=(len(self.free),len(self.free))).tocsr()

    def solve(self,p,u0=None):
        q=self.coeff(p);lam=p[4]
        u=np.zeros(len(self.free)) if u0 is None else np.asarray(u0).ravel()[self.free].copy()
        it=0
        for it in range(30):
            val,g=self.evaluate(u,q,lam)
            rel=np.linalg.norm(g)/(np.linalg.norm(self.f_free)+1e-15)
            if rel<2e-10:break
            step=spsolve(self.hessian(u,q,lam),-g)
            alpha=1.
            while alpha>1e-8 and self.evaluate(u+alpha*step,q,lam,jac=False)>val+1e-4*alpha*np.dot(g,step):
                alpha*=.5
            u=u+alpha*step
        val,g=self.evaluate(u,q,lam)
        res=type('NewtonStats',(),dict(x=u,jac=g,nit=it+1,success=(np.linalg.norm(g)/(np.linalg.norm(self.f_free)+1e-15)<2e-8),message='Armijo-damped Newton'))()
        field=np.zeros(self.n);field[self.free]=u
        relative_grad=np.linalg.norm(g)/(np.linalg.norm(self.f_free)+1e-15)
        return field.reshape(self.nx,self.ny),res,relative_grad

class KANLayer(nn.Module):
    def __init__(self,ni,no,k=3):
        super().__init__();self.k=k;self.w=nn.Parameter(torch.randn(no,ni)*0.06)
        self.a=nn.Parameter(torch.randn(no,ni,k)*0.015)
        self.b=nn.Parameter(torch.randn(no,ni,k)*0.015)
        self.bias=nn.Parameter(torch.zeros(no))
    def forward(self,x):
        omega=torch.arange(1,self.k+1,device=x.device,dtype=x.dtype)
        phase=x[:,:,None]*omega
        z=torch.einsum('bi,oi->bo',x,self.w)
        z=z+torch.einsum('bik,oik->bo',torch.sin(phase),self.a)
        z=z+torch.einsum('bik,oik->bo',torch.cos(phase),self.b)
        return z/(x.shape[1]**0.5)+self.bias

