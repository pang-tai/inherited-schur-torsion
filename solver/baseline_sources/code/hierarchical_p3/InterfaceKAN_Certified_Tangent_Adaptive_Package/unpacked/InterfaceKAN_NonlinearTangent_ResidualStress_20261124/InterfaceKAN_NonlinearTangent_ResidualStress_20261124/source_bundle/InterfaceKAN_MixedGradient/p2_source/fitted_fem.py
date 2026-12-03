"""Interface-CONFORMING piecewise affine FEM on a polygonal ellipse interface.

The interface polygon consists of ntheta vertices on the exact ellipse; elements do
not cross the material boundary in the polygonal model. Piecewise-constant phase
coefficients and exact P1-element integrals are used. This is NOT an exact curved-
interface discretization and continuum error certification is NOT claimed.
"""
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve, factorized
from scipy.optimize import OptimizeResult

class FittedP1:
    def __init__(self,p,ntheta=64,ninside=5,noutside=9,kappa=.30,aspect=.72,outer_boundary="square"):
        self.p=np.asarray(p,dtype=float); self.ntheta=ntheta;self.kappa=kappa;self.aspect=aspect;self.outer_boundary=outer_boundary
        cx,cy,rad,contrast,lam,scale=self.p
        theta=np.sort(np.unique(np.r_[np.arange(ntheta)*2*np.pi/ntheta, np.mod(np.arctan2(np.array([-1,-1,1,1])-cy,np.array([-1,1,-1,1])-cx),2*np.pi)])) if outer_boundary=="square" else np.arange(ntheta)*2*np.pi/ntheta
        ntheta=len(theta); self.ntheta=ntheta
        c,s=np.cos(theta),np.sin(theta)
        re=1/np.sqrt((c/rad)**2+(s/(aspect*rad))**2)
        with np.errstate(divide='ignore',invalid='ignore'):
            dx=np.where(c>1e-12,(1-cx)/c,np.where(c< -1e-12,(-1-cx)/c,np.inf))
            dy=np.where(s>1e-12,(1-cy)/s,np.where(s< -1e-12,(-1-cy)/s,np.inf))
        rb=np.minimum(dx,dy) if outer_boundary=="square" else np.ones(ntheta)
        if np.any(rb <= re):raise ValueError('Ellipse crosses domain boundary')
        xy=[[cx,cy]];rings=[];tri=[];phase=[]
        for k in range(1,ninside+noutside+1):
            if k<=ninside:r=(k/ninside)*re
            else:r=re+((k-ninside)/noutside)*(rb-re)
            rings.append(np.arange(len(xy),len(xy)+ntheta,dtype=int))
            xy.extend(np.column_stack([cx+r*c,cy+r*s]).tolist())
        for j in range(ntheta):tri.append([0,int(rings[0][j]),int(rings[0][(j+1)%ntheta])]);phase.append(True)
        for k in range(len(rings)-1):
            a,b=rings[k],rings[k+1]
            for j in range(ntheta):
                jp=(j+1)%ntheta
                tri.extend([[int(a[j]),int(b[j]),int(b[jp])],[int(a[j]),int(b[jp]),int(a[jp])]])
                phase.extend([k<ninside-1]*2)
        self.xy=np.asarray(xy,dtype=float);self.tri=np.asarray(tri,dtype=int)
        self.phase=np.asarray(phase,dtype=bool)
        x=self.xy[self.tri]
        v1=x[:,1]-x[:,0];v2=x[:,2]-x[:,0]
        det=v1[:,0]*v2[:,1]-v1[:,1]*v2[:,0]
        if np.min(det)<=0:raise AssertionError(('inverted triangle',np.min(det)))
        self.area=det/2
        # grad barycentric basis functions
        self.grad=np.stack([np.column_stack([(x[:,1,1]-x[:,2,1])/det,(x[:,2,0]-x[:,1,0])/det]),
                            np.column_stack([(x[:,2,1]-x[:,0,1])/det,(x[:,0,0]-x[:,2,0])/det]),
                            np.column_stack([(x[:,0,1]-x[:,1,1])/det,(x[:,1,0]-x[:,0,0])/det])],axis=1)
        self.D=self.grad.copy();self.D[:,:,0]*=kappa
        self.q=scale*np.where(self.phase,1/contrast,1.)
        self.f=np.bincount(self.tri.ravel(),weights=np.repeat(self.area*2/3,3),minlength=len(self.xy))
        self.n=len(self.xy)
        self.free=np.arange(self.n-ntheta)
        self.elemfree=self.tri.copy();self.elemfree[self.elemfree>=self.n-ntheta]=-1
        self.rows=self.elemfree[:,:,None].repeat(3,axis=2)
        self.cols=self.elemfree[:,None,:].repeat(3,axis=1)
        self.allowed=(self.rows>=0)&(self.cols>=0)
        self.numfree=len(self.free)
        self.K0=self._assemble_const()
        self.M=self._assemble_mass()
        self._trifinder=None

    def _make_sparse(self,local):
        return coo_matrix((local[self.allowed],(self.rows[self.allowed],self.cols[self.allowed])),shape=(self.numfree,self.numfree)).tocsr()

    def _assemble_const(self):
        h=self.area[:,None,None]*np.einsum('eia,eja->eij',self.D,self.D)
        return self._make_sparse(h)

    def _assemble_mass(self):
        base=np.ones((3,3))+np.eye(3)
        return self._make_sparse(self.area[:,None,None]/12*base[None,:,:])

    def values(self,u):
        a=np.zeros(self.n);a[:self.numfree]=u
        return a

    def energy_grad_hessian(self,u,need_hess=False):
        nodal=self.values(u)
        Dfield=np.einsum('ei,eia->ea',nodal[self.tri],self.D)
        rho=np.linalg.norm(Dfield,axis=1)
        q=self.q;lam=self.p[4]
        energy=np.sum(self.area*(.5*q*rho*rho+lam*q*q*rho**3/3))-np.dot(self.f,nodal)
        flux=(q+lam*q*q*rho)[:,None]*Dfield
        lg=self.area[:,None]*np.einsum('ea,eia->ei',flux,self.D)
        g=np.bincount(self.tri.ravel(),weights=lg.ravel(),minlength=self.n)[:self.numfree]-self.f[:self.numfree]
        if not need_hess:return energy,g
        H=(q+lam*q*q*rho)[:,None,None]*np.eye(2)
        H+=(lam*q*q/np.maximum(rho,1e-14))[:,None,None]*Dfield[:,:,None]*Dfield[:,None,:]
        local=self.area[:,None,None]*np.einsum('eia,eab,ejb->eij',self.D,H,self.D)
        return energy,g,self._make_sparse(local)

    def solve(self,u0=None,rtol=1e-9,maxiter=22):
        start=time.perf_counter()
        if u0 is None:u=np.zeros(self.numfree)
        else:u=np.asarray(u0).ravel()[:self.numfree].copy()
        history=[];ref=max(np.linalg.norm(self.f[:self.numfree]),1e-12)
        for it in range(maxiter):
            energy,g,h=self.energy_grad_hessian(u,True)
            rel=np.linalg.norm(g)/ref
            history.append(rel)
            if rel<=rtol:break
            delta=spsolve(h,-g)
            if not np.isfinite(delta).all(): raise RuntimeError('Invalid Newton direction')
            gd=np.dot(g,delta);alpha=1.
            for ls in range(25):
                trial=u+alpha*delta
                v,_=self.energy_grad_hessian(trial)
                if v<=energy+1e-4*alpha*gd:break
                alpha*=.5
            if ls==24:raise RuntimeError('Newton line search unsuccessful')
            u=trial
        _,g=self.energy_grad_hessian(u)
        rel=np.linalg.norm(g)/ref
        return u,{'seconds':time.perf_counter()-start,'iterations':len(history)-1,'residual':rel,'converged':rel<=rtol,'history':history}

    def value_gradient(self,u,points):
        """Triangle barycentric interpolation and per-element gradients for data points."""
        import matplotlib.tri as mtri
        if self._trifinder is None:
            tri=mtri.Triangulation(self.xy[:,0],self.xy[:,1],self.tri)
            self._trifinder=tri.get_trifinder()
        pts=np.asarray(points)
        idx=np.asarray(self._trifinder(pts[:,0],pts[:,1]))
        if (idx<0).any():
            raise ValueError(f'{(idx<0).sum()} points outside fitted domain')
        elements=self.tri[idx]
        tri_xy=self.xy[elements]
        basis_1=tri_xy[:,1]-tri_xy[:,0];basis_2=tri_xy[:,2]-tri_xy[:,0]
        v=pts-tri_xy[:,0]
        d=basis_1[:,0]*basis_2[:,1]-basis_1[:,1]*basis_2[:,0]
        a=(v[:,0]*basis_2[:,1]-v[:,1]*basis_2[:,0])/d
        b=(basis_1[:,0]*v[:,1]-basis_1[:,1]*v[:,0])/d
        vals=self.values(u)
        value=(1-a-b)*vals[elements[:,0]]+a*vals[elements[:,1]]+b*vals[elements[:,2]]
        gradient=np.einsum('ei,eij->ej',vals[elements],self.grad[idx])
        return value,gradient

    def metrics(self,u,u_ref,delta=.15):
        du=u-u_ref
        mass=np.sqrt(max(du@(self.M@du),0))/np.sqrt(max(u_ref@(self.M@u_ref),1e-20))
        h=np.sqrt(max(du@(self.K0@du),0))/np.sqrt(max(u_ref@(self.K0@u_ref),1e-20))
        torque=abs(np.dot(self.f[:self.numfree],du))/max(abs(np.dot(self.f[:self.numfree],u_ref)),1e-14)
        Dfield=np.einsum('ei,eia->ea',self.values(du)[self.tri],self.D)
        Rfield=np.einsum('ei,eia->ea',self.values(u_ref)[self.tri],self.D)
        cen=self.xy[self.tri].mean(axis=1)
        cx,cy,r=self.p[:3]
        sd=np.sqrt(((cen[:,0]-cx)/r)**2+((cen[:,1]-cy)/(.72*r))**2)-1
        bd=np.abs(sd)<delta
        band=np.sqrt(np.sum(self.area[bd]*np.sum(Dfield[bd]**2,axis=1))/max(np.sum(self.area[bd]*np.sum(Rfield[bd]**2,axis=1)),1e-18))
        return np.array([mass,h,torque,band])

    def discrete_certificate(self,u,requested=(.03,.10,.02,.15),cheap_reject=True):
        """Rigorous in exact arithmetic for THIS polygonal fitted P1 problem.
        Guarantees relative L2, H1, torque and local band stress error bounds.
        Does NOT certify continuous-domain geometry or FE discretization error.
        """
        t=time.perf_counter();en,r=self.energy_grad_hessian(u)
        qmin=np.min(self.q)
        unorm=np.sqrt(max(u@(self.K0@u),0))
        # bound norm_K0^{-1} r from BELOW, to cheaply reject impossible certification
        eigen_upper=np.abs(self.K0).sum(axis=1).max()
        dual_lower=np.linalg.norm(r)/np.sqrt(float(eigen_upper))
        rr=float(np.dot(r,r));rkr=float(r@(self.K0@r))
        if rkr>0:dual_lower=max(dual_lower,rr/np.sqrt(rkr))
        max_B=requested[1]/(1+requested[1])*unorm
        if cheap_reject and dual_lower/qmin > max_B:
            return dict(accepted=False,short_circuit=True,lower_grad_bound=dual_lower/qmin,bounds=[np.inf]*4,elapsed=time.perf_counter()-t,gradient_rel=np.linalg.norm(r)/max(np.linalg.norm(self.f[:self.numfree]),1e-16))
        dual=np.sqrt(max(np.dot(r,spsolve(self.K0,r)),0))
        B=dual/qmin
        # sharpen other functional bounds using Riesz representatives for P1 on this mesh
        P=(np.pi/2)*np.sqrt(1+self.kappa**2)
        m_pred=np.sqrt(max(u@(self.M@u),0));L2err=B/P
        l2=L2err/(m_pred-L2err) if m_pred>L2err else np.inf
        h1=B/(unorm-B) if unorm>B else np.inf
        fq=self.f[:self.numfree]
        fdual=np.sqrt(max(fq@spsolve(self.K0,fq),0))
        torerr=B*fdual;t_pred=abs(np.dot(fq,u))
        tor=torerr/(t_pred-torerr) if t_pred>torerr else np.inf
        nodal=self.values(u)
        gf=np.einsum('ei,eia->ea',nodal[self.tri],self.D)
        cen=self.xy[self.tri].mean(axis=1)
        cx,cy,rad=self.p[:3]
        sd=np.sqrt(((cen[:,0]-cx)/rad)**2+((cen[:,1]-cy)/(.72*rad))**2)-1
        band=np.abs(sd)<.15
        bn=np.sqrt(np.sum(self.area[band]*np.sum(gf[band]**2,axis=1)))
        stress=B/(bn-B) if bn>B else np.inf
        bounds=[float(l2),float(h1),float(tor),float(stress)]
        return dict(accepted=all(b<=z for b,z in zip(bounds,requested)),short_circuit=False,lower_grad_bound=dual_lower/qmin,energy_bound=B,bounds=bounds,elapsed=time.perf_counter()-t,gradient_rel=np.linalg.norm(r)/max(np.linalg.norm(fq),1e-16))
