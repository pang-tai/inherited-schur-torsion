#!/usr/bin/env python3
"""Conforming hierarchical P2 -> P3 enrichment with edge and cell modes."""
import os,sys,json,time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np,pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu,spsolve
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
from nested_enriched_tangent import NestedBubbleFEM, MultiCurvedP2, duffy_rule, shape_p2, shape_bubbles, distance_to_interface, cert_bound, PACKAGE_ROOT
DL=np.array([[-1.,-1.],[1.,0.],[0.,1.]])

class HierarchicalP3FEM(NestedBubbleFEM):
    def __init__(self,mesh,nq=8,marked=None):
        self.M=mesh; self.nq=nq; self.nmodes=0
        self.lam_ref,self.wref=duffy_rule(nq)
        lam=self.lam_ref
        Np,Gp=shape_p2(lam)
        # One cubic hierarchical edge mode on each edge.
        edge_pairs=((0,1),(1,2),(2,0))
        Ne=np.empty((len(lam),3)); Ge=np.empty((len(lam),3,2))
        for k,(i,j) in enumerate(edge_pairs):
            a=lam[:,i]; b=lam[:,j]
            Ne[:,k]=27*a*b*(a-b)
            Ge[:,k]=27*(b*(2*a-b))[:,None]*DL[i]+27*(a*(a-2*b))[:,None]*DL[j]
        Nb,Gb=shape_bubbles(lam,1)
        self.N=np.column_stack([Np,Ne,Nb])
        pts=mesh.xy[mesh.tri]
        J=np.einsum('eic,qir->eqcr',pts,Gp)
        det=np.linalg.det(J)
        if np.min(det)<=0:raise ValueError('nonpositive curved P2 Jacobian')
        inv=np.linalg.inv(J)
        gradp=np.einsum('qir,eqrc->eqic',Gp,inv)
        grade=np.einsum('qir,eqrc->eqic',Ge,inv)
        gradb=np.einsum('qir,eqrc->eqic',Gb,inv)
        grad=np.concatenate([gradp,grade,gradb],axis=2)
        D=grad.copy();D[:,:,:,0]*=mesh.kappa
        self.D=D;self.weights=det*self.wref[None,:]
        self.points=np.einsum('qi,eic->eqc',Np,pts)
        self.ne=len(mesh.tri);self.np2=mesh.numfree
        # Unique base edges and a global orientation for each edge mode.
        base=mesh.p1.tri;xy=mesh.p1.xy
        all_edges=np.stack([base[:,[0,1]],base[:,[1,2]],base[:,[2,0]]],axis=1)
        flat=np.sort(all_edges.reshape(-1,2),axis=1)
        edges,back=np.unique(flat,axis=0,return_inverse=True)
        edge_ids=back.reshape(self.ne,3)
        ep=xy[edges]
        tol=2e-10
        x0,y0=ep[:,0,0],ep[:,0,1];x1,y1=ep[:,1,0],ep[:,1,1]
        boundary=((np.abs(x0-1)<tol)&(np.abs(x1-1)<tol))|((np.abs(x0+1)<tol)&(np.abs(x1+1)<tol))|((np.abs(y0-1)<tol)&(np.abs(y1-1)<tol))|((np.abs(y0+1)<tol)&(np.abs(y1+1)<tol))
        if marked is None:
            active_cells=np.ones(self.ne,dtype=bool)
        else:
            active_cells=np.zeros(self.ne,dtype=bool); active_cells[np.asarray(marked,int)]=True
        active_edges=np.zeros(len(edges),dtype=bool)
        if marked is None: active_edges[:]=True
        else: active_edges[np.unique(edge_ids[active_cells].ravel())]=True
        active_edges &= ~boundary
        edge_dofs=np.full(len(edges),-1,dtype=int)
        ninterior=int(active_edges.sum())
        edge_dofs[active_edges]=self.np2+np.arange(ninterior)
        local_edge_dofs=edge_dofs[edge_ids]
        start=base[:,[0,1,2]];end=base[:,[1,2,0]]
        signs=np.where(start<end,1.,-1.)
        self.N[:,3:6]=self.N[:,3:6] # local edge mode signs applied to basis below
        self.Nedge_sign=signs
        bubble_dofs=np.full(self.ne,-1,dtype=int)
        nmarked=int(active_cells.sum())
        bubble_dofs[active_cells]=self.np2+ninterior+np.arange(nmarked)
        self.dofs=np.column_stack([mesh.index,local_edge_dofs,bubble_dofs[:,None]])
        self.valid=self.dofs>=0
        # Apply the orientation sign to the local edge basis and gradients.
        self.N[:,3:6] # reference basis shared; local sign is element-dependent
        self.Ne_local=np.broadcast_to(Ne[None,:,:],(self.ne,)+Ne.shape)*signs[:,None,:]
        self.Ge_local=np.broadcast_to(Ge[None,:,:,:],(self.ne,)+Ge.shape)*signs[:,None,:,None]
        self.Nlocal=np.concatenate([np.broadcast_to(Np[None,:,:],(self.ne,)+Np.shape),self.Ne_local,
                                    np.broadcast_to(Nb[None,:,:],(self.ne,)+Nb.shape)],axis=2)
        grad_local=np.concatenate([gradp,grade,gradb],axis=2)
        # Map edge-reference gradients with J^{-1}, then apply global orientation.
        grade_physical=grade*signs[:,None,:,None]
        grad_local=np.concatenate([gradp,grade_physical,gradb],axis=2)
        Dloc=grad_local.copy();Dloc[:,:,:,0]*=mesh.kappa
        self.D=Dloc
        self.q=mesh.q[:,None];self.lam=float(mesh.p[4]);self.qmin=float(np.min(mesh.q));self._A=None
        # Override shape values in the base evaluate method.
        self.N=self.Nlocal
        self.ndof=self.np2+ninterior+nmarked
        self.ne_interior_edges=ninterior
        self.marked_elements=np.where(active_cells)[0]
        self.edges=edges;self.edge_ids=edge_ids;self.edge_boundary=boundary

    def _local_values(self,x):
        loc=np.zeros(self.dofs.shape)
        loc[self.valid]=x[self.dofs[self.valid]]
        return loc

    def evaluate(self,x,need_hess=True):
        loc=self._local_values(x)
        disp=np.einsum('ei,eqi->eq',loc,self.Nlocal)
        g=np.einsum('ei,eqic->eqc',loc,self.D)
        rho=np.linalg.norm(g,axis=2);q=self.q
        coef=q+self.lam*q*q*rho
        energy=float(np.sum(self.weights*(.5*q*rho*rho+(self.lam/3)*q*q*rho**3-2*disp)))
        flux=coef[:,:,None]*g
        lr=np.einsum('eq,eqc,eqic->ei',self.weights,flux,self.D)-np.einsum('eq,eqi->ei',2*self.weights,self.Nlocal)
        rr=np.zeros(self.ndof);np.add.at(rr,self.dofs[self.valid],lr[self.valid])
        if not need_hess:return energy,rr
        H=coef[:,:,None,None]*np.eye(2)[None,None,:,:]
        fac=(self.lam*q*q/np.maximum(rho,1e-14))[:,:,None,None]
        H=H+fac*g[:,:,:,None]*g[:,:,None,:]
        lh=np.einsum('eq,eqia,eqab,eqjb->eij',self.weights,self.D,H,self.D)
        rows=np.broadcast_to(self.dofs[:,:,None],lh.shape);cols=np.broadcast_to(self.dofs[:,None,:],lh.shape)
        mask=(rows>=0)&(cols>=0)
        K=coo_matrix((lh[mask],(rows[mask],cols[mask])),shape=(self.ndof,self.ndof)).tocsr()
        return energy,rr,K

def run_one(case,p,nq=8):
    sh=int(round(float(p[6])));nt=16 if sh==2 else 12
    M=MultiCurvedP2(p,nt,1)
    H0=NestedBubbleFEM(M,nq=nq,nmodes=0)
    H1=HierarchicalP3FEM(M,nq=nq)
    # Restriction identity on random P2 coefficients.
    rng=np.random.default_rng(31000+sh);xr=rng.normal(size=H0.ndof)*.02
    E0,r0=H0.evaluate(xr,False);E1,r1=H1.evaluate(np.r_[xr,np.zeros(H1.ndof-H0.ndof)],False)
    re=abs(E1-E0)/max(abs(E0),1.);rr=np.linalg.norm(r1[:H0.ndof]-r0)/max(np.linalg.norm(r0),1.)
    uh,sh0=H0.solve(rtol=2e-11)
    uH,sh1=H1.solve(np.r_[uh,np.zeros(H1.ndof-H0.ndof)],rtol=2e-11)
    band=distance_to_interface(H0.points.reshape(-1,2),p).reshape(H0.ne,-1)<=.10
    e=np.r_[uh,np.zeros(H1.ndof-H0.ndof)]-uH
    Esp=H1.stress_norm(e,band)
    A0=H0.stiffness_zero();A1=H1.stiffness_zero();lu0=splu(A0);lu1=splu(A1)
    # exact coarse algebraic solution case first; then add controlled perturbation
    rows=[]
    for perturb in [0.,.01,.10]:
        v=uh.copy()
        if perturb:
            d=lu0.solve(rng.normal(size=H0.ndof));d/=np.sqrt(max(float(d@(A0@d)),1e-30))
            nd=H0.stress_norm(d,band)
            v+=perturb*Esp*d/max(nd,1e-12)
        rh=H0.evaluate(v,False)[1];balg=cert_bound(H0,rh,lu0)
        vH=np.r_[v,np.zeros(H1.ndof-H0.ndof)]
        _,r,K=H1.evaluate(vH,True);z=splu(K.tocsc()).solve(r)
        vp=vH-z;_,rp,Kp=H1.evaluate(vp,True);B1=cert_bound(H1,rp,lu1)
        z2=splu(Kp.tocsc()).solve(rp);vpp=vp-z2;_,rp2=H1.evaluate(vpp,False);B2=cert_bound(H1,rp2,lu1)
        ztot=z+z2;eta=H1.stress_norm(ztot,band)
        lo=max(0.,eta-B2-balg);hi=eta+B2+balg
        st=H1.stress_field(ztot);true=H1.stress_field(e)
        etat=np.sum(H1.weights*band*np.sum(st*st,axis=-1),axis=1)
        truet=np.sum(H1.weights*band*np.sum(true*true,axis=-1),axis=1)
        order=np.argsort(etat)[::-1];n10=max(1,int(np.ceil(.1*H1.ne)))
        top10=float(truet[order[:n10]].sum()/max(truet.sum(),1e-30))
        cum=np.cumsum(etat[order]);nm=int(np.searchsorted(cum,.5*max(etat.sum(),1e-30))+1);marked=order[:nm]
        share=float(etat[marked].sum()/max(etat.sum(),1e-30));capture=float(truet[marked].sum()/max(truet.sum(),1e-30))
        lower=(max(0.,np.sqrt(share)*eta-(B2+balg))/max(eta+B2+balg,1e-30))**2
        disc=H1.stress_norm(ztot-e,band)/max(Esp,1e-30)
        cos=float(np.sum(H1.weights[band]*np.sum(st[band]*true[band],axis=-1))/max(eta*Esp,1e-30))
        rows.append(dict(case=case,shape=sh,nq=nq,ntheta=nt,perturb=perturb,p2_dof=H0.ndof,p3_dof=H1.ndof,
          n_interior_edges=H1.ne_interior_edges,nelem=H0.ne,coarse_relres=sh0['relres'],p3_relres=sh1['relres'],
          restriction_energy_rel=re,restriction_residual_rel=rr,spatial_error=Esp,algebraic_bound=balg,
          tangent_norm=eta,post_certificate=B2,effectivity=eta/max(Esp,1e-30),relative_discrepancy=disc,cosine=cos,
          interval_lower=lo,interval_upper=hi,interval_covered=lo-1e-10<=Esp<=hi+1e-10,
          top10_true_capture=top10,doerfler_marked=nm,doerfler_true_capture=capture,doerfler_certified_lower=lower,
          coarse_to_spatial_bound_ratio=balg/max(Esp,1e-30),p3_solve_cpu=sh1['cpu_s']))
    return rows

def main():
    mats=pd.read_csv(str(PACKAGE_ROOT/'certified_results_dense/materials.csv'))
    selected=[]
    for sh in range(3):
        for _,r in mats[mats['shape']==sh].head(2).iterrows():selected.append((r['case'],np.asarray(json.loads(r['params']),float)))
    rows=[]
    with threadpool_limits(limits=1):
        for case,p in selected:
            print('RUN',case,flush=True)
            rr=run_one(case,p,nq=8);rows.extend(rr)
            pd.DataFrame(rows).to_csv(HERE/'hierarchical_p3_results.csv',index=False)
            print([(x['perturb'],x['p2_dof'],x['p3_dof'],x['effectivity'],x['relative_discrepancy'],x['cosine'],x['interval_covered'],x['top10_true_capture'],x['doerfler_true_capture']) for x in rr],flush=True)
    d=pd.DataFrame(rows)
    print('\nSUMMARY\n',d.groupby('perturb')[['effectivity','relative_discrepancy','cosine','interval_covered','top10_true_capture','doerfler_true_capture','doerfler_certified_lower','coarse_to_spatial_bound_ratio']].agg(['mean','min','max']).to_string(),flush=True)
if __name__=='__main__':main()
