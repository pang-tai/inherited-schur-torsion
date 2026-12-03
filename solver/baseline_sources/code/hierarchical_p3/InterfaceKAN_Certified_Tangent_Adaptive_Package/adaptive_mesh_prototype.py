import os,time,importlib.util
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,sys
from types import SimpleNamespace
from scipy.sparse import coo_matrix
from pathlib import Path
P2ROOT=Path(__file__).resolve().parent / Path('unpacked/InterfaceKAN_NonlinearTangent_ResidualStress_20261124/InterfaceKAN_NonlinearTangent_ResidualStress_20261124/source_bundle/InterfaceKAN_MixedGradient')
sys.path.insert(0,str(P2ROOT/'source'/'InterfaceKAN_Matched_Geometry_Study_20261024'))
sys.path.insert(0,str(P2ROOT/'p2_source'))
CP2=next(P2ROOT.rglob('curved_p2_fem.py')).parent
sys.path.insert(0,str(CP2))
sp=importlib.util.spec_from_file_location('multi',P2ROOT/'p2_source'/'fitted_multigeometry_p2.py');multi=importlib.util.module_from_spec(sp);sp.loader.exec_module(multi)
from fitted_multigeometry_p2 import make_mesh,MultiCurvedP2,NREF,GREF,QW,_projection

def refine_mesh(p,mesh_data,marked):
    xy,tri,ph,mark=mesh_data[:4];xy=np.asarray(xy,float);tri=np.asarray(tri,int);ph=np.asarray(ph,int)
    marked=set(map(int,marked)); edge_occ={}; local_edges=((0,1),(1,2),(2,0))
    for e,t in enumerate(tri):
        for le,(a,b) in enumerate(local_edges):
            key=tuple(sorted((int(t[a]),int(t[b]))));edge_occ.setdefault(key,[]).append((e,le))
    split_edges=set()
    for e in marked:
        for a,b in local_edges:split_edges.add(tuple(sorted((int(tri[e,a]),int(tri[e,b])))))
    # Add one midpoint per split edge; interface midpoints are projected.
    edges_sorted=sorted(split_edges);newid={};midpts=[];newmark={}
    for key in edges_sorted:
        a,b=key;mid=(xy[a]+xy[b])/2
        if key in mark:mid=_projection(mid[None,:],p)[0]
        idx=len(xy)+len(midpts);newid[key]=idx;midpts.append(mid)
        if key in mark:
            newmark[tuple(sorted((a,idx)))]=mark[key];newmark[tuple(sorted((b,idx)))]=mark[key]
    xy2=np.vstack([xy,np.asarray(midpts)]) if midpts else xy.copy()
    tri2=[];ph2=[]
    for e,(A,B,C) in enumerate(tri):
        mab=newid.get(tuple(sorted((int(A),int(B)))))
        mbc=newid.get(tuple(sorted((int(B),int(C)))))
        mca=newid.get(tuple(sorted((int(C),int(A)))))
        flags=[mab is not None,mbc is not None,mca is not None]
        n=sum(flags)
        if n==0:parts=[(A,B,C)]
        elif n==1:
            if flags[0]:parts=[(A,mab,C),(mab,B,C)]
            elif flags[1]:parts=[(B,mbc,A),(mbc,C,A)]
            else:parts=[(C,mca,B),(mca,A,B)]
        elif n==2:
            if flags[0] and flags[1]:parts=[(A,mab,C),(mab,mbc,C),(mab,B,mbc)]
            elif flags[1] and flags[2]:parts=[(B,mbc,A),(mbc,mca,A),(mbc,C,mca)]
            else:parts=[(C,mca,B),(mca,mab,B),(mca,A,mab)]
        else:
            parts=[(A,mab,mca),(mab,B,mbc),(mca,mbc,C),(mab,mbc,mca)]
        for tnew in parts:
            pts=xy2[np.asarray(tnew,int)];det=np.cross(pts[1]-pts[0],pts[2]-pts[0])
            if det<0:tnew=(tnew[0],tnew[2],tnew[1])
            tri2.append(tnew);ph2.append(ph[e])
    tri2=np.asarray(tri2,int);ph2=np.asarray(ph2,int)
    # Preserve all boundary vertices; new split outer-edge midpoints lie on the square.
    boundary=np.where(np.min(1-np.abs(xy2),axis=1)<1e-10)[0]
    # The interface marker map contains only split segments; unrefined marked edges remain.
    newmark_full={}
    for key,val in mark.items():
        if key in split_edges:continue
        newmark_full[key]=val
    newmark_full.update(newmark)
    # Check all interface boundary edges are represented by phase-jump edges.
    return xy2,tri2,ph2,newmark_full,boundary

class AdaptiveP2(MultiCurvedP2):
    def __init__(self,p,mesh_data,kappa=.30):
        self.p=np.asarray(p,float);self.kappa=kappa
        xy0,tri0,ph,mark,boundary=mesh_data;nv=len(xy0)
        all_edges=np.stack([tri0[:,[0,1]],tri0[:,[1,2]],tri0[:,[2,0]]],axis=1)
        flat=np.sort(all_edges.reshape(-1,2),axis=1);edges,back=np.unique(flat,axis=0,return_inverse=True)
        edge_ids=back.reshape(-1,3);tri=np.column_stack([tri0,nv+edge_ids]);n=nv+len(edges)
        mid=(xy0[edges[:,0]]+xy0[edges[:,1]])/2
        em=np.array([tuple(e) in mark for e in edges])
        if np.any(em):mid[em]=_projection(mid[em],p)
        xy=np.vstack([xy0,mid]);self.xy=xy;self.tri=tri;self.n=n;self.elements=len(tri)
        self.q=self.p[5]*np.where(ph<0,1.,1./self.p[3]);self.curved_edges=int(em.sum())
        obv=np.asarray(boundary,int)
        obmid=np.where(np.all(np.min(1.-np.abs(xy0[edges]),axis=2)<1e-10,axis=1)&(np.abs(xy0[edges[:,0]]-xy0[edges[:,1]]).min(axis=1)<1e-10))[0]
        bd=np.r_[obv,nv+obmid]
        keep=np.ones(self.n,bool);keep[bd]=False
        self.boundary=np.unique(bd);self.free=np.where(keep)[0];self.numfree=len(self.free)
        self.free_map=np.full(self.n,-1,dtype=int);self.free_map[self.free]=np.arange(self.numfree)
        self.index=self.free_map[self.tri];self.rows=np.broadcast_to(self.index[:,:,None],(len(self.tri),6,6));self.cols=np.broadcast_to(self.index[:,None,:],(len(self.tri),6,6));self.allowed=(self.rows>=0)&(self.cols>=0)
        pts=xy[self.tri];J=np.einsum('eic,kir->ekcr',pts,GREF);det=np.linalg.det(J)
        if det.min()<=0:raise ValueError('inverted adaptive curved P2 element '+str(det.min()))
        self.min_det=float(det.min());inv=np.linalg.inv(J);grad=np.einsum('kir,ekrc->ekic',GREF,inv)
        self.grad=grad;D=grad.copy();D[:,:,:,0]*=kappa;self.D=D
        self.points=np.einsum('ki,eic->ekc',NREF,pts);self.weights=det*QW[None,:]/2
        self.f=self._assemble_load();self._finder=None
        self.p1=SimpleNamespace(xy=xy0,tri=tri0)
        self.phase=ph;self.ntheta=len(boundary);self.refinements='adaptive';self.interface_edges=int(em.sum())

def base_mesh(p,ntheta=12,refinements=1):
    xy,tri,ph,mark=make_mesh(p,ntheta,refinements)
    boundary=np.where(np.min(1-np.abs(xy),axis=1)<1e-10)[0]
    return xy,tri,ph,mark,boundary

if __name__=='__main__':
    import importlib.util,torch
    from pathlib import Path
    pth=str(Path(__file__).resolve().parent/'prototype_adaptive_full.py');sp=importlib.util.spec_from_file_location('ad',pth);ad=importlib.util.module_from_spec(sp);sp.loader.exec_module(ad)
    p=ad.gs.generate(4,0,20261130,OOD=True)[0]
    md=base_mesh(p,12,1);M=AdaptiveP2(p,md)
    Mref=MultiCurvedP2(p,12,1)
    print('initial',M.numfree,M.elements,'ref',Mref.numfree,Mref.elements,'min det',M.min_det)
    print('same mesh energy',M.energy_grad_hessian(np.zeros(M.numfree))[0],Mref.energy_grad_hessian(np.zeros(Mref.numfree))[0])
    # refine first 30% elements to test conforming closure
    marks=np.arange(int(.3*M.elements))
    md2=refine_mesh(p,md,marks);M2=AdaptiveP2(p,md2)
    print('refined',M2.numfree,M2.elements,'boundary',len(md2[4]),'min det',M2.min_det,'interface edges',M2.interface_edges)
    u,st=M2.solve(rtol=2e-9);print(st)
