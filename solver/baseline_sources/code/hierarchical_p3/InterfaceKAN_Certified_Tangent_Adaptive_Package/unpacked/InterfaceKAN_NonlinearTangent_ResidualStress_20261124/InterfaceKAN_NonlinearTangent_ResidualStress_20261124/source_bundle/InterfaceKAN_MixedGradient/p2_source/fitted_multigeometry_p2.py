"""Experimental curved interface-fitted P2 FEM for 3 geometries.
Polygonal P1 interfaces are sampled from *the same implicit geometry* as the
archived neural problem. All P2 interface midside nodes are projected onto
that implicit curve. P2 is an isoparametric approximation, not exact geometry.
Uses GEOS constrained Delaunay region triangulations; no FEM fallback.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from shapely import Polygon, constrained_delaunay_triangles
from types import SimpleNamespace
from pathlib import Path
import sys,time
BASE=Path(__file__).resolve().parent/'InterfaceKAN_Matched_Geometry_Study_20261024'
sys.path.insert(0,str(BASE))
from geometry_fem import level_np
CP2=BASE/'legacy/InterfaceKAN_Research/dependencies/Interface_KAN_P2_Optimized_20261024'
sys.path.insert(0,str(CP2))
sys.path.insert(0,str(CP2.parent/"Interface_KAN_LocalProjection_20261024/Interface_KAN_Verified_Stress"))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from curved_p2_fem import CurvedP2,NREF,GREF,QW

def _geometry(p, ntheta):
 p=np.asarray(p,float);cx,cy,r,contrast,lam,scale,shape=p
 theta=np.linspace(0,2*np.pi,ntheta,endpoint=False);ct=np.cos(theta);st=np.sin(theta)
 if round(shape)==2:
  centers=[(cx-.67*r,cy+.055),(cx+.67*r,cy-.055)]
 else:centers=[(cx,cy)]
 curves=[]
 for k,(ccx,ccy) in enumerate(centers):
  if round(shape)==0:
   rad=1/np.sqrt((ct/r)**2+(st/(.72*r))**2)
  elif round(shape)==1:
   rad=((np.abs(ct/r)**4+np.abs(st/(.72*r))**4))**(-.25)
  else:
   rad=[]
   for a,b in zip(ct,st):
    probe=np.linspace(0,1.2*r,81)
    fs=level_np(ccx+probe*a,ccy+probe*b,p)
    ix=np.where((fs[:-1]<0)&(fs[1:]>=0))[0]
    if not len(ix):raise ValueError('soft-min level set lacks separated component; topology check failed')
    i=ix[0]
    rad.append(brentq(lambda t:float(level_np(ccx+t*a,ccy+t*b,p)),probe[i],probe[i+1]))
   rad=np.array(rad)
  curves.append(np.column_stack([ccx+rad*ct,ccy+rad*st]))
 return curves

def _projection(x,p,eps=1e-11):
 x=np.asarray(x,dtype=float).copy()
 for _ in range(12):
  f=np.asarray(level_np(x[:,0],x[:,1],p))
  if np.max(np.abs(f))<eps:break
  h=2e-6
  grad=np.column_stack([(level_np(x[:,0]+h,x[:,1],p)-level_np(x[:,0]-h,x[:,1],p))/(2*h),
                        (level_np(x[:,0],x[:,1]+h,p)-level_np(x[:,0],x[:,1]-h,p))/(2*h)])
  x-=f[:,None]*grad/np.maximum((grad*grad).sum(axis=1)[:,None],1e-18)
 return x

def _triangulate_polygon(poly):
 out=constrained_delaunay_triangles(poly)
 return [np.array(t.exterior.coords[:3]) for t in out.geoms if t.area>1e-14]

def make_mesh(p,ntheta=18,refinements=1, nboundary=None):
 """Return conforming linear triangulation, material phase flag, curved-edge labels.
 Markers are set using original polygon contour segments then propagated on red refinements.
 """
 loops=_geometry(p,ntheta)
 for l in loops:
  if not Polygon(l).is_valid:raise ValueError('invalid inclusion polygon')
 if len(loops)==2 and Polygon(loops[0]).intersects(Polygon(loops[1])):raise ValueError('touching/overlapping inclusions')
 nb=nboundary or max(12,ntheta//2)
 t=np.linspace(-1,1,nb+1)
 outer=np.vstack([np.column_stack([t[:-1],-np.ones(nb)]),np.column_stack([np.ones(nb),t[:-1]]),np.column_stack([t[:0:-1],np.ones(nb)]),np.column_stack([-np.ones(nb),t[:0:-1]])])
 bg=Polygon(outer,holes=[v.tolist() for v in loops]);assert bg.is_valid
 region_tris=[(_triangulate_polygon(bg),-1)]+[(_triangulate_polygon(Polygon(l)),i) for i,l in enumerate(loops)]
 xy=[];mp={};faces=[];ph=[]
 def add(v):
  key=tuple(np.round(v,11))
  if key not in mp:mp[key]=len(xy);xy.append(list(v))
  return mp[key]
 for tr,part in region_tris:
  for t3 in tr:
   ids=[add(v) for v in t3]
   if len(set(ids))!=3:continue
   vv=np.asarray([xy[i] for i in ids]);det=np.cross(vv[1]-vv[0],vv[2]-vv[0])
   if det<0:ids=[ids[0],ids[2],ids[1]]
   faces.append(ids);ph.append(part)
 xy=np.asarray(xy,float);tri=np.asarray(faces,int);ph=np.asarray(ph,int)
 # original interface edges from contour coordinate keys; all triangles share same indexed segment endpoints
 edge_marker={}
 for i,l in enumerate(loops):
  ids=[mp[tuple(np.round(v,11))] for v in l]
  for a,b in zip(ids,ids[1:]+ids[:1]):edge_marker[tuple(sorted((a,b)))]=i
 for _ in range(refinements):
  ed=np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])
  keys=np.sort(ed,axis=1);uniq,inv=np.unique(keys,axis=0,return_inverse=True)
  mid=(xy[uniq[:,0]]+xy[uniq[:,1]])*.5
  newmarker={}
  for ix,(a,b) in enumerate(uniq):
   key=(int(a),int(b))
   if key in edge_marker:
    mid[ix]=_projection(mid[ix:ix+1],p)[0]
    idnew=len(xy)+ix
    newmarker[tuple(sorted((int(a),idnew)))]=edge_marker[key]
    newmarker[tuple(sorted((int(b),idnew)))]=edge_marker[key]
  xy=np.vstack([xy,mid]);midx=len(xy)-len(uniq)+inv.reshape(3,len(tri)).T
  new=[];npht=[]
  for (a,b,c),(ab,bc,ca),phase in zip(tri,midx,ph):
   new.extend([[a,ab,ca],[ab,b,bc],[ca,bc,c],[ab,bc,ca]]);npht.extend([phase]*4)
  tri=np.asarray(new,int);ph=np.asarray(npht,int);edge_marker=newmarker
 return xy,tri,ph,edge_marker

class MultiCurvedP2(CurvedP2):
 def __init__(self,p,ntheta=18,refinements=1,kappa=.30):
  self.p=np.asarray(p,float);self.kappa=kappa
  base_xy,base_tri,ph,mark=make_mesh(p,ntheta,refinements)
  nv=len(base_xy)
  all_edges=np.stack([base_tri[:,[0,1]],base_tri[:,[1,2]],base_tri[:,[2,0]]],axis=1)
  flat=np.sort(all_edges.reshape(-1,2),axis=1)
  edges,back=np.unique(flat,axis=0,return_inverse=True)
  edge_ids=back.reshape(-1,3);tri=np.column_stack([base_tri,nv+edge_ids]);n=nv+len(edges)
  mid=(base_xy[edges[:,0]]+base_xy[edges[:,1]])/2
  em=np.array([tuple(e) in mark for e in edges]);
  if np.any(em):mid[em]=_projection(mid[em],p)
  xy=np.vstack([base_xy,mid]);self.xy=xy;self.tri=tri;self.n=n;self.elements=len(tri)
  self.q=self.p[5]*np.where(ph<0,1.,1./self.p[3]);self.curved_edges=int(em.sum())
  # square exterior edges
  obv=np.where(np.min(1.-np.abs(base_xy),axis=1)<1e-10)[0]
  obmid=np.where(np.all(np.min(1.-np.abs(base_xy[edges]),axis=2)<1e-10,axis=1)&
                 (np.abs(base_xy[edges[:,0]]-base_xy[edges[:,1]]).min(axis=1)<1e-10))[0]
  boundary=np.r_[obv,nv+obmid];self.boundary=np.unique(boundary)
  keep=np.ones(self.n,bool);keep[self.boundary]=False
  self.free=np.where(keep)[0];self.numfree=len(self.free)
  self.free_map=np.full(self.n,-1,dtype=int);self.free_map[self.free]=np.arange(self.numfree)
  self.index=self.free_map[self.tri]
  self.rows=np.broadcast_to(self.index[:,:,None],(len(self.tri),6,6))
  self.cols=np.broadcast_to(self.index[:,None,:],(len(self.tri),6,6))
  self.allowed=(self.rows>=0)&(self.cols>=0)
  pts=xy[self.tri]
  J=np.einsum('eic,kir->ekcr',pts,GREF)
  det=np.linalg.det(J)
  if det.min()<=0:raise ValueError('inverted curved P2 element det_min='+str(det.min()))
  self.min_det=float(det.min())
  inv=np.linalg.inv(J)
  grad=np.einsum('kir,ekrc->ekic',GREF,inv)
  self.grad=grad;D=grad.copy();D[:,:,:,0]*=kappa;self.D=D
  self.points=np.einsum('ki,eic->ekc',NREF,pts);self.weights=det*QW[None,:]/2
  self.f=self._assemble_load();self._finder=None
  self.p1=SimpleNamespace(xy=base_xy,tri=base_tri)
  self.phase=ph;self.ntheta=ntheta;self.refinements=refinements
  # geometric marker checks: shared curve boundaries are properly paired by region phases
  self.interface_edges=int(em.sum())
  self.interface_vertex_level_max=float(np.max(np.abs(level_np(base_xy[np.unique(edges[em])][:,0],base_xy[np.unique(edges[em])][:,1],p)))) if em.any() else np.nan
