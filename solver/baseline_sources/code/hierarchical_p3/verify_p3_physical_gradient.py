#!/usr/bin/env python3
"""Independent physical-gradient chain-rule check for curved hierarchical P3 edge basis."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from nested_enriched_tangent import MultiCurvedP2,PACKAGE_ROOT,shape_p2
from hierarchical_p3_audit import HierarchicalP3FEM

DL = np.array([[-1.,-1.],[1.,0.],[0.,1.]])
def check_one(par,nq=8):
    shape=int(round(float(par[6]))); mesh=MultiCurvedP2(par,16 if shape==2 else 12,1)
    fe=HierarchicalP3FEM(mesh,nq=nq)
    rng=np.random.default_rng(1989+shape)
    errors=[]
    for z in range(8):
        e=int(rng.integers(0,fe.ne)); k=int(rng.integers(0,len(fe.lam_ref)))
        q=fe.lam_ref[k]; a=np.array([q[1],q[2]],float)
        geom=mesh.xy[mesh.tri[e]]
        def x_of(t):
            l=np.array([[1.-t.sum(), t[0],t[1]]]);N,_=shape_p2(l)
            return (N[0]@geom)
        J=np.column_stack([(x_of(a+np.array([h,0]))-x_of(a-np.array([h,0])))/(2*h) for h in [1e-6]]) if False else None
        h=1e-6
        J=np.column_stack([
          (x_of(a+h*np.eye(2)[j])-x_of(a-h*np.eye(2)[j]))/(2*h) for j in range(2)])
        for edge in range(3):
            col=6+edge
            if fe.dofs[e,col]<0: continue
            sign=fe.Nedge_sign[e,edge]
            pair=((0,1),(1,2),(2,0))[edge]
            def val(t):
                l=np.array([1-t.sum(), t[0], t[1]])
                i,j=pair
                return sign*27*l[i]*l[j]*(l[i]-l[j])
            gref=np.array([(val(a+h*np.eye(2)[j])-val(a-h*np.eye(2)[j]))/(2*h) for j in range(2)])
            gphys=np.linalg.solve(J.T,gref)
            pred=fe.D[e,k,col].copy()
            pred[0]/=mesh.kappa
            errors.append(float(np.linalg.norm(pred-gphys)/max(np.linalg.norm(gphys),1e-12)))
    return dict(max_rel=max(errors),mean_rel=float(np.mean(errors)),n=len(errors))

def main():
    materials=pd.read_csv(PACKAGE_ROOT/'certified_results_dense/materials.csv')
    result=[]
    for shape in range(3):
        for _,row in materials[materials['shape']==shape].head(2).iterrows():
            par=np.asarray(json.loads(row['params']),float)
            rr=check_one(par)
            result.append(dict(case=row['case'],shape=shape,**rr))
    d=pd.DataFrame(result)
    dst=Path(__file__).with_name('physical_gradient_chain_rule_audit.csv')
    d.to_csv(dst,index=False)
    print(d.to_string(index=False));print('overall max',d.max_rel.max())
if __name__=='__main__': main()
