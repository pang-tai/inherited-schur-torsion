"""Compare rotated gradients on a shared set of physical points."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import shapely
from threadpoolctl import threadpool_limits

from revision_experiments import launch, save_table, RESULTS
from full_p3_inherited_schur import PACKAGE_ROOT, prepare
from nested_enriched_tangent import shape_p2, shape_bubbles, distance_to_interface, DL


def evaluate_points(fe, coefficients, points):
    cells = fe.M.xy[fe.M.tri]
    pairs = ((0, 1), (1, 2), (2, 0))
    controls = np.stack([2*cells[:,i+3]-.5*(cells[:,a]+cells[:,b])
                         for i, (a,b) in enumerate(pairs)], axis=1)
    hull = np.concatenate((cells[:,:3],controls), axis=1)
    lower, upper = hull.min(axis=1)-1e-10, hull.max(axis=1)+1e-10
    tree = shapely.STRtree(shapely.box(lower[:,0],lower[:,1],upper[:,0],upper[:,1]))
    point_index, cell_index = tree.query(shapely.points(points))
    local_cells, query = cells[cell_index], points[point_index]
    jac = np.swapaxes(local_cells[:,1:3]-local_cells[:,:1], 1, 2)
    xi = np.linalg.solve(jac,(query-local_cells[:,0])[...,None])[...,0]
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        for _ in range(12):
            lam = np.c_[1-xi.sum(axis=1),xi]
            N, G = shape_p2(lam)
            mapped = np.einsum("ki,kic->kc",N,local_cells)
            jac = np.einsum("kic,kir->kcr",local_cells,G)
            det = np.linalg.det(jac)
            valid_jac = np.isfinite(det) & (np.abs(det)>1e-20)
            if not np.any(valid_jac):
                break
            xi[valid_jac] -= np.linalg.solve(jac[valid_jac],(mapped-query)[valid_jac,:,None])[...,0]
        valid = (np.min(lam,axis=1)>=-1e-9) & (np.linalg.norm(mapped-query,axis=1)<1e-9)
    ids, index = np.unique(point_index[valid],return_index=True)
    chosen = np.flatnonzero(valid)[index]
    if len(ids)!=len(points):
        raise RuntimeError(f"Only located {len(ids)}/{len(points)} physical points")
    lam, G, jac, cell_index = lam[chosen],G[chosen],jac[chosen],cell_index[chosen]
    edge_gradients = []
    for j,(a,b) in enumerate(pairs):
        pa,pb=lam[:,a],lam[:,b]
        grad=27*(pb*(2*pa-pb))[:,None]*DL[a]+27*(pa*(pa-2*pb))[:,None]*DL[b]
        edge_gradients.append(grad*fe.Nedge_sign[cell_index,j,None])
    gradients=np.concatenate((G,np.stack(edge_gradients,axis=1),shape_bubbles(lam,1)[1]),axis=1)
    physical=np.einsum("kir,krc->kic",gradients,np.linalg.inv(jac))
    stress=np.einsum("ki,kic->kc",fe._local_values(coefficients)[cell_index],physical)
    return np.c_[stress[:,1],-fe.M.kappa*stress[:,0]]


def main():
    folder = RESULTS/"mechanics"
    folder.mkdir(parents=True,exist_ok=True)
    materials = pd.read_csv(PACKAGE_ROOT/"certified_results_dense/materials.csv").set_index("case")
    rows, initial_rows = [], []
    grid=np.linspace(-1,1,161,endpoint=False)+1/161
    points=np.stack(np.meshgrid(grid,grid),axis=-1).reshape(-1,2)
    with threadpool_limits(limits=1):
        for case in ("new_g0_2","new_g2_2"):
            p=np.array(json.loads(materials.loc[case].params))
            d=distance_to_interface(points,p)
            obs=points[d<=.15]
            masks={delta:d[d<=.15]<=delta for delta in (.05,.10,.15)}
            for contrast in (float(p[3]), 5., 10.):
                params=p.copy()
                params[3]=contrast
                orders=(8,12,16) if contrast==p[3] else (8,)
                # Both fields use the same constitutive parameters. The finer
                # solve also uses a higher assembly quadrature order.
                ref=prepare(case,params,115,192,nq=16,initial="zero")[2]
                xr,mr=ref.solve(rtol=2e-11)
                if not mr["converged"]:
                    raise RuntimeError(f"Fine reference failed: {case}, contrast {contrast}")
                sr=evaluate_points(ref,xr,obs)
                del ref
                for nq in orders:
                    fe=prepare(case,params,115,64,nq=nq,initial="zero")[2]
                    x,m=fe.solve(rtol=2e-11)
                    if not m["converged"]:
                        raise RuntimeError(f"Sensitivity solve failed: {case}, nq={nq}")
                    sf=evaluate_points(fe,x,obs)
                    bands=masks.keys() if contrast==p[3] and nq==8 else (.10,)
                    for band in bands:
                        mask=masks[band]
                        rows.append(dict(case=case,contrast=contrast,nq=nq,delta=band,dof=fe.ndof,points=int(mask.sum()),
                                         relative_sample_error=float(np.linalg.norm((sf-sr)[mask])/np.linalg.norm(sr[mask]))))
                    del fe
                    save_table(folder/"physical_points.csv",rows)
            for rep in range(4):
                for position, initial in enumerate(("kan","zero") if rep%2==0 else ("zero","kan")):
                    f=folder/f"{case}_{initial}_{rep}.npz"
                    result=launch(case,128,"schur",.001,f,("--initial",initial))
                    initial_rows.append(dict(case=case,initial=initial,repeat=rep,position=position,**result))
                    save_table(folder/"initialization.csv",initial_rows)


if __name__=="__main__":
    main()
