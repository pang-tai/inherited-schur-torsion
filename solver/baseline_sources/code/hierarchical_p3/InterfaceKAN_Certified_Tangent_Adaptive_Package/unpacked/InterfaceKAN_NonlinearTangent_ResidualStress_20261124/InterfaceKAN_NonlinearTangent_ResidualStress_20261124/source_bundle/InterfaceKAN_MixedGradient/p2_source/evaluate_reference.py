import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
import numpy as np,pandas as pd,time
from fitted_multigeometry_p2 import MultiCurvedP2,_geometry
from pathlib import Path
from geometry_fem import level_np
OUT=Path(__file__).resolve().parent
D=np.load(OUT/'InterfaceKAN_Matched_Geometry_Study_20261024/geometry_dataset.npz')

def probes(p,points_per_curve=36,distances=(.014,.028)):
 curves=_geometry(p,points_per_curve)
 z=[]; side=[]; iface=[];bpoints=[]
 for k,line in enumerate(curves):
  bpoints.extend(line)
  h=1e-6
  gf=np.column_stack([(level_np(line[:,0]+h,line[:,1],p)-level_np(line[:,0]-h,line[:,1],p))/(2*h),
                      (level_np(line[:,0],line[:,1]+h,p)-level_np(line[:,0],line[:,1]-h,p))/(2*h)])
  n=gf/np.linalg.norm(gf,axis=1)[:,None]
  for sign in (-1,1):
   for delta in distances:
    test=line+sign*delta*n;ph=level_np(test[:,0],test[:,1],p)
    valid=np.where((ph*sign>0)&(np.max(np.abs(test),axis=1)<.97))[0]
    z.extend(test[valid]);side.extend([sign]*len(valid));iface.extend([k]*len(valid))
 return np.asarray(z),np.asarray(side),np.asarray(iface),np.asarray(bpoints)

def stresses(g,kappa=.3):return np.column_stack([g[:,1],-kappa*g[:,0]])

def solve_and_audit(case_id,p,sizes=((16,1),(24,1),(16,2),(24,2))):
 Z,S,I,B=probes(p)
 rec=[];res=[]
 for ntheta,ref in sizes:
  ts=time.perf_counter()
  M=MultiCurvedP2(p,ntheta,ref);u,stats=M.solve(rtol=2e-9)
  v,g=M.value_gradient(u,Z)
  result={'points':len(Z),'v':v,'tau':stresses(g),'torque':M.integrated_torque(u),'stats':stats,'mesh':M}
  rec.append((ntheta,ref,result))
  res.append({'case_id':case_id,'shape':int(p[6]),'ntheta':ntheta,'red_refinements':ref,'P2_dofs':M.numfree,'elements':M.elements,'curved_edges':M.curved_edges,'max_interface_vertex_level_residual':M.interface_vertex_level_max,'min_Quadrature_Jacobian':M.min_det,'solve_s':time.perf_counter()-ts,'Newton_relres':stats['relres'],'torque':result['torque']})
 ref=rec[-1][2];nr=np.linalg.norm(ref['tau']); nv=np.linalg.norm(ref['v'])
 for (ntheta,red,r),s in zip(rec,res):
  s.update({'vs_finest_interface_stress_gap':np.linalg.norm(r['tau']-ref['tau'])/nr,
            'vs_finest_probe_values_gap':np.linalg.norm(r['v']-ref['v'])/nv,
            'vs_finest_torque_gap':abs(r['torque']-ref['torque'])/abs(ref['torque'])})
 print('REF_DONE',case_id,'shape',int(p[6]),'max_gap',[round(v['vs_finest_interface_stress_gap'],5) for v in res],flush=True)
 return res,ref,Z,S,I

if __name__=='__main__':
 rows=[]
 for shape in range(3):
  for j in (0,1,2):
   i=shape*6+j;p=D['jointOOD_p'][i]
   try:
    r,_,_,_,_=solve_and_audit(i,p);rows+=r
   except Exception as e:print('FAILED',i,type(e).__name__,str(e),flush=True)
   pd.DataFrame(rows).to_csv(OUT/'p2_reference_convergence.csv',index=False)
