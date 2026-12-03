#!/usr/bin/env python3
"""Budget sweep for KAN-start hierarchical P3 local enrichment.

Dorfler fractions 0.25, 0.50, 0.75; interface-distance and random controls
are matched to the added-DOF count of the stress-density set.
"""
import os,sys,json,time,importlib.util
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np,pandas as pd,torch
from scipy.sparse.linalg import splu,spsolve
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
from nested_enriched_tangent import ARCH, PACKAGE_ROOT

SRC=ARCH/'source_bundle/InterfaceKAN_MixedGradient/source/InterfaceKAN_Matched_Geometry_Study_20261024'
P2SRC=ARCH/'source_bundle/InterfaceKAN_MixedGradient/p2_source';CP2=SRC/'legacy/InterfaceKAN_Research/dependencies/Interface_KAN_P2_Optimized_20261024'
for p in [SRC,P2SRC,CP2]:
 if str(p) not in sys.path:sys.path.insert(0,str(p))
from fitted_multigeometry_p2 import MultiCurvedP2
from variational_basis import basis_grad
from nested_enriched_tangent import NestedBubbleFEM,distance_to_interface,cert_bound,ARCH,PACKAGE_ROOT
from hierarchical_p3_audit import HierarchicalP3FEM

def loadmod(name,path):
 sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
tg=loadmod('tgkan_sweep',ARCH/'scripts/InterfaceKAN_TangentGoal_Gradient_20261124.py')
p2t=loadmod('p2tkan_sweep',ARCH/'scripts/InterfaceKAN_P2TangentTransfer_20261124.py')
torch.set_num_threads(1)

def budget(full,marked):
 edges=np.unique(full.edge_ids[np.asarray(marked,int)].ravel()) if len(marked) else np.array([],int)
 ne=int((~full.edge_boundary[edges]).sum()) if len(edges) else 0
 return ne+len(marked),ne,len(marked)
def select(full,score,target):
 chosen=[]
 for e in np.argsort(score)[::-1]:
  chosen.append(int(e))
  if budget(full,chosen)[0]>=target:break
 return np.asarray(chosen,int)
def normerr(FE1,x,FE2,y,band):
 d=np.sum((FE1.stress_field(x)-FE2.stress_field(y))**2,axis=-1)
 return float(np.sqrt(np.sum(FE1.weights[band]*d[band])))
def newton(FE,x):
 E,r,K=FE.evaluate(x,True);z=spsolve(K,r);rz=float(r@z);a=1.
 for _ in range(30):
  En,_=FE.evaluate(x-a*z,False)
  if En<=E-1e-4*a*rz+1e-14:break
  a*=.5
 if a<1e-9:raise RuntimeError('coarse Armijo failure')
 return x-a*z
def run_case(case,p,model,seed,nq=8):
 sh=int(round(float(p[6])));nt=16 if sh==2 else 12
 t_setup=time.process_time();M=MultiCurvedP2(p,nt,1);H0=NestedBubbleFEM(M,nq=nq,nmodes=0);setup_cpu=time.process_time()-t_setup
 t_full=time.process_time();HF=HierarchicalP3FEM(M,nq=nq);full_build_cpu=time.process_time()-t_full
 uh,_=H0.solve(rtol=2e-11);uf,smf=HF.solve(np.r_[uh,np.zeros(HF.ndof-H0.ndof)],rtol=2e-11)
 band=distance_to_interface(H0.points.reshape(-1,2),p).reshape(H0.ne,-1)<=.10
 # KAN projection and two coarse Newton updates.
 t=time.process_time();beta,sc,_=p2t.get_alpha(model,p);mq=float(tg.C.qfield(p).mean())
 up=tg.net_output(model,p,M.xy,mq,False).detach().numpy();B,_=basis_grad(M.xy,p,mode='signed',width=.75)
 A16=np.column_stack([up[M.free],(B/sc[1:,None]).T[M.free]]);v=A16@beta;projection_cpu=time.process_time()-t
 tc=time.process_time();v=newton(H0,v);v=newton(H0,v);coarse_cpu=time.process_time()-tc
 rh=H0.evaluate(v,False)[1];b_alg=cert_bound(H0,rh,splu(H0.stiffness_zero()))
 # P3 two-step tangent indicator.
 test=np.r_[v,np.zeros(HF.ndof-H0.ndof)]
 ti=time.process_time();_,r,K=HF.evaluate(test,True);z1=spsolve(K,r);x1=test-z1
 _,r1,K1=HF.evaluate(x1,True);z2=spsolve(K1,r1);x2=x1-z2
 _,r2=HF.evaluate(x2,False);Bsp=cert_bound(HF,r2,splu(HF.stiffness_zero()))
 z=z1+z2;etaT2=np.sum(HF.weights*band*np.sum(HF.stress_field(z)**2,axis=-1),axis=1)
 true_sp=np.r_[uh,np.zeros(HF.ndof-H0.ndof)]-uf
 trueT2=np.sum(HF.weights*band*np.sum(HF.stress_field(true_sp)**2,axis=-1),axis=1)
 estimator_cpu=time.process_time()-ti
 base=np.r_[v,np.zeros(HF.ndof-H0.ndof)]
 base_error=normerr(HF,base,HF,uf,band)
 cent=M.p1.xy[M.p1.tri].mean(axis=1);dist=distance_to_interface(cent,p)
 rows=[]
 for theta in [.25,.50,.75]:
  order=np.argsort(etaT2)[::-1];nmark=int(np.searchsorted(np.cumsum(etaT2[order]),theta*etaT2.sum())+1)
  dm=order[:nmark];target,nedge,ncell=budget(HF,dm)
  methods={'Stress-density':dm,'Interface-distance':select(HF,-dist,target),
           'Random':select(HF,np.random.default_rng(8000+seed+sh*100+int(theta*100)).random(HF.ne),target)}
  for name,marked in methods.items():
   tl=time.process_time();FE=HierarchicalP3FEM(M,nq=nq,marked=marked);x0=np.r_[v,np.zeros(FE.ndof-H0.ndof)]
   ul,meta=FE.solve(x0,rtol=2e-10);local_cpu=time.process_time()-tl
   err=normerr(FE,ul,HF,uf,band);added,ne,nc=budget(HF,marked)
   rows.append(dict(case=case,shape=sh,seed=seed,theta=theta,strategy=name,coarse_dof=H0.ndof,
     full_p3_dof=HF.ndof,local_dof=FE.ndof,added_dof=added,target_added_dof=target,
     added_dof_rel_mismatch=(added-target)/max(target,1),marked_cells=nc,selected_edges=ne,
     base_error=base_error,remaining_error=err,remaining_error_ratio=err/max(base_error,1e-30),
     error_reduction=1-err/max(base_error,1e-30),projection_cpu=projection_cpu,coarse_cpu=coarse_cpu,
     estimator_cpu=estimator_cpu,local_cpu=local_cpu,setup_cpu=setup_cpu,full_build_cpu=full_build_cpu,
     corrected_online_cpu=setup_cpu+projection_cpu+coarse_cpu+local_cpu+((estimator_cpu+full_build_cpu) if name=='Stress-density' else 0.),
     total_cpu=projection_cpu+coarse_cpu+estimator_cpu+local_cpu,
     b_alg=b_alg,spatial_true_error=normerr(HF,np.r_[uh,np.zeros(HF.ndof-H0.ndof)],HF,uf,band),
     b_alg_to_spatial_ratio=b_alg/max(normerr(HF,np.r_[uh,np.zeros(HF.ndof-H0.ndof)],HF,uf,band),1e-30),
     post_certificate=Bsp,post_certificate_to_eta=Bsp/max(np.sqrt(etaT2.sum()),1e-30),
     density_mark_capture=float(trueT2[dm].sum()/max(trueT2.sum(),1e-30)),density_indicator_share=float(etaT2[dm].sum()/max(etaT2.sum(),1e-30)),
     local_relres=meta['relres'],local_newton_updates=meta['iters']))
 return rows

def main():
 mats=pd.read_csv(str(PACKAGE_ROOT/'certified_results_dense/materials.csv'))
 selected=[]
 for sh in range(3):
  for _,r in mats[mats['shape']==sh].head(2).iterrows():selected.append((r['case'],np.asarray(json.loads(r['params']),float)))
 models={}
 for seed in [115,116,117]:
  m=tg.gs.DualKAN().double();m.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt',map_location='cpu',weights_only=True));m.eval();models[seed]=m
 rows=[]
 with threadpool_limits(limits=1):
  for case,p in selected:
   for seed,model in models.items():
    print('RUN',case,seed,flush=True);rr=run_case(case,p,model,seed);rows.extend(rr)
    pd.DataFrame(rows).to_csv(HERE/'adaptive_p3_kan_budget_sweep_corrected.csv',index=False)
    print([(x['theta'],x['strategy'],x['added_dof'],round(x['remaining_error_ratio'],3),round(x['total_cpu'],3)) for x in rr],flush=True)
 d=pd.DataFrame(rows)
 print('\nSUMMARY\n',d.groupby(['theta','strategy'])[['added_dof','remaining_error_ratio','total_cpu','local_cpu']].mean().to_string(),flush=True)
if __name__=='__main__':main()
