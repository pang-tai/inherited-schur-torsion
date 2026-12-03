import os,sys,time
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd,torch
from pathlib import Path
from torch.nn.utils import parameters_to_vector,vector_to_parameters
P=str(Path(__file__).resolve().with_name('InterfaceKAN_TangentGoal_Gradient_20261124.py'))
import importlib.util
sp=importlib.util.spec_from_file_location('tg',P);tg=importlib.util.module_from_spec(sp);sp.loader.exec_module(tg)
Q=str(Path(__file__).resolve().with_name('InterfaceKAN_P2TangentTransfer_20261124.py'))
sp2=importlib.util.spec_from_file_location('p2tt',Q);p2tt=importlib.util.module_from_spec(sp2);sp2.loader.exec_module(p2tt)
R=str(Path(__file__).resolve().with_name('InterfaceKAN_P2GoalGradient_20261124.py'))
sp3=importlib.util.spec_from_file_location('p2g',R);p2g=importlib.util.module_from_spec(sp3);sp3.loader.exec_module(p2g)
from fitted_multigeometry_p2 import MultiCurvedP2
from variational_basis import basis_grad
from evaluate_reference import stresses
OUT=Path(__file__).resolve().parents[1]/'results'/'InterfaceKAN_GeometryConditionedGoal_20261124_results';OUT.mkdir(exist_ok=True)
SEEDS=[115,116,117]

def main():
 ds=np.load(tg.SRC/'geometry_dataset.npz');trainp=ds['train_p']
 cases=[]
 for sh in range(3):
  for j,p in enumerate(tg.gs.generate(4,sh,20261129+971*sh,OOD=True)):
   cases.append((f'g{sh}_{j}',sh,p))
 refs={}
 for case,sh,p in cases:
  Z,_,_,_,w=tg.probes_and_weights(p);P2=MultiCurvedP2(p,24,2);u,st=P2.solve(rtol=2e-9);_,g=P2.value_gradient(u,Z);refs[case]=(Z,w,stresses(g))
 allrows=[];grows=[]
 for seed in SEEDS:
  model=tg.gs.DualKAN().double();model.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt',map_location='cpu',weights_only=True));model.eval();base=parameters_to_vector(model.parameters()).detach().clone()
  raw_by={s:[] for s in range(3)};goal_by={s:[] for s in range(3)};t0=time.process_time()
  for j,p in enumerate(trainp):
   sh=int(p[6]);Z,_,_,_,w=tg.probes_and_weights(p);P2=MultiCurvedP2(p,12,1);S=p2tt.p2_stress_matrix(P2,Z)
   eta,gt,info=p2g.p2_goal_value_and_grad(model,p,P2,Z,S,w)
   beta,Ac,ucT,qc,Kc,rc,sc,proj=tg.project(model,p)
   raw_u=2*(Kc@rc)/float(tg.C.f@tg.C.f);raw_full=np.zeros(tg.C.n);raw_full[tg.C.free]=raw_u
   parts=torch.autograd.grad(ucT,list(model.parameters()),grad_outputs=tg.T(raw_full));graw=torch.cat([x.detach().reshape(-1) for x in parts])
   raw_by[sh].append(graw);goal_by[sh].append(gt)
   if j%15==0:print('TRAIN',seed,j,flush=True)
  rawg={s:torch.stack(raw_by[s]).mean(0) for s in range(3)}
  goalg={s:torch.stack(goal_by[s]).mean(0) for s in range(3)}
  unit=lambda x:x/x.norm().clamp_min(1e-30)
  # Geometry-conditioned control: raw target for ellipse/superellipse; tangent goal for twin inclusions.
  gh=(unit(rawg[0])+unit(rawg[1])+unit(goalg[2]))/3
  # Conservative version: keep raw dominant for twin and add 0.25 tangent-goal component.
  c2=float(torch.dot(rawg[2],goalg[2])/(rawg[2].norm()*goalg[2].norm()))
  omega=max(.25,min(1.,.1-c2))
  ghc=(unit(rawg[0])+unit(rawg[1])+unit(rawg[2]+omega*goalg[2]))/3
  allraw=torch.stack([*raw_by[0],*raw_by[1],*raw_by[2]]).mean(0)
  allgoal=torch.stack([*goal_by[0],*goal_by[1],*goal_by[2]]).mean(0)
  dirs={'RawAll':-unit(allraw),'GoalAll':-unit(allgoal),'GeoHybrid':-unit(gh),'GeoHybridCompatible':-unit(ghc)}
  grows.append(dict(seed=seed,cos_twin=float(c2),omega_twin=omega,cos_raw_goal_all=float(torch.dot(allraw,allgoal)/(allraw.norm()*allgoal.norm())),grad_cpu_s=time.process_time()-t0))
  for case,sh,p in cases:
   Z,w,tauh=refs[case];beta,_,_,_,_,_,sc,_=tg.project(model,p);meanq=float(tg.C.qfield(p).mean())
   _,g=tg.net_output(model,p,Z,meanq,True);_,G=basis_grad(Z,p,mode='signed',width=.75)
   tau0=stresses(beta[0]*g.detach().numpy()+np.einsum('k,knc->nc',beta[1:],G/sc[1:,None,None]))
   e0=p2g.tg_weighted_norm(tau0-tauh,w)/max(p2g.tg_weighted_norm(tauh,w),1e-30)
   for name,d in dirs.items():
    for h in [.001,.005]:
     vector_to_parameters((base+h*d).clone(),model.parameters());beta1,_,_,_,_,_,sc1,_=tg.project(model,p)
     _,g1=tg.net_output(model,p,Z,meanq,True);_,G1=basis_grad(Z,p,mode='signed',width=.75)
     tau1=stresses(beta1[0]*g1.detach().numpy()+np.einsum('k,knc->nc',beta1[1:],G1/sc1[1:,None,None]))
     e1=p2g.tg_weighted_norm(tau1-tauh,w)/max(p2g.tg_weighted_norm(tauh,w),1e-30)
     allrows.append(dict(seed=seed,case=case,shape=sh,method=name,h=h,stress_before=e0,stress_after=e1,delta_pp=100*(e1-e0)))
   vector_to_parameters(base.clone(),model.parameters())
  print('SEED_DONE',seed,flush=True)
 pd.DataFrame(grows).to_csv(OUT/'gradient_summary.csv',index=False);pd.DataFrame(allrows).to_csv(OUT/'ood_direction_trials.csv',index=False)
 print('DONE',OUT,flush=True)
if __name__=='__main__':main()
