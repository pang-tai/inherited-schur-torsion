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
OUT=Path(__file__).resolve().parents[1]/'results'/'InterfaceKAN_P2Goal_HighTail_20261124_results';OUT.mkdir(exist_ok=True)
SEEDS=[115,116,117]

def main():
 ds=np.load(tg.SRC/'geometry_dataset.npz');trainp=ds['train_p']
 # Parameter-only high-end rule, fixed before OOD evaluation: top 10 per geometry by normalized contrast + normalized lambda.
 high_ids=[];scores=[]
 for sh in range(3):
  ids=np.where(trainp[:,6]==sh)[0]
  x=trainp[ids,3];l=trainp[ids,4]
  score=(x-x.min())/max(x.max()-x.min(),1e-12)+(l-l.min())/max(l.max()-l.min(),1e-12)
  order=ids[np.argsort(score)[-10:]]
  high_ids.extend(order.tolist())
  for ii in order:scores.append(dict(train_idx=int(ii),shape=sh,contrast=trainp[ii,3],lambda_=trainp[ii,4],score=float(score[np.where(ids==ii)[0][0]])))
 high_ids=np.array(sorted(high_ids),int)
 pd.DataFrame(scores).to_csv(OUT/'high30_selection.csv',index=False)
 cases=[]
 for sh in range(3):
  for j,p in enumerate(tg.gs.generate(4,sh,20261129+971*sh,OOD=True)):
   cases.append((f'g{sh}_{j}',sh,p))
 refs={}
 for case,sh,p in cases:
  Z,side,iface,dist,w=tg.probes_and_weights(p);P2=MultiCurvedP2(p,24,2);u,st=P2.solve(rtol=2e-9);_,g=P2.value_gradient(u,Z);refs[case]=(Z,w,stresses(g))
 allrows=[];grows=[]
 for seed in SEEDS:
  model=tg.gs.DualKAN().double();model.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt',map_location='cpu',weights_only=True));model.eval();base=parameters_to_vector(model.parameters()).detach().clone()
  gr0=[];gr1=[];h0=[];h1=[];shape_grads={}
  t0=time.process_time()
  for j,p in enumerate(trainp):
   Z,_,_,_,w=tg.probes_and_weights(p);P2=MultiCurvedP2(p,12,1);S=p2tt.p2_stress_matrix(P2,Z)
   eta,gt,info=p2g.p2_goal_value_and_grad(model,p,P2,Z,S,w)
   beta,Ac,ucT,qc,Kc,rc,sc,proj=tg.project(model,p)
   raw_u=2*(Kc@rc)/float(tg.C.f@tg.C.f);raw_full=np.zeros(tg.C.n);raw_full[tg.C.free]=raw_u
   parts=torch.autograd.grad(ucT,list(model.parameters()),grad_outputs=tg.T(raw_full));graw=torch.cat([x.detach().reshape(-1) for x in parts])
   gr0.append(graw);gr1.append(gt)
   if j in high_ids:h0.append(graw);h1.append(gt)
   shape_grads.setdefault(int(p[6]),[[],[]]);shape_grads[int(p[6])][0].append(graw);shape_grads[int(p[6])][1].append(gt)
   if j%15==0:print('TRAIN',seed,j,flush=True)
  g0all=torch.stack(gr0).mean(0);g1all=torch.stack(gr1).mean(0)
  g0high=torch.stack(h0).mean(0);g1high=torch.stack(h1).mean(0)
  c=float(torch.dot(g0high,g1high)/(g0high.norm()*g1high.norm()));omega=max(.25,min(1.,.1-c))
  dirs={'Raw_all90':-g0all/g0all.norm(),'Goal_all90':-g1all/g1all.norm(),
        'Raw_high30':-g0high/g0high.norm(),'Goal_high30':-g1high/g1high.norm(),
        'Compatible_high30':-(g0high/g0high.norm()+omega*g1high/g1high.norm())/(g0high/g0high.norm()+omega*g1high/g1high.norm()).norm()}
  grows.append(dict(seed=seed,high_cos=c,high_omega=omega,all_cos=float(torch.dot(g0all,g1all)/(g0all.norm()*g1all.norm())),
      all_goal_norm=float(g1all.norm()),high_goal_norm=float(g1high.norm()),grad_cpu_s=time.process_time()-t0))
  for case,sh,p in cases:
   Z,w,tauh=refs[case];beta,Ac,ucT,qc,Kc,rc,sc,proj=tg.project(model,p);meanq=float(tg.C.qfield(p).mean())
   _,g=tg.net_output(model,p,Z,meanq,True);_,G=basis_grad(Z,p,mode='signed',width=.75)
   tau0=stresses(beta[0]*g.detach().numpy()+np.einsum('k,knc->nc',beta[1:],G/sc[1:,None,None]))
   e0=p2g.tg_weighted_norm(tau0-tauh,w)/max(p2g.tg_weighted_norm(tauh,w),1e-30)
   for name,d in dirs.items():
    for step in [.001,.005]:
     vector_to_parameters((base+step*d).clone(),model.parameters());beta1,_,_,_,_,_,sc1,_=tg.project(model,p)
     _,g1=tg.net_output(model,p,Z,meanq,True);_,G1=basis_grad(Z,p,mode='signed',width=.75)
     tau1=stresses(beta1[0]*g1.detach().numpy()+np.einsum('k,knc->nc',beta1[1:],G1/sc1[1:,None,None]))
     e1=p2g.tg_weighted_norm(tau1-tauh,w)/max(p2g.tg_weighted_norm(tauh,w),1e-30)
     allrows.append(dict(seed=seed,case=case,shape=sh,method=name,h=step,stress_before=e0,stress_after=e1,delta_pp=100*(e1-e0)))
   vector_to_parameters(base.clone(),model.parameters())
  print('SEED_DONE',seed,flush=True)
 pd.DataFrame(grows).to_csv(OUT/'gradient_summary.csv',index=False)
 pd.DataFrame(allrows).to_csv(OUT/'ood_direction_trials.csv',index=False)
 print('DONE',OUT,flush=True)
if __name__=='__main__':main()
