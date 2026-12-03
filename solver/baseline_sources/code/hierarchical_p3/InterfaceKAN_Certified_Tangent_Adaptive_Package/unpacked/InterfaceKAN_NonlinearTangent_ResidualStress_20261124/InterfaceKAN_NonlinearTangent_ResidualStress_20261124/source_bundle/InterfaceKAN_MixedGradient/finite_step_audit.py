from mixed_audit import *
rows=[];refs=[]
for seed in SEEDS:
 model=m.load_model('weakPINN_checkpoint',seed).double();model.eval();base=parameters_to_vector(model.parameters()).detach().clone();raw=Raw(model)
 for pi,idx in enumerate(POOLS):
  setv(model,base);cs=[Case(TRAIN[j]) for j in idx];g0,_=raw.grad(model,idx);gg=[fast_grad(c,model)[0] for c in cs];g1=torch.stack(gg).mean(0);gt=torch.stack(gg[-2:]).mean(0);dirs,_,_=make_dirs(g0,g1);dirs['twin_compatible']=make_dirs(g0,gt)[0]['compatible'];starts=[c.values(model,False) for c in cs]
  for h in [.001,.005]:
   for nm in ['raw','compatible','mix1','twin_compatible']:
    setv(model,base+h*dirs[nm]);ends=[c.values(model,False) for c in cs];row=dict(seed=seed,pool=pi,h=h,method=nm)
    for k in ['raw','post']:
     for tag,ii in [('all',range(6)),('twin',range(4,6))]:
      a=np.mean([starts[i][k] for i in ii]);b=np.mean([ends[i][k] for i in ii]);row[f'{k}_{tag}_before']=a;row[f'{k}_{tag}_after']=b;row[f'{k}_{tag}_relchange']=(b-a)/a
    rows.append(row)
  print(seed,pi,flush=True)
pd.DataFrame(rows).to_csv(OUT/'finite_training_steps.csv',index=False)
