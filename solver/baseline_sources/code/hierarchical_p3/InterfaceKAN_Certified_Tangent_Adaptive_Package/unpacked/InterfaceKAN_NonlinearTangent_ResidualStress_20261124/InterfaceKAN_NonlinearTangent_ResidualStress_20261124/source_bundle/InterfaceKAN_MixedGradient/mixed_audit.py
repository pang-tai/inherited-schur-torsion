from implicit_audit import *
from audit_fast import fast_grad
import json
OUT=Path(__file__).parent/'mixed_results';OUT.mkdir(exist_ok=True)
SEEDS=[112,113,114]; OOD_SEED=20261124731; POOLS=[np.r_[4:6,34:36,64:66],np.r_[12:14,42:44,72:74]]
DS=np.load(m.SRC/'geometry_dataset.npz'); TRAIN=DS['train_p']; DSPL={k:(DS[k+'_p'],DS[k+'_u']) for k in ['train','val']}
class Raw:
 def __init__(self,model):
  self.dtype=next(model.parameters()).dtype; T=lambda a:torch.as_tensor(a,dtype=self.dtype)
  self.x=T(xy(C));self.p=T(TRAIN);self.q=T(np.array([C.qfield(p) for p in TRAIN]));self.mean=self.q.mean((1,2));self.e=torch.tensor(C.elem);self.D=T(C.D);self.w=T(C.w);self.fel=T(C.fel);self.free=torch.tensor(C.free);self.norm=float(C.f@C.f)
 def loss(self,model,ids):
  ids=np.asarray(ids);n=len(self.x);b=len(ids);u=model(self.x.repeat(b,1),self.p[ids].repeat_interleave(n,0),self.mean[ids].repeat_interleave(n)).reshape(b,n)
  grad=torch.einsum('bec,qcd->beqd',u[:,self.e],self.D);rho=(grad.square().sum(-1)+1e-22).sqrt();q=self.q[ids];flux=(q+self.p[ids,4,None,None]*q.square()*rho)[...,None]*grad
  loc=torch.einsum('q,beqd,qcd->bec',self.w,flux,self.D)-self.fel
  force=torch.zeros((b,C.n),dtype=self.dtype).scatter_add(1,self.e.ravel().expand(b,-1),loc.reshape(b,-1))[:,self.free]
  return force.square().sum(1).mean()/self.norm
 def grad(self,model,ids):
  t=time.process_time();l=self.loss(model,ids);g=torch.cat([v.detach().ravel() for v in torch.autograd.grad(l,model.parameters())]);return g,time.process_time()-t
 def step(self,model,opt,ids):
  opt.zero_grad(set_to_none=True);self.loss(model,ids).backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
def unit(g):return g/g.norm().clamp_min(1e-30)
def cosine(a,b):return float(unit(a)@unit(b))
def make_dirs(g0,g1):
 a,b=unit(g0),unit(g1);c=float(a@b);t=max(.25,min(1.,.1-c))
 return {'raw':-a,'implicit':-b,'mix025':-unit(a+.25*b),'mix1':-unit(a+b),'compatible':-unit(a+t*b)},t,c

def main():
 protocol=dict(seeds=SEEDS,train_pools=[x.tolist() for x in POOLS],ood_seed=OOD_SEED,ood_count=12,steps=[.001,.005],directions=['raw','implicit','mix025','mix1','compatible','twin_compatible'],stale_steps=[0,10,30],note='Fixed candidates; original Adam only for checkpoints and staleness trajectory. No mixed Adam training. All stress diagnostics developmental.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));rows=[];compat=[];cost=[];stale=[];meta=[];cases=[]
 for shape in range(3):
  for i,p in enumerate(m.gs.generate(4,shape,OOD_SEED+971*shape,OOD=True)):
   c=Case(p,True);cases.append((shape,i,c));meta.append(dict(shape=shape,case=i,**{f'p{j}':v for j,v in enumerate(p)},p2_relres=c.refres));print('ref',shape,i,flush=True)
 pd.DataFrame(meta).to_csv(OUT/'cases.csv',index=False)
 for seed in SEEDS:
  model,tr,log=m.gs.train(C,DSPL,'KAN_weakPINN',seed,steps=1100,lr=.002,batch_fields=4);pd.DataFrame(log).to_csv(OUT/f'baseline_curve_{seed}.csv',index=False);(OUT/f'baseline_{seed}.json').write_text(json.dumps(tr,indent=2));model=model.double();model.eval();base=parameters_to_vector(model.parameters()).detach().clone();raw=Raw(model)
  starts=[c.values(model) for _,_,c in cases];traincases={j:Case(TRAIN[j]) for j in np.concatenate(POOLS)}
  for pi,idx in enumerate(POOLS):
   setv(model,base);g0,t0=raw.grad(model,idx);g1s=[];ts=[]
   for j in idx:
    g,t=fast_grad(traincases[j],model);g1s.append(g);ts.append(t['fast_s'])
   g1=torch.stack(g1s).mean(0);gt=torch.stack(g1s[-2:]).mean(0);dirs,t,c=make_dirs(g0,g1);dt,tt,ct=make_dirs(g0,gt);dirs['twin_compatible']=dt['compatible']
   for name,d in dirs.items():
    compat.append(dict(seed=seed,pool=pi,method=name,cos_raw_implicit=c,cos_raw_twin=ct,mix_weight=tt if name=='twin_compatible' else (t if name=='compatible' else (.25 if name=='mix025' else (1 if name=='mix1' else np.nan))),raw_slope=float(unit(g0)@d),implicit_slope=float(unit(g1)@d),twin_slope=float(unit(gt)@d)))
   for shape in range(3):
    gg,_=raw.grad(model,idx[2*shape:2*shape+2]);gi=torch.stack(g1s[2*shape:2*shape+2]).mean(0);compat.append(dict(seed=seed,pool=pi,method=f'geometry_{shape}',cos_raw_implicit=cosine(gg,gi),cos_raw_twin=cosine(gg,gt)))
   r4=[raw.grad(model,idx[:4])[1] for _ in range(3)];cost.append(dict(seed=seed,pool=pi,raw6_s=t0,raw4_s=np.median(r4),implicit6_s=sum(ts),implicit2_s=sum(ts[-2:]),raw_norm=float(g0.norm()),implicit_norm=float(g1.norm()),twin_norm=float(gt.norm())))
   pd.DataFrame(compat).to_csv(OUT/'compatibility.csv',index=False);pd.DataFrame(cost).to_csv(OUT/'cost.csv',index=False)
   for name,d in dirs.items():
    for h in [.001,.005]:
     setv(model,base+h*d)
     for (shape,i,cse),start in zip(cases,starts):
      end=cse.values(model);rows.append(dict(seed=seed,pool=pi,shape=shape,case=i,method=name,h=h,**{f'{k}_before':start[k] for k in ['raw','post','post_global','stress','stress_all']},**{f'{k}_after':end[k] for k in ['raw','post','post_global','stress','stress_all']}))
    print('direction',seed,pi,name,flush=True);pd.DataFrame(rows).to_csv(OUT/'directions.csv',index=False)
  setv(model,base);opt=torch.optim.Adam(model.parameters(),lr=.002);rng=np.random.default_rng(9221+seed);idx=POOLS[0];cache=None
  for step in range(31):
   if step in [0,10,30]:
    g0,_=raw.grad(model,idx);gg=[fast_grad(traincases[j],model)[0] for j in idx];g1=torch.stack(gg).mean(0)
    if cache is None:cache=g1.clone()
    d,_,_=make_dirs(g0,g1);dc,_,_=make_dirs(g0,cache);v=parameters_to_vector(model.parameters()).detach().clone();ss=[c.values(model) for _,_,c in cases]
    for nm,dd in [('raw',d['raw']),('fresh',d['compatible']),('cached',dc['compatible'])]:
     setv(model,v+.005*dd)
     for (shape,i,cse),start in zip(cases,ss):
      e=cse.values(model);stale.append(dict(seed=seed,step=step,shape=shape,case=i,method=nm,cos_cached=cosine(cache,g1),raw_slope=float(unit(g0)@dd),true_implicit_slope=float(unit(g1)@dd),stress_before=start['stress'],stress_after=e['stress'],stress_all_before=start['stress_all'],stress_all_after=e['stress_all']))
    setv(model,v);pd.DataFrame(stale).to_csv(OUT/'staleness.csv',index=False);print('staleness',seed,step,flush=True)
   if step<30:raw.step(model,opt,rng.integers(0,90,4))
 print('DONE',flush=True)
if __name__=='__main__':main()
