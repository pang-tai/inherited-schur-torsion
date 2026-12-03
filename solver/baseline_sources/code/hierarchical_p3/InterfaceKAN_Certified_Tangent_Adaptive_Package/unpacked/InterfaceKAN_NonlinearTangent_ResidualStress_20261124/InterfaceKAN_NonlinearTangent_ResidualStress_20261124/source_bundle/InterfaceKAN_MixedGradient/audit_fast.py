from implicit_audit import *
# Fine nodal residual and tangent action, no global fine Hessian assembly.
def residual_and_action(M,u,q,lam,w):
 def tograd(v):
  full=np.zeros(M.n);full[M.free]=v
  return np.einsum('ei,qic->eqc',full[M.elem],M.D)
 def assemble(flux,load=False):
  local=np.einsum('q,eqc,qic->ei',M.w,flux,M.D)
  if load:local-=M.fel
  return np.bincount(M.index[M.index>=0],weights=local[M.index>=0],minlength=len(M.free))
 g=tograd(u);r=np.linalg.norm(g,axis=2);s=q+lam*q*q*r
 rf=assemble(s[...,None]*g,True);d=tograd(w*rf)
 # H(v) d = s d + lam q^2 / |g| (g dot d) g, with zero limit
 hd=s[...,None]*d+(lam*q*q/np.maximum(r,1e-14)*np.sum(g*d,axis=2))[...,None]*g
 return rf,2*assemble(hd)
def fast_grad(c,model):
 t0=time.process_time();params=list(model.parameters());ucT=c.net(model,c.xc)[C.free];ufT=c.net(model,c.xf)[F.free];uc=ucT.detach().numpy();uf=ufT.detach().numpy();t1=time.process_time();A,a,r,H,K,stat,cond,it=c.projection(uc);t2=time.process_time();B=np.column_stack([uf,c.bf]);w=c.mask.astype(float)*len(F.free)/c.mask.sum()/(F.f@F.f);rf,v=residual_and_action(F,B@a,c.fq,c.lam,w);t3=time.process_time();rhs=B.T@v;z=np.linalg.solve(K,rhs);vc=-(z[0]*r+a[0]*(H@(A@z)));t4=time.process_time();gs=torch.autograd.grad((ucT,ufT),params,grad_outputs=(tensor(vc),tensor(a[0]*v)));t5=time.process_time()
 return torch.cat([g.detach().reshape(-1) for g in gs]),dict(fast_s=t5-t0,forward_s=t1-t0,projection_s=t2-t1,fine_action_s=t3-t2,adjoint_s=t4-t3,backward_s=t5-t4)
if __name__=='__main__':
 out=[];rows=[];checks=[];ds=np.load(m.SRC/'geometry_dataset.npz');train=ds['train_p'];idx=np.concatenate([np.where(train[:,6]==s)[0][2:4] for s in range(3)])
 # Repeat cost audit on same 9 materials, two models; no P2 construction here.
 for seed in [100,101]:
  model=m.load_model('weakPINN_checkpoint',seed).double();base=parameters_to_vector(model.parameters()).detach().clone();
  for shape in range(3):
   for i,p in enumerate(m.gs.generate(3,shape,seed=2026112409+shape*971,OOD=True)):
    c=Case(p);g,t=c.gradients(model);gf,tf=fast_grad(c,model); rel=float((gf-g['implicit']).norm()/g['implicit'].norm());assert rel<1e-9
    # Compare exact reduced solve with archived L-BFGS-B on identical double-precision neural nodal values.
    with torch.no_grad(): u=c.net(model,c.xc).numpy()
    A,a,r,H,K,stat,cond,it=c.projection(u[C.free]); coeff,info=m.fit_reduced(C,p,u,'signed',.75); bb=basis_grad(c.xc,p)[0].T[C.free];old=coeff[0]*u[C.free]+bb@coeff[1:];new=A@a
    eo,ro=C.residual(old,c.cq,c.lam);en,rn=C.residual(new,c.cq,c.lam)
    checks.append(dict(seed=seed,shape=shape,case=i,energy_diff=eo-en,field_rel_diff=np.linalg.norm(old-new)/np.linalg.norm(new),original_solver_success=info['success']))
    for j in range(3):
     _,tf=fast_grad(c,model);out.append(dict(seed=seed,shape=shape,case=i,repeat=j,gradient_relative_difference=rel,raw_s=t['raw_s'],original_implicit_s=t['implicit_s'],**tf))
  pd.DataFrame(out).to_csv(O/'fast_timing.csv',index=False);pd.DataFrame(checks).to_csv(O/'projection_equivalence.csv',index=False)
  # second training pool; compute fixed direction only, no P2 labels in gradient.
  gg=[]
  for j in idx:
   c=Case(train[j]);g,t=c.gradients(model);gg.append(g)
  dirs={k:-g/g.norm() for k in ['raw','implicit','frozen'] for g in [torch.stack([v[k] for v in gg]).mean(0)]}
  for shape in range(3):
   for i,p in enumerate(m.gs.generate(3,shape,seed=2026112409+shape*971,OOD=True)):
    c=Case(p,True);setv(model,base);start=c.values(model)
    for k,d in dirs.items():
     setv(model,base+.005*d);end=c.values(model);rows.append(dict(seed=seed,shape=shape,case=i,direction=k,h=.005,**{f'{k}_before':start[k] for k in ['raw','post','post_global','stress','stress_all']},**{f'{k}_after':end[k] for k in ['raw','post','post_global','stress','stress_all']}))
    print('batch2',seed,shape,i,flush=True)
    pd.DataFrame(rows).to_csv(O/'transfer_batch2.csv',index=False)
  print('seed done',seed,flush=True)
