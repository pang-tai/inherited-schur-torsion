"""Independent stress-band certification and local marking experiment."""
import os,time,importlib.util,json
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,torch
from scipy.sparse.linalg import splu
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from curved_quality import validate, stress_at, native_stress_matrix
ROOT=Path(__file__).resolve().parent

def load(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
ad=load('ad','prototype_adaptive_full.py');am=load('am','adaptive_mesh_prototype.py');tg=ad.tg;gs=ad.gs
from fitted_multigeometry_p2 import MultiCurvedP2
from evaluate_reference import stresses
from variational_basis import basis_grad
OUT=ROOT/'certified_results_dense';OUT.mkdir(exist_ok=True)
SEEDS=[115,116,117]; TOL=.005; DELTA=.10

def field(M,u):
 g=np.einsum('ei,ekic->ekc',M.values(u)[M.tri],M.D);return np.stack([g[:,:,1],-g[:,:,0]],axis=-1)
def mask(M,p):return ad.distance_to_interface(M.points.reshape(-1,2),p).reshape(M.weights.shape)<=DELTA
def norm(v,w):return float(np.sqrt(np.sum(w*np.sum(v*v,axis=-1))))
def init(model,p,M,beta,sc,mq):
 with torch.no_grad():u=tg.net_output(model,p,M.xy,mq,False).numpy()
 B,_=basis_grad(M.xy,p,mode='signed',width=.75);return (beta[0]*u+(B/sc[1:,None]).T@beta[1:])[M.free]
def stiffness(M):return splu(M.energy_grad_hessian(np.zeros(M.numfree),True)[2].tocsc())
def bound(M,r,fac):return np.sqrt(max(float(r@fac.solve(r)),0)/float(M.q.min()))
def solve_cert(M,u0,band):
 t=time.process_time();u=u0.copy();fac=stiffness(M);w=M.weights*band;ok=False
 for it in range(16):
  E,r=M.energy_grad_hessian(u);B=bound(M,r,fac);ns=norm(field(M,u),w);rel=B/(ns-B) if ns>B else np.inf
  if rel<=TOL:ok=True;break
  if it==15:break
  E,r,K=M.energy_grad_hessian(u,True);z=splu(K.tocsc()).solve(r);a=1.;s=float(r@z)
  for ls in range(25):
   En,_=M.energy_grad_hessian(u-a*z)
   if En<=E-1e-4*a*s+1e-15:break
   a*=.5
  else:break
  u-=a*z
 return u,dict(cert_B=B,cert_rel=rel,cert_pass=ok,iters=it,relres=float(np.linalg.norm(r)/np.linalg.norm(M.f)),solve_cpu=time.process_time()-t)
def valid_refine(p,md,score,nmark):
 # Geometry-only fallback. Drop least-priority marked cell until all quadrature Jacobians are positive.
 order=np.argsort(score)[::-1][:nmark]; rejects=0
 while len(order):
  try:
   A=validate(am.AdaptiveP2(p,am.refine_mesh(p,md,order)));return A,len(order),rejects
  except ValueError as ex:
   if 'inverted adaptive curved P2 element' not in str(ex):raise
   rejects+=1;order=order[:-1]
 return validate(am.AdaptiveP2(p,md)),0,rejects

def err(M,u,Z,w,ref):
 tau,_=stress_at(M,u,Z);return norm(tau-ref,w)/norm(ref,w)

def base_valid(p):
 for nt in [12,16,20,24,32,40,48]:
  try:
   md=am.base_mesh(p,nt,1);return md,validate(am.AdaptiveP2(p,md)),nt
  except ValueError as ex:
   if 'inverted' not in str(ex):raise
 raise RuntimeError('all base meshes invalid')
def uniform_valid(p,nt,red):
 for nt2 in [nt,nt+4,nt+8,nt+16,nt+24]:
  try:return validate(MultiCurvedP2(p,nt2,red)),nt2
  except ValueError as ex:
   if 'inverted' not in str(ex):raise
 raise RuntimeError('all uniform meshes invalid')
def main():
 torch.set_num_threads(1);models={}
 for s in SEEDS:
  model=gs.DualKAN().double();model.load_state_dict(torch.load(tg.SRC/'geometry_checkpoints'/f'KAN_weakPINN_{s}.pt',map_location='cpu',weights_only=True));model.eval();models[s]=model
 rows=[];certs=[];materials=[]
 for sh in range(3):
  for j,p in enumerate(gs.generate(6,sh,907241+1009*sh,OOD=True)):
   case=f'new_g{sh}_{j}';materials.append(dict(case=case,shape=sh,params=json.dumps(p.tolist())))
   t=time.process_time();md,M,ntbase=base_valid(p);b=mask(M,p);mesh=time.process_time()-t
   t=time.process_time();H,nth=uniform_valid(p,24,2);uh,stH=H.solve(rtol=2e-9);high=time.process_time()-t
   # Finer independent P2 reference and a common dense physical evaluation quadrature.
   t=time.process_time();F,nthf=uniform_valid(p,32,2);uf,stF=F.solve(rtol=2e-9);finecpu=time.process_time()-t
   bf=mask(F,p);Z=F.points[bf];w=F.weights[bf];ref=field(F,uf)[bf];ref24,nrepair=stress_at(H,uh,Z);refdiff=norm(ref24-ref,w)/norm(ref,w)
   Zp,side,iface,dist,wp=tg.probes_and_weights(p);refp,nrepairp=stress_at(F,uf,Zp); ref24p,_=stress_at(H,uh,Zp);refdiffp=norm(ref24p-refp,wp)/norm(refp,wp)
   t=time.process_time();us,st=M.solve(rtol=2e-9);low_full=time.process_time()-t+mesh
   w0=M.weights*b; t=time.process_time();fac=stiffness(M);factime=time.process_time()-t;base=dict(case=case,shape=sh,high_cpu=high,high_relres=stH['relres'],base_ntheta=ntbase,high_ntheta=nth,ref_band_relocated=nrepair,ref_probe_relocated=nrepairp,fine_ntheta=nthf,fine_cpu=finecpu,fine_relres=stF['relres'],ref_band_24_32=refdiff,ref_probe_24_32=refdiffp)
   def append(M,v,name,seed,cpu,**extra):
    tb=time.process_time();ep=err(M,v,Zp,wp,refp);epcpu=time.process_time()-tb
    rows.append(dict(**base,seed=seed,method=name,dof=M.numfree,band=err(M,v,Z,w,ref),probe=ep,cpu=cpu,probe_cpu=epcpu,online_cpu=cpu+epcpu,whole_min_det=M.whole_min_det,band_relocated=stress_at(M,v,Z)[1],probe_relocated=stress_at(M,v,Zp)[1],**extra))
   append(M,us,'DirectLow',-1,low_full,relres=st['relres'])
   t=time.process_time();U,ntu=uniform_valid(p,24 if sh==2 else 28,1);uu,stu=U.solve(rtol=2e-9);unif=time.process_time()-t
   append(U,uu,'DirectUniform',-1,unif,relres=stu['relres'])
   t=time.process_time();dc=ad.distance_to_interface(M.p1.xy[M.p1.tri].mean(axis=1),p);nmark=int(np.ceil(.10*M.elements));A,nkeep,rejects=valid_refine(p,md,-dc,nmark);ua,sa=A.solve(rtol=2e-9);direct_a=time.process_time()-t+mesh
   append(A,ua,'DirectInterface',-1,direct_a,relres=sa['relres'],marked=nkeep,rejected=rejects)
   for seed,model in models.items():
    t=time.process_time();beta,sc,pr=ad.get_alpha(model,p);mq=float(tg.C.qfield(p).mean());u0=init(model,p,M,beta,sc,mq);basecpu=time.process_time()-t+mesh
    t=time.process_time();E,r,K=M.energy_grad_hessian(u0,True);z=splu(K.tocsc()).solve(r);u1=u0-z;eta=norm(field(M,z),w0);_,r1=M.energy_grad_hessian(u1);B=bound(M,r1,fac);estcpu=time.process_time()-t+factime
    true=norm(field(M,u0-us),w0);remaining=norm(field(M,u1-us),w0)
    density=np.sum(w0*np.sum(field(M,z)**2,axis=2),axis=1);true_density=np.sum(w0*np.sum(field(M,u0-us)**2,axis=2),axis=1)
    t=time.process_time();S=native_stress_matrix(M,b);gi=ad.goal_indicator_fast(M,u0,S,M.weights[b]);dwrtime=time.process_time()-t
    active=b.any(axis=1);top=np.argsort(density)[-int(np.ceil(.1*M.elements)):];frac=float(true_density[top].sum()/max(true_density.sum(),1e-30)); cap=float(density[top].sum()/max(density.sum(),1e-30));lb=(max(0,np.sqrt(cap)*eta-B)/(eta+B))**2
    certs.append(dict(case=case,shape=sh,seed=seed,dof=M.numfree,true=true,eta=eta,B=B,remaining=remaining,eff=eta/max(true,1e-30),bound_ratio=B/max(remaining,1e-30),covered=remaining<=B+1e-11,lower=max(0,eta-B),upper=eta+B,initial_covered=max(0,eta-B)<=true+1e-11 and true<=eta+B+1e-11,energy_before=E,energy_after=M.energy_grad_hessian(u1)[0],density_identity=abs(density.sum()-eta**2),corr_density=spearmanr(density[active],true_density[active]).statistic,corr_dwr=spearmanr(np.abs(gi['c'])[active],true_density[active]).statistic,marked_true_fraction=frac,marked_est_fraction=cap,capture_lower=lb))
    append(M,u0,'KAN16_P2',seed,basecpu);append(M,u1,'OneNewton',seed,basecpu+estcpu)
    v,scert=solve_cert(M,u0,b);same=norm(field(M,v-us),w0)/norm(field(M,us),w0)
    append(M,v,'CertifiedLow',seed,basecpu+scert['solve_cpu'],true_same_rel=same,**scert)
    nmark=int(np.ceil(.10*M.elements));dc=ad.distance_to_interface(M.p1.xy[M.p1.tri].mean(axis=1),p)
    for name,score,extra in [('Density',density,estcpu),('DWR_band',np.where(b.any(axis=1),np.abs(gi['c']),-np.inf),dwrtime),('Interface',-dc,0.)]:
     t=time.process_time();A,nkeep,rejects=valid_refine(p,md,score,nmark);ba=mask(A,p);v0=init(model,p,A,beta,sc,mq);prep=time.process_time()-t
     v,sta=solve_cert(A,v0,ba);append(A,v,name,seed,basecpu+extra+prep+sta['solve_cpu'],marked=nkeep,rejected=rejects,**sta)
   pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False);pd.DataFrame(certs).to_csv(OUT/'certificates.csv',index=False);pd.DataFrame(materials).to_csv(OUT/'materials.csv',index=False)
   print(case,'high CPU',round(high,3),'ref relres',stH['relres'],flush=True)
 print(pd.DataFrame(rows).groupby('method')[['dof','band','probe','cpu','iters']].mean().to_string(),flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
