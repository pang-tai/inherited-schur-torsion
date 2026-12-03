import os,sys,time,math,json
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd,torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr,rankdata
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'source/InterfaceKAN_Matched_Geometry_Study_20261024'
P2SRC=ROOT/'p2_source'
CP2=SRC/'legacy/InterfaceKAN_Research/dependencies/Interface_KAN_P2_Optimized_20261024'
sys.path.insert(0,str(SRC));sys.path.insert(0,str(P2SRC));sys.path.insert(0,str(CP2));sys.path.insert(0,str(CP2.parent/'Interface_KAN_LocalProjection_20261024/Interface_KAN_Verified_Stress'))
import geometry_study as gs
from geometry_fem import CutQ1,level_np
from fitted_multigeometry_p2 import MultiCurvedP2,_geometry
from evaluate_reference import stresses
from variational_basis import fit_reduced,corrected

torch.set_num_threads(1)
OUT=ROOT/'results_directional_fresh';OUT.mkdir(exist_ok=True)
MCOARSE=CutQ1(17,13,nsub=2)
MFINE=CutQ1(33,25,nsub=2)
BAND=1.0/6.0
METHODS=['weakPINN_checkpoint','mean_adam_5s','geo_stoch_R10']
SEEDS=[100,101]

def load_model(method,seed):
    model=gs.DualKAN()
    if method=='weakPINN_checkpoint': ck=SRC/'geometry_checkpoints'/f'KAN_weakPINN_{seed}.pt'
    elif method=='mean_adam_5s': ck=ROOT/'checkpoints'/f'mean_adam_seed{seed}.pt'
    elif method=='geo_stoch_R10': ck=ROOT/'checkpoints'/f'geo_stoch_R10_seed{seed}.pt'
    else: raise ValueError(method)
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));model.eval()
    assert gs.parameters(model)==7191
    return model

def boundary_geometry(p, ntheta=1024):
    curves=_geometry(p,ntheta)
    allpts=[]; allif=[]; allnorm=[]; allsector=[]
    for k,line in enumerate(curves):
        hh=1e-6
        gf=np.column_stack([
            (level_np(line[:,0]+hh,line[:,1],p)-level_np(line[:,0]-hh,line[:,1],p))/(2*hh),
            (level_np(line[:,0],line[:,1]+hh,p)-level_np(line[:,0],line[:,1]-hh,p))/(2*hh)])
        nn=gf/np.maximum(np.linalg.norm(gf,axis=1)[:,None],1e-14)
        for n in nn:
            if int(round(p[6]))==2:
                if (k==0 and n[0]>.5) or (k==1 and n[0]<-.5): sec='gap_facing'
                elif (k==0 and n[0]<-.5) or (k==1 and n[0]>.5): sec='outer_facing'
                else: sec='side_arc'
            else:
                # Four equal angular sectors, indexed by the nearest cardinal normal.
                if abs(n[0])>=abs(n[1]): sec='east' if n[0]>=0 else 'west'
                else: sec='north' if n[1]>=0 else 'south'
            allsector.append(sec)
        allpts.append(line);allif.extend([k]*len(line));allnorm.append(nn)
    pts=np.vstack(allpts);return pts,np.asarray(allif,int),np.vstack(allnorm),np.asarray(allsector,object),curves

def residual_vector(model,p,M):
    nodes=np.column_stack([M.X.ravel(),M.Y.ravel()]).astype(np.float32)
    z=torch.tensor(nodes,dtype=torch.float32)
    pp=torch.tensor(np.repeat(np.asarray(p,dtype=np.float32)[None,:],len(nodes),axis=0),dtype=torch.float32)
    mm=torch.full((len(nodes),),float(M.qfield(p).mean()),dtype=torch.float32)
    with torch.no_grad(): u=model(z,pp,mm)
    ue=u[torch.tensor(M.elem,dtype=torch.long)]
    DB=torch.tensor(M.D,dtype=torch.float32);WW=torch.tensor(M.w,dtype=torch.float32)
    grad=torch.einsum('ei,qid->eqd',ue,DB)
    rho=torch.sqrt(grad.square().sum(dim=-1)+1e-22)
    qq=torch.tensor(M.qfield(p),dtype=torch.float32);lam=float(p[4])
    flux=(qq+lam*qq.square()*rho)[...,None]*grad
    local=torch.einsum('q,eqd,qid->ei',WW,flux,DB)-torch.tensor(M.fel,dtype=torch.float32)
    el=torch.tensor(M.elem,dtype=torch.long).reshape(-1)
    force=torch.zeros(M.n,dtype=torch.float32).scatter_add_(0,el,local.reshape(-1))
    free=torch.tensor(M.free,dtype=torch.long)
    r=force[free]*math.sqrt(2.0/float(M.f@M.f))
    return nodes[M.free],r.detach().cpu().numpy().astype(float)

def assign_residual_groups(p,xy,r,band):
    bpts,bif,bnorm,bsec,curves=boundary_geometry(p,1024)
    dist,idx=cKDTree(bpts).query(xy,k=1)
    iface=bif[idx];norm=bnorm[idx];sector=bsec[idx]
    ph=level_np(xy[:,0],xy[:,1],p)
    side=np.where(ph<0,'inclusion','matrix')
    keep=dist<=band
    d=pd.DataFrame({'dist':dist[keep],'interface_id':iface[keep],'side':side[keep],
                    'sector':sector[keep],'r':r[keep]})
    rows=[]
    for (ii,ss,sec),g in d.groupby(['interface_id','side','sector'],sort=True):
        rv=g.r.to_numpy();energy=.5*float(np.dot(rv,rv));rms=float(np.sqrt(np.mean(rv*rv)))
        rows.append({'interface_id':int(ii),'side':str(ss),'sector':str(sec),'band':float(band),
                     'n_residual_dofs':int(len(rv)),'residual_rms':rms,
                     'residual_energy':energy,'residual_energy_per_dof':energy/len(rv),
                     'band_energy_share':energy/max(.5*float(np.dot(r[keep],r[keep])),1e-30),
                     'residual_total':.5*float(np.dot(r,r))})
    return rows,{'band_nodes':int(keep.sum()),'all_free_nodes':int(len(r)),
                 'band_dof_fraction':float(keep.mean()),'boundary_samples':len(bpts)}

def make_probes(p, ntheta=96, distances=(.014,.028)):
    bpts,bif,bnorm,bsec,curves=boundary_geometry(p,ntheta)
    z=[];side=[];iface=[];sector=[];distarr=[]
    off=0
    for k,line in enumerate(curves):
        n=bnorm[off:off+len(line)];sec=bsec[off:off+len(line)];off+=len(line)
        for sgn in (-1,1):
            for dd in distances:
                test=line+sgn*dd*n
                ph=level_np(test[:,0],test[:,1],p)
                valid=(ph*sgn>0)&(np.max(np.abs(test),axis=1)<.97)
                z.extend(test[valid]);side.extend([('inclusion' if sgn<0 else 'matrix')]*int(valid.sum()))
                iface.extend([k]*int(valid.sum()));sector.extend(sec[valid]);distarr.extend([dd]*int(valid.sum()))
    return np.asarray(z,float),np.asarray(side,object),np.asarray(iface,int),np.asarray(sector,object),np.asarray(distarr,float)

def build_cases():
    # Use only the fresh diagnostic cohort for this directional analysis.
    # The archived cohort is retained for prior global diagnostics, but is not
    # mixed into the present confirmatory-style directional comparison.
    cases=[]
    for shape in range(3):
        for j,p in enumerate(gs.generate(6,shape,seed=20261125+shape*971,OOD=True)):
            cases.append((f'fresh_diag_g{shape}_c{j:02d}','fresh_diagnostic',np.asarray(p,float)))
    return cases

def p2_and_local_stress(model,p,Mproj):
    ref=MultiCurvedP2(p,24,2);u,stat=ref.solve(rtol=2e-9)
    Z,side,iface,sector,dd=make_probes(p,96,(.014,.028))
    _,gref=ref.value_gradient(u,Z);tau_ref=stresses(gref)
    coarse=np.column_stack([Mproj.X.ravel(),Mproj.Y.ravel()]);meanq=float(Mproj.qfield(p).mean())
    pred0,_=gs.eval_pred(model,p,coarse,meanq)
    coeff,pm=fit_reduced(Mproj,p,pred0,'signed',.75)
    up,gp=gs.eval_pred(model,p,Z,meanq)
    _,gcor=corrected(Z,p,up,gp,coeff,'signed',.75)
    tau_pred=stresses(gcor)
    rows=[]
    for (ii,ss,sec,distv) in sorted(set(zip(iface.tolist(),side.tolist(),sector.tolist(),dd.tolist()))):
        mask=(iface==ii)&(side==ss)&(sector==sec)&np.isclose(dd,distv)
        if int(mask.sum())<4: continue
        err=float(np.linalg.norm(tau_pred[mask]-tau_ref[mask])/max(np.linalg.norm(tau_ref[mask]),1e-30))
        rows.append({'interface_id':int(ii),'side':str(ss),'sector':str(sec),'distance':float(distv),
                     'n_stress_probes':int(mask.sum()),'local_stress_error':err,
                     'stress_ref_norm':float(np.linalg.norm(tau_ref[mask]))})
    return rows,{'p2_relres':float(stat['relres']),'p2_iters':int(stat['iters']),
                 'p2_seconds':float(stat['seconds']),'projection_s':float(pm['time_s'])}

def run():
    cases=build_cases();allres=[];allstress=[];metarows=[]
    t0=time.perf_counter()
    for ic,(case,cohort,p) in enumerate(cases):
        print('CASE',ic+1,'/',len(cases),case,flush=True)
        # independent curved P2 solve for local stress reference
        ref=MultiCurvedP2(p,24,2);u,stat=ref.solve(rtol=2e-9)
        Z,side,iface,sector,dd=make_probes(p,96,(.014,.028))
        _,gref=ref.value_gradient(u,Z);tau_ref=stresses(gref)
        metarows.append({'case':case,'cohort':cohort,'shape':int(round(p[6])),
                         'p2_relres':float(stat['relres']),'p2_iters':int(stat['iters']),
                         'p2_seconds':float(stat['seconds']),'n_probe':len(Z)})
        # fixed 16D correction always fitted on the original coarse CutQ1 grid
        for method in METHODS:
            for seed in SEEDS:
                model=load_model(method,seed)
                meanq=float(MCOARSE.qfield(p).mean())
                coarse=np.column_stack([MCOARSE.X.ravel(),MCOARSE.Y.ravel()])
                pred0,_=gs.eval_pred(model,p,coarse,meanq)
                coeff,pm=fit_reduced(MCOARSE,p,pred0,'signed',.75)
                up,gp=gs.eval_pred(model,p,Z,meanq)
                _,gcor=corrected(Z,p,up,gp,coeff,'signed',.75)
                tau_pred=stresses(gcor)
                for (ii,ss,sec,distv) in sorted(set(zip(iface.tolist(),side.tolist(),sector.tolist(),dd.tolist()))):
                    mask=(iface==ii)&(side==ss)&(sector==sec)&np.isclose(dd,distv)
                    if int(mask.sum())<4: continue
                    err=float(np.linalg.norm(tau_pred[mask]-tau_ref[mask])/max(np.linalg.norm(tau_ref[mask]),1e-30))
                    allstress.append({'case':case,'cohort':cohort,'shape':int(round(p[6])),
                        'method':method,'seed':seed,'interface_id':int(ii),'side':str(ss),'sector':str(sec),
                        'distance':float(distv),'n_stress_probes':int(mask.sum()),'local_stress_error':err,
                        'projection_s':float(pm['time_s'])})
                # Coarse training-grid residual and fine diagnostic-grid residual.
                for meshname,MM in [('coarse17x13',MCOARSE),('fine33x25',MFINE)]:
                    xy,rv=residual_vector(model,p,MM)
                    for bfac in ([1.0,1.5] if meshname=='coarse17x13' else [2.0,3.0]):
                        h=max(MM.xs[1]-MM.xs[0],MM.ys[1]-MM.ys[0]);band=bfac*h
                        rg,info=assign_residual_groups(p,xy,rv,band)
                        for rr in rg:
                            allres.append({'case':case,'cohort':cohort,'shape':int(round(p[6])),
                                'method':method,'seed':seed,'mesh':meshname,'band_factor':bfac,
                                'band':band,**rr,**info})
                print('  METHOD',method,'seed',seed,'done',flush=True)
        print('  P2',stat['relres'],'seconds',round(stat['seconds'],2),flush=True)
        # Checkpoint partial results after each material field.
        pd.DataFrame(allres).to_csv(OUT/'directional_residual_per_group.partial.csv',index=False)
        pd.DataFrame(allstress).to_csv(OUT/'directional_p2_stress_per_group.partial.csv',index=False)
        pd.DataFrame(metarows).to_csv(OUT/'directional_p2_meta.partial.csv',index=False)
    pd.DataFrame(allres).to_csv(OUT/'directional_residual_per_group.csv',index=False)
    pd.DataFrame(allstress).to_csv(OUT/'directional_p2_stress_per_group.csv',index=False)
    pd.DataFrame(metarows).to_csv(OUT/'directional_p2_meta.csv',index=False)
    analyze(pd.DataFrame(allres),pd.DataFrame(allstress))
    print('TOTAL_SECONDS',time.perf_counter()-t0,flush=True)

def pooled_within_stratum(g,xcol,ycol,nboot=3000,seed=20261124):
    # Each stratum is (interface, side, sector, distance); rank within each stratum
    # across material fields, then pool the centered ranks. Bootstrap resamples
    # material fields as clusters, preserving all of each field's strata.
    rng=np.random.default_rng(seed)
    case_ids=np.array(sorted(g.case.unique()))
    strata=[q.copy() for _,q in g.groupby(['interface_id','side','sector','distance']) if q.case.nunique()>=5]
    def stat(sample_ids):
        xx=[];yy=[]
        for q in strata:
            q2=q.set_index('case').reindex(sample_ids).reset_index()
            x=q2[xcol].to_numpy(float);y=q2[ycol].to_numpy(float)
            if len(x)<3 or np.nanstd(x)==0 or np.nanstd(y)==0: continue
            rx=rankdata(x,nan_policy='omit');ry=rankdata(y,nan_policy='omit')
            rx=rx-np.nanmean(rx);ry=ry-np.nanmean(ry)
            xx.extend(rx.tolist());yy.extend(ry.tolist())
        if len(xx)<4 or np.std(xx)==0 or np.std(yy)==0:return np.nan
        return float(np.corrcoef(xx,yy)[0,1])
    obs=stat(case_ids)
    boots=[]
    for _ in range(nboot):
        samp=rng.choice(case_ids,size=len(case_ids),replace=True)
        v=stat(samp)
        if np.isfinite(v):boots.append(v)
    if boots: lo,hi=np.quantile(boots,[.025,.975])
    else:lo=hi=np.nan
    return obs,float(lo),float(hi),len(strata),len(case_ids)

def analyze(res,stress):
    # Average the two network seeds within each material-field/sector before inferential summaries.
    r=res.groupby(['case','cohort','shape','method','mesh','band_factor','band','interface_id','side','sector'],as_index=False).agg(
        residual_rms=('residual_rms','mean'),residual_energy_per_dof=('residual_energy_per_dof','mean'),
        residual_energy=('residual_energy','mean'),n_residual_dofs=('n_residual_dofs','mean'),
        band_dof_fraction=('band_dof_fraction','mean'))
    s=stress.groupby(['case','cohort','shape','method','interface_id','side','sector','distance'],as_index=False).agg(
        local_stress_error=('local_stress_error','mean'),n_stress_probes=('n_stress_probes','mean'))
    r.to_csv(OUT/'directional_residual_seed_averaged.csv',index=False)
    s.to_csv(OUT/'directional_stress_seed_averaged.csv',index=False)
    j=r.merge(s,on=['case','cohort','shape','method','interface_id','side','sector'],how='inner')
    j.to_csv(OUT/'directional_residual_stress_join.csv',index=False)
    corr=[]
    for (cohort,shape,method,mesh,bf,distv),g in j.groupby(['cohort','shape','method','mesh','band_factor','distance']):
        # Need enough local residual equations in every retained group.
        g=g[g.n_residual_dofs>=3]
        if g.case.nunique()<5: continue
        rho,lo,hi,nstr,ncase=pooled_within_stratum(g,'residual_rms','local_stress_error',nboot=2000,
            seed=20261124+int(shape)*101+int(bf*10)+int(distv*1000))
        strrho=[]
        for _,q in g.groupby(['interface_id','side','sector']):
            if q.case.nunique()>=5:
                rr=spearmanr(q.residual_rms,q.local_stress_error).statistic
                if np.isfinite(rr):strrho.append(float(rr))
        corr.append({'cohort':cohort,'shape':int(shape),'method':method,'mesh':mesh,'band_factor':bf,
                     'distance':distv,'n_cases':ncase,'n_strata':nstr,
                     'within_stratum_rank_corr':rho,'cluster_boot95_low':lo,'cluster_boot95_high':hi,
                     'median_stratum_spearman':float(np.median(strrho)) if strrho else np.nan,
                     'min_stratum_spearman':float(np.min(strrho)) if strrho else np.nan,
                     'max_stratum_spearman':float(np.max(strrho)) if strrho else np.nan,
                     'positive_strata':int(np.sum(np.array(strrho)>0)),'valid_strata':len(strrho)})
    pd.DataFrame(corr).to_csv(OUT/'directional_correlations.csv',index=False)
    # Detailed per-stratum Spearman for audit.
    sr=[]
    for (cohort,shape,method,mesh,bf,distv,ii,side,sec),g in j.groupby(['cohort','shape','method','mesh','band_factor','distance','interface_id','side','sector']):
        g=g[g.n_residual_dofs>=3]
        if g.case.nunique()<5:continue
        sp=spearmanr(g.residual_rms,g.local_stress_error)
        sr.append({'cohort':cohort,'shape':int(shape),'method':method,'mesh':mesh,'band_factor':bf,
                   'distance':distv,'interface_id':ii,'side':side,'sector':sec,'n_cases':g.case.nunique(),
                   'spearman':float(sp.statistic),'pvalue':float(sp.pvalue),
                   'resid_mean':g.residual_rms.mean(),'stress_mean':g.local_stress_error.mean()})
    pd.DataFrame(sr).to_csv(OUT/'directional_correlations_by_stratum.csv',index=False)
    # Summary residual and stress levels by group, for practical interpretation.
    summ=j.groupby(['cohort','shape','method','mesh','band_factor','interface_id','side','sector','distance'],as_index=False).agg(
        n_cases=('case','nunique'),mean_residual_rms=('residual_rms','mean'),
        mean_local_stress_error=('local_stress_error','mean'),mean_residual_dofs=('n_residual_dofs','mean'))
    summ.to_csv(OUT/'directional_group_summary.csv',index=False)
    print('\nDIRECTIONAL CORRELATIONS\n',pd.DataFrame(corr).to_string(index=False),flush=True)
    print('\nGROUP SUMMARY SAMPLE\n',summ[(summ.cohort=='fresh_diagnostic')&(summ.mesh=='fine33x25')&(summ.band_factor==2.0)].head(30).to_string(index=False),flush=True)

if __name__=='__main__':run()
