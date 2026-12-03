"""Isolate coarse accuracy by holding the terminal P3 field and bound fixed."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
sys.path.insert(0, str(REPRO / "solver" / "code"))
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits
from full_p3_inherited_schur import PACKAGE_ROOT, prepare
from full_p3_schur_reusable_tangent import armijo
from revision_experiments import save_table

CASES = ("new_g0_2","new_g2_2")
TARGET = 1e-3
NT = 128
COARSE_STOP = 5e-5


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def check_row(case, initial, steps, fe, coarse, band, vh, fine_state, fine_bound, ah, c0, uh, uH):
    frozen = np.r_[vh,np.zeros(fe.ndof-coarse.ndof)]
    projected_ref = np.r_[uh,np.zeros(fe.ndof-coarse.ndof)]
    center = fe.stress_norm(frozen-fine_state,band)
    residual = coarse.evaluate(vh,False)[1]
    coarse_bound = float(np.sqrt(max(0.,float(residual@ah.solve(residual))) * c0/coarse.qmin))
    observed_coarse = fe.stress_norm(frozen-projected_ref,band)
    observed_fine = fe.stress_norm(fine_state-uH,band)
    true_increment = fe.stress_norm(projected_ref-uH,band)
    lower,upper = max(0.,center-coarse_bound-fine_bound),center+coarse_bound+fine_bound
    return dict(case=case,initial=initial,coarse_steps=steps,nt=NT,dof=fe.ndof,
                observation_nodes=int(band.sum()),coarse_bound=coarse_bound,observed_coarse_error=observed_coarse,
                frozen_fine_bound=fine_bound,observed_fine_error=observed_fine,
                center=center,lower=lower,upper=upper,reference_increment=true_increment,
                width_pct=100*(upper-lower)/true_increment,
                coarse_covers=coarse_bound+1e-10>=observed_coarse,
                fine_covers=fine_bound+1e-10>=observed_fine,
                interval_covers=lower-1e-10<=true_increment<=upper+1e-10)


def run_case(case, params, historical, previous):
    checks, summary = [], []
    uh, uH = None,None
    for initial in ("zero","kan"):
        _,coarse,fe,band,x0,xref,ah,*_ = prepare(case,params,115,NT,initial=initial)
        vb = fe.stress_field(xref)
        c0 = float(np.max(1+2*fe.lam*fe.q*np.linalg.norm(vb,axis=-1)))
        if uh is None:
            uh,coarse_progress = coarse.solve(rtol=2e-11)
            uH,fine_progress = fe.solve(x0,rtol=2e-11)
            assert coarse_progress["converged"] and fine_progress["converged"]
        fine_states = []
        archived = [r for r in historical if r["case"]==case and r["initial"]==initial]
        assert len(archived)==4 and all(r["status"]=="ok" for r in archived)
        for r in archived:
            with np.load(previous/f"{case}_{initial}_{r['repeat']}.npz") as z:
                fine_states.append(z["x"])
            assert float(r["certificate"])<=TARGET
            cert = check_row(case,initial,2,fe,coarse,band,x0[:coarse.ndof],fine_states[-1],
                             float(r["B"]),ah,c0,uh,uH)
            for field in ("center","coarse_bound","lower","upper"):
                assert np.isclose(cert[field],float(r[field]),rtol=2e-8,atol=2e-10),(case,initial,field)
            assert all(cert[k] for k in ("coarse_covers","fine_covers","interval_covers"))
            summary.append(dict(repeat=r["repeat"],terminal_cert=float(r["certificate"]),
                                archived_cpu=float(r["cpu"]),**cert))
        if initial!="zero":
            continue
        vh = x0[:coarse.ndof].copy()
        for step in range(2,11):
            cert = check_row(case,initial,step,fe,coarse,band,vh,fine_states[0],
                             float(archived[0]["B"]),ah,c0,uh,uH)
            assert all(cert[k] for k in ("coarse_covers","fine_covers","interval_covers"))
            checks.append(cert)
            if cert["coarse_bound"]<=COARSE_STOP:
                break
            energy,residual,matrix = coarse.evaluate(vh,True)
            step_direction = splu(matrix.tocsc()).solve(residual)
            alpha,_ = armijo(coarse,vh,step_direction,energy,float(residual@step_direction))
            vh -= alpha*step_direction
        if checks[-1]["coarse_bound"]>COARSE_STOP:
            raise RuntimeError(f"The coarse control did not reach its target in {case}")
    return checks,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/"initializer_summary.csv").exists():
        raise SystemExit("Choose a fresh --out directory to preserve the existing results.")
    previous=REPRO/"data/targeted/initializer_input"
    historical=read(previous/"initialization.csv")
    parameters={r["case"]:np.asarray(json.loads(r["params"])) for r in
                read(PACKAGE_ROOT/"certified_results_dense/materials.csv")}
    trajectory, verified = [], []
    with threadpool_limits(limits=1):
        for case in CASES:
            checks,rows=run_case(case,parameters[case],historical,previous)
            trajectory.extend(checks)
            verified.extend(rows)
    save_table(args.out/"coarse_only.csv",trajectory)
    save_table(args.out/"archived_initializer_audit.csv",verified)
    summary=[]
    for case in CASES:
        for initial in ("kan","zero"):
            group=[r for r in verified if r["case"]==case and r["initial"]==initial]
            record=dict(case=case,initial=initial,verified=len(group),
                       positive_lower=sum(r["lower"]>0 for r in group))
            for key in ("coarse_bound","observed_coarse_error","frozen_fine_bound","terminal_cert",
                        "lower","upper","width_pct","archived_cpu"):
                record[key+"_median"]=median(r[key] for r in group)
            summary.append(record)
    save_table(args.out/"initializer_summary.csv",summary)
    print(f"Audited {len(verified)} archived initializer runs and {len(trajectory)} frozen-fine coarse iterates.")


if __name__=="__main__":
    main()
