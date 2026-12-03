"""One worker per timed run, separately audited against converged references."""
import argparse
import csv
import itertools
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

METHODS = ("schur", "chord", "newton", "block_pcg")
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT.parent / "results"


def worker(args):
    from types import SimpleNamespace
    import numpy as np
    import pandas as pd
    from scipy.sparse.linalg import splu
    from threadpoolctl import threadpool_limits
    from full_p3_inherited_schur import PACKAGE_ROOT, prepare
    from full_p3_schur_reusable_tangent import CertifiedBlockSchur, armijo, solve_schur_chord
    from block_pcg import FullSpacePCG

    with threadpool_limits(limits=1):
        row = pd.read_csv(PACKAGE_ROOT / "certified_results_dense/materials.csv").set_index("case").loc[args.case]
        parameters = np.array(json.loads(row.params))
        if args.contrast:
            parameters[3] = args.contrast
        start = time.process_time()
        mesh, coarse, fine, band, x0, xref, coarse_lu, active, prep, coarse_meta = prepare(
            args.case, parameters, 115, args.nt, nq=args.nq, delta=args.delta, initial=args.initial
        )
        if not np.any(band):
            raise ValueError("Empty stress band")
        if np.any(fine.weights <= 0):
            raise ValueError("Nonpositive mapped quadrature weight")
        tref = fine.stress_field(xref)
        c0 = float(np.max(1 + 2 * fine.lam * fine.q * np.linalg.norm(tref, axis=-1)))
        coarse_residual = coarse.evaluate(x0[:coarse.ndof], False)[1]
        coarse_bound = float(np.sqrt(max(float(coarse_residual @ coarse_lu.solve(coarse_residual)), 0.) * c0 / coarse.qmin))
        prep_done = time.process_time()
        output = dict(dof=fine.ndof, coarse_dof=coarse.ndof, qmin=float(fine.qmin),
                      qmax=float(np.max(fine.q)), contrast=float(parameters[3]),
                      prep_cpu=prep, coarse_cpu=coarse_meta["cpu"], coarse_bound=coarse_bound)
        if args.method == "audit":
            uh, hm = coarse.solve(rtol=2e-11)
            uH, HM = fine.solve(x0, rtol=2e-11)
            if not hm["converged"] or not HM["converged"]:
                raise RuntimeError(f"Reference solve failed: {hm['relres']}, {HM['relres']}")
            uf = np.r_[uh, np.zeros(fine.ndof - coarse.ndof)]
            true = fine.stress_norm(uf - uH, band)
            tangent = fine.evaluate(xref, True)[2].tocsc()
            delta = tangent[:coarse.ndof, :coarse.ndof] - active
            active_diff = float(np.max(np.abs(delta.data), initial=0))
            if active_diff > 2e-8:
                raise RuntimeError(f"Inherited tangent mismatch: {active_diff}")
            lu = splu(tangent)
            zero_lu = splu(fine.evaluate(np.zeros_like(x0), True)[2].tocsc())
            reference_r = fine.evaluate(uH, False)[1]
            rb = float(np.sqrt(max(float(reference_r @ zero_lu.solve(reference_r)), 0.) / fine.qmin))
            np.savez_compressed(args.output, reference=uH, stress=fine.stress_norm(uH, band),
                                exact_interlevel=true, reference_bound=rb)
            records = []
            for name in args.states:
                with np.load(name) as state:
                    x = state["x"]
                    r = fine.evaluate(x, False)[1]
                    err = fine.stress_norm(x - uH, band)
                    records.append(dict(file=Path(name).name, actual_error=err,
                                        actual_relative_error=err/fine.stress_norm(uH, band),
                                        exact_tangent_bound=float(np.sqrt(max(float(r @ lu.solve(r)), 0.) * c0 / fine.qmin))))
            output.update(audit=records, exact_interlevel=true, active_block_diff=active_diff,
                          reference_bound=rb, reference_relative_residual=HM["relres"])
        else:
            assembly = factor = 0.
            if args.method in ("schur", "block_pcg"):
                view = SimpleNamespace(dofs=np.c_[coarse.dofs, np.full((coarse.ne, 4), -1)], ndof=coarse.ndof)
                cls = CertifiedBlockSchur if args.method == "schur" else FullSpacePCG
                solver = cls(fine, view, xref, eta=.1, maxit=600, inherited_lu=coarse_lu, inherited_Aaa=active)
                if solver.lu_a is not coarse_lu:
                    raise RuntimeError("Coarse factor was not reused")
                assembly, factor = solver.block_assembly_cpu, solver.factor_prec_cpu
                x, meta = solve_schur_chord(fine, solver, x0, band, args.eps)
            else:
                t = time.process_time()
                tangent = fine.evaluate(xref, True)[2].tocsc()
                assembly = time.process_time() - t
                t = time.process_time()
                lu = splu(tangent)
                factor = time.process_time() - t
                x = x0.copy()
                backtracks = 0
                for j in range(81):
                    t = time.process_time()
                    E, r, *K = fine.evaluate(x, True) if args.method == "newton" else fine.evaluate(x, False)
                    if K:
                        assembly += time.process_time() - t
                    fixed = lu.solve(r)
                    B = float(np.sqrt(max(float(r @ fixed), 0.) * c0 / fine.qmin))
                    stress = fine.stress_norm(x, band)
                    if stress > B and B/(stress-B) <= args.eps:
                        break
                    if args.method == "newton":
                        t = time.process_time()
                        p = splu(K[0].tocsc()).solve(r)
                        factor += time.process_time() - t
                    else:
                        p = fixed
                    alpha, bt = armijo(fine, x, p, E, float(r @ p))
                    x -= alpha * p
                    backtracks += bt
                else:
                    raise RuntimeError("Outer iteration did not meet its certified tolerance")
                meta = dict(B=B, iterations=j, pcg_total=0, backtracks=backtracks, certificate=B/(stress-B))
            center = fine.stress_norm(x0-x, band)
            B = meta["B"]
            lo, hi = max(0., center - B - coarse_bound), center + B + coarse_bound
            elapsed = time.process_time()
            output.update(cpu=elapsed-start, branch_cpu=elapsed-prep_done, assembly_cpu=assembly,
                          factor_cpu=factor, iterations=meta["iterations"], pcg_iterations=meta["pcg_total"],
                          backtracks=meta["backtracks"]+coarse_meta["backtracks"], certificate=meta["certificate"],
                          B=B, center=center, lower=lo, upper=hi, terminal_stress=float(fine.stress_norm(x, band)),
                          rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=="darwin" else 1024))
            np.savez_compressed(args.output, x=x)
    print(json.dumps(output))


def save_table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.with_suffix(".pending").open("w") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".pending").replace(path)


def launch(case, nt, method, eps, path, opts=(), timeout=150):
    cmd = [sys.executable, __file__, "worker", "--case", case, "--nt", str(nt), "--method", method,
           "--eps", str(eps), "--output", str(path), *map(str, opts)]
    start = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode:
            return dict(status="failed", error=proc.stderr[-2400:], wall=time.monotonic()-start)
        return dict(status="ok", wall=time.monotonic()-start, **json.loads(proc.stdout.splitlines()[-1]))
    except subprocess.TimeoutExpired:
        return dict(status="timeout", wall=time.monotonic()-start)


def suite(args):
    cases = [f"new_g{i}_{j}" for i in range(3) for j in (2, 3)]
    groups = {
        "pilot": (cases[::2], [64, 128], [.005], 1),
        "large_pilot": (cases[::2], [192], [.001], 1),
        "main": (cases, args.levels, [.005, .001], 4),
        "external": ([f"new_g{i}_4" for i in range(3)], [128], [.005, .001], 4),
    }
    samples, scales, tolerances, reps = groups[args.stage]
    if args.shards > 1:
        samples = samples[args.shard::args.shards]
    directory = RESULTS / (args.stage if args.shards == 1 else f"{args.stage}_{args.shard}")
    directory.mkdir(parents=True, exist_ok=True)
    table = directory / "runs.csv"
    rows = []
    if table.exists():
        with table.open() as stream:
            rows = list(csv.DictReader(stream))
    complete = {(r["case"], int(r["nt"])) for r in rows if r.get("group_complete") == "True"}
    rows = [r for r in rows if (r["case"], int(r["nt"])) in complete]
    for case, nt in itertools.product(samples, scales):
        if (case, nt) in complete:
            continue
        group = []
        for eps, rep in itertools.product(tolerances, range(reps)):
            order = METHODS[rep:] + METHODS[:rep]
            for position, method in enumerate(order):
                state = directory / f"{case}_{nt}_{eps}_{rep}_{method}.npz"
                result = launch(case, nt, method, eps, state)
                group.append(dict(case=case, nt=nt, eps=eps, repeat=rep, position=position, method=method,
                                  state=state.name, **result))
                save_table(table, rows+group)
                print(args.stage, case, nt, eps, rep, method, result["status"], result.get("cpu", result.get("error", "")), flush=True)
        states = [directory / row["state"] for row in group if row["status"] == "ok"]
        audit = launch(case, nt, "audit", 0., directory/f"{case}_{nt}_reference.npz",
                       ["--states", *states], timeout=240)
        lookup = {a["file"]: a for a in audit.get("audit", [])}
        for row in group:
            row.update(group_complete=True, audit_status=audit["status"], audit_error=audit.get("error"))
            if row["state"] in lookup:
                check = lookup[row["state"]]
                row.update(check)
                row.update(active_block_diff=audit["active_block_diff"], reference_bound=audit["reference_bound"],
                           true_interlevel=audit["exact_interlevel"],
                           interval_covered=row["lower"]-1e-9 <= audit["exact_interlevel"] <= row["upper"]+1e-9,
                           certificate_covers=row["B"]+audit["reference_bound"]+1e-10 >= check["actual_error"],
                           quadratic_covers=row["B"]+1e-9 >= check["exact_tangent_bound"],
                           effectivity=row["B"]/check["actual_error"] if check["actual_error"] > 1e-13 else None)
        rows.extend(group)
        save_table(table, rows)


def main():
    os.environ.update({k:"1" for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS")})
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sweep = sub.add_parser("suite")
    sweep.add_argument("stage", choices=("pilot","large_pilot","main","external"))
    sweep.add_argument("--levels", type=int, nargs="+", default=[64,128,192])
    sweep.add_argument("--shard", type=int, default=0)
    sweep.add_argument("--shards", type=int, default=1)
    run = sub.add_parser("worker")
    run.add_argument("--case", required=True)
    run.add_argument("--nt", type=int, required=True)
    run.add_argument("--method", choices=(*METHODS,"audit"), required=True)
    run.add_argument("--eps", type=float, default=.005)
    run.add_argument("--output", required=True)
    run.add_argument("--states", nargs="*", default=[])
    run.add_argument("--initial", choices=("kan","zero"), default="kan")
    run.add_argument("--nq", type=int, default=8)
    run.add_argument("--delta", type=float, default=.1)
    run.add_argument("--contrast", type=float)
    args = parser.parse_args()
    (worker if args.command == "worker" else suite)(args)


if __name__ == "__main__":
    main()
