"""Matched Schur versus block PCG timing on one fixed twin-inclusion mesh."""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REPRO = ROOT.parent
sys.path.insert(0, str(REPRO))
from retime_shared_factors import THREADS, archive, instrument_outer

CASE = "new_g2_2"
NT = 192
EPS = 1e-3
LEVELS = (("base",None),("5",5.),("10",10.))
METHODS = ("schur","block_pcg")
REPEATS = 4


def worker(args):
    import full_p3_schur_reusable_tangent as schur

    original = schur.solve_schur_chord
    timing = {}

    def timed(fine, solver, x0, band, eps):
        solution, meta = instrument_outer(original, fine, solver, x0, band, eps)
        timing.update(meta["timing"])
        return solution, meta

    schur.solve_schur_chord = timed
    with redirect_stdout(io.StringIO()) as captured:
        archive.worker(argparse.Namespace(case=CASE, nt=NT, eps=EPS, method=args.method,
                       contrast=args.contrast, nq=8, delta=.1, initial="kan", output=args.state))
    print(json.dumps(dict(json.loads(captured.getvalue().splitlines()[-1]), **timing)))


def timed_launch(path, method, contrast):
    start = time.monotonic()
    command = [sys.executable, str(Path(__file__).resolve()), "worker", method, str(path)]
    if contrast is not None:
        command += ["--contrast",str(contrast)]
    try:
        result = subprocess.run(command, capture_output=True,text=True,timeout=180)
        elapsed = time.monotonic() - start
        if result.returncode:
            return dict(status="failed", error=result.stderr[-3500:], wall=elapsed)
        return dict(status="ok",wall=elapsed,**json.loads(result.stdout.splitlines()[-1]))
    except subprocess.TimeoutExpired:
        return dict(status="timeout",wall=time.monotonic()-start)


def audit_runs(out, rows):
    for label,contrast in LEVELS:
        group = [r for r in rows if r["level"] == label]
        finished = [out/r["state"] for r in group if r["status"] == "ok"]
        if not finished:
            continue
        options = [] if contrast is None else ["--contrast",str(contrast)]
        audit = archive.launch(CASE, NT, "audit", EPS, out/f"reference_{label}.npz",
                               [*options,"--states",*finished],timeout=240)
        (out/f"audit_{label}.json").write_text(json.dumps(audit,indent=2)+"\n")
        offline = {r["file"]:r for r in audit.get("audit",[])}
        for r in group:
            check = offline.get(r["state"])
            r["audit_status"] = audit["status"]
            if check:
                r.update(check)
                r["actual_error_meets"] = check["actual_relative_error"] <= EPS
                r["certificate_meets"] = r["certificate"] <= EPS
                r["covers_reference"] = r["B"] + audit["reference_bound"] + 1e-10 >= check["actual_error"]
                r["covers_fixed_tangent"] = r["B"] + 1e-9 >= check["exact_tangent_bound"]
                r["interval_covered"] = r["lower"] - 1e-9 <= audit["exact_interlevel"] <= r["upper"] + 1e-9
                r["reference_increment"] = audit["exact_interlevel"]
                r["reference_bound"] = audit["reference_bound"]
                r["active_block_diff"] = audit["active_block_diff"]
                r["verified"] = all(r[k] for k in ("actual_error_meets","certificate_meets",
                                    "covers_reference","covers_fixed_tangent","interval_covered"))
            else:
                r["verified"] = False
        archive.save_table(out/"runs.csv",rows)
        print("audit",label,audit["status"],sum(r["verified"] for r in group),len(group),flush=True)


def summarize(out,rows):
    summary,pairs = [],[]
    for label,_ in LEVELS:
        group = [r for r in rows if r["level"] == label]
        a,b = [[r for r in group if r["method"] == method] for method in METHODS]
        entry = dict(level=label, contrast=next((r["contrast"] for r in group if "contrast" in r),None),
                     dof=next((r["dof"] for r in group if "dof" in r),None))
        for side,table in zip(METHODS,(a,b)):
            entry[f"{side}_passed"] = sum(bool(r.get("verified")) for r in table)
        for x,y in zip(a,b):
            assert x["repeat"] == y["repeat"]
            paired = dict(level=label, repeat=x["repeat"], schur_status=x["status"],
                          block_status=y["status"], both_verified=bool(x.get("verified") and y.get("verified")))
            if paired["both_verified"]:
                paired.update(schur_cpu=x["cpu"],block_cpu=y["cpu"],
                              cpu_reduction_pct=100*(1-x["cpu"]/y["cpu"]))
            pairs.append(paired)
        if all(r.get("verified") for r in a+b):
            for side,table in zip(METHODS,(a,b)):
                for field in ("cpu","branch_cpu","linear_cpu","assembly_cpu","factor_cpu","pcg_iterations",
                              "iterations","rss_bytes","certificate","actual_relative_error"):
                    entry[f"{side}_{field}_median"] = statistics.median(r[field] for r in table)
                entry[f"{side}_rss_bytes_max"] = max(r["rss_bytes"] for r in table)
            ta,tb = (entry[f"{m}_cpu_median"] for m in METHODS)
            la,lb = (entry[f"{m}_linear_cpu_median"] for m in METHODS)
            entry.update(cpu_reduction_pct=100*(1-ta/tb), linear_reduction_pct=100*(1-la/lb),
                         schur_wins=sum(x["cpu"]<y["cpu"] for x,y in zip(a,b)))
        summary.append(entry)
    archive.save_table(out/"paired_summary.csv",summary)
    archive.save_table(out/"pairs.csv",pairs)


def main(args):
    out = args.out.resolve()
    out.mkdir(parents=True)
    os.environ.update(dict.fromkeys(THREADS,"1"))
    protocol = dict(case=CASE, mesh_nt=NT, target=EPS, band=.1, quadrature="8 x 8 Gauss–Duffy",
                    initial="archived KAN checkpoint 115 plus two P2 Newton steps",
                    inner_eta=.1, contrasts=LEVELS,repeats=REPEATS, threads=1,
                    method_order="alternate AB/BA",contrast_order="cyclic across repeats",
                    platform=platform.platform(),python=sys.version,
                    timing="process CPU, including preparation and online certification",
                    memory="peak worker RSS, including shared preparation")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    rows = []
    for repeat in range(REPEATS):
        order = METHODS if repeat%2==0 else METHODS[::-1]
        for label,contrast in LEVELS[repeat%3:]+LEVELS[:repeat%3]:
            for rank,method in enumerate(order,1):
                state = out/f"{label}_{repeat}_{method}.npz"
                row = timed_launch(state,method,contrast)
                rows.append(dict(level=label,case=CASE,nt=NT,eps=EPS,repeat=repeat,order=rank,
                                 method=method,state=state.name,**row))
                archive.save_table(out/"runs.csv",rows)
                print(label,repeat,method,row["status"],row.get("cpu"),flush=True)
    audit_runs(out,rows)
    summarize(out,rows)
    if not all(r.get("verified") for r in rows):
        raise SystemExit("Some configurations failed. See the recorded statuses and audits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    run = commands.add_parser("run")
    run.add_argument("--out",type=Path,required=True)
    work = commands.add_parser("worker")
    work.add_argument("method",choices=METHODS)
    work.add_argument("state",type=Path)
    work.add_argument("--contrast",type=float)
    args = parser.parse_args()
    (worker if args.command=="worker" else main)(args)
