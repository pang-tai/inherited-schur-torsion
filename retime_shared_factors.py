"""Sequential, order-balanced retest using the archived solver and audit workers."""
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from contextlib import redirect_stdout
from functools import wraps
from pathlib import Path
from statistics import median
import csv
import io
import json
import os
import platform
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "solver"
sys.path.insert(0, str(ARCHIVE / "code"))
import revision_experiments as archive

METHODS = ("schur", "block_pcg")
CONDITIONS = [(f"new_g{i}_2", 192, .001) for i in range(3)] + [
    ("new_g2_2", 128, .001), ("new_g2_2", 192, .005)
]
THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def instrument_outer(original, fine, solver, x0, band, eps):
    linear_times, observation_times = [], []
    original_linear, original_observe = solver.solve, fine.stress_norm

    def timed_linear(residual):
        start = time.process_time()
        result = original_linear(residual)
        linear_times.append(time.process_time() - start)
        return result

    def timed_observe(coefficients, mask):
        start = time.process_time()
        result = original_observe(coefficients, mask)
        observation_times.append(time.process_time() - start)
        return result

    solver.solve, fine.stress_norm = timed_linear, timed_observe
    try:
        solution, meta = original(fine, solver, x0, band, eps)
    finally:
        solver.solve, fine.stress_norm = original_linear, original_observe
    if len(linear_times) != meta["iterations"] + 1 or len(observation_times) != len(linear_times):
        raise RuntimeError("Unexpected number of direction or observation evaluations")
    meta["timing"] = dict(
        linear_cpu=sum(linear_times),
        update_linear_cpu=sum(linear_times[:-1]),
        terminal_linear_cpu=linear_times[-1],
        observation_cpu=sum(observation_times),
        terminal_observation_cpu=observation_times[-1],
    )
    return solution, meta


def timed_worker(case, nt, method, eps, output):
    import full_p3_schur_reusable_tangent as schur

    original = schur.solve_schur_chord
    timings = {}

    @wraps(original)
    def instrument(fine, solver, x0, band, eps):
        solution, meta = instrument_outer(original, fine, solver, x0, band, eps)
        timings.update(meta["timing"])
        return solution, meta

    schur.solve_schur_chord = instrument
    with redirect_stdout(io.StringIO()) as captured:
        archive.worker(Namespace(case=case, nt=int(nt), method=method, eps=float(eps),
                                 output=output, contrast=None, nq=8, delta=.1, initial="kan"))
    result = json.loads(captured.getvalue().splitlines()[-1])
    print(json.dumps(dict(result, **timings)))


def launch(case, nt, method, eps, state):
    start = time.monotonic()
    command = [sys.executable, __file__, "worker", case, str(nt), method, str(eps), str(state)]
    try:
        job = subprocess.run(command, capture_output=True, text=True, timeout=150)
        if job.returncode:
            return dict(status="failed", error=job.stderr[-3000:], wall=time.monotonic()-start)
        return dict(status="ok", wall=time.monotonic()-start, **json.loads(job.stdout.splitlines()[-1]))
    except subprocess.TimeoutExpired:
        return dict(status="timeout", wall=time.monotonic()-start)


def summarize(rows):
    paired = defaultdict(list)
    for row in rows:
        if row["verified"]:
            paired[row["case"], row["nt"], row["eps"], row["method"]].append(row)
    summary = []
    keys = ("cpu", "branch_cpu", "assembly_cpu", "factor_cpu", "linear_cpu", "update_linear_cpu",
            "terminal_linear_cpu", "observation_cpu", "terminal_observation_cpu", "pcg_iterations")
    for case, nt, eps in CONDITIONS:
        a, b = (paired[case, nt, eps, method] for method in METHODS)
        if len(a) != 4 or len(b) != 4:
            continue
        record = dict(case=case, nt=nt, eps=eps, dof=a[0]["dof"])
        for key in keys:
            record[f"schur_{key}"] = median(r[key] for r in a)
            record[f"block_{key}"] = median(r[key] for r in b)
        record["total_reduction_pct"] = 100*(1-record["schur_cpu"]/record["block_cpu"])
        record["linear_reduction_pct"] = 100*(1-record["schur_linear_cpu"]/record["block_linear_cpu"])
        record["paired_repeats_faster"] = sum(x["cpu"] < y["cpu"] for x, y in zip(a, b))
        summary.append(record)
    return summary


def main():
    os.environ.update(dict.fromkeys(THREADS, "1"))
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "retest")
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "runs.csv").exists():
        raise SystemExit("Choose a new --out directory to preserve existing run evidence.")
    rows = []
    (out / "protocol.json").write_text(json.dumps(dict(
        host=platform.machine(), os=platform.mac_ver(), python=sys.version,
        conditions=CONDITIONS, repeats=4, threads=1,
        order=("Schur then block PCG", "block PCG then Schur"),
        scheduling="One fresh worker at a time. Audit after all timed processes."
    ), indent=2))
    for case, nt, eps in CONDITIONS:
        for repeat in range(4):
            order = METHODS if repeat % 2 == 0 else METHODS[::-1]
            for position, method in enumerate(order, start=1):
                state = out / f"{case}_{nt}_{eps}_{repeat}_{method}.npz"
                row = launch(case, nt, method, eps, state)
                rows.append(dict(case=case, nt=nt, eps=eps, method=method, repeat=repeat,
                                 position=position, state=state.name, **row))
                archive.save_table(out / "runs.csv", rows)
                print(case, nt, eps, repeat, method, row["status"], row.get("cpu"), flush=True)
    for case, nt in dict.fromkeys((case, nt) for case, nt, _ in CONDITIONS):
        matching = [r for r in rows if (r["case"], r["nt"]) == (case, nt)]
        paths = [out / r["state"] for r in matching if r["status"] == "ok"]
        ref = out / f"{case}_{nt}_reference.npz"
        audit = archive.launch(case, nt, "audit", 0., ref, ["--states", *paths], timeout=240)
        lookup = {d["file"]: d for d in audit.get("audit", [])}
        for row in matching:
            check = lookup.get(row["state"], {})
            row.update(audit_status=audit["status"], **check)
            row["verified"] = bool(check and row["certificate"] <= row["eps"]
                and row["B"] + 1e-9 >= check["exact_tangent_bound"]
                and row["B"] + audit["reference_bound"] + 1e-10 >= check["actual_error"]
                and check["actual_relative_error"] <= row["eps"]
                and row["lower"] - 1e-9 <= audit["exact_interlevel"] <= row["upper"] + 1e-9)
        archive.save_table(out / "runs.csv", rows)
        print("audit", case, nt, audit["status"], sum(r["verified"] for r in matching),
              len(matching), flush=True)
    summary = summarize(rows)
    archive.save_table(out / "paired_summary.csv", summary)
    if len(summary) != len(CONDITIONS):
        raise SystemExit("Some retest conditions lack four verified pairs")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        timed_worker(*sys.argv[2:])
    else:
        main()
