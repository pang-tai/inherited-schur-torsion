"""Run one matched pair and audit the terminal states with independent references."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "solver/code"))
from revision_experiments import launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new output directory")
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True)
    import shapely
    if shapely.geos_version < (3, 10, 0):
        raise RuntimeError("The mesh generator requires GEOS 3.10 or later")
    case, nt, eps = "new_g2_2", 64, 1e-3
    threads = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    os.environ.update(dict.fromkeys(threads, "1"))
    states, rows = [], []
    for method in ("schur", "block_pcg"):
        state = out / f"{method}.npz"
        row = launch(case, nt, method, eps, state)
        rows.append(dict(method=method, state=state.name, **row))
        states.append(state)
    if any(r["status"] != "ok" for r in rows):
        (out / "smoke.json").write_text(json.dumps(rows, indent=2))
        raise RuntimeError(f"Timed solve failed: {rows}")
    reference = launch(case, nt, "audit", 0, out / "reference.npz",
                       ["--states", *states], timeout=240)
    if reference["status"] != "ok":
        (out / "smoke.json").write_text(json.dumps(reference, indent=2))
        raise RuntimeError(f"Independent audit failed: {reference}")
    with (ROOT / "data/main/runs.csv").open() as stream:
        expected = {r["method"]: r for r in csv.DictReader(stream) if
                    r["case"] == case and int(r["nt"]) == nt and float(r["eps"]) == eps}
    for row, check in zip(rows, reference["audit"]):
        assert check["file"] == row["state"]
        archived = expected[row["method"]]
        row.update(check)
        row.update(
            target_met=row["certificate"] <= eps and row["actual_relative_error"] <= eps,
            covers_reference=row["B"] + reference["reference_bound"] + 1e-10 >= row["actual_error"],
            fixed_tangent_covered=row["B"] + 1e-9 >= row["exact_tangent_bound"],
            interval_covered=row["lower"] - 1e-9 <= reference["exact_interlevel"] <= row["upper"] + 1e-9,
            dof_matches_archive=row["dof"] == int(archived["dof"]),
        )
        row["passed"] = all(row[k] for k in ("target_met", "covers_reference", "fixed_tangent_covered",
                                            "interval_covered", "dof_matches_archive"))
    record = dict(case=case, nt=nt, target=eps, geos=shapely.geos_version_string,
                  audit={k:v for k,v in reference.items() if k != "audit"}, runs=rows)
    (out / "smoke.json").write_text(json.dumps(record, indent=2))
    for row in rows:
        print(f"{row['method']}: {row['dof']} DOFs, certificate {row['certificate']:.6g}, "
              f"reference error {row['actual_relative_error']:.6g}, audit {'PASS' if row['passed'] else 'FAIL'}")
    if not all(row["passed"] for row in rows):
        raise SystemExit("Some numerical smoke checks failed")


if __name__ == "__main__":
    main()
