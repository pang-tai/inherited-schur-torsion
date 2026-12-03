"""Reconstruct the manuscript and supplementary tables from archived runs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import json
from itertools import product
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
METHODS = ("schur", "chord", "newton", "block_pcg")
TOLERANCES = (.005, .001)
LEVELS = (64, 128, 192)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, headers, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def measurements():
    main = read_csv(DATA / "main/runs.csv")
    external = read_csv(DATA / "external/runs.csv")
    retest = read_csv(DATA / "retest/runs.csv")
    assert (len(main), len(external), len(retest)) == (576, 96, 40)
    assert all(r["status"] == r["audit_status"] == "ok"
               and all(r[name] == "True" for name in ("certificate_covers", "interval_covered", "quadratic_covers"))
               and float(r["certificate"]) <= float(r["eps"]) for r in main + external)
    assert all(r["verified"] == "True" and r["audit_status"] == "ok" for r in retest)
    return main, external, retest


def split(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[int(row["nt"]), float(row["eps"]), row["case"], row["method"]].append(row)
    assert all(len(group) == 4 for group in groups.values())
    return groups


def median_column(group, key):
    return median(float(r[key]) for r in group)


def manuscript_tables(main, out):
    grouped = split(main)
    materials = sorted({r["case"] for r in main})
    times, quality, costs, resampling = [], [], [], []
    for nt in LEVELS:
        for eps in TOLERANCES:
            by_method = {m:[grouped[nt,eps,c,m] for c in materials] for m in METHODS}
            rows = [r for group in by_method["schur"] for r in group]
            dofs = [int(r["dof"]) for r in rows]
            t = {m:[median_column(g,"cpu") for g in by_method[m]] for m in METHODS}
            reductions = [100*mean(1-x/y for x,y in zip(t["schur"], t[m]))
                          for m in ("chord","block_pcg")]
            paired = [100 * (1 - schur / pcg) for schur, pcg in zip(t["schur"], t["block_pcg"], strict=True)]
            means = [mean(sample) for sample in product(paired, repeat=len(paired))]
            lo, hi = np.quantile(means, [.025, .975])
            resampling.append((nt, eps, len(paired), len(means), f"{mean(paired):.6f}",
                               f"{lo:.6f}", f"{hi:.6f}", bool(lo <= 0 <= hi)))
            effectivity = [median_column([r for g in by_method[m] for r in g],"effectivity") for m in METHODS]
            iterative = [[r for g in by_method[m] for r in g] for m in ("schur","block_pcg")]
            fixed = [median(float(r["exact_tangent_bound"])/float(r["actual_error"]) for r in group)
                     for group in iterative]
            inflation = [100*median(float(r["B"])/float(r["exact_tangent_bound"])-1 for r in group)
                         for group in iterative]
            times.append((nt,eps,min(dofs),max(dofs),*(f"{mean(t[m]):.3f}" for m in METHODS)))
            quality.append((nt,eps,*(f"{x:.2f}" for x in effectivity+fixed),
                            *(f"{x:.3f}" for x in inflation),*(f"{x:.1f}" for x in reductions)))
            if nt == 192:
                for m in METHODS:
                    stats = [mean(median_column(g,key) for g in by_method[m])
                             for key in ("assembly_cpu","factor_cpu","pcg_iterations","cpu")]
                    costs.append((eps,m,f"{stats[0]:.3f}",f"{stats[1]:.3f}",
                                  f"{stats[2]:.1f}" if m in ("schur","block_pcg") else "",
                                  f"{stats[3]:.3f}"))
    save_csv(out/"table1.csv", ("nt","target","dof_min","dof_max",*METHODS), times)
    save_csv(out/"table2.csv", ("nt","target",*(m+"_effectivity" for m in METHODS),
                               "schur_fixed","block_fixed","schur_inflation_pct","block_inflation_pct",
                               "vs_chord_pct","vs_block_pct"), quality)
    save_csv(out/"table3.csv", ("target","method","assembly_cpu","factor_cpu","inner_steps","total_cpu"), costs)
    save_csv(out/"block_pcg_resampling.csv",
             ("nt", "target", "material_pairs", "resamples", "mean_reduction_pct",
              "p025_pct", "p975_pct", "includes_zero"), resampling)


def supplementary_tables(main, external, retest, out):
    groups = split(retest)
    order = list(dict.fromkeys((r["case"],int(r["nt"]),float(r["eps"])) for r in retest))
    summary = []
    for case, nt, eps in order:
        a,b = [sorted(groups[nt,eps,case,m],key=lambda r:int(r["repeat"]))
               for m in ("schur","block_pcg")]
        la,lb = [median_column(group, "linear_cpu") for group in (a,b)]
        ta,tb = [median_column(group, "cpu") for group in (a,b)]
        wins = sum(float(x["cpu"]) < float(y["cpu"]) for x,y in zip(a,b))
        summary.append((case, nt, int(a[0]["dof"]), eps,
                        *[f"{x:.3f}" for x in (la,lb,ta,tb)],
                        f"{100*(1-ta/tb):.1f}",wins))
    save_csv(out/"table_s1.csv",("case","nt","dof","target","schur_linear","block_linear",
                              "schur_cpu","block_cpu","total_reduction_pct","schur_pair_wins"),summary)
    shapes = ("Ellipse", "Superellipse", "Twin inclusions")
    source = next((ROOT/"solver/baseline_sources/code/hierarchical_p3").glob(
        "*/certified_results_dense/materials.csv"))
    params = {r["case"]:json.loads(r["params"]) for r in read_csv(source)}
    materials = sorted({r["case"] for r in main+external})
    table = [(c,shapes[int(params[c][6])],*(f"{x:.5f}" for x in params[c][:6])) for c in materials]
    save_csv(out/"table_s2.csv",("case","geometry","cx","cy","r","contrast","lambda","s_q"),table)


def layer_evidence(main, out):
    references = {}
    selected = []
    for row in (r for r in main if r["method"] == "schur"):
        key = row["case"],int(row["nt"])
        if key not in references:
            file = DATA/row["lane"]/f"{row['case']}_{row['nt']}_reference.npz"
            with np.load(file) as state:
                references[key] = float(state["stress"]),float(state["exact_interlevel"])
        stress,change = references[key]
        lo,hi = float(row["lower"]),float(row["upper"])
        selected.append((row["case"],row["nt"],row["eps"],row["repeat"],change,
                         stress,100*change/stress,lo,hi,100*(hi-lo)/change,lo <= change <= hi))
    assert len(selected) == 144 and all(r[7]>0 and r[10] for r in selected)
    save_csv(out/"layer_stress.csv",("case","nt","target","repeat","stress_increment",
                              "fine_equilibrium_stress","increment_pct","lower","upper",
                              "relative_width_pct","reference_covered"),selected)
    summary = dict(configurations=len(references), runs=len(selected),
                   change_pct_min=min(r[6] for r in selected), change_pct_max=max(r[6] for r in selected),
                   positive_lower_count=sum(r[7]>0 for r in selected),
                   covered_count=sum(r[10] for r in selected),
                   median_width_pct=median(r[9] for r in selected),
                   max_reference_bound=max(float(r["reference_bound"]) for r in main))
    (out/"layer_summary.json").write_text(json.dumps(summary,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new directory for rebuilt tables")
    out = parser.parse_args().out
    out.mkdir(parents=True)
    primary, external, retest = measurements()
    manuscript_tables(primary,out)
    supplementary_tables(primary,external,retest,out)
    layer_evidence(primary,out)
    print("Rebuilt Tables 1–3 and S1–S2 and the layer-stress statistics.")


if __name__ == "__main__":
    main()
