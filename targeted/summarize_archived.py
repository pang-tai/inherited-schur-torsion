"""Summarize the archived coarse control, contrast pairs, and largest-mesh retest."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "data"
METHODS = ("schur", "block_pcg")
CASES = ("new_g0_2", "new_g2_2")


def read_csv(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def layer_control():
    grouped = defaultdict(list)
    for row in read_csv("targeted/layer/coarse_only.csv"):
        coarse, fine, center = (float(row[key]) for key in ("coarse_bound", "frozen_fine_bound", "center"))
        assert row["coarse_covers"] == row["fine_covers"] == row["interval_covers"] == "True"
        assert (float(row["lower"]) > 0) == (center > coarse + fine)
        grouped[row["case"]].append(dict(row, radius_to_center=(coarse + fine) / center))
    assert set(grouped) == set(CASES)
    for rows in grouped.values():
        assert [int(r["coarse_steps"]) for r in rows] == [2, 3, 4]
        assert len({(r["frozen_fine_bound"], r["observed_fine_error"]) for r in rows}) == 1
    return [row for case in CASES for row in grouped[case]]


def reduction(schur, block):
    return 100 * (1 - schur / block)


def contrast_results():
    geometry = json.loads((DATA / "targeted/contrast/mesh_invariance.json").read_text())
    assert len({r["geometry_phase_band_sha256"] for r in geometry}) == 1
    runs = read_csv("targeted/contrast/runs.csv")
    groups = defaultdict(dict)
    for row in runs:
        assert row["case"] == "new_g2_2" and row["nt"] == "192" and row["dof"] == "19549"
        assert row["status"] == row["audit_status"] == "ok"
        assert all(row[key] == "True" for key in ("verified", "actual_error_meets", "certificate_meets",
                                                  "covers_reference", "covers_fixed_tangent", "interval_covered"))
        assert float(row["certificate"]) <= float(row["eps"]) == .001
        key = row["level"], int(row["repeat"])
        assert row["method"] not in groups[key]
        groups[key][row["method"]] = row
    assert len(runs) == 24 and len(groups) == 12
    pairs, summary = [], []
    for level in ("base", "5", "10"):
        first_index = len(pairs)
        for repeat in range(4):
            a, b = (groups[level, repeat][method] for method in METHODS)
            assert {a["order"], b["order"]} == {"1", "2"}
            pairs.append(dict(
                level=level, contrast=float(a["contrast"]), pair=repeat + 1,
                first="schur" if a["order"] == "1" else "block_pcg",
                schur_linear_cpu=float(a["linear_cpu"]), block_pcg_linear_cpu=float(b["linear_cpu"]),
                schur_total_cpu=float(a["cpu"]), block_pcg_total_cpu=float(b["cpu"]),
                linear_reduction_pct=reduction(float(a["linear_cpu"]), float(b["linear_cpu"])),
                total_reduction_pct=reduction(float(a["cpu"]), float(b["cpu"])),
            ))
        selected = pairs[first_index:]
        med = lambda key: median(row[key] for row in selected)
        values = dict(level=level, contrast=selected[0]["contrast"], pairs=len(selected))
        for stage in ("linear", "total"):
            reductions = [r[f"{stage}_reduction_pct"] for r in selected]
            values.update({
                f"{stage}_reduction_pct": reduction(med(f"schur_{stage}_cpu"), med(f"block_pcg_{stage}_cpu")),
                f"{stage}_pair_min_pct": min(reductions), f"{stage}_pair_max_pct": max(reductions),
                f"{stage}_wins": sum(value > 0 for value in reductions),
            })
        values["block_linear_share_pct"] = 100 * med("block_pcg_linear_cpu") / med("block_pcg_total_cpu")
        for method in METHODS:
            rows = [groups[level, j][method] for j in range(4)]
            for source, target in (("iterations", "outer_updates"), ("pcg_iterations", "inner_steps"),
                                   ("rss_bytes", "rss_bytes"), ("certificate", "certificate"),
                                   ("actual_relative_error", "observed_error")):
                values[f"{method}_{target}"] = median(float(row[source]) for row in rows)
            values[f"{method}_effectivity"] = median(float(row["B"]) / float(row["actual_error"]) for row in rows)
            values[f"{method}_inflation_max_pct"] = max(
                100 * (float(row["B"]) / float(row["exact_tangent_bound"]) - 1) for row in rows)
        summary.append(values)
    return pairs, summary


def largest_retest():
    rows = [r for r in read_csv("retest/runs.csv")
            if r["case"] == "new_g2_2" and r["nt"] == "192" and float(r["eps"]) == .001]
    assert len(rows) == 8 and all(r["dof"] == "19549" and r["verified"] == "True" for r in rows)
    summary = []
    for method in METHODS:
        runs = [r for r in rows if r["method"] == method]
        assert {r["repeat"] for r in runs} == {"0", "1", "2", "3"}
        summary.append(dict(method=method, **{key: median(float(r[key]) for r in runs) for key in (
            "assembly_cpu", "factor_cpu", "pcg_iterations", "linear_cpu", "cpu")}))
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True)
    pairs, summary = contrast_results()
    for file, rows in (("table3_largest_retest.csv", largest_retest()),
                       ("table_s3_control.csv", layer_control()),
                       ("table_s4_pairs.csv", pairs), ("table_s4_summary.csv", summary)):
        with (out / file).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Rebuilt the Table 3 retest and Tables S3–S4 statistics from archived runs.")


if __name__ == "__main__":
    main()
