# Reproduction of the inherited Schur solver for nonlinear heterogeneous torsion

This repository accompanies the study on an inherited Schur solver for nonlinear heterogeneous torsion. It includes the two manuscript figures, three main tables, four Appendix B tables, the timed states, the independently converged reference states and the solver inputs. The archived numerical records are under data. Newly reproduced files write to separate directories.

## Software

Use Python 3.12. The archived results used x86-64 Python on an Apple M4 host, with the package versions in requirements.lock.txt and environment.json. On a platform with the compatible CPU wheels, install the requirements inside an isolated environment.

    python -m pip install -r requirements.lock.txt

The archived environment can also be constructed with Conda. Set the platform to osx-64 for that environment file.

    CONDA_SUBDIR=osx-64 conda env create -f environment-osx64.yml
    conda activate cmame-osx64

The constrained Delaunay routine requires Shapely 2.1 and GEOS 3.10 or later. No checkpoint download or original author directory is needed. The retained solver source and frozen checkpoint are in solver. When comparing times, use the same host, dependencies and process schedule. Solver convergence, coverage and numerical values can be checked independently of process CPU.

## Quick verification

Run the following commands from the extracted CMAME_reproduction directory with the prepared interpreter. Select fresh output directory names.

    python verify_archive.py
    python smoke_check.py --out smoke_output
    python rebuild_tables.py --out rebuilt_tables
    python solver/code/check_revision_solver.py

The smoke test runs both iterative solvers on new_g2_2 at n_theta=64 and tolerance 0.001. A separate worker recomputes the full cubic reference, exact fixed-tangent upper bound and interlevel reference. The output includes both timed states and a JSON report of the tolerance and coverage checks. The table script reads the archived runs rather than the smoke runs.

## Tables and figures

| Item | Data and generation |
| --- | --- |
| Tables 1–3 | data/main/runs.csv supports Tables 1 and 2 and Table 3(a). Table 3(b) uses the archived sequential retest of the largest twin-inclusion case in data/retest/runs.csv. |
| Table B.1 | data/retest/runs.csv and data/retest/paired_summary.csv contain the 40 sequential runs and full median cost breakdown. Table B.1 reports linear and total CPU medians and the count of paired wins. |
| Tables B.3–B.4 | The archived data and commands below rebuild coarse bounds, contrast pairs and effectivities. |
| Table B.2 | The nine full-precision parameter rows are in the material manifest below solver/baseline_sources/code/hierarchical_p3. The table script gives the rounded display values. |
| Section 5 layer-stress result | data/paper_tables/layer_stress.csv and layer_summary.json use the offline reference stress norms in data/main_0, main_1 and main_2. |
| Figure 1 | make_twin_inclusion.py reads the archived independent reference state for new_g2_2 at n_theta=64. It verifies the band norm before plotting. |
| Figure 2 | make_comparison.py aggregates audited states by material, mesh, tolerance and method. |

The tables under data/paper_tables are snapshots for checking a rebuild. The row-level records contain the methods, timing order, certificates, observed errors and reference file names. The lane field in data/main/runs.csv and data/external/runs.csv identifies the directory under data containing the associated states and references. Tables B.1–B.4 appear in the manuscript and can be regenerated as CMAME_appendix_tables.tex.

    python make_twin_inclusion.py --out rebuilt_figure_1
    python make_comparison.py --out rebuilt_figure_2
    python data/audit_curved_maps.py --out rebuilt_curved_maps.csv

For Section 5.2, the table builder also writes block_pcg_resampling.csv. It enumerates all ordered samples with replacement of the six material-wise paired CPU reductions in each group. The 2.5th and 97.5th percentiles of the sample means form descriptive intervals.

## Retiming

The shared-factor retest runs the same five configurations, with four order-balanced pairs of fresh single-thread processes per configuration.

    python retime_shared_factors.py --out new_retest

The full experiment driver can likewise rerun the three archived main lanes and three external lanes. For each lane index j in 0, 1 and 2, run the following commands with that index. To reproduce the original scheduling, run the three main lanes concurrently, then the three external lanes. These commands write below results.

    python solver/code/revision_experiments.py suite main --shards 3 --shard j
    python solver/code/revision_experiments.py suite external --shards 3 --shard j

The archived retest includes the inner bound in its direction timer. The terminal directional solve is reported separately in its CSV and is included in all linear-stage totals. The archived direct Newton comparison includes an unused terminal tangent and is an implementation reference. Upper bounds are computed in double precision and checked independently on the archived terminal states.

The numerical workers use the archived deterministic finite-element solver and frozen initializer.

The file SHA256SUMS.txt lists the archived file hashes.

## Targeted verification in Section 5.3

Table B.3 uses data/targeted/layer. The input folder data/targeted/initializer_input contains the 16 saved cubic states and their original records. The coarse-only control regenerates the two independent equilibria and then updates the quadratic field while keeping the cubic terminal state and bound fixed.

Table B.4 uses data/targeted/contrast. The folder contains 24 runs, three independent audits, every timed terminal state, and the paired and per-configuration timing summaries. The mesh invariance report records identical nodes, connectivity, material phase labels and band masks across the contrast sweep.

    python targeted/check_coarse_interval.py --out layer_replay
    python targeted/contrast_study.py run --out contrast_replay
    python targeted/summarize_archived.py --out revised_tables
    python targeted/build_appendix.py --out appendix_tables_rebuilt.tex

The timing driver runs four order-balanced, single-threaded pairs at each contrast on the 19,549-DOF twin-inclusion mesh. It compares inherited Schur with full-space block PCG at a common target of 0.001. The offline audits are run after the timed solves. Process CPU is host-dependent. The solver implementation, experimental inputs, and archived records used in the paper are included here.

The radius-to-center ratios in Table B.3(b) use the sum of the two algebraic error bounds divided by the computed band-stress separation. The Table B.4 reductions from the method medians and reductions within individual pairs are different summaries. The paired output retains process order, unrounded timings and both losses. Each Table 3(b) timing comes from one of four fresh single-thread workers per method and is summarized by its median.
