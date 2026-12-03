"""Build the supplementary LaTeX tables directly from archived data."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from summarize_archived import contrast_results, layer_control, read_csv

HERE = Path(__file__).resolve().parent
CASES = {"new_g0_2": "Ellipse", "new_g2_2": "Twin inclusions"}
METHODS = {"schur": "Schur", "block_pcg": "Block PCG"}


def row(*fields):
    return " & ".join(map(str, fields)) + r" \\"


def scientific(value):
    return f"{float(value):.3e}"


def contrast_label(value):
    return "2.097" if value < 3 else f"{value:g}"


def layer_rows():
    initializer_rows = []
    archived = read_csv("targeted/layer/archived_initializer_audit.csv")
    assert len(archived) == 16
    for case, label in CASES.items():
        for initial, name in (("kan", "KAN"), ("zero", "Zero")):
            group = [r for r in archived if (r["case"], r["initial"]) == (case, initial)]
            assert len(group) == 4
            assert all(r["interval_covers"] == "True" and float(r["terminal_cert"]) <= 0.001 for r in group)
            values = [scientific(median(float(r[key]) for r in group))
                      for key in ("coarse_bound", "terminal_cert", "lower", "upper")]
            n = sum(float(r["lower"]) > 0 for r in group)
            initializer_rows.append(row(label, name, *values, f"{n}/4"))
    control_rows = [
        row(CASES[r["case"]], r["coarse_steps"], scientific(r["coarse_bound"]),
            scientific(r["frozen_fine_bound"]), f'{r["radius_to_center"]:.3f}',
            scientific(r["lower"]), f'{float(r["width_pct"]):.2f}')
        for r in layer_control()
    ]
    return initializer_rows, control_rows


def contrast_rows():
    pairs, summaries = contrast_results()
    methods, comparisons = [], []
    for s in summaries:
        group = [r for r in pairs if r["level"] == s["level"]]
        for method, label in METHODS.items():
            t = lambda key: median(r[f"{method}_{key}_cpu"] for r in group)
            m = lambda key: s[f"{method}_{key}"]
            methods.append(row(contrast_label(s["contrast"]), label, f'{t("total"):.3f}', f'{t("linear"):.3f}',
                               f'{m("inner_steps"):.0f}', f'{m("rss_bytes")/2**20:.1f}',
                               scientific(m("certificate")), scientific(m("observed_error")),
                               f'{m("effectivity"):.2f}'))
        for p in group:
            comparisons.append(row(
                contrast_label(p["contrast"]), p["pair"], METHODS[p["first"]],
                f'{p["schur_linear_cpu"]:.3f}', f'{p["block_pcg_linear_cpu"]:.3f}',
                f'{p["schur_total_cpu"]:.3f}', f'{p["block_pcg_total_cpu"]:.3f}',
                f'{p["linear_reduction_pct"]:.2f}', f'{p["total_reduction_pct"]:.2f}',
            ))
    return methods, comparisons


BODY = r"""
\clearpage
\noindent\textbf{Table S3. Interlevel stress intervals and coarse accuracy.}
The ellipse and twin-inclusion fields are \texttt{new\_g0\_2} and \texttt{new\_g2\_2}, respectively.
Both use $n_\theta=128$ and a cubic relative target of $10^{-3}$.
Panel (a) gives medians of four archived runs per initializer after two quadratic Newton updates. All intervals cover the independently computed increments.
In panel (b), the terminal cubic field, its bound $B_H$ and the factor used to certify the coarse error stay fixed. Additional Newton steps update only the quadratic field.
The radius-to-center ratio is $(b_h+B_H)/s$, with center $s=\|S_H(Pv_h-v_H)\|_2$.
A ratio below one gives a positive lower endpoint. Relative width is the interval width divided by the reference increment.

\medskip
\noindent\textit{(a) Fixed coarse step count}\\[2pt]
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Case & Initial value & $b_h$ & Fine relative bound & Lower end & Upper end & Positive \\
\midrule
INITIAL_ROWS
\bottomrule
\end{tabular}

\medskip
\noindent\textit{(b) Fixed cubic field and bound}\\[2pt]
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Case & Coarse steps & $b_h$ & $B_H$ & Radius/center & Lower end & Rel. width (\%) \\
\midrule
CONTROL_ROWS
\bottomrule
\end{tabular}
\normalsize

\clearpage
\noindent\textbf{Table S4. Shared-factor solver comparison across material contrasts.}
The twin-inclusion mesh has 19,549 cubic degrees of freedom ($n_\theta=192$).
Only the material contrast $\chi$ varies. All 24 runs meet the $10^{-3}$ relative stress target and pass the offline bound and interval audits.
The linear phase includes inner bound evaluation and the terminal call. Peak RSS includes common preparation.
Panel (a) gives medians of four runs per method. Effectivity is the median of the bound divided by the observed stress error.
Panel (b) shows the run order and observed reductions within each pair. A positive reduction indicates lower CPU for Schur. Reductions use unrounded times.

\medskip
\noindent\textit{(a) Per-method medians}\\[2pt]
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}rlrrrrrrr@{}}
\toprule
 & & Total & Linear & Inner & Peak RSS & Relative & Observed & \\
$\chi$ & Method & CPU (s) & CPU (s) & steps & (MiB) & certificate & rel. error & Effectivity \\
\midrule
METHOD_ROWS
\bottomrule
\end{tabular}

\medskip
\noindent\textit{(b) Sequential timing pairs}\\[2pt]
\begin{tabular}{@{}rrlrrrrrr@{}}
\toprule
 & & & \multicolumn{2}{c}{Linear CPU (s)} & \multicolumn{2}{c}{Total CPU (s)} & \multicolumn{2}{c}{Reduction (\%)} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
$\chi$ & Pair & First & Schur & PCG & Schur & PCG & Linear & Total \\
\midrule
PAIR_ROWS
\bottomrule
\end{tabular}
\normalsize
"""



def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new .tex path")
    args = parser.parse_args()
    initials, control = layer_rows()
    methods, pairs = contrast_rows()
    body = BODY
    for marker, rows in (("INITIAL_ROWS", initials), ("CONTROL_ROWS", control),
                         ("METHOD_ROWS", methods), ("PAIR_ROWS", pairs)):
        body = body.replace(marker, "\n".join(rows))
    source = (HERE / "supplement_s1_s2.tex").read_text()
    with args.out.open("x") as stream:
        stream.write(source.replace(r"\end{document}", body + "\n" + r"\end{document}") + "\n")


if __name__ == "__main__":
    main()
