"""Build the four Appendix B tables from the archived experiment tables."""
from argparse import ArgumentParser
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

TITLE = re.compile(r"\\noindent\\textbf\{Table S([1-4])\. ([^{}]+)\}")
TABULAR = re.compile(r"\\begin\{tabular\}\{[^\n]+\}\n(.*?)\\end\{tabular\}", re.S)
SCIENCE = re.compile(r"(?<![0-9.])([0-9]+\.[0-9]+)e([+-][0-9]{2})(?![0-9])")

LABELS = ("tab:app-retest", "tab:app-materials", "tab:app-layer", "tab:app-contrast")
WIDTHS = (10, 8, 7, 9)
CONTRAST_HEADERS = (
    (r"$\chi$", "Method", "Total CPU (s)", "Linear CPU (s)", "Inner steps",
     "Peak RSS (MiB)", "Rel. cert.", "Rel. error", "Effectivity"),
    (r"$\chi$", "Pair", "First", "Schur lin. (s)", "PCG lin. (s)",
     "Schur tot. (s)", "PCG tot. (s)", r"Lin. saving (\%)", r"Total saving (\%)"),
)


def numerical_value(match):
    mantissa, exponent = match.groups()
    return "0" if float(mantissa) == 0 else "$" + rf"{mantissa}\times10^{{{int(exponent)}}}$"


def cells_text(cells):
    return " & ".join(cells) + r" \\"


def panels(index, group, bodies, width):
    titles = re.findall(r"\\noindent\\textit\{(\([ab]\)[^{}]+)\}", group)
    assert len(titles) == len(bodies) == 2, (index, titles)
    parts = [r"\toprule"]
    for number, (title, body) in enumerate(zip(titles, bodies, strict=True)):
        parts.append(rf"\multicolumn{{{width}}}{{@{{}}l}}{{\textit{{{title}}}}}" + r" \\")
        first, data = body.split(r"\midrule", maxsplit=1)
        data = data.replace(r"\bottomrule", "").strip()
        if index == 4:
            column_head = cells_text(CONTRAST_HEADERS[number])
        else:
            column_head = first.replace(r"\toprule", "").strip()
        parts.extend((column_head, r"\midrule", data, r"\midrule" if number == 0 else r"\bottomrule"))
    return "\n".join(parts)


def appendix_tables(source):
    matches = list(TITLE.finditer(source))
    assert [m.group(1) for m in matches] == list("1234")
    parts = []
    for n, match in enumerate(matches):
        right = matches[n+1].start() if n+1 < len(matches) else len(source)
        rest = source[match.end():right]
        caption = re.split(r"\\(?:smallskip|begin\{center\}|medskip)", rest, maxsplit=1)[0].strip()
        caption = f"{match.group(2)} {' '.join(caption.split())}"
        bodies = TABULAR.findall(rest)
        width = WIDTHS[n]
        block = panels(n+1, rest, bodies, width) if n >= 2 else bodies[0].strip()
        block = SCIENCE.sub(numerical_value, block)
        alignment = ("lrrrrrrrrr", "llrrrrrr", "llrrrrr", "rllrrrrrr")[n]
        tabular = f"\\begin{{tabular}}{{@{{}}{alignment}@{{}}}}\n{block}\n\\end{{tabular}}\n"
        if n >= 2:
            tabular = "\\begin{adjustbox}{max width=\\linewidth}\n" + tabular + "\\end{adjustbox}\n"
        part = (
            "\\begin{table}[!htbp]\n\\centering\n"
            f"\\caption{{{caption}}}\n\\label{{{LABELS[n]}}}\n"
            "\\small\n\\setlength{\\tabcolsep}{3pt}\n"
            f"{tabular}"
            "\\end{table}\n"
        )
        if n in (2, 3):
            part = "\\clearpage\n" + part
        parts.append(part)
    return "\n".join(parts)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--from-tex", type=Path, help="Archived TeX table input")
    args = parser.parse_args()
    if args.from_tex:
        source = args.from_tex.read_text()
    else:
        with TemporaryDirectory() as temp:
            source_file = Path(temp)/"archived_tables.tex"
            subprocess.run([sys.executable, Path(__file__).with_name("build_supplement.py"),
                            "--out", source_file], check=True)
            source = source_file.read_text()
    with args.out.open("x") as stream:
        stream.write(appendix_tables(source))


if __name__ == "__main__":
    main()
