"""Plot the native stress mask and curved mesh for the twin-inclusion reference."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from argparse import ArgumentParser

parser = ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True, help="A new output directory")
output = parser.parse_args().out
output.mkdir(parents=True)

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "solver" / "code"
sys.path.insert(0, str(CODE))
from mechanics_sensitivity import evaluate_points
from full_p3_inherited_schur import PACKAGE_ROOT, prepare
from nested_enriched_tangent import distance_to_interface

case, nt, delta = "new_g2_2", 64, .10
manifest = pd.read_csv(PACKAGE_ROOT / "certified_results_dense/materials.csv").set_index("case")
parameters = np.asarray(json.loads(manifest.loc[case].params))
mesh, _, fine, band, *_ = prepare(case, parameters, 115, nt, nq=8, delta=delta, initial="zero")
with np.load(ROOT / "data/main_1/new_g2_2_64_reference.npz") as state:
    reference = state["reference"]
    recorded_norm = float(state["stress"])
assert reference.size == fine.ndof == 6493
assert np.isclose(fine.stress_norm(reference, band), recorded_norm, rtol=5e-12)

pairs = ((0, 1), (1, 2), (2, 0))
s = np.linspace(0, 1, 13)[:, None]
seen = {}
curves, interface_curves = [], []
for nodes, phase in zip(mesh.tri, mesh.q):
    for index, (i, j) in enumerate(pairs):
        key = tuple(sorted((nodes[i], nodes[j])))
        if key in seen:
            if seen[key] != phase:
                interface_curves.append(curve_for_key[key])
            continue
        a, b, mid = mesh.xy[[nodes[i], nodes[j], nodes[index + 3]]]
        curve = ((1-s)*(1-2*s)*a + s*(2*s-1)*b + 4*s*(1-s)*mid)
        if not seen:
            curve_for_key = {}
        curve_for_key[key] = curve
        curves.append(curve)
        seen[key] = phase

q_native = fine.points[band]
ranges = np.concatenate(interface_curves)
xlo, ylo = ranges.min(axis=0) - .20
xhi, yhi = ranges.max(axis=0) + .20
xx = np.linspace(xlo, xhi, 186)
yy = np.linspace(ylo, yhi, 155)
X, Y = np.meshgrid(xx, yy)
points = np.column_stack([X.ravel(),Y.ravel()])
assert np.max(np.abs(points)) < 1
dist = distance_to_interface(points, parameters).reshape(X.shape)
stress = np.concatenate([evaluate_points(fine, reference, p) for p in np.array_split(points, 24)])
stress = np.linalg.norm(stress, axis=1).reshape(X.shape)

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "axes.linewidth": .55, "axes.spines.right": False,
    "axes.spines.top": False, "legend.frameon": False,
})
fig, (left, right) = plt.subplots(1, 2, figsize=(7.05, 3.22))
fig.subplots_adjust(left=.085, right=.955, top=.92, bottom=.25, wspace=.32)
for ax in (left, right):
    ax.set(xlim=(xlo,xhi), ylim=(ylo,yhi), xlabel=r"$\xi$", ylabel=r"$\eta$", aspect="equal")
    ax.tick_params(length=2.8)
left.set_title("(a) Curved mesh and observation band", loc="left", weight="bold", fontsize=9)
right.set_title("(b) Equilibrium shear stress", loc="left", weight="bold", fontsize=9)
left.contourf(X, Y, dist, levels=[0,delta], colors=["#dbedf7"], zorder=0)
left.add_collection(LineCollection(curves, colors="#697582", linewidths=.35, alpha=.63, zorder=1))
left.scatter(q_native[:,0],q_native[:,1],s=.68,c="#3e89b3",alpha=.40,linewidths=0,rasterized=True,zorder=2)
for ax,color in [(left,"#182a35"),(right,"#1b2226")]:
    ax.add_collection(LineCollection(interface_curves, colors=color, linewidths=1.27,zorder=4))
handles=[
    Line2D([],[],color="#182a35",lw=1.3,label="Material interface"),
    Patch(facecolor="#dbedf7",label="Observation band"),
    Line2D([],[],color="#3e89b3",marker=".",linestyle="",label="Selected nodes")
]
field = right.pcolormesh(X,Y,stress,shading="auto",cmap="viridis",rasterized=True)
right.contour(X,Y,dist,levels=[delta],colors=["white"],linewidths=.8,linestyles="--",zorder=5)
handles.append(Line2D([],[],color="#8797a4",lw=1.2,linestyle="--",label="Band boundary"))
fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.045),ncol=4,fontsize=7,columnspacing=1.15)
bar=fig.colorbar(field,ax=right,pad=.035,shrink=.77)
bar.set_label("Shear-stress magnitude")
bar.outline.set_linewidth(.45)
for ext in ("png","pdf"):
    fig.savefig(output/f"twin_inclusion.{ext}",dpi=500)
print(f"{case}, mesh parameter {nt}, {fine.ndof} cubic unknowns, "
      f"{len(q_native)} selected nodes, verified band norm {recorded_norm:.12g}")
