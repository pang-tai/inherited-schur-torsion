"""Check the extrema of the quadratic mapped Jacobian over each reference triangle."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]
archive = root / "solver"
from argparse import ArgumentParser
parser = ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
output = parser.parse_args().out
sys.path.insert(0, str(archive / "code"))
from full_p3_inherited_schur import MultiCurvedP2, PACKAGE_ROOT
from nested_enriched_tangent import shape_p2

with (PACKAGE_ROOT / "certified_results_dense/materials.csv").open() as stream:
    cases = {r["case"]: json.loads(r["params"]) for r in csv.DictReader(stream)}

conditions = {}
for lane in ("main", "external"):
    with (root / "data" / lane / "runs.csv").open() as stream:
        conditions.update(dict.fromkeys((row["case"], int(row["nt"])) for row in csv.DictReader(stream)))
nodes = np.array([(0,0),(1,0),(0,1),(.5,0),(.5,.5),(0,.5)])
u, v = nodes.T
matrix = np.column_stack((np.ones(len(u)), u, v, u*u, u*v, v*v))
grad = shape_p2(np.column_stack((1-u-v,u,v)))[1]

def jacobian_min(mesh):
    jacobian = np.einsum("eic,qir->eqcr", mesh.xy[mesh.tri], grad)
    samples = np.linalg.det(jacobian)
    a, b, c, d, e, f = np.linalg.solve(matrix, samples.T)
    minimum = samples[:, :3].min(axis=1)
    for offset, slope, quad in ((a,b,d),(a,c,f),(a+c+f,b-c+e-2*f,d+f-e)):
        t = np.divide(-slope,2*quad,out=np.zeros_like(slope),where=quad!=0)
        interior = (0 < t) & (t < 1)
        minimum[interior]=np.minimum(minimum[interior],(offset+(slope+quad*t)*t)[interior])
    determinant = 4*d*f-e*e
    convex = (d>0) & (determinant>0)
    u = np.divide(e*c-2*f*b,determinant,out=np.zeros_like(b),where=convex)
    v = np.divide(e*b-2*d*c,determinant,out=np.zeros_like(c),where=convex)
    interior = convex & (u>0) & (v>0) & (u+v<1)
    value = a+b*u+c*v+d*u*u+e*u*v+f*v*v
    minimum[interior]=np.minimum(minimum[interior],value[interior])
    return float(minimum.min())

with output.open("x") as stream:
    writer = csv.writer(stream)
    writer.writerow(["case","nt","elements","min_mapped_jacobian_determinant"])
    for case, nt in conditions:
        mesh = MultiCurvedP2(cases[case], nt, 1)
        item = case, nt, mesh.elements, jacobian_min(mesh)
        writer.writerow(item)
        print(*item, flush=True)
