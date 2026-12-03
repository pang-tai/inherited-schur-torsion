"""Small deterministic regression checks for the revised stopping logic."""
import unittest
from types import SimpleNamespace

import full_p3_inherited_schur  # Configure experiment input paths.
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from block_pcg import FullSpacePCG
from full_p3_schur_reusable_tangent import CertifiedBlockSchur, armijo, solve_schur_chord


def model(cls, maxit=50):
    solver = cls.__new__(cls)
    solver.active_idx = np.array([0])
    solver.inactive_ids = np.array([1,2])
    solver.Aaa = csc_matrix([[3.]])
    solver.C = csc_matrix([[.8,.5]])
    solver.Aii = csc_matrix([[2.,.3],[.3,1.9]])
    solver.lu_a = splu(solver.Aaa)
    solver.L = csc_matrix(np.eye(2))
    solver.lu_L = splu(solver.L)
    solver.ni = 2
    solver.FE = SimpleNamespace(ndof=3)
    solver.preconditioner = "fullL"
    solver.maxit = maxit
    solver.c0 = 1.
    solver.eta = .1
    return solver


class StopChecks(unittest.TestCase):
    def test_full_quadratic_bound_and_descent(self):
        r = np.array([.8,.4,-.6])
        K = np.array([[3.,.8,.5],[.8,2.,.3],[.5,.3,1.9]])
        for cls in (FullSpacePCG, CertifiedBlockSchur):
            p, ub, meta = model(cls).solve(r)
            self.assertGreaterEqual(ub+1e-14, float(r@np.linalg.solve(K,r)))
            self.assertGreaterEqual(float(r@p), .9*float(p@K@p))
            self.assertLessEqual(meta["gap"], .1**2*float(p@K@p)+1e-15)

    def test_zero_rhs(self):
        for cls in (FullSpacePCG, CertifiedBlockSchur):
            p, radius, _ = model(cls).solve(np.zeros(3))
            np.testing.assert_equal(p,np.zeros(3))
            self.assertEqual(radius,0.)

    def test_empty_band(self):
        with self.assertRaisesRegex(ValueError,"Empty stress band"):
            solve_schur_chord(None,None,np.zeros(3),np.zeros(2,dtype=bool))

    def test_linear_cap(self):
        for cls in (FullSpacePCG, CertifiedBlockSchur):
            with self.assertRaises(RuntimeError):
                model(cls,maxit=0).solve(np.array([.8,.4,-.6]))

    def test_backtracking_failure(self):
        fe = SimpleNamespace(evaluate=lambda x, need: (2., x))
        with self.assertRaisesRegex(RuntimeError,"Armijo"):
            armijo(fe,np.zeros(3),np.ones(3),1.,1.)


if __name__=="__main__":
    unittest.main()
