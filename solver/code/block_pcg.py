"""Full-space fixed-tangent PCG using the same inherited block factors."""
import numpy as np

from full_p3_schur_reusable_tangent import CertifiedBlockSchur


class FullSpacePCG(CertifiedBlockSchur):
    def matvec(self, p):
        pa, pi = p[self.active_idx], p[self.inactive_ids]
        out = np.empty_like(p)
        out[self.active_idx] = self.Aaa @ pa + self.C @ pi
        out[self.inactive_ids] = self.C.T @ pa + self.Aii @ pi
        return out

    def precondition(self, r):
        out = np.empty_like(r)
        out[self.active_idx] = self.lu_a.solve(r[self.active_idx])
        out[self.inactive_ids] = self.lu_L.solve(r[self.inactive_ids])
        return out

    def residual_upper_bound(self, g):
        ga, gi = g[self.active_idx], g[self.inactive_ids]
        z = self.lu_a.solve(ga)
        d = gi - self.C.T @ z
        return max(float(ga @ z + d @ self.lu_L.solve(d)), 0.)

    def solve(self, rhs):
        p = np.zeros_like(rhs)
        if not np.any(rhs):
            return p, 0., dict(iterations=0, gap=0.)
        r = rhs.copy()
        z = self.precondition(r)
        direction = z.copy()
        rz = float(r @ z)
        for step in range(1, self.maxit + 1):
            applied = self.matvec(direction)
            curvature = float(direction @ applied)
            if curvature <= 0 or rz <= 0:
                raise RuntimeError("Full-space PCG lost positive curvature")
            alpha = rz / curvature
            p += alpha * direction
            r -= alpha * applied
            kp = self.matvec(p)
            energy = float(p @ kp)
            gap = self.residual_upper_bound(rhs - kp)
            if energy > 0 and gap <= self.eta**2 * energy:
                bound = 2 * float(rhs @ p) - energy + gap
                return p, self.c0 * max(bound, 0.), dict(iterations=step, gap=gap)
            z = self.precondition(r)
            new_rz = float(r @ z)
            direction = z + (new_rz / rz) * direction
            rz = new_rz
        raise RuntimeError("Full-space PCG did not meet its certified inner tolerance")
