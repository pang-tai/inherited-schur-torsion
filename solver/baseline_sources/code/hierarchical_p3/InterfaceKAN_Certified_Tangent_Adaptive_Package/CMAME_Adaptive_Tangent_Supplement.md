---
title: Certified tangent transfer and stress-directed refinement for interface neural surrogates
subtitle: Theory and independent numerical assessment
---

# 1. Scope and motivation

This study extends the tangent-transfer analysis of the fixed InterfaceKAN–16D surrogate. The network, material law, training data and original sixteen-dimensional energy projection are unchanged. A separate P2 correction branch is introduced to control the stress error. Its cost is compared with direct P2 solutions, including interface-distance refinement. Neither the reference solution nor stress labels enter the correction, marking or stopping rules.

The distinction between the algebraic error in a fixed discrete space and the spatial discretization error is essential. The analysis below establishes computable bounds for the former. An equilibrated-flux construction also gives a continuum bound under exact integration. Nonlinear adaptive stopping and flux equilibration have established precedents [1–3]. The contribution considered here is the integration of a stress-band certificate and a nonnegative local stress indicator with an interface neural surrogate. Mesh convergence and competitive computational cost are separate numerical questions.

# 2. Computable stress certificates

## 2.1. Discrete monotonicity

Let $D_\kappa v=(\kappa v_\xi,v_\eta)^\top$, $\kappa=0.3$, and $\tau(v)=(v_\eta,-\kappa v_\xi)^\top$. The compliance is $q=s_q/\chi$ in the inclusion and $q=s_q$ in the matrix. Here $s_q>0$, $\chi>1$ and $\lambda\geq0$. On a phase-fitted P2 mesh, the quadrature energy is

$$\mathcal E_h(v)=\sum_{T,\ell}\omega_{T,\ell}\left[\frac{q_T}{2}|B_{T,\ell}v|^2+\frac{\lambda q_T^2}{3}|B_{T,\ell}v|^3-2N_{T,\ell}^\top v_T\right].$$

The assembly operators $B_{T,\ell}$ include $D_\kappa$ and the free-degree-of-freedom restriction. Assume positive quadrature weights and a nondegenerate discrete gradient norm. The minimum compliance is $q_{\mathrm{min}}=s_q/\chi$. Let $R_h=\nabla\mathcal E_h$, $K_h=\nabla^2\mathcal E_h$, and

$$A_h=\sum_{T,\ell}\omega_{T,\ell}q_T B_{T,\ell}^\top B_{T,\ell}=K_h(0).$$

For $g\ne0$, the constitutive tangent is

$$H(g)=(q_T+\lambda q_T^2|g|)I+\lambda q_T^2\frac{gg^\top}{|g|},$$

with $H(0)=q_TI$. Hence $K_h(v)\succeq A_h\succ0$ on the homogeneous Dirichlet space. The equilibrium $u_{h,\mathrm{eq}}$ is unique. Denote the matrix norm by $\|x\|_A=(x^\top Ax)^{1/2}$.

**Proposition 1 (computable discrete stress bound).** Let $\mathcal B_\delta=\{x:\operatorname{dist}(x,\Gamma)\leq\delta\}$. The norm $\|\tau(v)\|_{\Gamma,h}$ uses the native positive quadrature weights at points in $\mathcal B_\delta$. Then

$$\|\tau(v-u_{h,\mathrm{eq}})\|_{\Gamma,h}\leq b_h(v),\qquad b_h(v)=q_{\min}^{-1/2}\|R_h(v)\|_{A_h^{-1}}.$$

*Proof.* With $e=v-u_{h,\mathrm{eq}}$, monotonicity and duality yield

$$\|e\|_{A_h}^2\leq R_h(v)^\top e\leq\|R_h(v)\|_{A_h^{-1}}\|e\|_{A_h}.$$

Since $|\tau(e)|=|D_\kappa e|$, restriction to the band gives $\|\tau(e)\|_{\Gamma,h}^2\leq q_{\min}^{-1}\|e\|_{A_h}^2$. Combining the inequalities proves the result. $\square$

The bound contains no unknown solution norm or tangent Lipschitz constant. It concerns the quadrature-defined discrete problem, not a continuum pointwise stress error.

## 2.2. Two-sided tangent certificate

Define the Newton correction and the corrected field by

$$K_h(v)z_h=R_h(v),\qquad v_{\mathrm{N}}=v-z_h.$$

Set $\eta_h=\|\tau(z_h)\|_{\Gamma,h}$ and $B_h=b_h(v_{\mathrm{N}})$. Proposition 1 and the decomposition $v-u_{h,\mathrm{eq}}=z_h+(v_{\mathrm{N}}-u_{h,\mathrm{eq}})$ imply

$$\max(0,\eta_h-B_h)\leq\|\tau(v-u_{h,\mathrm{eq}})\|_{\Gamma,h}\leq\eta_h+B_h.$$

The same bound applies to the continuous-to-discrete estimator. If $v$ is the P2 interpolant of a continuous surrogate $u_c$ and all stress evaluations use the same native quadrature points, the vector estimate is $\tau(u_c)-\tau(v)+\tau(z_h)$. Its difference from $\tau(u_c)-\tau(u_{h,\mathrm{eq}})$ has norm at most $B_h$.

## 2.3. Local stress density and marking

For each element define

$$\eta_T^2=\sum_{\ell:\,x_{T,\ell}\in\mathcal B_\delta}\omega_{T,\ell}|B_{T,\ell}z_h|^2,\qquad \eta_h^2=\sum_T\eta_T^2.$$

Let $E_T$ denote the corresponding true same-space stress-error norm. The triangle inequality on each element and Proposition 1 give

$$\sum_T(E_T-\eta_T)^2\leq B_h^2.$$

**Proposition 2 (certified error capture).** Let $\mathcal M_h$ satisfy $\sum_{T\in\mathcal M_h}\eta_T^2\geq\vartheta\eta_h^2$, $0<\vartheta\leq1$. If the total stress error is nonzero and $\eta_h+B_h>0$, then

$$\frac{\sum_{T\in\mathcal M_h}E_T^2}{\sum_T E_T^2}\geq\left(\frac{\max(0,\sqrt\vartheta\eta_h-B_h)}{\eta_h+B_h}\right)^2.$$

*Proof.* The numerator square root is bounded below by $\max(0,\sqrt\vartheta\eta_h-B_h)$. The denominator square root is bounded above by $\eta_h+B_h$. $\square$

For comparison, an adjoint $\psi_h$ satisfying $K_h(v)^\top\psi_h=S_h^\top W_hS_h z_h$ gives the signed identity $\eta_h^2=\sum_T R_T(v)^\top\psi_h$. Here $S_h$ maps nodal values to the native band stresses and $W_h$ contains their quadrature weights. The signed contributions identify residual sensitivity, whereas $\eta_T$ identifies local stress error. Neither result implies reduction of the spatial error following remeshing.

## 2.4. Stress-based stopping

For a requested discrete relative error $\epsilon_\Gamma>0$, stop the damped Newton iteration when

$$b_h(v)\leq\frac{\epsilon_\Gamma}{1+\epsilon_\Gamma}\|\tau(v)\|_{\Gamma,h}.$$

If $\|\tau(v)\|_{\Gamma,h}>0$, Proposition 1 then gives

$$\frac{\|\tau(v-u_{h,\mathrm{eq}})\|_{\Gamma,h}}{\|\tau(u_{h,\mathrm{eq}})\|_{\Gamma,h}}\leq\epsilon_\Gamma.$$

The factorization of $A_h$ is reused within each mesh. Armijo backtracking is applied to the nonlinear energy. The stopping condition controls the same-space algebraic error. It is not a mesh acceptance criterion.

# 3. Continuum bound by flux equilibration

Write $Q=\operatorname{diag}(\kappa,1)$ and $F(g)=(q+\lambda q^2|g|)g$. Let $u_{\mathrm{eq}}$ denote the continuous equilibrium. The physical conormal flux is $QF(D_\kappa u_{\mathrm{eq}})$. For a conforming field $v$ with $F(D_\kappa v)\in L^2(\Omega)^2$, take any $J\in H(\mathrm{div};\Omega)$ satisfying $-\nabla\cdot J=2$. The weak equations imply

$$\int_\Omega [F(D_\kappa v)-F(D_\kappa u_{\mathrm{eq}})]\cdot D_\kappa(v-u_{\mathrm{eq}})\,dx=\int_\Omega [F(D_\kappa v)-Q^{-1}J]\cdot D_\kappa(v-u_{\mathrm{eq}})\,dx.$$

Pointwise monotonicity and weighted Cauchy–Schwarz yield the continuum estimate

$$\|\tau(v-u_{\mathrm{eq}})\|_{L^2(\mathcal B_\delta)}\leq\mathcal M(v,J),\qquad \mathcal M(v,J)=\frac{\|q^{-1/2}[F(D_\kappa v)-Q^{-1}J]\|_{L^2(\Omega)}}{\sqrt{q_{\min}}}.$$

The coefficient $q$ in this integral is the true material coefficient, not the mesh phase label. A divergence-equilibrated field is obtained from any continuous stream function $\varphi\in H^1(\Omega)$ through

$$J=(0,-2\eta)^\top+(\partial_\eta\varphi,-\partial_\xi\varphi)^\top.$$

The distributional divergence of the second term vanishes. The stream function is computed by minimizing the squared flux mismatch in a conforming P2 space, fixing one nodal value to remove the constant nullspace. This requires a linear system. If $w$ is the corrected P2 field, put $d_\Gamma=\|\tau(u_c)-\tau(w)\|_{L^2(\mathcal B_\delta)}$. The triangle inequality gives

$$\max(0,d_\Gamma-\mathcal M(w,J))\leq\|\tau(u_c-u_{\mathrm{eq}})\|_{L^2(\mathcal B_\delta)}\leq d_\Gamma+\mathcal M(w,J).$$

 Exact integration, or an independently certified integration enclosure, is required for a numerical continuum certificate. The quadrature study below does not provide such an enclosure.

# 4. Numerical assessment

## 4.1. Protocol

Eighteen new material fields (six per geometry) are generated independently of the previous development cohorts. The realized ranges are $\chi\in[2.063,2.586]$, $\lambda\in[1.739,2.694]$ and $s_q\in[0.870,1.159]$. The three frozen networks use initialization seeds 115–117. No retraining is performed. The band width is $\delta=0.10$ and the discrete stopping tolerance is $\epsilon_\Gamma=0.005$.

The initial P2 mesh uses 12 interface segments and one red refinement. Two twin-inclusion cases require 16 segments following a geometry-only validity check. The determinant of the quadratic isoparametric mapping is minimized over the reference triangle by evaluating the vertices, admissible edge stationary points and admissible interior stationary points. Nonpositive determinants trigger rejection. Stress evaluation uses a curved inverse-map containment test; points are not evaluated by extrapolation from an adjacent straight triangle. The minimum determinant among the accepted meshes is $3.88\times10^{-7}$ in the stated coordinates. This quality check is numerical, not an interval-arithmetic proof of validity.

The independent reference uses 32 segments and two refinements. Its maximum relative algebraic residual is $2.81\times10^{-13}$. Evaluation on the 32-segment reference quadrature gives a mean 24-to-32-segment relative stress difference of 1.18% in the band and 1.52% at the one-sided probes. The maxima are 2.10% and 2.55%. All methods are evaluated on the same reference band points and the same one-sided probes. Neither reference is used in marking.

## 4.2. Certificate and local identification

**Table 1.** Discrete certificate audit over 54 seed–material pairs.

| Quantity | Result |
|:--|--:|
| Mean effectivity $\eta_h/\|\tau(v-u_{h,\mathrm{eq}})\|_{\Gamma,h}$ | 1.0410 |
| Effectivity range | 0.9977–1.0952 |
| Two-sided interval coverage | 54/54 |
| Remaining-error bound coverage | 54/54 |
| Median $B_h/\eta_h$ | 0.2510 |
| Mean remaining same-space error after one Newton step | 5.97% of initial error |
| Maximum absolute local density sum discrepancy | $1.74\times10^{-18}$ |
| Mean local density rank correlation | 0.9991 |
| Mean absolute adjoint contribution rank correlation | 0.6223 |
| Mean true error-square fraction captured by top 10% of elements | 76.84% |
| Mean certified lower fraction for the marked set | 23.50% |

The correlations use only elements containing band quadrature points. The one-step energy decreases in all 54 cases. All 216 certified solves, including three marked-mesh variants, satisfy the requested tolerance after two Newton updates. The maximum computed relative certificate is 0.4834%. On the initial mesh, the maximum observed relative same-space stress error after stopping is 0.1445%. This error is measured against a converged solution in the same space. The exact-arithmetic bound is implemented with floating-point linear solves; the numerical audit is not an interval certification.

## 4.3. Refinement and computational cost

The refinement methods mark the highest-ranked 10% of the initial elements, with conforming closure. Density uses the local squared tangent stress; DWR-band uses the magnitude of the adjoint contribution restricted to band elements. Interface selects elements by centroid distance to the interface. Direct interface refinement uses the same mesh rule but solves from zero without the neural projection. Direct uniform P2 uses 28 interface segments for single inclusions and 24 for twins, with one red refinement. Thus the degree-of-freedom counts are comparable, not exactly matched.

**Table 2.** Mean relative stress errors and recorded CPU cost. Direct methods have 18 runs; neural methods have 54 runs. Errors are relative to the finer P2 reference. CPU excludes reference generation and dense validation, and includes mesh construction, relevant network/projection work, indicators, correction, and recorded probe evaluation. Probe-map caching is retained within a mesh; it favours later methods sharing that mesh. The CPU differences are not equal-time training comparisons.

| Method | DOFs | Band (%) | Probes (%) | CPU (s) |
|:--|--:|--:|--:|--:|
| KAN16–P2 interpolation | 543 | 16.378 | 17.158 | 0.064 |
| One Newton update | 543 | 4.056 | 4.058 | 0.073 |
| Certified low P2 | 543 | 3.850 | 3.738 | 0.080 |
| Density refinement | 828 | 2.966 | 2.998 | 0.129 |
| DWR-band refinement | 850 | 2.882 | 2.904 | 0.125 |
| Interface refinement (KAN start) | 824 | 3.023 | 2.991 | 0.120 |
| Direct low P2 | 543 | 3.850 | 3.738 | 0.051 |
| Direct uniform P2 | 860 | 3.702 | 3.569 | 0.071 |
| Direct interface refinement | 824 | 3.023 | 2.990 | 0.090 |

The density rule reduces the mean band error relative to direct uniform P2 by 0.736 percentage points. The paired, geometry-stratified material-bootstrap 95% interval is [-0.795, -0.680] percentage points. The DWR-band rule reduces it by 0.820 points, with interval [-0.883, -0.761]. Both rules improve all 18 material averages over the uniform baseline. Their mean CPU costs are larger.

Against direct interface refinement, the density rule changes the band error by -0.057 points (95% interval [-0.137, 0.024]); DWR-band changes it by -0.141 points ([-0.238, -0.044]). The latter accuracy gain is accompanied by an additional mean CPU cost of 0.035 s. These small differences also warrant reference refinement checks. The nonnegative density identifies the algebraic stress error more accurately than the signed indicator, but it is not a better predictor of spatial refinement benefit in this experiment.

**Table 3.** Geometry-specific mean band errors (%) against the same fine P2 reference.

| Geometry | Density | DWR-band | Direct interface | Direct uniform |
|:--|--:|--:|--:|--:|
| Ellipse | 2.541 | 2.545 | 2.432 | 3.328 |
| Superellipse | 2.351 | 2.289 | 2.364 | 3.386 |
| Twin inclusions | 4.005 | 3.812 | 4.273 | 4.392 |

The direct low P2 solve achieves practically the same accuracy as certified low P2, with lower end-to-end cost. One Newton correction substantially improves the interpolated neural field, but the remaining error is predominantly spatial. The present refinement rules therefore establish accuracy gains at comparable mesh sizes, not a competitive end-to-end CPU advantage.

## 4.4. Flux majorant audit

For seed 115, the stream-function recovery is evaluated on all 18 new materials for the initial P2 interpolant, its one-step correction and the converged low P2 field. An 8-by-8 Duffy quadrature is used in recovery; 12-by-12 and 24-by-24 rules evaluate the recovered majorant, with the actual phase coefficient at each integration point. The integral estimate is divided by the reference band stress norm for comparison.

**Table 4.** Quadrature-evaluated continuum majorant and observed fine-P2 band error (18 fields, seed 115).

| Field | Observed error (%) | Majorant, 24-by-24 (%) | Mean effectivity | Recovery CPU (s) |
|:--|--:|--:|--:|--:|
| KAN16–P2 | 15.330 | 120.104 | 8.83 | 0.0380 |
| One Newton update | 4.000 | 83.781 | 21.52 | 0.0373 |
| Direct low P2 | 3.850 | 83.519 | 22.12 | 0.0376 |

The maximum change from 12-by-12 to 24-by-24 quadrature is 1.23% of the latter majorant. The exact continuum inequality is valid under the assumptions of Section 3, but the evaluated numbers are not certified integral enclosures. The majorant is too conservative to govern a small prescribed band-stress tolerance at the present mesh resolution.

# 5. Implications for the manuscript

The same-space stress certificate and the local capture result are established independently of any training modification. The discrete numerical audit confirms their applicability on the stated material cohort. The refinement experiment also shows a reduction in stress error at comparable DOF counts relative to uniform P2. It does not establish lower CPU cost than direct interface refinement. The continuous flux majorant requires a sharper reconstruction and certified integration before being used as an acceptance criterion.

A further methodological development should distinguish the initial surrogate's algebraic error from the discretization error of the corrected field. The latter may be estimated from a lifted coarse equilibrium in a genuinely enriched test space, followed by tangent transfer and local marking. A proof of mesh-error reduction would require conditions on the mesh family and the stress observation; it does not follow from Proposition 2. The original KAN–16D training and inference remain unchanged. The present results support a certified diagnostic and a refinement prototype, not a superior surrogate solver.

# References

[1] L. El Alaoui, A. Ern, M. Vohralík, Guaranteed and robust a posteriori error estimates and balancing discretization and linearization errors for monotone nonlinear problems, *Computer Methods in Applied Mechanics and Engineering* (2011), doi:10.1016/j.cma.2010.03.024.

[2] A. Ern, M. Vohralík, Adaptive inexact Newton methods with a posteriori stopping criteria for nonlinear diffusion PDEs, *SIAM Journal on Scientific Computing* 35 (2013) A1761–A1791, doi:10.1137/120896918.

[3] V. Dolejší, O. Bartoš, F. Roskovec, Goal-oriented mesh adaptation method for nonlinear problems including algebraic errors, *Computers & Mathematics with Applications* 93 (2021) 178–198, doi:10.1016/j.camwa.2021.04.004.
