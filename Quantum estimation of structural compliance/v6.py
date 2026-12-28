"""Fixed 3/5/8 spectral policy and multi-order Chebyshev residuals for Q4.

All polynomial selection uses only the small eigenvalue list. No input from a
compliance solve, eigenvector load projections or simulation is required.
"""
from dataclasses import dataclass, field
from numbers import Integral

import mpmath as mp
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog
from scipy.sparse.linalg import eigsh

from . import q4_core as q
from . import v5

NAME = "V6"
ARCHITECTURE = v5.ARCHITECTURE

MARGIN = 0.99
DEFAULT_EPS = 2.e-4
DPS = 85


class DesignError(ArithmeticError):
    """The requested V6 design failed a numerical or feasibility check."""


def eigenvalue_count(nx, ny):
    """S <= 1/2, 1/2 < S < 3, S >= 3. Use exact integer comparisons."""
    nx, ny = q.size_check(nx, ny)
    return 3 if 2*nx <= ny else (8 if nx >= 3*ny else 5)


def settings(eps, max_degree):
    if isinstance(eps, (bool, np.bool_)) or not np.isfinite(eps) or not 0 < eps < 1:
        raise ValueError("Require 0 < eps < 1.")
    if isinstance(max_degree, bool) or not isinstance(max_degree, Integral) or max_degree < 1:
        raise ValueError("max_degree must be a positive integer.")


def low_modes(K, count):
    """Smallest eigenvalues and residual diagnostics. Discard vectors on return."""
    n = K.shape[0]
    if count > n:
        raise DesignError(f"Only {n} free DOFs for {count} requested eigenvalues.")
    if n <= 512 or count >= n-1:
        values, vectors = eigh(K.toarray(), subset_by_index=[0, count-1], driver='evr')
        method = "symmetric subset"
    else:
        values, vectors = eigsh(K, k=count, sigma=0., which="LM", tol=1.e-12,
                                v0=np.random.default_rng(13).normal(size=n))
        perm = values.argsort()
        values, vectors = values[perm], vectors[:, perm]
        method = "sparse shift-invert"
    residuals = np.linalg.norm(K @ vectors - vectors*values, axis=0)
    if not np.isfinite(values).all() or values[0] <= 0:
        raise DesignError("Stiffness spectrum is not positive and finite.")
    if not np.isfinite(residuals).all() or np.max(residuals/values) > 1.e-7:
        raise DesignError("The low eigenpairs are insufficiently resolved.")
    return values, residuals, method


def _support(rows, m):
    """QR-preconditioned l1 LP supplies a candidate basis, never the final weights."""
    A = np.array(rows, dtype=float)
    n = len(rows)
    Q, U = np.linalg.qr(A.T, mode="reduced")
    cond = float(np.linalg.cond(A))
    if np.isfinite(cond) and cond < 1.e15:
        rhs = np.linalg.solve(U.T, np.eye(n)[0])
        rhs /= np.linalg.norm(rhs)
        result = linprog(np.ones(2*(m+1)), A_eq=np.c_[Q.T, -Q.T], b_eq=rhs,
                         bounds=(0, None), method="highs-ds",
                         options={"primal_feasibility_tolerance": 1.e-9,
                                  "dual_feasibility_tolerance": 1.e-9})
        if result.success:
            signed = result.x[:m+1] - result.x[m+1:]
            chosen = np.sort(np.argsort(-abs(signed))[:n])
            if abs(signed[chosen]).min() > 1.e-15:
                return list(map(int, chosen)), cond, "QR + HiGHS"
    # A small basis next to m works even when double precision cannot select it.
    return list(range(m-n+1, m+1)), cond, "exchange only"


@dataclass
class MultiFilter:
    m: int
    g: float
    indices: tuple
    weights: tuple            # decimal strings preserve cancellation in the gap
    bound: float
    diagnostics: dict = field(default_factory=dict)
    name: str = "multi"

    @property
    def degree(self):
        return 2*self.m-1

    def residual(self, z):
        """Stable both on the target interval and on the extrapolation interval."""
        z = np.asarray(z, dtype=float)
        u = z.reshape(-1)
        if not np.all(np.isfinite(u)) or np.any(u < 0) or np.any(u > 1+1.e-10):
            raise ValueError("Residual input must be normalized squared singular values.")
        out = np.empty_like(u)
        inside = u >= self.g
        angle = 2*np.arcsin(np.sqrt(np.clip((u[inside]-self.g)/(1-self.g), 0., 1.)))
        out[inside] = sum(float(a)*np.cos(j*angle) for a,j in zip(self.weights,self.indices))
        if not inside.all():
            ctx = mp.mp.clone()
            ctx.dps = DPS
            g = ctx.mpf(self.g)
            weights = tuple(ctx.mpf(a) for a in self.weights)
            for i in np.flatnonzero(~inside):
                theta = ctx.acosh(1+2*(g-float(u[i]))/(1-g))
                out[i] = float(ctx.fsum(a*ctx.cosh(j*theta)
                                        for a,j in zip(weights,self.indices)))
        return out.reshape(z.shape)


def _order(ctx, rates, g, m):
    """Solve one finite LP with high precision primal and dual checks.

    For each interpolation point, divide the row by cosh(m*h_i). Use a unit
    right-hand side, then remove cosh(m*h_0) from the weights. If QR/HiGHS
    chose an inaccurate basis, exchange columns using the reduced costs.
    """
    n = len(rates)
    rows = []
    for r in rates:  # r_i = exp(-h_i)
        powers = [ctx.one]
        for _ in range(2*m):
            powers.append(powers[-1]*r)
        denom = 1+powers[-1]
        rows.append([(powers[m-j]+powers[m+j])/denom for j in range(m+1)])
    idx, cond, seed = _support(rows, m)
    rhs = ctx.matrix([1]+[0]*(n-1))
    seen = set()
    for pivot in range(300):
        labels = tuple(sorted(idx))
        if labels in seen:
            raise DesignError("Repeated LP basis.")
        seen.add(labels)
        B = ctx.matrix([[row[j] for j in idx] for row in rows])
        x = ctx.lu_solve(B, rhs)
        dual = ctx.lu_solve(B.T, ctx.matrix([ctx.sign(t) for t in x]))
        prices = [ctx.fsum(dual[i]*rows[i][j] for i in range(n)) for j in range(m+1)]
        j = max(range(m+1), key=lambda j: abs(prices[j]))
        peak = abs(prices[j])
        if peak <= 1 + ctx.mpf('1e-28'):
            break
        col = ctx.matrix([row[j]*ctx.sign(prices[j]) for row in rows])
        direction = ctx.lu_solve(B, col)
        possible = [(t/direction[i],i) for i,t in enumerate(x) if t*direction[i] > 0]
        if not possible:
            raise DesignError("LP pivot failed.")
        idx[min(possible)[1]] = j
    else:
        raise DesignError("LP refinement exceeded its iteration budget.")
    r0 = rates[0]**m
    scale = 2*r0/(1+r0*r0)
    labels, coefficients = zip(*sorted(zip(idx, (t*scale for t in x))))
    upper = ctx.fsum(abs(t) for t in coefficients)
    lower = dual[0]*scale/max(1,peak)
    # Test original, unscaled constraints. They may involve severe cancellation.
    defect = max(abs((B*x-rhs)[i])*scale*(rates[i]**m+rates[i]**(-m))/2 for i in range(n))
    if defect > ctx.mpf('1e-22') or abs(upper-lower) > upper*ctx.mpf('1e-20'):
        raise DesignError("Ill-conditioned interpolation constraints or dual mismatch.")
    info = dict(condition=float(cond) if np.isfinite(cond) else None, seed=seed, pivots=pivot,
                lower=float(lower), upper=float(upper), constraint_defect=float(defect))
    if not np.isfinite(info['upper']) or info['upper'] <= 0:
        raise DesignError("Coefficient bound outside floating-point range.")
    return MultiFilter(m, float(g), labels, tuple(ctx.nstr(t,DPS) for t in coefficients),
                       float(upper), info)


def multi_design(z, eps=DEFAULT_EPS, max_degree=8191):
    """Find the first m passing the coefficient-sum test for the given spectrum."""
    settings(eps, max_degree)
    z = np.asarray(z, float)
    if z.ndim != 1 or len(z) < 2 or not np.all(np.isfinite(z)) or z[0] <= 0 or z[-1] > 1:
        raise DesignError("Invalid normalized eigenvalues.")
    if np.any(np.diff(z) <= 1.e-10*z[1:]):
        raise DesignError("Clustered or unordered eigenvalues.")
    g = float(MARGIN**2*z[-1])
    if g <= z[-2]:
        raise DesignError("The spectral margin intersects the last fitted mode.")
    ctx = mp.mp.clone()
    ctx.dps = DPS
    G = ctx.mpf(g)
    heights = [ctx.acosh(1+2*(G-float(t))/(1-G)) for t in np.r_[0.,z[:-1]]]
    rates = [ctx.exp(-x) for x in heights]
    cap = int((max_degree+1)//2)
    # At zero |T_j| <= cosh(m*h0), hence sum |a_j| >= sech(m*h0).
    first = max(len(z)-1, int(ctx.ceil(ctx.acosh(1/ctx.mpf(float(eps)))/heights[0])))
    if first > cap:
        raise DesignError("No feasible multi-order degree within the allowed budget.")
    cache = {}

    def solve(m):
        if m not in cache:
            cache[m] = _order(ctx, rates, G, m)
        return cache[m]

    lo, hi = first, first
    while solve(hi).bound > eps:
        if hi == cap:
            raise DesignError("No multi-order polynomial met the residual bound within max_degree.")
        lo, hi = hi+1, min(cap, 2*hi)
    while lo < hi:
        mid = (lo+hi)//2
        if solve(mid).bound <= eps:
            hi = mid
        else:
            lo = mid+1
    result = solve(lo)
    previous = solve(lo-1) if lo > first else None
    result.diagnostics.update(evaluated_orders=sorted(cache), analytic_floor=first,
                              preceding_bound=previous.bound if previous else None,
                              preceding_dual=previous.diagnostics["lower"] if previous else None)
    return result


def build(nx,ny,K,F,ke,eps,max_degree):
    """Use only the multi-order filter; never compare to or call V5 design.

    A longer V6 polynomial is a valid experimental outcome. An infeasible
    eigenvalue policy is reported explicitly, without changing the version.
    """
    settings(eps,max_degree)
    L=q.Layout(nx,ny)
    _,theta,emax=q.element_modes(ke)
    beta=4.*emax
    need=eigenvalue_count(nx,ny)
    w,res,method=low_modes(K,need)
    filt=multi_design(w/beta,eps=eps,max_degree=max_degree)
    gamma,phi,c,it,err=q.phase_solution(filt)
    info=dict(slenderness=nx/ny,requested=need,fitted=need-1,margin=MARGIN,
              eigenvalues=w.tolist(),eigenpair_residuals=res.tolist(),solver=method,
              orders=list(filt.indices),residual_coefficients=list(filt.weights),
              lp=filt.diagnostics,precision_digits=DPS)
    model=q.Model(L,K,F,theta,beta,filt,gamma,phi,c,it,err,info)
    return v5.hybrid_program(model)
