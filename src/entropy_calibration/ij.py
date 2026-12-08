"""Infinitesimal jackknife for normalized equality-constrained entropy calibration.

Observation multipliers a reweight the original probabilities; features and targets remain fixed.
All derivatives are evaluated at a regular baseline. Enable JAX float64 before use.
"""
from typing import NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve
from jax.scipy.special import logsumexp
from .dual import (posterior_probabilities as adjusted_probabilities, analytical_gradient,
                   analytical_hessian, dual_objective)
from .solvers import custom_newton

TOL = 1e-9

class IJState(NamedTuple):
    multipliers: jax.Array
    adjusted: jax.Array
    centered: jax.Array
    factor: jax.Array


class Fit(NamedTuple):
    multipliers: jax.Array
    iterations: int
    objective: jax.Array
    gradient: jax.Array
    hessian: jax.Array

def checked_inputs(B, q, m):
    B, q, m = map(lambda x: np.asarray(x, dtype=np.float64), (B, q, m))
    if B.ndim != 2 or q.shape != (B.shape[0],) or m.shape != (B.shape[1],):
        raise ValueError("B, q, m have inconsistent shapes")
    if not all(np.isfinite(x).all() for x in (B, q, m)):
        raise ValueError("Inputs must be finite")
    if np.any(q <= 0) or not np.isclose(q.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("Original probabilities must be strictly positive and normalized")
    return tuple(map(jnp.asarray, (B, q, m)))


def checked_weights(a, n):
    a = np.asarray(a, dtype=np.float64)
    if a.shape != (n,) or not np.isfinite(a).all() or np.any(a < 0) or not np.any(a > 0):
        raise ValueError("Require finite nonnegative weights with positive retained mass")
    return jnp.asarray(a)


@jax.jit
def reweighted_log_original(log_q, a):
    log_mass = log_q + jnp.log(a)  # log(0) = -inf, correctly excludes that scenario
    return log_mass - logsumexp(log_mass)


@jax.jit
def prepare_ij(multipliers, B, p):
    """Prepare the covariance and its Cholesky factor once, outside Newton."""
    D = B - B.T @ p
    H = D.T @ (p[:, None] * D)
    factor, _ = cho_factor(H, lower=True)
    return IJState(multipliers, p, D, factor)


def full_sensitivity(state):
    """Return the K by N matrix d(lambda)/d(a) at the baseline."""
    return cho_solve((state.factor, True), state.centered.T * state.adjusted)


@jax.jit
def ij_predict(state, B, log_q, a):
    """First-order multiplier update followed by nonlinear probability recovery."""
    rhs = state.centered.T @ (state.adjusted * (a - 1))
    lam = state.multipliers + cho_solve((state.factor, True), rhs)
    return lam, adjusted_probabilities(lam, B, reweighted_log_original(log_q, a))


@jax.jit
def influence_scores(state, z):
    """Return local derivatives of p(a) @ z, WLS residuals and slopes."""
    p, D = state.adjusted, state.centered
    centered_z = z - p @ z
    gamma = cho_solve((state.factor, True), D.T @ (p * centered_z))
    residual = centered_z - D @ gamma
    return p * residual, residual, gamma


def exact_refit(B, log_q, m, a, initial=None, tolerance=TOL):
    # Warm start WITHOUT changing custom_newton: solve for a multiplier increment.
    # The shifted log probabilities represent the same dual up to a constant.
    lp = reweighted_log_original(log_q, a)
    offset = jnp.zeros(B.shape[1], dtype=B.dtype) if initial is None else initial
    shift = lp - B @ offset
    delta, iterations = custom_newton(B, shift, m, tolerance=tolerance, compiled=True)
    lam = offset + delta
    p = adjusted_probabilities(lam, B, lp)
    return lam, p, iterations


def refit(B, log_q, m, a, initial=None, tolerance=TOL):
    # Diagnostic wrapper for small fixtures and baseline fits, not a solver change.
    lam, p, iterations = exact_refit(B, log_q, m, a, initial, tolerance)
    lp = reweighted_log_original(log_q, a)
    return Fit(lam, iterations, dual_objective(lam,B,lp,m),
               analytical_gradient(lam,B,lp,m), analytical_hessian(lam,B,lp)), p

