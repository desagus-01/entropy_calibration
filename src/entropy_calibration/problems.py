"""Problem construction, feasibility, and preprocessing utilities."""

from typing import TypedDict

import cvxpy
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from scipy.optimize import linprog


class CalibrationProblem(TypedDict):
    """Generated calibration data and feasibility diagnostics."""

    features: np.ndarray
    prior: np.ndarray
    targets: np.ndarray
    adjustment_scale: float
    feasibility_margin: float


def primal_solver(
    features: np.ndarray, prior: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Solve the primal KL calibration problem with CVXPY/CLARABEL."""
    posterior = cvxpy.Variable(len(prior), nonneg=True)
    objective = cvxpy.Minimize(cvxpy.sum(cvxpy.rel_entr(posterior, prior)))
    constraints = [cvxpy.sum(posterior) == 1, features.T @ posterior == targets]
    problem = cvxpy.Problem(objective, constraints)
    problem.solve(solver=cvxpy.CLARABEL)
    if problem.status != cvxpy.OPTIMAL:
        raise RuntimeError(str(problem.status))
    if posterior.value is None:
        raise RuntimeError("Solver reported optimal status without a posterior")
    return np.asarray(posterior.value, dtype=np.float64)


def generate_targets(
    features: np.ndarray, maximum_adjustment: float = 0.1, seed: int = 42
) -> np.ndarray:
    """Generate return targets by perturbing each feature mean by volatility."""
    random_generator = np.random.default_rng(seed)
    historical_means = features.mean(axis=0)
    historical_volatilities = features.std(axis=0)
    adjustments = random_generator.uniform(
        -maximum_adjustment, maximum_adjustment, size=features.shape[1]
    )
    return np.asarray(historical_means + adjustments * historical_volatilities)


def check_feasibility(
    features: np.ndarray, prior: np.ndarray, targets: np.ndarray
) -> float | None:
    """Return the maximal feasible prior-mixture margin, or None if infeasible.

    The LP variables are the nonnegative residual mass ``u`` and margin ``t``
    in ``p = t * prior + u``. A positive returned value certifies strict
    positivity relative to the prior, subject to the LP tolerances.
    """
    number_of_scenarios = features.shape[0]
    prior_moments = features.T @ prior
    equality_matrix = np.vstack([
        np.ones(number_of_scenarios + 1),
        np.column_stack([features.T, prior_moments]),
    ])
    equality_targets = np.concatenate([[1.0], targets])
    objective_coefficients = np.zeros(number_of_scenarios + 1)
    objective_coefficients[-1] = -1.0
    bounds: list[tuple[float, float | None]] = (
        [(0.0, None)] * number_of_scenarios + [(0.0, 1.0)]
    )
    result = linprog(
        c=objective_coefficients,
        A_eq=equality_matrix,
        b_eq=equality_targets,
        bounds=bounds,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    if result.x is None:
        raise RuntimeError("LP reported success without a solution")

    margin = float(result.x[-1])
    residual_mass = result.x[:-1]
    feasible_posterior = residual_mass + margin * prior
    if (
        abs(feasible_posterior.sum() - 1) > 1e-8
        or np.max(np.abs(features.T @ feasible_posterior - targets)) > 1e-8
        or np.min(residual_mass) < -1e-9
    ):
        raise RuntimeError("LP feasibility witness failed residual checks")
    return margin


def construct_calibration_problem(
    historical_returns: np.ndarray,
    number_of_scenarios: int,
    number_of_constraints: int,
    maximum_adjustment: float = 0.1,
    seed: int = 42,
    feasibility_tolerance: float = 1e-6,
    maximum_attempts: int = 15,
) -> CalibrationProblem:
    """Select a historical window and construct strictly feasible targets."""
    if not 1 <= number_of_scenarios <= historical_returns.shape[0]:
        raise ValueError("Invalid number of scenarios")
    if not 1 <= number_of_constraints < number_of_scenarios:
        raise ValueError("Require fewer constraints than scenarios")
    if number_of_constraints > historical_returns.shape[1]:
        raise ValueError("Not enough asset columns")
    if maximum_attempts < 1:
        raise ValueError("maximum_attempts must be positive")

    random_generator = np.random.default_rng(seed)
    asset_order = random_generator.permutation(historical_returns.shape[1])
    features = np.asarray(
        historical_returns[-number_of_scenarios:, asset_order[:number_of_constraints]],
        dtype=np.float64,
    )
    prior = np.full(features.shape[0], 1.0 / features.shape[0])
    historical_means = features.T @ prior
    requested_targets = generate_targets(features, maximum_adjustment, seed)
    adjustment_scale = 1.0
    for _ in range(maximum_attempts):
        targets = historical_means + adjustment_scale * (requested_targets - historical_means)
        feasibility_margin = check_feasibility(features, prior, targets)
        if feasibility_margin is not None and feasibility_margin > feasibility_tolerance:
            return {
                "features": features,
                "prior": prior,
                "targets": targets,
                "adjustment_scale": adjustment_scale,
                "feasibility_margin": feasibility_margin,
            }
        adjustment_scale *= 0.5
    raise RuntimeError("Could not establish strict feasibility")


def standardize_problem(
    features: ArrayLike, targets: ArrayLike
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Center and scale features and targets, returning feature scales too."""
    features_array = jnp.asarray(features)
    targets_array = jnp.asarray(targets)
    feature_means = features_array.mean(axis=0)
    feature_volatilities = features_array.std(axis=0)
    if (
        not jnp.all(jnp.isfinite(feature_volatilities))
        or not jnp.all(feature_volatilities > 0)
    ):
        raise ValueError("Standardization requires positive finite volatilities")
    return (
        (features_array - feature_means) / feature_volatilities,
        (targets_array - feature_means) / feature_volatilities,
        feature_volatilities,
    )
