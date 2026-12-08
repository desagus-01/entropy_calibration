"""Optimization algorithms for entropy calibration."""

from collections.abc import Callable
from typing import Literal, NamedTuple, TypeAlias

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from scipy.optimize import OptimizeResult, minimize

from .dual import (
    Evaluation,
    analytical_evaluation,
    analytical_hessian_wrapper,
    analytical_objective_gradient,
    automatic_hessian,
    automatic_objective_gradient,
    candidate_dual_objective,
    compiled_analytical_evaluation,
    compiled_analytical_hessian,
    compiled_analytical_objective_gradient,
    compiled_automatic_hessian,
    compiled_automatic_objective_gradient,
    compiled_candidate_dual_objective,
    compiled_newton_direction,
    newton_direction,
)

Method: TypeAlias = Literal["Custom Newton", "trust-exact", "BFGS"]
Differentiation: TypeAlias = Literal["AD", "Analytical"]
CandidateFunction: TypeAlias = Callable[[ArrayLike, ArrayLike, ArrayLike, ArrayLike, ArrayLike], Array]


def backtracking(
    multipliers: ArrayLike,
    features: ArrayLike,
    targets: ArrayLike,
    objective: ArrayLike,
    gradient: ArrayLike,
    direction: ArrayLike,
    log_weights: ArrayLike,
    sufficient_decrease: float = 1e-4,
    contraction: float = 0.5,
    maximum_trials: int = 50,
    candidate_function: CandidateFunction = candidate_dual_objective,
) -> float:
    """Find an Armijo-acceptable step, projecting the direction only once."""
    step_size = 1.0
    features_array = jnp.asarray(features)
    targets_array = jnp.asarray(targets)
    multipliers_array = jnp.asarray(multipliers)
    gradient_array = jnp.asarray(gradient)
    direction_array = jnp.asarray(direction)
    projected_direction = features_array @ direction_array
    current_linear_term = multipliers_array @ targets_array
    directional_linear_term = direction_array @ targets_array
    directional_derivative = gradient_array @ direction_array

    if not jnp.isfinite(directional_derivative) or directional_derivative >= 0:
        raise RuntimeError("Invalid descent direction")

    for _ in range(maximum_trials):
        candidate_objective = candidate_function(
            step_size, log_weights, projected_direction,
            current_linear_term, directional_linear_term
        )
        acceptance_threshold = (
            jnp.asarray(objective)
            + sufficient_decrease * step_size * directional_derivative
        )
        if jnp.isfinite(candidate_objective) and candidate_objective <= acceptance_threshold:
            return step_size
        step_size *= contraction
    raise RuntimeError("Backtracking failed")


class NewtonFit(NamedTuple):
    """Converged multipliers and the evaluation already computed at that iterate."""

    multipliers: Array
    iterations: int
    objective: Array
    gradient: Array
    hessian: Array
    log_weights: Array


def custom_newton_fit(
    features: ArrayLike,
    log_prior: ArrayLike,
    targets: ArrayLike,
    tolerance: float = 1e-8,
    maximum_iterations: int = 100,
    compiled: bool = False,
    *,
    initial_multipliers: ArrayLike | None = None,
) -> NewtonFit:
    """Solve the reduced dual and retain the evaluation at the converged iterate."""
    evaluation_function: Evaluation = (
        compiled_analytical_evaluation if compiled else analytical_evaluation
    )
    direction_function = compiled_newton_direction if compiled else newton_direction
    candidate_function = (
        compiled_candidate_dual_objective if compiled else candidate_dual_objective
    )
    features_array = jnp.asarray(features)
    log_prior_array = jnp.asarray(log_prior)
    targets_array = jnp.asarray(targets)
    if initial_multipliers is None:
        multipliers = jnp.zeros(features_array.shape[1], dtype=features_array.dtype)
    else:
        multipliers = jnp.asarray(initial_multipliers, dtype=features_array.dtype)
        if multipliers.shape != (features_array.shape[1],):
            raise ValueError("Initial multiplier shape does not match feature count")
        if not jnp.all(jnp.isfinite(multipliers)):
            raise ValueError("Initial multipliers must be finite")

    for iteration in range(maximum_iterations + 1):
        objective, gradient, hessian, log_weights = evaluation_function(
            multipliers, features_array, log_prior_array, targets_array
        )
        if not jnp.isfinite(objective) or not jnp.all(jnp.isfinite(gradient)):
            raise RuntimeError("Nonfinite objective or gradient")
        residual = jnp.max(jnp.abs(gradient))
        if residual <= tolerance:
            return NewtonFit(multipliers, iteration, objective, gradient, hessian, log_weights)
        if iteration == maximum_iterations:
            break
        direction = direction_function(hessian, gradient)
        step_size = backtracking(
            multipliers, features_array, targets_array, objective, gradient,
            direction, log_weights, candidate_function=candidate_function
        )
        candidate_multipliers = multipliers + step_size * direction
        if jnp.array_equal(candidate_multipliers, multipliers):
            raise RuntimeError("Numerical stagnation")
        multipliers = candidate_multipliers
    raise RuntimeError("Maximum iterations reached")


def custom_newton(
    features: ArrayLike,
    log_prior: ArrayLike,
    targets: ArrayLike,
    tolerance: float = 1e-8,
    maximum_iterations: int = 100,
    compiled: bool = False,
) -> tuple[Array, int]:
    """Backward-compatible entry point: return multipliers and iteration count."""
    fit = custom_newton_fit(
        features, log_prior, targets, tolerance, maximum_iterations, compiled
    )
    return fit.multipliers, fit.iterations


def scipy_solver(
    features: ArrayLike,
    log_prior: ArrayLike,
    targets: ArrayLike,
    method: Literal["trust-exact", "BFGS"],
    tolerance: float = 1e-8,
    maximum_iterations: int = 100,
    differentiation: Differentiation = "AD",
    compiled: bool = False,
) -> OptimizeResult:
    """Solve the reduced dual using SciPy trust-exact or BFGS."""
    if differentiation == "AD":
        objective_gradient_function = (
            compiled_automatic_objective_gradient if compiled
            else automatic_objective_gradient
        )
        hessian_function = compiled_automatic_hessian if compiled else automatic_hessian
    elif differentiation == "Analytical":
        objective_gradient_function = (
            compiled_analytical_objective_gradient if compiled
            else analytical_objective_gradient
        )
        hessian_function = (
            compiled_analytical_hessian if compiled else analytical_hessian_wrapper
        )
    else:
        raise ValueError(f"Unknown differentiation method: {differentiation}")

    initial_multipliers = np.zeros(int(np.shape(features)[1]), dtype=np.float64)
    additional_arguments: dict[str, object] = {}
    if method == "trust-exact":
        additional_arguments["hess"] = hessian_function
    elif method != "BFGS":
        raise ValueError(f"Unknown optimization method: {method}")

    options: dict[str, float | int] = {"gtol": tolerance, "maxiter": maximum_iterations}
    if method == "BFGS":
        options["norm"] = np.inf  # type: ignore[assignment]
    return minimize(
        fun=objective_gradient_function,
        x0=initial_multipliers,
        args=(features, log_prior, targets),
        jac=True,
        method=method,
        options=options,
        **additional_arguments,  # type: ignore[arg-type]
    )


def run_solver(
    method: Method,
    features: ArrayLike,
    log_prior: ArrayLike,
    targets: ArrayLike,
    differentiation: Differentiation,
    compiled: bool,
    tolerance: float,
) -> tuple[Array, int, bool]:
    """Run one configured optimizer and return multipliers, iterations, status."""
    if method == "Custom Newton":
        multipliers, iterations = custom_newton(
            features, log_prior, targets, tolerance=tolerance,
            maximum_iterations=1000, compiled=compiled
        )
        return multipliers, iterations, True
    result = scipy_solver(
        features, log_prior, targets, method=method,
        tolerance=tolerance, maximum_iterations=1000,
        differentiation=differentiation, compiled=compiled
    )
    return jnp.asarray(result.x), int(result.nit), bool(result.success)
