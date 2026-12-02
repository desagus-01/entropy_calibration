"""Benchmark helpers for entropy-calibration solvers."""

from time import perf_counter
from typing import Any, TypeAlias

import cvxpy
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.typing import ArrayLike
from scipy.special import rel_entr

from .dual import (
    compiled_analytical_evaluation,
    compiled_newton_direction,
    posterior_probabilities,
)
from .problems import primal_solver, standardize_problem
from .solvers import Differentiation, Method, custom_newton, run_solver

BenchmarkRecord: TypeAlias = dict[str, Any]
Precision: TypeAlias = npt.DTypeLike


def benchmark_solver(
    method: Method,
    differentiation: Differentiation,
    scaling: str,
    compiled: bool,
    features: ArrayLike,
    targets: ArrayLike,
    prior: ArrayLike,
    repetitions: int = 10,
    moment_tolerance: float = 1e-8,
) -> BenchmarkRecord:
    """Time repeated dual solves and return runtime and accuracy metrics.

    ``Runtime (ms)`` excludes one warm-up solve. Accuracy diagnostics always
    use the original feature and target units.
    """
    features_array = jnp.asarray(features)
    targets_array = jnp.asarray(targets)
    prior_array = jnp.asarray(prior)
    log_prior = jnp.log(prior_array)
    if scaling == "Standardized":
        solver_features, solver_targets, volatilities = standardize_problem(
            features_array, targets_array
        )
        tolerance = moment_tolerance / float(volatilities.max())
    elif scaling == "Raw":
        solver_features, solver_targets = features_array, targets_array
        tolerance = moment_tolerance
    else:
        raise ValueError(f"Unknown scaling: {scaling}")

    def solve() -> tuple[Array, int, bool]:
        return run_solver(
            method, solver_features, log_prior, solver_targets,
            differentiation, compiled, tolerance
        )

    row: BenchmarkRecord = {
        "Method": method,
        "Differentiation": differentiation,
        "Scaling": scaling,
        "JIT": compiled,
    }
    jax.block_until_ready((solver_features, solver_targets, log_prior))
    runtimes: list[float] = []
    try:
        jax.block_until_ready(solve()[0])
        for _ in range(repetitions):
            start_time = perf_counter()
            multipliers, iterations, success = solve()
            jax.block_until_ready(multipliers)
            runtimes.append(1000 * (perf_counter() - start_time))
    except RuntimeError as error:
        return {**row, "Success": False, "Calibration achieved": False,
                "Error": str(error)}

    posterior = np.asarray(
        posterior_probabilities(multipliers, solver_features, log_prior),
        dtype=np.float64,
    )
    original_features = np.asarray(features_array, dtype=np.float64)
    original_targets = np.asarray(targets_array, dtype=np.float64)
    original_prior = np.asarray(prior_array, dtype=np.float64)
    moment_residual = float(np.max(np.abs(original_features.T @ posterior - original_targets)))
    normalization_error = float(abs(posterior.sum() - 1))
    calibration_achieved = bool(
        np.all(np.isfinite(posterior)) and np.all(posterior >= 0)
        and normalization_error <= moment_tolerance
        and moment_residual <= moment_tolerance
    )
    return {
        **row,
        "Runtime (ms)": float(np.median(runtimes)),
        "Runtime IQR (ms)": float(np.percentile(runtimes, 75) - np.percentile(runtimes, 25)),
        "Iterations": iterations,
        "KL divergence": float(np.sum(rel_entr(posterior, original_prior))),
        "Moment residual": moment_residual,
        "Success": success,
        "Calibration achieved": calibration_achieved,
    }


def benchmark_primal(
    features: ArrayLike,
    targets: ArrayLike,
    prior: ArrayLike,
    repetitions: int = 3,
    moment_tolerance: float = 1e-8,
) -> BenchmarkRecord:
    """Benchmark fresh CVXPY primal problems and assess original-unit residuals."""
    features_array = np.asarray(features, dtype=np.float64)
    targets_array = np.asarray(targets, dtype=np.float64)
    prior_array = np.asarray(prior, dtype=np.float64)
    standardized_features, standardized_targets, _ = standardize_problem(
        features_array, targets_array
    )
    primal_features = np.asarray(standardized_features)
    primal_targets = np.asarray(standardized_targets)
    row: BenchmarkRecord = {
        "Method": "CVXPY primal", "Differentiation": "Solver-managed"
    }
    runtimes: list[float] = []
    try:
        primal_solver(primal_features, prior_array, primal_targets)
        for _ in range(repetitions):
            start_time = perf_counter()
            posterior = primal_solver(primal_features, prior_array, primal_targets)
            runtimes.append(1000 * (perf_counter() - start_time))
    except (RuntimeError, cvxpy.error.SolverError) as error:
        return {**row, "Success": False, "Calibration achieved": False,
                "Error": str(error)}

    moment_residual = float(np.max(np.abs(features_array.T @ posterior - targets_array)))
    calibration_achieved = bool(
        np.all(np.isfinite(posterior)) and np.all(posterior >= 0)
        and abs(posterior.sum() - 1) <= moment_tolerance
        and moment_residual <= moment_tolerance
    )
    return {
        **row,
        "Runtime (ms)": float(np.median(runtimes)),
        "Runtime IQR (ms)": float(np.percentile(runtimes, 75) - np.percentile(runtimes, 25)),
        "KL divergence": float(np.sum(rel_entr(posterior, prior_array))),
        "Moment residual": moment_residual,
        "Success": True,
        "Calibration achieved": calibration_achieved,
    }


def benchmark_precision(
    standardized_features: ArrayLike,
    standardized_targets: ArrayLike,
    original_features: npt.ArrayLike,
    original_targets: npt.ArrayLike,
    original_prior: npt.ArrayLike,
    volatilities: ArrayLike,
    dtype: Precision,
    moment_tolerance: float,
    repetitions: int = 3,
) -> tuple[BenchmarkRecord, np.ndarray | None]:
    """Benchmark custom Newton at one dtype and validate in float64 units.

    Returns a result record and the posterior, or ``None`` if Newton raises.
    The dtype of inputs and Newton kernels is asserted before timing.
    """
    solver_features = jnp.asarray(standardized_features, dtype=dtype)
    solver_targets = jnp.asarray(standardized_targets, dtype=dtype)
    solver_prior = jnp.asarray(original_prior, dtype=dtype)
    solver_log_prior = jnp.log(solver_prior)
    tolerance = moment_tolerance / float(np.max(volatilities))

    initial_multipliers = jnp.zeros(solver_features.shape[1], dtype=dtype)
    objective, gradient, hessian, _ = compiled_analytical_evaluation(
        initial_multipliers, solver_features, solver_log_prior, solver_targets
    )
    direction = compiled_newton_direction(hessian, gradient)
    if not all(array.dtype == np.dtype(dtype) for array in (objective, gradient, hessian, direction)):
        raise TypeError("Evaluation and Newton solve did not preserve requested dtype")
    jax.block_until_ready((solver_features, solver_targets, solver_log_prior,
                           objective, gradient, hessian, direction))

    def solve() -> tuple[Array, int]:
        return custom_newton(
            solver_features, solver_log_prior, solver_targets,
            tolerance=tolerance, maximum_iterations=100, compiled=True
        )

    row: BenchmarkRecord = {
        "Precision": np.dtype(dtype).name, "Tolerance": moment_tolerance
    }
    runtimes: list[float] = []
    try:
        jax.block_until_ready(solve()[0])
        for _ in range(repetitions):
            start_time = perf_counter()
            multipliers, iterations = solve()
            jax.block_until_ready(multipliers)
            runtimes.append(1000 * (perf_counter() - start_time))
    except RuntimeError as error:
        return ({**row, "Success": False, "Calibration achieved": False,
                 "Meets strict tolerance": False, "Error": str(error)}, None)

    native_posterior = posterior_probabilities(multipliers, solver_features, solver_log_prior)
    if multipliers.dtype != native_posterior.dtype or multipliers.dtype != np.dtype(dtype):
        raise TypeError("Posterior computation did not preserve requested dtype")
    posterior = np.asarray(native_posterior, dtype=np.float64)
    features64 = np.asarray(original_features, dtype=np.float64)
    targets64 = np.asarray(original_targets, dtype=np.float64)
    prior64 = np.asarray(original_prior, dtype=np.float64)
    moment_residual = float(np.max(np.abs(features64.T @ posterior - targets64)))
    normalization_error = float(abs(posterior.sum() - 1))
    valid_probabilities = bool(np.isfinite(posterior).all() and np.all(posterior >= 0))
    maximum_residual = max(moment_residual, normalization_error)
    return ({
        **row,
        "Runtime (ms)": float(np.median(runtimes)),
        "Runtime IQR (ms)": float(np.percentile(runtimes, 75) - np.percentile(runtimes, 25)),
        "Iterations": iterations,
        "Moment residual": moment_residual,
        "Normalization error": normalization_error,
        "KL objective": float(np.sum(rel_entr(posterior, prior64))),
        "Success": True,
        "Calibration achieved": bool(valid_probabilities and maximum_residual <= moment_tolerance),
        "Meets strict tolerance": bool(valid_probabilities and maximum_residual <= 1e-8),
    }, posterior)
