"""Matched CPU/GPU benchmark for normalized entropy calibration.

Numerical functions below are a standalone snapshot of the rendered
calibration.html (Sections 3–7), not a new solver. If the current QMD has
changed these functions, reconcile them before running. No report rendering.
"""
import argparse
import hashlib
import os
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
import pandas as pd
import scipy
from jax.scipy.special import logsumexp
from jax.scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog
from scipy.special import rel_entr

jax.config.update("jax_enable_x64", True)


# Existing numerical functions (rendered report).
def log_normalizer(multipliers, features, log_prior):
    log_weights = log_prior - features @ multipliers
    return log_weights, logsumexp(log_weights)


def posterior_probabilities(multipliers, features, log_prior):
    log_weights, log_partition = log_normalizer(multipliers, features, log_prior)
    return jnp.exp(log_weights - log_partition)


def analytical_evaluation(multipliers, features, log_prior, targets):
    log_weights, log_partition = log_normalizer(multipliers, features, log_prior)
    posterior = jnp.exp(log_weights - log_partition)
    weighted_mean = features.T @ posterior
    objective = log_partition + multipliers @ targets
    gradient = targets - weighted_mean
    weighted_features = posterior[:, None] * features
    hessian = features.T @ weighted_features - jnp.outer(weighted_mean, weighted_mean)
    return objective, gradient, hessian, log_weights


compiled_analytical_evaluation = jax.jit(analytical_evaluation)


def newton_direction(hessian, gradient):
    factorization = cho_factor(hessian, lower=True)
    return cho_solve(factorization, -gradient)


compiled_newton_direction = jax.jit(newton_direction)


def candidate_dual_objective(step_size, log_weights, projected_direction,
                             current_linear_term, directional_linear_term):
    return (logsumexp(log_weights - step_size * projected_direction)
            + current_linear_term + step_size * directional_linear_term)


compiled_candidate_dual_objective = jax.jit(candidate_dual_objective)


def backtracking(multipliers, features, targets, objective, gradient,
                 direction, log_weights, sufficient_decrease=1e-4,
                 contraction=0.5, maximum_trials=50,
                 candidate_function=candidate_dual_objective):
    step_size = 1.0
    projected_direction = features @ direction
    current_linear_term = multipliers @ targets
    directional_linear_term = direction @ targets
    directional_derivative = gradient @ direction
    if not jnp.isfinite(directional_derivative) or directional_derivative >= 0:
        raise RuntimeError("Invalid descent direction")
    for trial in range(maximum_trials):
        candidate_objective = candidate_function(
            step_size, log_weights, projected_direction,
            current_linear_term, directional_linear_term)
        acceptance_threshold = objective + sufficient_decrease * step_size * directional_derivative
        if jnp.isfinite(candidate_objective) and candidate_objective <= acceptance_threshold:
            return step_size
        step_size *= contraction
    raise RuntimeError("Backtracking failed")


def custom_newton(features, log_prior, targets, tolerance=1e-8,
                  maximum_iterations=100, compiled=False):
    evaluation_function = compiled_analytical_evaluation if compiled else analytical_evaluation
    direction_function = compiled_newton_direction if compiled else newton_direction
    candidate_function = compiled_candidate_dual_objective if compiled else candidate_dual_objective
    multipliers = jnp.zeros(features.shape[1], dtype=features.dtype)
    for iteration in range(maximum_iterations + 1):
        objective, gradient, hessian, log_weights = evaluation_function(
            multipliers, features, log_prior, targets)
        if not jnp.isfinite(objective) or not jnp.all(jnp.isfinite(gradient)):
            raise RuntimeError("Nonfinite objective or gradient")
        residual = jnp.max(jnp.abs(gradient))
        if residual <= tolerance:
            return multipliers, iteration
        if iteration == maximum_iterations:
            break
        direction = direction_function(hessian, gradient)
        step_size = backtracking(multipliers, features, targets, objective,
                                 gradient, direction, log_weights,
                                 candidate_function=candidate_function)
        candidate_multipliers = multipliers + step_size * direction
        if jnp.array_equal(candidate_multipliers, multipliers):
            raise RuntimeError("Numerical stagnation")
        multipliers = candidate_multipliers
    raise RuntimeError("Maximum iterations reached")


def load_historical_returns(path):
    import polars as pl
    data = pl.read_parquet(path)
    data = data.filter(~pl.all_horizontal(pl.exclude("Date").is_null()))
    data = data.drop([column for column in data.columns
                      if column != "Date" and data[column].null_count() > 0])
    data = data.sort("Date")
    historical_returns = np.asarray(data.drop("Date").to_numpy(), dtype=np.float64)
    if not np.isfinite(historical_returns).all():
        raise ValueError("Historical returns contain NaN or infinite values")
    if historical_returns.shape != (2510, 469):
        raise ValueError(f"Historical panel differs from Sections 9–10: {historical_returns.shape}")
    return historical_returns


def generate_targets(features, maximum_adjustment=0.1, seed=42):
    random_generator = np.random.default_rng(seed)
    historical_means = features.mean(axis=0)
    historical_volatilities = features.std(axis=0)
    adjustments = random_generator.uniform(-maximum_adjustment, maximum_adjustment,
                                           size=features.shape[1])
    return historical_means + adjustments * historical_volatilities


def check_feasibility(features, prior, targets):
    number_of_scenarios = features.shape[0]
    prior_moments = features.T @ prior
    equality_matrix = np.vstack([
        np.ones(number_of_scenarios + 1),
        np.column_stack([features.T, prior_moments])])
    equality_targets = np.concatenate([[1.0], targets])
    objective_coefficients = np.zeros(number_of_scenarios + 1)
    objective_coefficients[-1] = -1.0
    bounds = [(0, None)] * number_of_scenarios + [(0, 1)]
    result = linprog(c=objective_coefficients, A_eq=equality_matrix,
                     b_eq=equality_targets, bounds=bounds, method="highs",
                     options={"primal_feasibility_tolerance": 1e-9,
                              "dual_feasibility_tolerance": 1e-9})
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    margin = float(result.x[-1])
    feasible_posterior = result.x[:-1] + margin * prior
    if (abs(feasible_posterior.sum() - 1) > 1e-8
            or np.max(np.abs(features.T @ feasible_posterior - targets)) > 1e-8
            or np.min(result.x[:-1]) < -1e-9):
        raise RuntimeError("LP feasibility witness failed residual checks")
    return margin


def construct_calibration_problem(historical_returns, number_of_scenarios,
                                  number_of_constraints, maximum_adjustment=0.1,
                                  seed=42, feasibility_tolerance=1e-6,
                                  maximum_attempts=15):
    if not 1 <= number_of_scenarios <= historical_returns.shape[0]:
        raise ValueError("Invalid number of scenarios")
    if not 1 <= number_of_constraints < number_of_scenarios:
        raise ValueError("Require fewer constraints than scenarios")
    if number_of_constraints > historical_returns.shape[1]:
        raise ValueError("Not enough asset columns")
    random_generator = np.random.default_rng(seed)
    asset_order = random_generator.permutation(historical_returns.shape[1])
    features = np.asarray(historical_returns[-number_of_scenarios:,
                          asset_order[:number_of_constraints]], dtype=np.float64)
    prior = np.full(features.shape[0], 1.0 / features.shape[0])
    historical_means = features.T @ prior
    requested_targets = generate_targets(features, maximum_adjustment, seed)
    adjustment_scale = 1.0
    for attempt in range(maximum_attempts):
        targets = historical_means + adjustment_scale * (requested_targets - historical_means)
        feasibility_margin = check_feasibility(features, prior, targets)
        if feasibility_margin is not None and feasibility_margin > feasibility_tolerance:
            return {"features": features, "prior": prior, "targets": targets,
                    "adjustment_scale": adjustment_scale,
                    "feasibility_margin": feasibility_margin}
        adjustment_scale *= 0.5
    raise RuntimeError("Could not establish strict feasibility")


def standardize_problem(features, targets):
    feature_means = features.mean(axis=0)
    feature_volatilities = features.std(axis=0)
    if not jnp.all(jnp.isfinite(feature_volatilities)) or not jnp.all(feature_volatilities > 0):
        raise ValueError("Standardization requires positive finite volatilities")
    return ((features - feature_means) / feature_volatilities,
            (targets - feature_means) / feature_volatilities,
            feature_volatilities)


# Hardware benchmark (adapted from the previous standalone QMD section).
def benchmark_device(problem, standardized_inputs, device, dtype,
                     repetitions=5, moment_tolerance=1e-6):
    features = problem["features"]
    prior = problem["prior"]
    targets = problem["targets"]
    scaled_features, log_prior, scaled_targets, volatilities = standardized_inputs
    tolerance = moment_tolerance / float(np.max(volatilities))
    row = {
        "n": features.shape[0], "k": features.shape[1],
        "Device": device.platform, "Precision": np.dtype(dtype).name,
        "Adjustment scale": problem["adjustment_scale"],
        "Feasibility margin": problem["feasibility_margin"],
        "Success": False, "Calibration achieved": False,
        "Timed solves": 0, "Error": ""
    }
    runtimes, iterations, moments, normalizations = [], [], [], []
    posterior = None

    with jax.default_device(device), jax.default_matmul_precision("highest"):
        inputs = tuple(jax.device_put(np.asarray(x, dtype=dtype), device)
                       for x in (scaled_features, log_prior, scaled_targets))
        jax.block_until_ready(inputs)

        def check_array(array):
            if array.dtype != np.dtype(dtype) or array.devices() != {device}:
                raise ValueError("Unexpected dtype or device placement")

        def solve():
            return custom_newton(*inputs, tolerance=tolerance,
                                 maximum_iterations=100, compiled=True)

        try:
            for array in inputs:
                check_array(array)
            # Verify numerical kernels and warm the full solver separately.
            initial = jnp.zeros(features.shape[1], dtype=dtype)
            evaluation = compiled_analytical_evaluation(initial, *inputs)
            for array in evaluation:
                check_array(array)
            check_array(compiled_newton_direction(evaluation[2], evaluation[1]))
            jax.block_until_ready(solve()[0])

            for _ in range(repetitions):
                start = perf_counter()
                multipliers, iteration = solve()
                jax.block_until_ready(multipliers)
                runtimes.append(1000 * (perf_counter() - start))
                iterations.append(iteration)

                check_array(multipliers)
                native_posterior = posterior_probabilities(multipliers, inputs[0], inputs[1])
                check_array(native_posterior)
                # Do not renormalize: measure native numerical errors.
                posterior = np.asarray(jax.device_get(native_posterior), dtype=np.float64)
                if not np.all(np.isfinite(posterior)) or np.any(posterior < 0):
                    raise RuntimeError("Invalid posterior")
                moments.append(np.max(np.abs(features.T @ posterior - targets)))
                normalizations.append(abs(posterior.sum() - 1))

            row.update({
                "Success": True,
                "Calibration achieved": bool(max(moments) <= moment_tolerance
                                             and max(normalizations) <= moment_tolerance),
                "Runtime (ms)": np.median(runtimes),
                "Runtime IQR (ms)": np.percentile(runtimes, 75) - np.percentile(runtimes, 25),
                "Iterations": np.median(iterations),
                "Min iterations": min(iterations), "Max iterations": max(iterations),
                "Moment residual": max(moments),
                "Normalization error": max(normalizations),
                "KL expression": np.sum(rel_entr(posterior, prior))
            })
        except (RuntimeError, ValueError) as error:
            row["Error"] = str(error)
            posterior = None

    row["Timed solves"] = len(runtimes)
    return row, posterior

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("../data/sp500_returns.parquet"))
    parser.add_argument("--output", type=Path, default=Path("cpu_gpu_run"))
    args = parser.parse_args()
    cpu_device = jax.devices("cpu")[0]
    gpu_device = jax.devices("gpu")[0]  # No CPU-only fallback for this experiment.
    historical_returns = load_historical_returns(args.data)
    args.output.mkdir(parents=True, exist_ok=False)  # Avoid overwriting an earlier run.
    hardware_results_path = args.output / "cpu_gpu_results.csv"
    hardware_environment_path = args.output / "cpu_gpu_environment.txt"
    environment = {
        "Node": platform.node(), "Python": platform.python_version(),
        "JAX": jax.__version__, "jaxlib": jaxlib.__version__,
        "NumPy": np.__version__, "SciPy": scipy.__version__,
        "CPU affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else "unknown",
        "CPU": cpu_device.device_kind, "GPU": gpu_device.device_kind,
        "Matmul precision": "highest", "X64 enabled": jax.config.jax_enable_x64,
        "Slurm job": os.environ.get("SLURM_JOB_ID", "unknown"),
        "Slurm CPUs per task": os.environ.get("SLURM_CPUS_PER_TASK", "unknown"),
        "Data": str(args.data.resolve()),
        "Data SHA256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "Script SHA256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "Seed": 42, "Repetitions": 5, "Moment tolerance": 1e-6,
        "Maximum iterations": 100,
    }
    hardware_info = "\n".join(f"{key}: {value}" for key, value in environment.items())
    for command in (["lscpu"], ["nvidia-smi"]):
        try:
            hardware_info += "\n\n" + subprocess.check_output(command, text=True)
        except (OSError, subprocess.CalledProcessError):
            hardware_info += "\nUnavailable: " + command[0]
    hardware_environment_path.write_text(hardware_info)
    print(hardware_info.split("\n\n")[0], flush=True)
    hardware_records = []
    for number_of_constraints in (50, 200, 469):
        with jax.default_device(cpu_device), jax.default_matmul_precision("highest"):
            problem = construct_calibration_problem(historical_returns, 2510,
                                                    number_of_constraints,
                                                    maximum_adjustment=0.1, seed=42)
            expected_scale = 0.5 if number_of_constraints == 469 else 1.0
            if problem["adjustment_scale"] != expected_scale:
                raise ValueError("Feasibility adjustment differs from the handoff; investigate before comparing")
            scaled_features, scaled_targets, volatilities = standardize_problem(
                jnp.asarray(problem["features"], dtype=jnp.float64),
                jnp.asarray(problem["targets"], dtype=jnp.float64))
            standardized_inputs = tuple(np.asarray(x) for x in (
                scaled_features, jnp.log(jnp.asarray(problem["prior"], dtype=jnp.float64)),
                scaled_targets, volatilities))
        reference_posterior = None
        for dtype in (np.float64, np.float32):
            cpu_row, cpu_posterior = benchmark_device(problem, standardized_inputs, cpu_device, dtype)
            if dtype == np.float64 and cpu_row["Calibration achieved"]:
                reference_posterior = cpu_posterior
            cpu_row["L1 vs CPU float64"] = (
                np.sum(np.abs(cpu_posterior - reference_posterior))
                if cpu_posterior is not None and reference_posterior is not None else np.nan)
            hardware_records.append(cpu_row)
            pd.DataFrame(hardware_records).to_csv(hardware_results_path, index=False)
            print(cpu_row, flush=True)
            gpu_row, gpu_posterior = benchmark_device(problem, standardized_inputs, gpu_device, dtype)
            gpu_row["L1 vs CPU float64"] = (
                np.sum(np.abs(gpu_posterior - reference_posterior))
                if gpu_posterior is not None and reference_posterior is not None else np.nan)
            gpu_row["L1 vs same-dtype CPU"] = (
                np.sum(np.abs(gpu_posterior - cpu_posterior))
                if gpu_posterior is not None and cpu_posterior is not None else np.nan)
            gpu_row["GPU speedup"] = (
                cpu_row["Runtime (ms)"] / gpu_row["Runtime (ms)"]
                if cpu_row["Calibration achieved"] and gpu_row["Calibration achieved"] else np.nan)
            hardware_records.append(gpu_row)
            pd.DataFrame(hardware_records).to_csv(hardware_results_path, index=False)
            print(gpu_row, flush=True)
    if len(hardware_records) != 12:
        raise RuntimeError("Incomplete experiment")
    print(f"Finished 12 configurations: {hardware_results_path}", flush=True)


if __name__ == "__main__":
    main()
