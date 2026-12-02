"""Numerical functions for the reduced entropy-calibration dual."""

from collections.abc import Callable
from typing import TypeAlias

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import cho_factor, cho_solve
from jax.scipy.special import logsumexp
from jax.typing import ArrayLike

Objective: TypeAlias = Callable[[Array, Array, Array, Array], Array]
GradientFunction: TypeAlias = Callable[[Array, Array, Array, Array], Array]
Hessian4Function: TypeAlias = Callable[[Array, Array, Array, Array], Array]
ObjectiveGradient: TypeAlias = Callable[
    [Array, Array, Array, Array], tuple[Array, Array]
]
Evaluation: TypeAlias = Callable[
    [Array, Array, Array, Array], tuple[Array, Array, Array, Array]
]
HessianFunction: TypeAlias = Callable[[Array, Array, Array], Array]
CandidateObjective: TypeAlias = Callable[
    [ArrayLike, ArrayLike, ArrayLike, ArrayLike, ArrayLike], Array
]


def log_normalizer(
    multipliers: ArrayLike, features: ArrayLike, log_prior: ArrayLike
) -> tuple[Array, Array]:
    """Return scenario log-weights and their log-sum-exp normalizer."""
    log_weights = jnp.asarray(log_prior) - jnp.asarray(features) @ jnp.asarray(
        multipliers
    )
    return log_weights, logsumexp(log_weights)


def posterior_probabilities(
    multipliers: ArrayLike, features: ArrayLike, log_prior: ArrayLike
) -> Array:
    """Compute calibrated probabilities using stable log normalization."""
    log_weights, log_partition = log_normalizer(multipliers, features, log_prior)
    return jnp.exp(log_weights - log_partition)


def dual_objective(
    multipliers: ArrayLike,
    features: ArrayLike,
    log_prior: ArrayLike,
    targets: ArrayLike,
) -> Array:
    """Evaluate the reduced dual objective."""
    multipliers_array = jnp.asarray(multipliers)
    _, log_partition = log_normalizer(multipliers_array, features, log_prior)
    return log_partition + multipliers_array @ jnp.asarray(targets)


automatic_gradient: GradientFunction = jax.grad(dual_objective, argnums=0)
automatic_hessian: Hessian4Function = jax.hessian(dual_objective, argnums=0)
automatic_objective_gradient: Callable[..., tuple[Array, Array]] = jax.value_and_grad(
    dual_objective, argnums=0
)


def analytical_gradient(
    multipliers: ArrayLike,
    features: ArrayLike,
    log_prior: ArrayLike,
    targets: ArrayLike,
) -> Array:
    """Compute the dual gradient, equal to target minus posterior moments."""
    posterior = posterior_probabilities(multipliers, features, log_prior)
    return jnp.asarray(targets) - jnp.asarray(features).T @ posterior


def analytical_hessian(
    multipliers: ArrayLike, features: ArrayLike, log_prior: ArrayLike
) -> Array:
    """Compute the weighted feature covariance Hessian without a dense diagonal."""
    features_array = jnp.asarray(features)
    posterior = posterior_probabilities(multipliers, features_array, log_prior)
    weighted_mean = features_array.T @ posterior
    weighted_features = posterior[:, None] * features_array
    return features_array.T @ weighted_features - jnp.outer(
        weighted_mean, weighted_mean
    )


def direct_hessian(
    multipliers: ArrayLike, features: ArrayLike, log_prior: ArrayLike
) -> Array:
    """Compute the Hessian with an explicit diagonal, for comparison only."""
    features_array = jnp.asarray(features)
    posterior = posterior_probabilities(multipliers, features_array, log_prior)
    weighted_mean = features_array.T @ posterior
    return features_array.T @ jnp.diag(posterior) @ features_array - jnp.outer(
        weighted_mean, weighted_mean
    )


def analytical_evaluation(
    multipliers: ArrayLike,
    features: ArrayLike,
    log_prior: ArrayLike,
    targets: ArrayLike,
) -> tuple[Array, Array, Array, Array]:
    """Evaluate objective, gradient, Hessian, and log-weights together."""
    multipliers_array = jnp.asarray(multipliers)
    features_array = jnp.asarray(features)
    targets_array = jnp.asarray(targets)
    log_weights, log_partition = log_normalizer(
        multipliers_array, features_array, log_prior
    )
    posterior = jnp.exp(log_weights - log_partition)
    weighted_mean = features_array.T @ posterior
    objective = log_partition + multipliers_array @ targets_array
    gradient = targets_array - weighted_mean
    weighted_features = posterior[:, None] * features_array
    hessian = features_array.T @ weighted_features - jnp.outer(
        weighted_mean, weighted_mean
    )
    return objective, gradient, hessian, log_weights


def analytical_objective_gradient(
    multipliers: ArrayLike,
    features: ArrayLike,
    log_prior: ArrayLike,
    targets: ArrayLike,
) -> tuple[Array, Array]:
    """Evaluate objective and gradient in one pass for SciPy."""
    multipliers_array = jnp.asarray(multipliers)
    features_array = jnp.asarray(features)
    targets_array = jnp.asarray(targets)
    log_weights, log_partition = log_normalizer(
        multipliers_array, features_array, log_prior
    )
    posterior = jnp.exp(log_weights - log_partition)
    return (
        log_partition + multipliers_array @ targets_array,
        targets_array - features_array.T @ posterior,
    )


def analytical_hessian_wrapper(
    multipliers: ArrayLike,
    features: ArrayLike,
    log_prior: ArrayLike,
    targets: ArrayLike,
) -> Array:
    """Adapt the analytical Hessian to SciPy's four-argument callback interface."""
    del targets
    return analytical_hessian(multipliers, features, log_prior)


def newton_direction(hessian: ArrayLike, gradient: ArrayLike) -> Array:
    """Solve the positive-definite Newton system using Cholesky factorization."""
    factorization = cho_factor(jnp.asarray(hessian), lower=True)
    return cho_solve(factorization, -jnp.asarray(gradient))


def candidate_dual_objective(
    step_size: ArrayLike,
    log_weights: ArrayLike,
    projected_direction: ArrayLike,
    current_linear_term: ArrayLike,
    directional_linear_term: ArrayLike,
) -> Array:
    """Evaluate a line-search candidate reusing the projected direction."""
    step = jnp.asarray(step_size)
    return (
        logsumexp(jnp.asarray(log_weights) - step * jnp.asarray(projected_direction))
        + jnp.asarray(current_linear_term)
        + step * jnp.asarray(directional_linear_term)
    )


compiled_automatic_objective_gradient: Callable[..., tuple[Array, Array]] = jax.jit(
    automatic_objective_gradient
)
compiled_automatic_hessian: Callable[..., Array] = jax.jit(automatic_hessian)
compiled_analytical_objective_gradient: Callable[..., tuple[Array, Array]] = jax.jit(
    analytical_objective_gradient
)
compiled_analytical_hessian: Callable[..., Array] = jax.jit(analytical_hessian_wrapper)
compiled_analytical_evaluation: Evaluation = jax.jit(analytical_evaluation)
compiled_newton_direction: Callable[[Array, Array], Array] = jax.jit(newton_direction)
compiled_candidate_dual_objective: CandidateObjective = jax.jit(
    candidate_dual_objective
)
