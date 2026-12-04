"""Hamiltonian sampling of a Gaussian-residual PINN posterior."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import accumulate
import math
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._activation import scaled_affines
from ._hamiltonian import MIN_MASS_WARMUP, DenseMass, DiagonalMass, apply_metric, kinetic_change
from ._nuts import make_nuts_transition
from .expression import TensorExpr, tensor
from .jets import JetPlan
from .losses import Loss, normalized_weights
from .problem import Solution
from .solver import (DeepGalerkin, DeepONet, MLP, MultiFidelity, Trainer, _TiledObservation,
                     _jax_value_prediction, _point_array)


POSTERIOR_METHODS = ("hmc", "nuts")


@dataclass(frozen=True)
class InverseGammaNoise:
    """Infer a Gaussian noise scale using an inverse-gamma prior on its variance."""

    shape: float
    scale: float

    def __post_init__(self):
        for name in ("shape", "scale"):
            value = getattr(self, name)
            if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
                raise ValueError(f"inverse-gamma {name} must be a finite positive number")
            try:
                value = float(value)
            except OverflowError:
                value = math.inf
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"inverse-gamma {name} must be a finite positive number")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class Posterior:
    """Parameter draws in chain order and the acceptance rate of each chain."""

    samples: tuple[np.ndarray, ...]
    acceptance_rate: tuple[float, ...]
    warmup_acceptance_rate: tuple[float, ...]
    _model: MLP | DeepONet | MultiFidelity | DeepGalerkin = field(repr=False, compare=False)
    _compiled: bool = field(repr=False, compare=False)
    step_sizes: tuple[float, ...] = ()
    method: Literal["hmc", "nuts"] = "hmc"
    trajectory_steps: np.ndarray | None = field(default=None, repr=False, compare=False)
    divergences: np.ndarray | None = field(default=None, repr=False, compare=False)
    depth_limit_hits: np.ndarray | None = field(default=None, repr=False, compare=False)
    inverse_mass_diagonal: tuple[np.ndarray, ...] | None = field(default=None, repr=False, compare=False)
    inverse_mass_dense: np.ndarray | None = field(default=None, repr=False, compare=False)
    inverse_mass_block_indices: tuple[int, ...] | None = None
    _noise_samples: tuple[tuple[str, np.ndarray], ...] = field(default=(), repr=False, compare=False)

    @property
    def coefficient_samples(self) -> dict[str, np.ndarray]:
        """Return named coefficient arrays of shape (chains, draws)."""
        return {name: self.samples[-1][..., i] for i, name in enumerate(self._model.coefficient_names)}

    @property
    def noise_samples(self) -> dict[str, np.ndarray]:
        """Return inferred noise standard deviations by term in chain and draw order."""
        return dict(self._noise_samples)

    def predict(self, points: ArrayLike) -> np.ndarray:
        """Return latent field draws of shape (chains, draws, points, fields)."""
        model = self._model
        backend = model.backend
        plan = JetPlan.from_derivatives(((),), model.input_dimensions)
        network_samples = self.samples[:-1] if model.coefficient_names else self.samples
        chains, draws = network_samples[0].shape[:2]
        with backend.scope():
            points = _point_array(points, backend, model.input_dimensions)
            stack = model._inputs(points, plan)
            constraint = model._output_transform(points, plan)
            graph = (model._bind_jets(stack, plan, None, model.output_dimensions)
                     if isinstance(model, (DeepONet, MultiFidelity, DeepGalerkin)) else None)
            prediction = np.empty((chains, draws, points.shape[0], model.output_dimensions),
                                  dtype=backend.dtype_name)

            def evaluate(parameters):
                values = (model._predict_jets(parameters, stack, plan) if graph is None
                          else graph.forward(parameters, retain=False)[0])
                return (constraint.forward(values) if constraint is not None else values)[0]

            if isinstance(model, MLP) and backend.kind in ("jax", "mlx") and chains * draws > 1:
                # Limit the per-layer activations and parameter arrays for a prediction batch.
                count = chains * draws
                elements = max(points.shape[0] * max(model.widths),
                               sum(block[0, 0].size for block in network_samples))
                batch = min(count, 128, max(1, 262144 // elements))
                if batch > 1:
                    vectorize = backend.jax.vmap if backend.kind == "jax" else backend.xp.vmap
                    cache_prediction = backend.kind == "jax" and self._compiled and type(model) is MLP
                    if cache_prediction:
                        predict = _jax_value_prediction(backend.jax, backend.xp, model.activations,
                                                        model.adaptive_activation, batched=True)
                        bound = () if constraint is None else constraint.value_coefficients(model.output_dimensions)
                        predict_batch = lambda parameters: predict(parameters, stack, bound)
                    else:
                        predict_batch = backend.compile(vectorize(evaluate), self._compiled)
                    states = tuple(block.reshape((count, *block.shape[2:])) for block in network_samples)
                    output = prediction.reshape((count, points.shape[0], model.output_dimensions))
                    for start in range(0, count, batch):
                        stop = min(start + batch, count)
                        chunks = tuple(block[start:stop] for block in states)
                        if cache_prediction and stop - start < batch:
                            # Keep one compiled batch shape by repeating the last valid draw.
                            pad = batch - (stop - start)
                            chunks = tuple(np.concatenate((chunk, np.repeat(chunk[-1:], pad, axis=0)))
                                           for chunk in chunks)
                        values = predict_batch(tuple(backend.array(chunk) for chunk in chunks))
                        output[start:stop] = backend.host(values[:stop - start])
                    return prediction

            evaluate = backend.compile(evaluate, self._compiled)
            for chain in range(chains):
                for draw in range(draws):
                    parameters = tuple(backend.array(block[chain, draw]) for block in network_samples)
                    prediction[chain, draw] = backend.host(evaluate(parameters))
        return prediction


def _normal_prior(value, name, dtype):
    try:
        mean, scale = value
        with np.errstate(over="ignore", under="ignore"):
            mean, scale = np.asarray((mean, scale), dtype=dtype)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} prior must contain a finite mean and a positive standard deviation") from None
    if not math.isfinite(mean) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"{name} prior must contain a finite mean and a positive standard deviation")
    return float(mean), float(scale)


def _residual_layout(trainer):
    layout = [None] * len(trainer.terms)
    for group in trainer.groups:
        if isinstance(group, _TiledObservation):
            index = group.weight_index
            layout[index] = len(trainer.terms[index].points), len(group.groups[0].terms[0].graphs)
            continue
        terms = (group.term,) if hasattr(group, "term") else group.terms
        for term in terms:
            index = term.weight_index
            sizes, width = set(), 0
            for graph in term.graphs:
                size = graph.row_counts[graph.root]
                components = graph.result_width if graph.result_shape else 1
                sizes.add(size // components if size is not None else None)
                width += components
            if len(sizes) != 1 or None in sizes:
                name = trainer.terms[index].name
                raise ValueError(f"split {name!r} into terms with a common number of residuals before specifying noise")
            layout[index] = sizes.pop(), width
    return layout


def _correlated_loss(noise, term, rows, backend):
    name = term.name
    if np.iscomplexobj(noise):
        raise ValueError(f"{name} noise covariance must be real")
    try:
        covariance = np.asarray(noise, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} noise covariance must contain real numbers") from None
    if covariance.shape != (rows, rows):
        raise ValueError(f"{name} noise covariance must have shape ({rows}, {rows}) in residual row order")
    if not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T, rtol=1e-7, atol=0.):
        raise ValueError(f"{name} noise covariance must be finite and symmetric")
    try:
        lower = np.linalg.cholesky(covariance)
        whitening = np.linalg.solve(lower, np.eye(rows))
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{name} noise covariance must be positive definite") from error
    with np.errstate(over="ignore", under="ignore"):
        whitening = whitening.astype(backend.dtype_name)
    if np.any(whitening.diagonal() <= 0):
        raise ValueError(f"{name} noise covariance is outside the training dtype's range")
    if term.sample_weights is not None:
        precision = np.sqrt(rows * normalized_weights(term.sample_weights, rows)).astype(whitening.dtype)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            whitening *= precision
    if not np.isfinite(whitening).all():
        raise ValueError(f"{name} noise covariance is outside the training dtype's range")
    factor = backend.array(whitening)
    backend.evaluate(factor)

    def square_and_gradient(residual, xp):
        whitened = factor @ residual.reshape(rows, -1)
        direction = 2 * (factor.T @ whitened)
        return xp.sum(whitened * whitened), direction.reshape(residual.shape)

    return Loss("gaussian_row_covariance", square_and_gradient)


def _inverse_gamma_loss(prior, term, rows, width, backend):
    if isinstance(prior, Mapping):
        config = prior.get("inverse_gamma")
        if (set(prior) != {"inverse_gamma"} or not isinstance(config, Mapping)
                or set(config) != {"shape", "scale"}):
            raise ValueError(f"{term.name} noise prior must give inverse_gamma shape and scale")
        try:
            prior = InverseGammaNoise(**config)
        except ValueError as error:
            raise ValueError(f"{term.name} noise prior: {error}") from None
    samples = None
    observed_rows = rows
    if term.sample_weights is not None:
        weights = normalized_weights(term.sample_weights, rows).astype(backend.dtype_name)
        observed_rows = np.count_nonzero(weights)
        samples = backend.array(weights[:, None] * rows)
        backend.evaluate(samples)
    with np.errstate(over="ignore", under="ignore"):
        shape, scale = np.asarray((prior.shape + .5 * observed_rows * width, prior.scale),
                                  dtype=backend.dtype_name)
    limits = np.finfo(shape.dtype)
    if not (0 < shape <= limits.max / 2 and limits.tiny <= scale <= limits.max):
        raise ValueError(f"{term.name} noise prior is outside the training dtype's range")
    shape, scale = float(shape), float(scale)
    log_scale = math.log(scale)

    def marginal(residual, xp):
        matrix = residual.reshape(rows, width)
        weighted = matrix if samples is None else samples * matrix
        half_square = .5 * xp.sum(weighted * matrix)
        updated_scale = scale + half_square
        small = half_square < scale
        ratio = xp.where(small, half_square, scale) / scale
        log_ratio = xp.where(small, xp.log1p(ratio), xp.log(updated_scale) - log_scale)
        value = (2 * shape) * log_ratio
        direction = (2 * shape) * (weighted / updated_scale)
        return value, direction.reshape(residual.shape)

    # A single marginal likelihood couples all the residual columns in a term.
    equations = term.residual if isinstance(term.residual, (list, tuple)) else (term.residual,)
    if len(equations) == 1:
        residual = equations[0]
    else:
        entries = []
        for equation in equations:
            if isinstance(equation, TensorExpr):
                entries.extend(equation[index] for index in np.ndindex(equation.shape))
            else:
                entries.append(equation)
        residual = tensor(entries)
    return residual, Loss("inverse_gamma_noise", marginal), shape, scale


def _likelihood(trainer, noise):
    if noise is None:
        return trainer, trainer._weight_inputs, {}
    names = {term.name for term in trainer.terms}
    if not isinstance(noise, Mapping) or noise.keys() != names:
        raise ValueError(f"noise must describe each term name: {', '.join(sorted(names))}")
    backend = trainer.backend
    weights = np.empty(len(trainer.terms), dtype=backend.dtype_name)
    terms = list(trainer.terms)
    rebind = False
    inferred = {}
    for index, (term, (rows, width)) in enumerate(zip(trainer.terms, _residual_layout(trainer), strict=True)):
        value = noise[term.name]
        if isinstance(value, (InverseGammaNoise, Mapping)):
            if term.name in inferred:
                raise ValueError(f"inferred noise requires a unique name for term {term.name!r}")
            residual, loss, shape, scale = _inverse_gamma_loss(value, term, rows, width, backend)
            terms[index] = replace(term, residual=residual, loss=loss, sample_weights=None)
            inferred[term.name] = (replace(term, weight=float(rows)), shape, scale)
            weights[index] = 1
            rebind = True
            continue
        try:
            value = np.asarray(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{term.name} noise must be a standard deviation or a rectangular covariance") from None
        if value.ndim == 0:
            if np.iscomplexobj(value):
                raise ValueError(f"{term.name} noise standard deviation must be real")
            _, sigma = _normal_prior((0, value), f"{term.name} noise", backend.dtype_name)
            with np.errstate(divide="ignore", over="ignore", under="ignore"):
                weights[index] = np.divide(rows, np.float64(sigma)**2)
        else:
            loss = _correlated_loss(value, term, rows, backend)
            terms[index] = replace(term, loss=loss, sample_weights=None)
            weights[index] = 1
            rebind = True
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("likelihood weights are outside the training dtype's range")
    if rebind:
        # Bind the sampling objective to the same model without modifying the fit.
        terms = [replace(term, weight=float(weight)) for term, weight in zip(terms, weights, strict=True)]
        trainer = Trainer(trainer.model, terms, compile=trainer.compiled, _dynamic_weights=True)
        return trainer, trainer._weight_inputs, inferred
    return trainer, (backend.array(weights),), inferred


def _conditional_noise_statistics(trainer, terms):
    groups = tuple(trainer._prepare_terms((term,))[1][0] for term in terms)
    backend = trainer.backend
    coefficient_names = trainer.model.coefficient_names

    def sum_squares(parameters):
        if coefficient_names:
            parameters, coefficients = parameters[:-1], parameters[-1]
        else:
            coefficients = None
        weights = scaled_affines(parameters, trainer._adaptive_activation)
        return backend.xp.stack([group.loss(weights, coefficients) for group in groups])

    return backend.compile(sum_squares, trainer.compiled)


def sample_posterior(fit: Trainer | Solution, *, draws: int = 256, warmup: int = 128,
                     chains: int = 2, step_size: float = .02, leapfrog_steps: int | None = None,
                     seed: int = 0, network_prior: Sequence[float] = (0., 1.),
                     coefficient_priors: Mapping[str, Sequence[float]] | None = None,
                     noise: Mapping[str, float | ArrayLike | InverseGammaNoise | Mapping] | None = None,
                     target_acceptance: float | None = None, method: Literal["hmc", "nuts"] = "hmc",
                     max_tree_depth: int | None = None, adapt_mass: bool | Literal["dense"] = False) -> Posterior:
    """Draw from exp(-0.5 * training_loss) times independent normal priors.

    Give each named MSE term a Gaussian standard deviation or a covariance
    matrix in its residual row order, or use InverseGammaNoise to infer a term's
    standard deviation. Each equation or tensor component contributes to the
    same term likelihood. Sample weights specify relative residual precision.
    Without noise, the fit's MSE weights define the likelihood. Sampling leaves
    the fit untouched.
    Provide a target acceptance probability to tune the step size during warmup.
    The no-U-turn method adapts trajectory length and defaults to a warmup
    target acceptance of 0.8. Its diagnostic arrays are in chain, draw order.
    Set adapt_mass=True for a diagonal inverse mass or adapt_mass="dense" for
    a dense inverse mass over the active parameter blocks. Warmup estimates
    the metric separately for each chain.
    """
    trainer = fit.trainer if isinstance(fit, Solution) else fit
    if not isinstance(trainer, Trainer):
        raise TypeError("sample_posterior requires a Trainer or a Solution with a Trainer")
    if any(term.loss != "mse" for term in trainer.terms):
        raise ValueError("Gaussian-residual sampling requires MSE for every term")
    if method not in POSTERIOR_METHODS:
        raise ValueError("method must be 'hmc' or 'nuts'")
    nuts = method == "nuts"
    if nuts and leapfrog_steps is not None:
        raise ValueError("leapfrog_steps applies to method='hmc'")
    if not nuts and max_tree_depth is not None:
        raise ValueError("max_tree_depth applies to method='nuts'")
    depth = 8 if max_tree_depth is None else max_tree_depth
    leapfrog_steps = 10 if leapfrog_steps is None else leapfrog_steps
    for name, value, minimum in (("draws", draws, 1), ("warmup", warmup, 0), ("chains", chains, 1),
                                 ("leapfrog_steps", leapfrog_steps, 1), ("seed", seed, 0),
                                 ("max_tree_depth", depth, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    if type(adapt_mass) is not bool and (type(adapt_mass) is not str or adapt_mass != "dense"):
        raise ValueError("adapt_mass must be a boolean or 'dense'")
    dense = adapt_mass == "dense"
    if adapt_mass and warmup < MIN_MASS_WARMUP:
        raise ValueError(f"adapt_mass requires at least {MIN_MASS_WARMUP} warmup transitions")
    if (nuts or adapt_mass) and warmup and target_acceptance is None:
        target_acceptance = .8
    if target_acceptance is not None and (
            not isinstance(target_acceptance, Real) or not 0 < target_acceptance < 1 or warmup == 0):
        raise ValueError("target_acceptance must be between zero and one and requires positive warmup")
    backend = trainer.backend
    try:
        with np.errstate(over="ignore", under="ignore"):
            step = np.asarray(step_size, dtype=backend.dtype_name)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("step_size must be finite and positive in the training dtype") from None
    if step.ndim != 0 or not 0 < step < np.finfo(step.dtype).max / 1.1:
        raise ValueError("step_size must be finite and positive in the training dtype")
    limits = np.finfo(step.dtype)
    step = float(step)
    min_log_step, max_log_step = math.log(limits.tiny), math.log(limits.max / 1.1)

    model = trainer.model
    names = model.coefficient_names
    coefficient_priors = {} if coefficient_priors is None else coefficient_priors
    if not isinstance(coefficient_priors, Mapping) or set(coefficient_priors).difference(names):
        raise ValueError("coefficient_priors must map fitted coefficient names to (mean, standard deviation)")
    net_mean, net_scale = _normal_prior(network_prior, "network", backend.dtype_name)
    coefficient_normals = tuple(_normal_prior(coefficient_priors.get(name, (0., 1.)), name, backend.dtype_name)
                                for name in names)
    rng = np.random.default_rng(seed)
    xp = backend.xp
    with backend.scope():
        trainer, weights, inferred = _likelihood(trainer, noise)
        noise_samples = np.empty((chains, draws, len(inferred)), dtype=np.float64) if inferred else None
        if inferred:
            terms, shape, scale = zip(*inferred.values())
            noise_shape, noise_scale = np.array(shape), np.array(scale)
            noise_statistic = _conditional_noise_statistics(trainer, terms)
            noise_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
        full_start = model._state()
        active = tuple(range(len(full_start)))
        if isinstance(model, MultiFidelity) and not all(model.trainable):
            active = model._active_parameter_indices()
            if names:
                active += (len(model.parameters),)
        if not active:
            raise ValueError("posterior sampling needs a trainable stage or physical coefficient")
        conditional = len(active) != len(full_start)
        positions = {index: i for i, index in enumerate(active)}

        def full_state(state):
            if not conditional:
                return state
            return tuple(state[positions[i]] if i in positions else block for i, block in enumerate(full_start))

        start = tuple(full_start[i] for i in active)
        if dense:
            edges = tuple(accumulate((math.prod(block.shape) for block in start), initial=0))
            layout = tuple(zip(edges[:-1], edges[1:], (block.shape for block in start), strict=True))
            start = (xp.concatenate([block.reshape(-1) for block in start]),)

        def unpack(vector):
            return tuple(vector[a:b].reshape(shape) for a, b, shape in layout)

        means = (net_mean,) * len(model.parameters)
        scales = (net_scale,) * len(model.parameters)
        if coefficient_normals:
            means += (backend.array([mean for mean, _ in coefficient_normals]),)
            scales += (backend.array([scale for _, scale in coefficient_normals]),)
        means = tuple(means[i] for i in active)
        scales = tuple(scales[i] for i in active)
        samples = tuple(np.empty((chains, draws, *block.shape), dtype=backend.dtype_name) for block in full_start)
        mass_diagonal = (tuple(np.ones((chains, *block.shape), dtype=backend.dtype_name) for block in full_start)
                         if adapt_mass is True else None)
        mass_dense = np.empty((chains, edges[-1], edges[-1]), dtype=backend.dtype_name) if dense else None
        mass_class = DenseMass if dense else DiagonalMass
        if nuts:
            trajectory_steps = np.empty((chains, draws), dtype=np.int64)
            divergences = np.empty((chains, draws), dtype=bool)
            depth_limit_hits = np.empty((chains, draws), dtype=bool)
        else:
            trajectory_steps = divergences = depth_limit_hits = None

        objective_gradient = trainer._loss_and_gradient
        if trainer.devices is not None:
            objective_gradient = partial(objective_gradient, distributed=False)

        def potential(parameters, *objective_weights):
            if dense:
                parameters = unpack(parameters[0])
            loss, gradient = objective_gradient(full_state(parameters), *objective_weights)
            if conditional:
                gradient = tuple(gradient[i] for i in active)
            standardized = tuple((p - mean) / scale for p, mean, scale in zip(parameters, means, scales))
            prior_energy = sum(xp.sum(block * block) for block in standardized)
            energy_gradient = tuple(.5 * g + z / scale for g, z, scale in zip(gradient, standardized, scales))
            if dense:
                energy_gradient = (xp.concatenate([block.reshape(-1) for block in energy_gradient]),)
            return .5 * (loss + prior_energy), energy_gradient

        jax_loop = trainer.compiled and backend.kind == "jax" and not nuts
        evaluate = backend.compile(potential, trainer.compiled and not jax_loop)

        def transition(parameters, momentum, energy, gradient, increment, inverse_mass, *objective_weights):
            initial_momentum = tuple(p - .5 * increment * g for p, g in zip(momentum, gradient))

            def advance(state, fraction):
                q, p, _, _ = state
                q = tuple(a + increment * b for a, b in zip(q, apply_metric(p, inverse_mass, dense=dense)))
                value, grad = evaluate(q, *objective_weights)
                p = tuple(a - fraction * increment * b for a, b in zip(p, grad))
                return q, p, value, grad

            state = parameters, initial_momentum, energy, gradient
            if jax_loop:
                state = backend.jax.lax.fori_loop(0, leapfrog_steps - 1, lambda _, state: advance(state, 1.), state)
            else:
                for _ in range(leapfrog_steps - 1):
                    state = advance(state, 1.)
                    backend.evaluate(state)
            proposal, velocity, value, grad = advance(state, .5)
            delta = value - energy + kinetic_change(xp, velocity, momentum, inverse_mass, dense=dense)
            return proposal, value, grad, delta

        propose = (make_nuts_transition(backend, potential, trainer.compiled, dense=dense) if nuts
                   else backend.compile(transition, jax_loop))
        initialize = backend.compile(potential, jax_loop) if jax_loop else evaluate
        energy, gradient = initialize(start, *weights)
        backend.evaluate(energy, gradient)
        if not math.isfinite(float(backend.host(energy))) or any(
                not np.isfinite(backend.host(block)).all() for block in gradient):
            raise FloatingPointError("the starting PINN state has a nonfinite posterior energy or gradient")
        rates, warmup_rates, step_sizes = [], [], []
        for chain in range(chains):
            state, value, grad = start, energy, gradient
            conditional_scale = None
            accepted, accepted_warmup = 0, 0
            epsilon = step
            mean_error = 0.
            average_log_step = math.log(step)
            center = average_log_step + math.log(10.)
            adaptation_start = 0
            mass = mass_class(backend, start, warmup) if adapt_mass else None
            for i in range(warmup + draws):
                momentum = tuple(backend.array(rng.standard_normal(block.shape)) for block in state)
                inverse_mass = () if mass is None else mass.inverse_mass
                if mass is not None:
                    momentum = apply_metric(momentum, mass.momentum_scale, dense=dense)
                increment = epsilon * rng.uniform(.9, 1.1)
                if nuts:
                    (q, u, g), moved, probability, count, divergent, hit_depth = propose(
                        state, momentum, value, grad, increment, depth, rng, weights, inverse_mass)
                    if i >= warmup:
                        trajectory_steps[chain, i - warmup] = count
                        divergences[chain, i - warmup] = divergent
                        depth_limit_hits[chain, i - warmup] = hit_depth
                else:
                    q, u, g, delta = propose(state, momentum, value, grad, backend.array(increment), inverse_mass,
                                             *weights)
                    backend.evaluate(q, u, g, delta)
                    change = float(backend.host(delta))
                    finite = math.isfinite(change)
                    probability = math.exp(-max(change, 0.)) if finite else 0.
                    moved = finite and rng.random() < probability
                if moved:
                    state, value, grad = q, u, g
                    if i < warmup:
                        accepted_warmup += 1
                    else:
                        accepted += 1
                if target_acceptance is not None and i < warmup:
                    iteration = i + 1 - adaptation_start
                    # Dual averaging of the log step size, with the stable
                    # average used for all post-warmup trajectories.
                    mean_error += (target_acceptance - probability - mean_error) / (iteration + 10)
                    log_step = center - math.sqrt(iteration) * mean_error / .05
                    log_step = max(min_log_step, min(log_step, max_log_step))
                    average_log_step += iteration ** -.75 * (log_step - average_log_step)
                    epsilon = math.exp(average_log_step if i + 1 == warmup else log_step)
                    if mass is not None and mass.update(i, state):
                        # Tune the step again after each change of geometry.
                        epsilon = math.exp(average_log_step)
                        center = average_log_step + math.log(10.)
                        adaptation_start, mean_error = i + 1, 0.
                if i >= warmup:
                    position = unpack(state[0]) if dense else state
                    position = full_state(position)
                    for dest, block in zip(samples, position):
                        dest[chain, i - warmup] = backend.host(block)
                    if noise_samples is not None:
                        if conditional_scale is None or moved:
                            squared = backend.host(noise_statistic(position)).astype(np.float64)
                            conditional_scale = noise_scale + .5 * squared
                        noise_samples[chain, i - warmup] = (np.sqrt(conditional_scale) /
                                                           np.sqrt(noise_rng.standard_gamma(noise_shape)))
            rates.append(accepted / draws)
            warmup_rates.append(accepted_warmup / warmup if warmup else 0.)
            step_sizes.append(epsilon)
            if dense:
                mass_dense[chain] = backend.host(mass.inverse_mass)
            elif mass_diagonal is not None:
                for index, block in zip(active, mass.inverse_mass, strict=True):
                    mass_diagonal[index][chain] = backend.host(block)
    diagnostics = () if not nuts else (trajectory_steps, divergences, depth_limit_hits)
    for block in (*samples, *diagnostics, *(mass_diagonal or ())):
        block.setflags(write=False)
    if mass_dense is not None:
        mass_dense.setflags(write=False)
    named_noise = ()
    if noise_samples is not None:
        if not np.all(np.isfinite(noise_samples) & (noise_samples > 0)):
            raise FloatingPointError("the posterior contains a nonfinite or nonpositive noise scale")
        noise_samples.setflags(write=False)
        named_noise = tuple(zip(inferred, noise_samples.transpose(2, 0, 1), strict=True))
    return Posterior(samples, tuple(rates), tuple(warmup_rates), model, trainer.compiled, tuple(step_sizes),
                     method=method, trajectory_steps=trajectory_steps, divergences=divergences,
                     depth_limit_hits=depth_limit_hits, inverse_mass_diagonal=mass_diagonal,
                     inverse_mass_dense=mass_dense, inverse_mass_block_indices=active if dense else None,
                     _noise_samples=named_noise)
