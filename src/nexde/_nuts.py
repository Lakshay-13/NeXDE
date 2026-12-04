"""Slice-based no-U-turn trajectories for the native posterior gradient."""

import math
from typing import NamedTuple

from ._hamiltonian import apply_metric, kinetic_change


class _Tree(NamedTuple):
    left: tuple
    right: tuple
    candidate: tuple
    valid: int
    continuing: bool
    acceptance_sum: float
    steps: int
    divergent: bool


def make_nuts_transition(backend, potential, compiled, *, dense=False):
    """Compile the array work once and expand each trajectory by doubling."""
    xp = backend.xp

    def leapfrog(point, initial_energy, initial_momentum, increment, inverse_mass, *weights):
        position, momentum, _, gradient = point
        halfway = tuple(p - .5 * increment * g for p, g in zip(momentum, gradient))
        velocity = apply_metric(halfway, inverse_mass, dense=dense)
        position = tuple(q + increment * p for q, p in zip(position, velocity))
        energy, gradient = potential(position, *weights)
        momentum = tuple(p - .5 * increment * g for p, g in zip(halfway, gradient))
        delta = energy - initial_energy + kinetic_change(xp, momentum, initial_momentum, inverse_mass, dense=dense)
        return (position, momentum, energy, gradient), delta

    def is_turn(left, left_momentum, right, right_momentum):
        # Euclidean whitening transforms the displacement and conjugate momentum
        # by inverse transposes, leaving their dot product unchanged.
        distance = tuple(b - a for a, b in zip(left, right))
        toward_left = sum(xp.sum(d * p) for d, p in zip(distance, left_momentum))
        toward_right = sum(xp.sum(d * p) for d, p in zip(distance, right_momentum))
        return (toward_left < 0) | (toward_right < 0)

    step = backend.compile(leapfrog, compiled)
    turn = backend.compile(is_turn, compiled)

    def turning(left, right):
        return bool(backend.host(turn(left[0], left[1], right[0], right[1])))

    def transition(position, momentum, energy, gradient, increment, max_depth, rng, weights, inverse_mass=()):
        left = right = proposal = (position, momentum, energy, gradient)
        slice_offset = rng.exponential()
        valid = 1
        steps = 0
        divergent = False
        moved = False
        acceptance = 0.
        continuing = True

        def grow(point, signed_step, forward, depth):
            if depth == 0:
                leaf, change = step(point, energy, momentum, signed_step, inverse_mass, *weights)
                backend.evaluate(leaf, change)
                delta = float(backend.host(change))
                finite = math.isfinite(delta)
                unstable = not finite or delta > slice_offset + 1000.
                probability = math.exp(-max(delta, 0.)) if finite else 0.
                return _Tree(leaf, leaf, leaf, int(finite and delta <= slice_offset),
                             not unstable, probability, 1, unstable)

            first = grow(point, signed_step, forward, depth - 1)
            if not first.continuing:
                return first
            second = grow(first.right if forward else first.left, signed_step, forward, depth - 1)
            combined = first.valid + second.valid
            candidate = (second.candidate if second.valid and rng.random() < second.valid / combined
                         else first.candidate)
            start, end = (first.left, second.right) if forward else (second.left, first.right)
            continuing = second.continuing and not turning(start, end)
            return _Tree(start, end, candidate, combined, continuing,
                         first.acceptance_sum + second.acceptance_sum, first.steps + second.steps,
                         first.divergent or second.divergent)

        for depth in range(max_depth):
            forward = bool(rng.integers(2))
            signed = backend.array(increment if forward else -increment)
            subtree = grow(right if forward else left, signed, forward, depth)
            if forward:
                right = subtree.right
            else:
                left = subtree.left
            # The outer doubling uses the slice transition probability from
            # Hoffman and Gelman, Algorithm 6. The recursive merge is uniform.
            if subtree.continuing and subtree.valid and rng.random() < subtree.valid / valid:
                proposal = subtree.candidate
                moved = True
            valid += subtree.valid
            steps += subtree.steps
            divergent = divergent or subtree.divergent
            acceptance = subtree.acceptance_sum / subtree.steps
            continuing = subtree.continuing and not turning(left, right)
            if not continuing:
                break
        return (proposal[0], proposal[2], proposal[3]), moved, acceptance, steps, divergent, continuing

    return transition
