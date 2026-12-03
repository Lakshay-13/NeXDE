"""Coordinate derivatives and parameter adjoints through a Deep Galerkin network."""

from functools import lru_cache

from ._operator import _accelerator
from .jets import _affine_product, affine, derivative_products, forward, hidden, initial_jet, pullback


@lru_cache(maxsize=64)
def _product_rules(keys):
    indices = {axes: slot for slot, axes in enumerate(keys)}
    rules = tuple(tuple((indices[a], indices[b], c) for a, b, c in derivative_products(axes)) for axes in keys)
    reverse = [[] for _ in keys]
    for out, rule in enumerate(rules):
        for a, b, scale in rule:
            reverse[a].append((out, b, scale))
    return rules, tuple(map(tuple, reverse))


class DGMJets:
    def __init__(self, model, inputs, plan, kernel_platform=None):
        backend = model.backend
        self.plan, self.xp = plan, backend.xp
        self.features = inputs.shape[-1]
        self.width = model.width
        self.accelerator = _accelerator(backend, kernel_platform, plan, True)
        self.inputs = initial_jet(inputs, plan, self.xp) if inputs.ndim == 2 else inputs
        backend.evaluate(self.inputs)
        self.product_rules, self.product_reverse = _product_rules(plan.keys)

    def _products(self, a, b, rules):
        if len(rules) == 1:
            return a * b
        return self.xp.stack([sum(a[i] * b[j] if k == 1 else k * a[i] * b[j] for i, j, k in rule)
                              for rule in rules], axis=0)

    def _tanh(self, inputs, parameters):
        weight, bias = parameters
        if self.accelerator is None:
            linear = affine(inputs, weight, bias, self.xp)
            values, activation = hidden(linear, self.plan, self.xp)
        else:
            linear = _affine_product(inputs, weight)
            values = activation = self.accelerator.forward(linear, bias)
        return values, ((inputs, linear, activation, weight),)

    def forward(self, parameters, *, retain=True):
        xp, width = self.xp, self.width
        product = self.product_rules
        state, embedding = self._tanh(self.inputs, parameters[:2])
        layers = []
        for i in range(2, len(parameters)-2, 4):
            gates, gate_tape = self._tanh(xp.concatenate((self.inputs, state), axis=-1), parameters[i:i+2])
            update, forget, reset = gates[..., :width], gates[..., width:2*width], gates[..., 2*width:]
            retain_candidate = ((1-forget) if len(product) == 1 else
                                xp.concatenate(((1-forget[:1]), -forget[1:]), axis=0))
            reset_state = self._products(reset, state, product)
            candidate, candidate_tape = self._tanh(xp.concatenate((self.inputs, reset_state), axis=-1),
                                                   parameters[i+2:i+4])
            if retain:
                layers.append((state, update, retain_candidate, reset, candidate, gate_tape, candidate_tape))
            state = (self._products(retain_candidate, candidate, product)
                     + self._products(update, state, product))
        result, readout = forward(parameters[-2:], state, self.plan, xp, retain=retain)
        return result, (embedding, layers, readout) if retain else None

    def pullback(self, adjoint, tape):
        xp, plan, features = self.xp, self.plan, self.features
        reverse = self.product_reverse
        embedding, layers, readout = tape
        out_gradients, direction = pullback(adjoint, readout, plan, xp, input_adjoint=True)
        gradients = [out_gradients]
        for state, update, retain_candidate, reset, candidate, gates, next_state in reversed(layers):
            candidate_direction = self._products(direction, retain_candidate, reverse)
            candidate_grad, candidate_input = pullback(candidate_direction, next_state, plan, xp,
                                                         input_adjoint=True, accelerator=self.accelerator)
            reset_direction = candidate_input[..., features:]
            gate_direction = xp.concatenate((self._products(direction, state, reverse),
                                             -self._products(direction, candidate, reverse),
                                             self._products(reset_direction, state, reverse)), axis=-1)
            gate_grad, gate_input = pullback(gate_direction, gates, plan, xp, input_adjoint=True,
                                              accelerator=self.accelerator)
            direction = (gate_input[..., features:] + self._products(direction, update, reverse)
                         + self._products(reset_direction, reset, reverse))
            gradients.extend((candidate_grad, gate_grad))
        gradients.append(pullback(direction, embedding, plan, xp, accelerator=self.accelerator))
        return tuple(block for pair in reversed(gradients) for block in pair)
