"""Optional PyTorch field derivatives inside the NeXDE objective and optimizer."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256

import numpy as np

from ._module import _replay, module_definition
from .nn import Module, _materialize
from .solver import MLP, _FieldModel


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("install nexde[torch] to use a PyTorch model") from exc
    return torch


def _external(module):
    torch = _torch()
    if isinstance(module, Mapping):
        if not all(isinstance(m, torch.nn.Module) for m in module.values()):
            raise TypeError("all models must be NeXDE modules or all must be PyTorch modules")

        class Fields(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fields = torch.nn.ModuleDict(module)

            def forward(self, x):
                values = [m(x) for m in self.fields.values()]
                if any(y.shape != (len(x), 1) for y in values):
                    raise ValueError("each PyTorch field must return one column")
                return torch.cat(values, dim=1)

        template = Fields()
    elif isinstance(module, torch.nn.Module):
        template = module
    else:
        raise TypeError("expected a torch.nn.Module or nexde.Module")
    template = deepcopy(template).eval()
    named = {k: v for k, v in template.named_parameters() if v.requires_grad}
    if not named:
        raise ValueError("the PyTorch model has no trainable parameters")
    if any(not p.is_floating_point() for p in named.values()):
        raise TypeError("expected real floating-point PyTorch parameters")
    # Frozen tensors stay in the caller-supplied model. Refuse a different template on resume.
    fingerprint = sha256(repr(template).encode())
    for k, v in (*template.named_buffers(), *template.named_parameters()):
        if k not in named:
            fingerprint.update(repr((k, tuple(v.shape), v.dtype)).encode())
            fingerprint.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    initial = tuple(p.detach().cpu().double().numpy().copy() for p in named.values())
    return template, list(named), initial, fingerprint.hexdigest()


def torch_definition(module, widths, activation, feature_map, seed):
    _torch()
    inputs, outputs = widths[0], widths[-1]
    template = None
    if module is None:
        # Use precisely the same Xavier initialization and layout as the native MLP.
        if any(name.startswith("expr:") for name in activation):
            raise ValueError("supply a module for a custom PyTorch activation")
        initial = MLP(widths, activation=activation, seed=seed).host_parameters()
        spec = dict(kind="dense", activation=list(activation))
        names = [f"{i//2}.{'bias' if i%2 else 'weight'}" for i in range(len(initial))]
    elif isinstance(module, Module):
        _, native, args = module_definition(module, inputs, outputs, feature_map)
        initial, names = args["initial"], native["names"]
        spec = dict(kind="graph", graph=native["graph"])
    else:
        template, names, initial, signature = _external(module)
        spec = dict(kind="external", signature=signature,
                    fields=list(module) if isinstance(module, Mapping) else [])
    spec.update(inputs=inputs, outputs=outputs, names=names, shapes=[list(a.shape) for a in initial])
    return TorchModel, spec, dict(spec=spec, template=template, parameters0=initial, feature_map=feature_map)


class TorchModel(_FieldModel):
    _custom_module = _torch_backend = _has_hidden = True
    activations = ()

    def __init__(self, *, spec, template, feature_map, parameters0=None, device="cpu", dtype=None, seed=0,
                 parameters=None, coefficients=None, hard_constraints=()):
        if device not in ("cpu", "mps", "cuda") and not device.startswith("cuda:"):
            raise ValueError("the PyTorch backend requires cpu, mps or cuda")
        self._spec, self.feature_map = spec, feature_map
        self.input_dimensions = spec["inputs"] if feature_map is None else feature_map.dimensions
        self.output_dimensions = spec["outputs"]
        self._initialize((), device, dtype, seed, parameters0 if parameters is None else parameters,
                         coefficients, hard_constraints, extras=tuple(map(tuple, spec["shapes"])))
        self.template = None if template is None else template.to(device=device, dtype=self.backend.dtype)

    def _architecture(self):
        return self._spec

    def state_dict(self):
        """Return PyTorch tensors keyed by the supplied network's parameter names."""
        state = {} if self.template is None else {k: v.detach().clone() for k, v in self.template.state_dict().items()}
        trained = dict(zip(self._spec["names"], self.parameters, strict=True))
        if self.template is not None:
            by_id = {id(p): trained[k] for k, p in self.template.named_parameters() if k in trained}
            trained = {k: by_id[id(p)] for k, p in self.template.named_parameters(remove_duplicate=False)
                       if id(p) in by_id}
        state.update((k, v.detach().clone()) for k, v in trained.items())
        return state

    def _checkpoint_spec(self):
        return {"format": "nexde-torch-1", "network": self._spec, **self._checkpoint_data()}

    @classmethod
    def restore(cls, file, spec, device, dtype, model):
        network = spec["network"]
        template = None
        if network["kind"] == "external":
            if model is None:
                raise ValueError("supply model= with the original PyTorch architecture to load this checkpoint")
            fields = network["fields"]
            model = _materialize(None if fields else model, model if fields else None, fields, 0)
            template, names, _, signature = _external(model)
            if names != network["names"] or signature != network["signature"]:
                raise ValueError("checkpoint PyTorch architecture or frozen state differs from model")
        elif network["kind"] not in ("dense", "graph"):
            raise ValueError("invalid PyTorch network type")
        kwargs = cls._restore_kwargs(file, spec, device, dtype, len(network["names"]), "feature_map")
        return cls(spec=network, template=template, **kwargs)

    def _bind_jets(self, points, plan, kernel_platform, components):
        return _TorchJets(self, points, plan.keys)

    def _predict_jets(self, parameters, stack, plan):
        return _TorchJets(self, stack, plan.keys).forward(parameters, retain=False)[0]

    def _forward(self, x, params):
        torch = self.backend.xp
        if self.template is not None:
            state = dict(zip(self._spec["names"], params, strict=True))
            # Evaluate pointwise even for a user-defined reduction over the batch dimension.
            def one(row):
                value = torch.func.functional_call(self.template, state, (row.unsqueeze(0),))
                if not isinstance(value, torch.Tensor) or value.shape != (1, self.output_dimensions):
                    raise ValueError(f"PyTorch forward must return shape (points, {self.output_dimensions})")
                return value.squeeze(0)
            return torch.vmap(one)(x)
        if self._spec["kind"] == "graph":
            return _replay(self._spec["graph"], x, params, torch=torch)
        f = torch.nn.functional
        activations = {"identity": lambda t: t, "tanh": torch.tanh, "sin": torch.sin, "sigmoid": torch.sigmoid,
                       "silu": f.silu, "relu": f.relu, "softplus": f.softplus, "elu": f.elu,
                       "selu": f.selu, "gelu": f.gelu}
        for i, name in enumerate(self._spec["activation"]):
            x = activations[name](x @ params[2*i] + params[2*i+1])
        return x @ params[-2] + params[-1]


class _TorchJets:
    def __init__(self, model, points, keys):
        self.model, self.points, self.keys = model, points, keys

    def forward(self, parameters, *, retain=True):
        torch = self.model.backend.xp
        with torch.enable_grad():
            p = tuple(t.detach().requires_grad_(retain) for t in parameters)
            x = self.points.detach().requires_grad_(len(self.keys) > 1)
            featured = x.ndim == 3
            y = self.model._forward(x[0] if featured else x, p)
            jets = {(): y}
            slots = {key: i for i, key in enumerate(self.keys)}
            partials = {}
            for key in self.keys[1:]:
                prefix, axis = key[:-1], key[-1]
                columns = []
                for i, column in enumerate(jets[prefix].unbind(1)):
                    if (prefix, i) not in partials:
                        partials[prefix, i] = (torch.autograd.grad(
                            column.sum(), x, create_graph=True, retain_graph=True, allow_unused=True)[0]
                            if column.requires_grad else None)
                    partial = partials[prefix, i]
                    if partial is None:
                        columns.append(torch.zeros_like(column))
                    elif featured:
                        columns.append(sum((partial[j]*x[slots[k]]).sum(dim=1)
                                           for lower, j in slots.items()
                                           if (k := tuple(sorted((*lower, axis)))) in slots))
                    else:
                        columns.append(partial[:, axis])
                jets[key] = torch.stack(columns, dim=1)
            values = torch.stack(tuple(jets.values()))
        return values.detach(), (values, p) if retain else None

    def pullback(self, adjoint, tape):
        torch = self.model.backend.xp
        values, p = tape
        bars = (torch.autograd.grad(values, p, grad_outputs=adjoint, allow_unused=True)
                if values.requires_grad else (None,)*len(p))
        return tuple(torch.zeros_like(t) if g is None else g for t, g in zip(p, bars, strict=True))
