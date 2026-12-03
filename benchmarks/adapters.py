"""Equal-loss PINN adapters using the named libraries' derivative implementations."""

import math
import os

import numpy as np

from pinnfit import MLP, Trainer
from pinnfit.jets import JetPlan, forward, initial_jet

from cases import LEARNING_RATE, forcing, residual


class Pinnfit:
    def __init__(self, case, device, compile=False, backend=None):
        self.model = MLP(case.widths, parameters=case.parameters, device=backend or device,
                         dtype=str(case.points.dtype))
        self.trainer = Trainer(self.model, case.terms, lr=LEARNING_RATE, compile=compile)
        self.backend = self.model.backend

    def initial(self):
        return self.trainer.loss_and_gradient()

    def step(self):
        self.trainer.step(report=False)

    def set_learning_rate(self, value):
        self.trainer.lr = value

    def predict(self, points):
        return self.model.predict(points)

    def synchronize(self):
        self.backend.synchronize()


class TorchSolver:
    def __init__(self, case, device, method):
        import torch

        self.torch = torch
        self.method = method
        self.device = "mps" if device == "metal" else device
        self.dtype = getattr(torch, str(case.points.dtype))
        torch.set_default_device(None)
        torch.set_default_dtype(self.dtype)
        self.axes = [f"x{i}" for i in range(case.widths[0])]
        self.derivers = {}
        if method == "deepxde":
            os.environ["DDE_BACKEND"] = "pytorch"
            import deepxde as dde
            if dde.backend.backend_name != "pytorch":
                raise RuntimeError("DeepXDE must use its PyTorch backend for this method")
            torch.set_default_device(None)
            torch.set_default_dtype(self.dtype)
            self.net = dde.nn.FNN(list(case.widths), "tanh", "Glorot uniform")
            self.derivers["dde"] = dde.grad
        elif method == "neurodiffeq":
            from neurodiffeq import diff
            from neurodiffeq.networks import FCNN
            torch.set_default_device(None)
            torch.set_default_dtype(self.dtype)
            self.net = FCNN(case.widths[0], case.widths[-1], actv=torch.nn.Tanh,
                            hidden_units=case.widths[1:-1])
            self.derivers["diff"] = diff
        else:
            layers = []
            for j, (left, right) in enumerate(zip(case.widths,case.widths[1:])):
                layers.append(torch.nn.Linear(left, right, dtype=self.dtype, device=self.device))
                if j < len(case.widths)-2:
                    layers.append(torch.nn.Tanh())
            self.net = torch.nn.Sequential(*layers)
            if method == "pina":
                from pina import LabelTensor
                from pina.operator import fast_grad
                self.derivers.update(LabelTensor=LabelTensor, grad=fast_grad)
            if method == "torchphysics":
                from torchphysics.utils import grad
                self.derivers["grad"] = grad
        torch.set_default_device(None)
        torch.set_default_dtype(self.dtype)
        self.net = self.net.to(device=self.device,dtype=self.dtype)
        layers = [x for x in self.net.modules() if isinstance(x,torch.nn.Linear)]
        if len(layers)*2 != len(case.parameters):
            raise RuntimeError("comparator architecture does not match all affine layers")
        self.layers = layers
        with torch.no_grad():
            for i, layer in enumerate(layers):
                layer.weight.copy_(self._array(case.parameters[2*i]).T)
                layer.bias.copy_(self._array(case.parameters[2*i+1]))
        self.case = case
        self.x = self._array(case.points)
        if method == "pina":
            self.x = self.derivers["LabelTensor"](self.x, self.axes).requires_grad_()
        elif method == "neurodiffeq":
            self.columns = tuple(x.contiguous().detach().requires_grad_() for x in self.x.split(1,dim=1))
        else:
            self.x.requires_grad_()
        self.source = self._array(forcing(case.name,case.points,np))
        if method == "physicsnemo":
            self.informer = self._physics_informer(case)
        self.bound = self._array(np.concatenate([x for x,_ in case.samples]))
        self.bound_sizes = tuple(len(x) for x,_ in case.samples)
        self.bound_values = self._array(np.concatenate([y for _,y in case.samples]))
        self.parameters = tuple(self.net.parameters())
        self.optim = torch.optim.Adam(self.parameters,lr=LEARNING_RATE)
        self.validation_cache = None

    def _array(self,x):
        return self.torch.as_tensor(x,dtype=self.dtype,device=self.device)

    def _physics_informer(self, case):
        from physicsnemo.sym import PDE, PhysicsInformer
        from sympy import Function, Symbol, diff

        d = case.widths[0]
        x, y, source = Symbol("x"), Symbol("y"), Symbol("source")
        u = Function("u")(*(x,y)[:d])
        coords = (x,y)
        equation = residual(case.name, lambda axes: diff(u, *(coords[i] for i in axes)) if axes else u, source)
        class BenchmarkEquation(PDE):
            def __init__(self):
                self.dim = d
                self.equations = {"residual": equation}

        return PhysicsInformer(required_outputs=["residual"], equations=BenchmarkEquation(),
                               grad_method="autodiff", device=self.device)

    def _torch_full_gradient(self, value):
        torch = self.torch
        if self.method == "torchphysics":
            return self.derivers["grad"](value, self.x)
        return torch.autograd.grad(value, self.x, torch.ones_like(value),create_graph=True)[0]

    def _derivatives(self):
        torch = self.torch
        mode = self.method
        x = self.x
        if mode == "neurodiffeq":
            u = self.net(torch.cat(self.columns,dim=1))
        elif mode == "pina":
            u = self.derivers["LabelTensor"](self.net(x.tensor),["u"])
        else:
            u = self.net(x)
        cache = {(): u}
        vectors = {}

        def direction(axes):
            if axes in cache:
                value = cache[axes]
                return value.tensor if mode == "pina" else value
            if mode == "deepxde":
                grad = self.derivers["dde"]
                v = grad.jacobian(u,x,i=0,j=axes[0]) if len(axes)==1 else grad.hessian(u,x,component=0,i=axes[0],j=axes[1])
            elif mode == "neurodiffeq":
                differentiate = self.derivers["diff"]
                if len(axes)==2 and axes[0] == axes[1]:
                    v = differentiate(u,self.columns[axes[0]],order=2)
                else:
                    v = differentiate(direction(axes[:-1]),self.columns[axes[-1]])
            elif mode == "pina":
                prefix = axes[:-1]
                if prefix not in cache:
                    direction(prefix)
                prev = cache[prefix]
                v = self.derivers["grad"](prev,x,components=prev.labels,d=[self.axes[axes[-1]]])
            else:
                prefix = axes[:-1]
                if prefix not in vectors:
                    vectors[prefix] = self._torch_full_gradient(direction(prefix))
                v = vectors[prefix][:,axes[-1]:axes[-1]+1]
            cache[axes]=v
            return v.tensor if mode == "pina" else v
        return direction

    def _loss(self):
        if self.method == "physicsnemo":
            r = self.informer.forward({"coordinates": self.x, "u": self.net(self.x),
                                       "source": self.source})["residual"]
        else:
            r = residual(self.case.name,self._derivatives(),self.source)
        loss = r.square().mean()
        delta = (self.net(self.bound) - self.bound_values).square()
        for part in delta.split(self.bound_sizes, dim=0):
            loss = loss + 10 * part.mean()
        return loss

    def _clear(self):
        if self.method == "deepxde":
            self.derivers["dde"].clear()

    def initial(self):
        value = self._loss()
        derivatives = self.torch.autograd.grad(value,[p for layer in self.layers for p in (layer.weight,layer.bias)])
        self._clear()
        return float(value.detach().cpu()), tuple((d.T if i%2==0 else d).detach().cpu().numpy()
                                                  for i,d in enumerate(derivatives))

    def step(self):
        self.optim.zero_grad(set_to_none=True)
        loss = self._loss()
        loss.backward(inputs=self.parameters)
        self.optim.step()
        self._clear()

    def set_learning_rate(self, value):
        self.optim.param_groups[0]["lr"] = value

    def predict(self, points):
        if self.validation_cache is None:
            self.validation_cache = self._array(points)
        with self.torch.no_grad():
            return self.net(self.validation_cache).detach().cpu().numpy()

    def synchronize(self):
        if self.device=="mps":
            self.torch.mps.synchronize()
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)


class CompiledAD:
    """Compiled array AD comparison using JAX/XLA or MLX/Metal."""

    def __init__(self, case, device, method):
        self.method = method
        self.iteration = 0
        self.lr = LEARNING_RATE
        is_jax = method in ("jax-jit", "jax-forward")
        self.is_mlx = not is_jax
        if is_jax:
            import jax
            import jax.numpy as xp
            jax.config.update("jax_enable_x64", str(case.points.dtype) == "float64")
            actual = list(jax.devices("cpu" if device == "cpu" else "gpu"))
            if not actual:
                raise RuntimeError("no JAX device for this benchmark")
            self.sync = jax.block_until_ready
            self.array = lambda x: jax.device_put(xp.asarray(x,dtype=case.points.dtype),actual[0])
            grad, vmapped, compile = jax.grad, jax.vmap, jax.jit
            value_and_grad = jax.value_and_grad
        else:
            import mlx.core as xp
            if not xp.metal.is_available():
                raise RuntimeError("no Apple Metal device for MLX")
            xp.set_default_device(xp.gpu)
            self.array = lambda x: xp.array(x,dtype=xp.float32)
            self.sync = xp.eval
            grad, vmapped, compile = xp.grad, xp.vmap, xp.compile
            value_and_grad = xp.value_and_grad
        self.xp = xp
        self.params = tuple(self.array(p) for p in case.parameters)
        self.m = tuple(xp.zeros_like(p) for p in self.params)
        self.v = tuple(xp.zeros_like(p) for p in self.params)
        self.x = self.array(case.points)
        self.source = self.array(forcing(case.name,case.points,np))
        bx = self.array(np.concatenate([x for x,_ in case.samples]))
        by = self.array(np.concatenate([y for _,y in case.samples]))
        split = np.cumsum([len(x) for x,_ in case.samples]).tolist()
        ranges = tuple(zip([0, *split[:-1]], split))

        def network(p,x):
            for i in range(0,len(p),2):
                x = x@p[i]+p[i+1]
                if i+2 < len(p):
                    x = xp.tanh(x)
            return x

        def single(p,x):
            return network(p,x)[0]

        first = grad(single,argnums=1)
        second = {}
        for axes in case.required:
            if len(axes)==2 and axes[0] not in second:
                def sign(p,x,index=axes[0]):
                    return first(p,x)[index]
                second[axes[0]]=grad(sign,argnums=1)

        def derivative_set(p,x):
            vals=[]
            dx = first(p,x) if any(len(a)==1 for a in case.required) else None
            for axes in case.required:
                if len(axes)==2:
                    value=second[axes[0]](p,x)[axes[1]]
                elif len(axes)==1:
                    value=dx[axes[0]]
                else:
                    value=single(p,x)
                vals.append(value)
            return tuple(vals)

        if method == "jax-forward":
            axes_directions = tuple(xp.eye(case.widths[0],dtype=self.x.dtype))

            def first_direction(p, x, i):
                return jax.jvp(lambda z: single(p,z),(x,),(axes_directions[i],))[1]

            def directions(p,x):
                values = []
                for axes in case.required:
                    if len(axes)==2:
                        value = jax.jvp(lambda z: first_direction(p,z,axes[0]),
                                        (x,), (axes_directions[axes[1]],))[1]
                    elif len(axes)==1:
                        value = first_direction(p,x,axes[0])
                    else:
                        value = single(p,x)
                    values.append(value)
                return tuple(values)

            batch=vmapped(directions,in_axes=(None,0))
        elif method == "mlx-jet-ad":
            plan = JetPlan.from_derivatives(case.required,case.widths[0])
            stack = initial_jet(self.x,plan,xp)
            positions = tuple(plan.keys.index(axes) for axes in case.required)
            def batch(p,x):
                result, _ = forward(p,stack,plan,xp,retain=False)
                return tuple(result[i,:,0] for i in positions)
        else:
            batch=vmapped(derivative_set,in_axes=(None,0))

        def loss(p):
            derivs = batch(p,self.x)
            d = {axes: v[:,None] for axes,v in zip(case.required,derivs)}
            r = residual(case.name,d.__getitem__,self.source)
            value = xp.mean(r*r)
            err=network(p,bx)-by
            for a,b in ranges:
                value=value+10*xp.mean(err[a:b]*err[a:b])
            return value

        self._vg=value_and_grad(loss)

        def step(p,m,v,correction):
            _,g=self._vg(p)
            m=tuple(.9*a+.1*b for a,b in zip(m,g))
            v=tuple(.999*a+.001*b*b for a,b in zip(v,g))
            p=tuple(a-correction[0]*b/(xp.sqrt(c)/correction[1]+1e-8) for a,b,c in zip(p,m,v))
            return p,m,v
        self._step=compile(step)
        self._predict=network
        self._val=None

    def initial(self):
        loss,grad=self._vg(self.params)
        return float(np.asarray(loss)),tuple(np.asarray(g) for g in grad)

    def step(self):
        self.iteration+=1
        t=self.iteration
        correction=self.array((self.lr/(1-.9**t),math.sqrt(1-.999**t)))
        self.params,self.m,self.v=self._step(self.params,self.m,self.v,correction)
        if self.is_mlx:
            self.sync((self.params,self.m,self.v))

    def set_learning_rate(self, value):
        self.lr = value

    def predict(self, x):
        if self._val is None:
            self._val=self.array(x)
        return np.asarray(self._predict(self.params,self._val))

    def synchronize(self):
        self.sync((self.params,self.m,self.v))


def build(method,case,device):
    if method == "pinnfit-xla":
        return Pinnfit(case,device,compile=True,backend="cpu-xla")
    if method in ("pinnfit","pinnfit-eager"):
        return Pinnfit(case,device,compile=method=="pinnfit" and device=="metal")
    if method=="pinnfit-cuda-compiled":
        return Pinnfit(case,device,compile=True)
    if method in ("jax-jit","jax-forward","mlx-ad","mlx-jet-ad"):
        return CompiledAD(case,device,method)
    return TorchSolver(case,device,method)
