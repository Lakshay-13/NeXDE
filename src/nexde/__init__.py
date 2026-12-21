"""A differentiable collocation solver for strong-form physics-informed networks."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

from ._version import __version__

if TYPE_CHECKING:
    from ._precompile import precompile as precompile
    from ._additional import LossContext as LossContext, torch_loss as torch_loss
    from . import nn
    from .nn import Module, Linear, Parameter, Sequential, Tanh, ReLU, Sin, Sigmoid, GELU, SiLU, Softmax, Softplus
    from .autograd import (
        Tensor as Tensor, grad as grad, jacobian as jacobian, hessian as hessian, jvp as jvp,
        compile_value_and_grad as compile_value_and_grad, cat as cat, stack as stack, where as where,
        CompiledFunction as CompiledFunction, value_and_grad as value_and_grad, hvp as hvp,
    )
    from .backend import device_info as device_info
    from ._activation import (
        Activation as Activation, ActivationSpec as ActivationSpec, AdaptiveActivation as AdaptiveActivation,
    )
    from ._mesh_equivariance import MeshEquivariance as MeshEquivariance
    from .adaptive_quadrature import AdaptiveQuadrature as AdaptiveQuadrature
    from .builders import (
        bundle_solver as bundle_solver, dae_solver as dae_solver, dgm_solver as dgm_solver,
        multifidelity_solver as multifidelity_solver, operator_solver as operator_solver,
        solver_1d as solver_1d, solver_2d as solver_2d, solver_nd as solver_nd,
    )
    from .constraints import FeatureMap as FeatureMap, HardConstraint as HardConstraint
    from .density import fokker_planck_solver as fokker_planck_solver
    from .expression import (
        Expr as Expr, TensorExpr as TensorExpr, coefficient as coefficient, coordinate as coordinate,
        cos as cos, exp as exp, field as field, left as left, linear as linear, log as log, normal as normal,
        normal_derivative as normal_derivative, operation as operation, quadrature as quadrature,
        right as right, select as select, sin as sin, spherical_laplacian as spherical_laplacian,
        spherical_to_cartesian as spherical_to_cartesian, tanh as tanh, tensor as tensor,
        tensor_operation as tensor_operation,
    )
    from ._checkpoint import checkpoint_info as checkpoint_info
    from .diagnostics import (
        ErrorMap as ErrorMap, poisson_error_bound as poisson_error_bound, residual_error_bound as residual_error_bound,
    )
    from .formulation import Condition as Condition, Observation as Observation, Region as Region
    from .fourier import (
        FourierData as FourierData, FourierSolution as FourierSolution, FourierSolver as FourierSolver,
        fourier_operator_solver as fourier_operator_solver,
    )
    from .geometry import (
        Box as Box, CSG as CSG, Ellipsoid as Ellipsoid, Extrusion as Extrusion, Geometry as Geometry,
        MovingGeometry as MovingGeometry, Polygon as Polygon,
    )
    from .mesh import MeshData as MeshData, SimplexMesh as SimplexMesh
    from .mesh_operator import (
        MeshCondition as MeshCondition, MeshSolution as MeshSolution, MeshSolver as MeshSolver,
        mesh_operator_solver as mesh_operator_solver,
    )
    from .nonlocal_ops import (
        QuadratureGrid as QuadratureGrid, caputo as caputo, fractional_laplacian as fractional_laplacian,
        volterra as volterra,
    )
    from .losses import Loss as Loss
    from .posterior import (
        InverseGammaNoise as InverseGammaNoise, Posterior as Posterior, sample_posterior as sample_posterior,
    )
    from .problem import (
        Problem as Problem, Solution as Solution, SolutionSlice as SolutionSlice, Solver as Solver,
        example as example, problem_schema as problem_schema, solve as solve,
        validate_problem as validate_problem,
    )
    from .repeats import RepeatResult as RepeatResult, RepeatRun as RepeatRun
    from .sampling import (
        Chebyshev as Chebyshev, GaussLegendre as GaussLegendre, GeneratorInput as GeneratorInput,
        GeneratorSpec as GeneratorSpec, Grid as Grid, Halton as Halton, Hammersley as Hammersley,
        PointCloud as PointCloud, PointGenerator as PointGenerator, RandomSampler as RandomSampler,
        SampleBatch as SampleBatch, SampleRequest as SampleRequest, Sobol as Sobol,
        make_generator as make_generator, sample_points as sample_points,
    )
    from .solver import (
        DeepGalerkin as DeepGalerkin, DeepONet as DeepONet, FourierOperator as FourierOperator, MLP as MLP,
        MeshOperator as MeshOperator, MultiFidelity as MultiFidelity, Term as Term, Trainer as Trainer,
        load_model as load_model, residual_values as residual_values,
    )
    from .stochastic import SDESolver as SDESolver, sde_solver as sde_solver
    from .tooling import (
        capabilities as capabilities, fit_and_predict as fit_and_predict,
        fit_grid_and_predict as fit_grid_and_predict, fit_grid_predict_schema as fit_grid_predict_schema,
        fit_mesh_and_predict as fit_mesh_and_predict, fit_mesh_predict_schema as fit_mesh_predict_schema,
        fit_predict_schema as fit_predict_schema, sample_and_predict as sample_and_predict,
        sample_predict_schema as sample_predict_schema,
    )


_EXPORTS = {
    "precompile": "_precompile",
    "LossContext": "_additional",
    "torch_loss": "_additional",
    "Module": "nn",
    "Linear": "nn",
    "Parameter": "nn",
    "Sequential": "nn",
    "Tanh": "nn",
    "ReLU": "nn",
    "Sin": "nn",
    "Sigmoid": "nn",
    "GELU": "nn",
    "SiLU": "nn",
    "Softplus": "nn",
    "Softmax": "nn",
    "hvp": "autograd",
    "value_and_grad": "autograd",
    "CompiledFunction": "autograd",
    "Tensor": "autograd",
    "grad": "autograd",
    "jacobian": "autograd",
    "hessian": "autograd",
    "jvp": "autograd",
    "compile_value_and_grad": "autograd",
    "cat": "autograd",
    "stack": "autograd",
    "where": "autograd",
    "Activation": "_activation",
    "ActivationSpec": "_activation",
    "AdaptiveActivation": "_activation",
    "AdaptiveQuadrature": "adaptive_quadrature",
    "Box": "geometry",
    "CSG": "geometry",
    "Chebyshev": "sampling",
    "Condition": "formulation",
    "DeepGalerkin": "solver",
    "DeepONet": "solver",
    "Ellipsoid": "geometry",
    "Expr": "expression",
    "ErrorMap": "diagnostics",
    "Extrusion": "geometry",
    "FeatureMap": "constraints",
    "FourierData": "fourier",
    "FourierOperator": "solver",
    "FourierSolution": "fourier",
    "FourierSolver": "fourier",
    "GaussLegendre": "sampling",
    "GeneratorInput": "sampling",
    "GeneratorSpec": "sampling",
    "Geometry": "geometry",
    "Grid": "sampling",
    "Halton": "sampling",
    "Hammersley": "sampling",
    "HardConstraint": "constraints",
    "InverseGammaNoise": "posterior",
    "Loss": "losses",
    "MLP": "solver",
    "MeshCondition": "mesh_operator",
    "MeshData": "mesh",
    "MeshEquivariance": "_mesh_equivariance",
    "MeshOperator": "solver",
    "MeshSolution": "mesh_operator",
    "MeshSolver": "mesh_operator",
    "MovingGeometry": "geometry",
    "MultiFidelity": "solver",
    "Observation": "formulation",
    "PointCloud": "sampling",
    "PointGenerator": "sampling",
    "Polygon": "geometry",
    "Posterior": "posterior",
    "Problem": "problem",
    "QuadratureGrid": "nonlocal_ops",
    "RandomSampler": "sampling",
    "Region": "formulation",
    "RepeatResult": "repeats",
    "RepeatRun": "repeats",
    "SampleBatch": "sampling",
    "SampleRequest": "sampling",
    "SDESolver": "stochastic",
    "SimplexMesh": "mesh",
    "Sobol": "sampling",
    "Solution": "problem",
    "SolutionSlice": "problem",
    "Solver": "problem",
    "TensorExpr": "expression",
    "Term": "solver",
    "Trainer": "solver",
    "bundle_solver": "builders",
    "checkpoint_info": "_checkpoint",
    "capabilities": "tooling",
    "caputo": "nonlocal_ops",
    "coefficient": "expression",
    "coordinate": "expression",
    "cos": "expression",
    "dae_solver": "builders",
    "device_info": "backend",
    "dgm_solver": "builders",
    "example": "problem",
    "exp": "expression",
    "field": "expression",
    "fit_and_predict": "tooling",
    "fit_grid_and_predict": "tooling",
    "fit_grid_predict_schema": "tooling",
    "fit_mesh_and_predict": "tooling",
    "fit_mesh_predict_schema": "tooling",
    "fit_predict_schema": "tooling",
    "fokker_planck_solver": "density",
    "fourier_operator_solver": "fourier",
    "fractional_laplacian": "nonlocal_ops",
    "left": "expression",
    "linear": "expression",
    "load_model": "solver",
    "log": "expression",
    "make_generator": "sampling",
    "mesh_operator_solver": "mesh_operator",
    "multifidelity_solver": "builders",
    "normal": "expression",
    "normal_derivative": "expression",
    "operation": "expression",
    "operator_solver": "builders",
    "poisson_error_bound": "diagnostics",
    "problem_schema": "problem",
    "quadrature": "expression",
    "residual_error_bound": "diagnostics",
    "residual_values": "solver",
    "right": "expression",
    "sample_and_predict": "tooling",
    "sample_points": "sampling",
    "sample_posterior": "posterior",
    "sample_predict_schema": "tooling",
    "sde_solver": "stochastic",
    "select": "expression",
    "sin": "expression",
    "solve": "problem",
    "solver_1d": "builders",
    "solver_2d": "builders",
    "solver_nd": "builders",
    "spherical_laplacian": "expression",
    "spherical_to_cartesian": "expression",
    "tanh": "expression",
    "tensor": "expression",
    "tensor_operation": "expression",
    "validate_problem": "problem",
    "volterra": "nonlocal_ops",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> object:
    if name in ("nn", "autograd"):
        return _import_module(f".{name}", __name__)
    try:
        source = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(_import_module(f".{source}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(globals().keys() | _EXPORTS.keys())
