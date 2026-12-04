"""A differentiable collocation solver for strong-form physics-informed networks."""

from .backend import device_info
from ._activation import Activation, ActivationSpec, AdaptiveActivation
from ._mesh_equivariance import MeshEquivariance
from ._version import __version__
from .adaptive_quadrature import AdaptiveQuadrature
from .builders import bundle_solver, dae_solver, dgm_solver, multifidelity_solver, operator_solver, solver_1d, solver_2d, solver_nd
from .constraints import FeatureMap, HardConstraint
from .density import fokker_planck_solver
from .expression import (Expr, TensorExpr, coefficient, coordinate, cos, exp, field, left, linear, log, normal, normal_derivative,
                         operation, quadrature, right, select, sin, spherical_laplacian, spherical_to_cartesian, tanh,
                         tensor, tensor_operation)
from .formulation import Condition, Observation, Region
from .fourier import FourierData, FourierSolution, FourierSolver, fourier_operator_solver
from .geometry import Box, CSG, Ellipsoid, Extrusion, Geometry, MovingGeometry, Polygon
from .mesh import MeshData, SimplexMesh
from .mesh_operator import MeshCondition, MeshSolution, MeshSolver, mesh_operator_solver
from .nonlocal_ops import QuadratureGrid, caputo, fractional_laplacian, volterra
from .losses import Loss
from .posterior import InverseGammaNoise, Posterior, sample_posterior
from .problem import Problem, Solution, SolutionSlice, Solver, example, problem_schema, solve, validate_problem
from .repeats import RepeatResult, RepeatRun
from .sampling import (Chebyshev, GaussLegendre, GeneratorInput, GeneratorSpec, Grid, Halton, Hammersley,
                       PointCloud, PointGenerator, RandomSampler, SampleBatch, SampleRequest, Sobol,
                       make_generator, sample_points)
from .solver import DeepGalerkin, DeepONet, FourierOperator, MLP, MeshOperator, MultiFidelity, Term, Trainer, load_model, residual_values
from .stochastic import SDESolver, sde_solver
from .tooling import (capabilities, fit_and_predict, fit_grid_and_predict, fit_grid_predict_schema,
                      fit_mesh_and_predict, fit_mesh_predict_schema, fit_predict_schema, sample_and_predict,
                      sample_predict_schema)

__all__ = ["Activation", "ActivationSpec", "AdaptiveActivation", "AdaptiveQuadrature", "Box", "CSG", "Chebyshev",
           "Condition", "DeepGalerkin", "DeepONet", "Ellipsoid", "Expr", "Extrusion",
           "FeatureMap", "FourierData", "FourierOperator", "FourierSolution", "FourierSolver", "GaussLegendre", "GeneratorInput",
           "GeneratorSpec", "Geometry", "Grid", "Halton", "Hammersley",
           "HardConstraint", "InverseGammaNoise", "Loss", "MLP", "MeshCondition", "MeshData", "MeshEquivariance", "MeshOperator",
           "MeshSolution", "MeshSolver",
           "MovingGeometry", "MultiFidelity", "Observation", "PointCloud", "PointGenerator",
           "Polygon", "Posterior", "Problem", "QuadratureGrid", "RandomSampler", "Region", "RepeatResult", "RepeatRun",
           "SampleBatch", "SampleRequest", "SDESolver", "SimplexMesh", "Sobol", "Solution", "SolutionSlice", "Solver",
           "TensorExpr", "Term", "Trainer",
           "bundle_solver", "capabilities", "caputo", "coefficient", "coordinate",
           "cos", "dae_solver", "device_info", "dgm_solver", "example", "exp", "field", "fit_and_predict", "fit_grid_and_predict",
           "fit_grid_predict_schema", "fit_mesh_and_predict", "fit_mesh_predict_schema", "fit_predict_schema",
           "fokker_planck_solver", "fourier_operator_solver", "fractional_laplacian", "left", "linear", "load_model", "log", "make_generator",
           "mesh_operator_solver", "multifidelity_solver",
           "normal", "normal_derivative", "operation", "operator_solver", "problem_schema", "quadrature", "residual_values", "right",
           "sample_and_predict", "sample_points", "sample_posterior", "sample_predict_schema", "sde_solver", "select",
           "sin", "solve", "solver_1d", "solver_2d", "solver_nd", "spherical_laplacian",
           "spherical_to_cartesian", "tanh", "tensor", "tensor_operation", "validate_problem", "volterra"]
