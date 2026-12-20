import asyncio
import json
from pathlib import Path
import runpy
import subprocess
import sys

from jsonschema import Draft202012Validator
import numpy as np
import pytest

import nexde
from nexde import (Condition, Ellipsoid, Halton, Region, capabilities, example, fit_and_predict, fit_predict_schema,
                   make_generator, problem_schema, sample_points, solver_1d, solver_2d, validate_problem)


def _problem():
    return {"coordinates": {"t": [0, 1]}, "parameters": {"rate": [1, 2]},
            "equations": "D(u,t)-rate", "features": "rate",
            "hard_constraints": {"u": {"lift": 1, "factor": "t"}}, "reference": "1+rate*t",
            "train_generator": "halton", "validation_generator": {"type": "grid", "shape": [4, 8]},
            "training": {"interior": 30, "hidden": [], "optimizer": "lbfgs", "accuracy_target": 1e-5,
                         "stop_on_target": True, "record_every": 2}}


def _request():
    return {"problem": _problem(), "bind": {"rate": 1.25}, "points": [{"t": .2}, {"t": .8}],
            "steps": 20, "repeats": 2, "workers": 1, "seeds": [7, 11]}


def test_documented_builders_fit_independent_solutions():
    example = Path(__file__).resolve().parents[1] / "examples" / "public_solvers.py"
    rows = runpy.run_path(str(example))["run_examples"]()
    assert set(rows) == {"ode", "space_time", "mixed_3d", "multi_fidelity", "bundle"}
    assert max(row["max_absolute_error"] for row in rows.values()) < 1e-4
    assert rows["space_time"]["validation"]["sample_counts"]["conditions"]["initial"] == {"train": 11, "validation": 9}
    with pytest.raises(ValueError, match="distinct coordinate"):
        solver_2d((0, 1), (0, 1), "u", axes=("x", "x"))


def test_generators_validate_scoped_counts_and_supply_reproducible_weighted_rows():
    bounds = [(0, 2), (-1, 1)]
    grid = sample_points(bounds, generator={"type": "gauss_legendre", "shape": [3, 2]})
    assert len(grid.points) == 6
    assert np.dot(grid.weights, grid.points[:, 0]**4) == pytest.approx(16/5)
    shape = Ellipsoid([0, 0], [1, 1])
    a = sample_points(shape, 11, generator=Halton(), seed=9, fixed={1: 0.5}).points
    b = sample_points(shape, 11, generator="halton", seed=9, fixed={1: 0.5}).points
    np.testing.assert_array_equal(a, b)
    assert shape.contains(a).all() and len(np.unique(a[:, 0])) == 11 and (a[:, 1] == .5).all()
    with pytest.raises(ValueError, match="interiors or coordinate slices"):
        sample_points(bounds, 9, generator="halton", boundary=True)
    cloud = make_generator({"type": "point_cloud", "points": [[0.2], [0.4]], "weights": [1, 3]})
    draws = sample_points([(0, 1)], 2, seed=7, generator=cloud)
    assert np.dot(draws.weights, draws.points[:, 0]) == pytest.approx(.35)
    with pytest.raises(ValueError, match="unknown generator options"):
        make_generator({"type": "latin", "shape": 3})
    solver = solver_1d((0, 1), "u", regions=[Region(geometry={"type": "box", "bounds": [[0, 1]]},
                      equations="u", name="r", validation_generator={"type": "grid", "shape": 5})],
                      conditions=[Condition.at_points([[.2]], "u", name="fixed")])
    plan = solver.describe()["sample_counts"]
    assert plan["regions"]["r"]["validation"] == 5
    assert plan["conditions"]["fixed"] == {"train": 1, "validation": 1}
    bad = _problem()
    bad["validation_generator"]["shape"] = 4
    with pytest.raises(ValueError, match="interior validation_generator"):
        validate_problem(bad)


def test_python_json_tool_and_cli_named_seeded_bundle():
    request = _request()
    request["problem"]["training"]["line_search"] = "strong-wolfe"
    schema = fit_predict_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(request)
    cli_schema = subprocess.run([sys.executable, "-m", "nexde", "fit-predict-schema"],
                                text=True, capture_output=True, timeout=30, check=True)
    assert json.loads(cli_schema.stdout) == schema
    Draft202012Validator(problem_schema()).validate(request["problem"])
    gpu_config = {**request["problem"], "training": {**request["problem"]["training"], "device": "cuda-xla:0"}}
    Draft202012Validator(problem_schema()).validate(gpu_config)
    assert validate_problem(gpu_config)["status"] == "valid"
    assert "bundle_solver" in capabilities()["python_builders"]
    result = fit_and_predict(**request)
    assert result["report"]["validation"]["target_met"]
    assert all(run["stopped_on_target"] for run in result["report"]["runs"])
    assert all(run["line_search"] == "strong-wolfe" for run in result["report"]["runs"])
    assert result["coordinate_order"] == ["t"]
    exact = [[[1.25], [2.]], [[1.25], [2.]]]
    np.testing.assert_allclose(result["values"], exact, atol=1e-5)
    completed = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"], input=json.dumps(request),
                               text=True, capture_output=True, timeout=30, check=True)
    np.testing.assert_allclose(json.loads(completed.stdout)["values"], exact, atol=1e-5)
    with pytest.raises(ValueError, match="exactly the coordinates"):
        fit_and_predict(**{**request, "points": [{"rate": .7}]})
    with pytest.raises(ValueError, match="proper subset"):
        fit_and_predict(**{**request, "bind": {"missing": 1}})


def test_mcp_stdio_publishes_valid_schema_and_executes_registered_tool():
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    async def exercise():
        # The stdio client uses a minimal child environment. Use the same package as the Python calls below.
        package_root = Path(nexde.__file__).resolve().parents[1]
        params = mcp.StdioServerParameters(command=sys.executable, args=["-m", "nexde.mcp_server"],
                                           env={"PYTHONPATH": str(package_root)})
        async with stdio_client(params) as (read, write), mcp.ClientSession(read, write) as session:
            ready = await session.initialize()
            assert ready.serverInfo.name == "nexde"
            listing = {tool.name: tool for tool in (await session.list_tools()).tools}
            assert {"capabilities", "device_info", "problem_schema", "example_problem", "validate_problem",
                    "fit_and_predict", "fit_grid_and_predict", "fit_mesh_and_predict", "sample_and_predict"} == listing.keys()
            assert "NeXDE problem" in listing["problem_schema"].description
            assert listing["fit_and_predict"].inputSchema == fit_predict_schema()
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(_request())
            validation = await session.call_tool("validate_problem", {"problem": _problem()})
            assert not validation.isError and validation.structuredContent["parameter_order"] == ["rate"]
            result = await session.call_tool("fit_and_predict", {**_request(), "workers": 2, "executor": "process"})
            assert not result.isError and result.structuredContent["report"]["validation"]["target_met"]
            assert result.structuredContent["report"]["workers"] == 2
            assert all(run["stopped_on_target"] for run in result.structuredContent["report"]["runs"])
            np.testing.assert_allclose(result.structuredContent["values"], [[[1.25], [2.]], [[1.25], [2.]]], atol=1e-5)
            advertised = await session.call_tool("capabilities", {})
            assert advertised.structuredContent["version"] == nexde.__version__
            assert {"hammersley", "sobol", "chebyshev"} <= set(advertised.structuredContent["generators"])
            assert advertised.structuredContent["tensor_residuals"] == {"python": ["tensor", "tensor_operation"]}
            diagnostics = {"problem": _problem(), "bind": {"rate": 1.25},
                           "points": [[0.], [.5], [1.]], "steps": 20, "residuals": True,
                           "error_bound": {"initial": 1.}}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(diagnostics)
            mapped = await session.call_tool("fit_and_predict", diagnostics)
            assert not mapped.isError
            np.testing.assert_allclose(mapped.structuredContent["residuals"], 0., atol=1e-5)
            assert max(mapped.structuredContent["error_map"]["bound"]) < 1e-5
            coupled_problem = example("coupled-heat")
            coupled_problem["train_generator"] = "hammersley"
            coupled_problem["validation_generator"] = {"type": "chebyshev", "shape": [27, 25]}
            coupled_request = {"problem": coupled_problem, "points": [{"x": .5, "t": .5}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(coupled_request)
            coupled = await session.call_tool("fit_and_predict", coupled_request)
            assert not coupled.isError and coupled.structuredContent["report"]["validation"]["target_met"]
            assert coupled.structuredContent["fields"] == ["u", "v"]
            np.testing.assert_allclose(coupled.structuredContent["values"], [[.4872, .1193]], atol=.002)
            wave_problem = await session.call_tool("example_problem", {"name": "first-order-wave"})
            assert not wave_problem.isError and wave_problem.structuredContent == example("first-order-wave")
            wave_request = {"problem": wave_problem.structuredContent, "points": [{"x": .5, "t": .5}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(wave_request)
            wave = await session.call_tool("fit_and_predict", wave_request)
            assert not wave.isError and wave.structuredContent["report"]["validation"]["target_met"]
            assert wave.structuredContent["fields"] == ["u", "v", "forcing", "ux", "ut", "vx", "vt"]
            np.testing.assert_allclose(wave.structuredContent["values"][0],
                                       [1.625, 0., 1+np.pi**2*1.625, 0., 1.5, -np.pi*1.625, 0.], atol=1e-7)
            dae_request = {"problem": example("dae-index3"), "points": [{"t": .47}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(dae_request)
            dae = await session.call_tool("fit_and_predict", dae_request)
            assert not dae.isError and dae.structuredContent["report"]["validation"]["target_met"]
            assert dae.structuredContent["report"]["dae"]["constraint_differentiations"] == [2]
            np.testing.assert_allclose(dae.structuredContent["values"][0],
                                       [np.cos(.47), np.sin(.47), -np.sin(.47), np.cos(.47), 1.], atol=.002, rtol=0)
            operator_request = {"problem": example("operator"), "points": [{"x": .25}, {"x": .5}],
                                "bind": {"f0": 1., "f1": 1., "f2": 1.}}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(operator_request)
            operator = await session.call_tool("fit_and_predict", operator_request)
            assert not operator.isError and operator.structuredContent["report"]["validation"]["target_met"]
            np.testing.assert_allclose(operator.structuredContent["values"], [[-.09375], [-.125]], atol=1e-7)
            adaptive_problem = await session.call_tool("example_problem", {"name": "adaptive-operator"})
            assert not adaptive_problem.isError and adaptive_problem.structuredContent == example("adaptive-operator")
            adaptive_request = {"problem": adaptive_problem.structuredContent, "steps": 4,
                                "points": [{"x": .25, "a": .5, "b": -.75}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(adaptive_request)
            adaptive = await session.call_tool("fit_and_predict", adaptive_request)
            assert not adaptive.isError, adaptive.structuredContent
            expected = json.loads(json.dumps(fit_and_predict(**adaptive_request)))
            report = adaptive.structuredContent["report"]
            assert report["iterations"] == 4
            assert report["operator"]["activation_scales"] == expected["report"]["operator"]["activation_scales"]
            np.testing.assert_array_equal(adaptive.structuredContent["values"], expected["values"])
            from nexde import fit_grid_and_predict, fit_grid_predict_schema
            from test_fourier_operator import grid_request
            grid = grid_request()
            grid["problem"].update(differentiation="decoder", decoder_width=4)
            assert listing["fit_grid_and_predict"].inputSchema == fit_grid_predict_schema()
            Draft202012Validator(listing["fit_grid_and_predict"].inputSchema).validate(grid)
            grid_fit = await session.call_tool("fit_grid_and_predict", grid)
            assert not grid_fit.isError and grid_fit.structuredContent["report"]["validation"]["target_met"]
            assert grid_fit.structuredContent["report"]["differentiation"] == "decoder"
            np.testing.assert_array_equal(grid_fit.structuredContent["values"], fit_grid_and_predict(**grid)["values"])
            from nexde import fit_mesh_and_predict, fit_mesh_predict_schema
            from test_mesh_operator import _mesh_request
            request = _mesh_request()
            request["problem"]["graph_levels"] = 3
            assert listing["fit_mesh_and_predict"].inputSchema == fit_mesh_predict_schema()
            Draft202012Validator(listing["fit_mesh_and_predict"].inputSchema).validate(request)
            mesh_result = await session.call_tool("fit_mesh_and_predict", request)
            assert not mesh_result.isError and mesh_result.structuredContent["report"]["validation"]["target_met"]
            assert mesh_result.structuredContent["report"]["graph_levels"] == 3
            assert mesh_result.structuredContent["values"] == fit_mesh_and_predict(**request)["values"]
            from test_mesh_equivariance import equivariant_request
            vector_mesh = equivariant_request()
            Draft202012Validator(listing["fit_mesh_and_predict"].inputSchema).validate(vector_mesh)
            vector_fit = await session.call_tool("fit_mesh_and_predict", vector_mesh)
            assert not vector_fit.isError and vector_fit.structuredContent["report"]["validation"]["target_met"]
            assert vector_fit.structuredContent["report"]["equivariance"] == vector_mesh["problem"]["equivariance"]
            assert vector_fit.structuredContent["values"] == fit_mesh_and_predict(**vector_mesh)["values"]
            from test_mesh_time import temporal_request
            temporal = temporal_request()
            Draft202012Validator(listing["fit_mesh_and_predict"].inputSchema).validate(temporal)
            temporal_fit = await session.call_tool("fit_mesh_and_predict", temporal)
            assert not temporal_fit.isError and temporal_fit.structuredContent["report"]["validation"]["target_met"]
            assert temporal_fit.structuredContent["coordinate_order"] == ["x", "y", "t"]
            assert temporal_fit.structuredContent["report"]["mesh_time_counts"] == [4]
            np.testing.assert_array_equal(temporal_fit.structuredContent["values"],
                                          fit_mesh_and_predict(**temporal)["values"])
            moving = temporal_request(moving=True)
            moving["problem"]["temporal_modes"] = 2
            Draft202012Validator(listing["fit_mesh_and_predict"].inputSchema).validate(moving)
            moving_fit = await session.call_tool("fit_mesh_and_predict", moving)
            assert not moving_fit.isError and moving_fit.structuredContent["report"]["validation"]["target_met"]
            assert moving_fit.structuredContent["report"]["moving_meshes"] == 1
            assert moving_fit.structuredContent["report"]["temporal_modes"] == 2
            np.testing.assert_array_equal(moving_fit.structuredContent["values"], fit_mesh_and_predict(**moving)["values"])
            stacked_request = {"problem": example("multifidelity"), "points": [{"x": .25}, {"x": .5}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(stacked_request)
            stacked = await session.call_tool("fit_and_predict", stacked_request)
            assert not stacked.isError and stacked.structuredContent["report"]["validation"]["target_met"]
            np.testing.assert_allclose(stacked.structuredContent["values"], [[.1875, .5], [.375, .8]], atol=1e-5)
            dgm_request = {"problem": example("dgm"), "points": [{"t": .25, "x": .4}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(dgm_request)
            dgm = await session.call_tool("fit_and_predict", dgm_request)
            assert not dgm.isError and dgm.structuredContent["report"]["validation"]["target_met"]
            envelope = .45*np.exp(-.05*np.pi**2*.25)
            expected = .1*np.pi*envelope*np.sin(.4*np.pi)/(1+envelope*np.cos(.4*np.pi))
            np.testing.assert_allclose(dgm.structuredContent["values"], [[expected]], atol=.002)
            stochastic_request = {"problem": example("stochastic"), "points": [{"t": 0., "w0_0": .4},
                                                                                {"t": .5, "w0_0": -.3}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(stochastic_request)
            stochastic = await session.call_tool("fit_and_predict", stochastic_request)
            assert not stochastic.isError and stochastic.structuredContent["report"]["validation"]["target_met"]
            assert stochastic.structuredContent["report"]["stochastic"]["noise_order"] == ["w0_0"]
            expected = np.exp(.16875*.5 - .15*.3*2*np.sqrt(2)/np.pi*np.sin(np.pi/4))
            np.testing.assert_allclose(stochastic.structuredContent["values"], [[1.], [expected]], atol=.004)
            moment_request = {"problem": example("stochastic-moments"), "points": [{"t": .5, "w0_0": 0.}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(moment_request)
            moments = await session.call_tool("fit_and_predict", moment_request)
            assert not moments.isError and moments.structuredContent["report"]["validation"]["target_met"]
            assert moments.structuredContent["report"]["coefficients"]["mu"] == pytest.approx(.27, abs=.0003)
            np.testing.assert_allclose(moments.structuredContent["values"], [[1.135]], atol=.0003)
            density_request = {"problem": example("fokker-planck"), "points": [{"x": .5, "t": .5}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(density_request)
            density = await session.call_tool("fit_and_predict", density_request)
            assert not density.isError and density.structuredContent["report"]["validation"]["target_met"]
            np.testing.assert_allclose(density.structuredContent["values"], [[.5]], atol=.00025)
            cubature_request = {"problem": example("cubature"), "points": [{"x": .25, "y": .5}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(cubature_request)
            cubature = await session.call_tool("fit_and_predict", cubature_request)
            assert not cubature.isError and cubature.structuredContent["report"]["validation"]["target_met"]
            last = cubature.structuredContent["report"]["adaptation"]["quadrature"]["last_refresh"]
            assert last["regions"]["residual"]["target_met"] and last["regions"]["residual"]["cells"] > 1
            assert advertised.structuredContent["adaptive_quadrature"]["example"] == "ellipsoid-poisson"
            curved_request = {"problem": example("ellipsoid-poisson"), "points": [{"x": .25, "y": .15}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(curved_request)
            curved = await session.call_tool("fit_and_predict", curved_request)
            assert not curved.isError and curved.structuredContent["report"]["validation"]["target_met"]
            last = curved.structuredContent["report"]["adaptation"]["quadrature"]["last_refresh"]
            assert last["regions"]["residual"]["geometry"]["type"] == "ellipsoid"
            q = (.25/1.25)**2 + (.15/.75)**2
            np.testing.assert_allclose(curved.structuredContent["values"], [[(1-q)*(1+.3*q)]], atol=1e-6)
            moving_name = advertised.structuredContent["adaptive_quadrature"]["moving_example"]
            moving_request = {"problem": example(moving_name), "points": [{"t": .4, "x": .6}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(moving_request)
            moving = await session.call_tool("fit_and_predict", moving_request)
            assert not moving.isError and moving.structuredContent["report"]["validation"]["target_met"]
            np.testing.assert_allclose(moving.structuredContent["values"], [[(.6-.08)*(1.28-.6)]], atol=2e-6)
            example_name = advertised.structuredContent["adaptive_quadrature"]["readout_example"]
            adaptive_request = {"problem": example(example_name), "points": [{"x": .7, "y": .15}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(adaptive_request)
            adaptive = await session.call_tool("fit_and_predict", adaptive_request)
            assert not adaptive.isError and adaptive.structuredContent["report"]["validation"]["target_met"]
            assert adaptive.structuredContent["report"]["readout"]["accepted_steps"] >= 2
            activation_request = {"problem": example("activation-system"), "points": [{"x": .35, "y": -.2}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(activation_request)
            activation = await session.call_tool("fit_and_predict", activation_request)
            assert not activation.isError and activation.structuredContent["report"]["validation"]["target_met"]
            assert activation.structuredContent["report"]["activation"] == ["sin", "gelu"]
            np.testing.assert_allclose(activation.structuredContent["values"], [[np.sin(.15), .5*np.cos(.55)]], atol=.015)
            expression_request = {"problem": example("expression-activation"), "points": [{"x": .4}]}
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(expression_request)
            expression_fit = await session.call_tool("fit_and_predict", expression_request)
            assert not expression_fit.isError and expression_fit.structuredContent["report"]["validation"]["target_met"]
            np.testing.assert_allclose(expression_fit.structuredContent["values"], [[np.sin(.4) + .05*.4**3]], atol=1e-6)
            activation_request["problem"]["training"]["adaptive_activation"] = "layerwise"
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(activation_request)
            scaled = await session.call_tool("fit_and_predict", activation_request)
            assert not scaled.isError and scaled.structuredContent["report"]["validation"]["target_met"]
            assert scaled.structuredContent["report"]["adaptive_activation"] == "layerwise"
            assert len(scaled.structuredContent["report"]["activation_scales"]) == 2
            np.testing.assert_allclose(scaled.structuredContent["values"], [[np.sin(.15), .5*np.cos(.55)]], atol=.015)
            readout_request = {"problem": example("inverse"), "points": [{"x": .25}, {"x": .75}]}
            readout_request["problem"]["training"].update(optimizer="readout", lr=1, steps=8,
                                                          lr_schedule=[[7, .5]])
            Draft202012Validator(listing["fit_and_predict"].inputSchema).validate(readout_request)
            readout = await session.call_tool("fit_and_predict", readout_request)
            assert not readout.isError and readout.structuredContent["report"]["optimizer"] == "readout"
            assert readout.structuredContent["report"]["lr_schedule"] == [[7, .5]]
            assert readout.structuredContent["report"]["next_lr"] == .5
            np.testing.assert_allclose(readout.structuredContent["values"], [[.5], [1.5]], atol=1e-8)
            from nexde import sample_predict_schema
            sample_request = {"problem": example("inverse"), "points": [[.25], [.5]],
                              "sampling": {"noise": {"residual": .4, "origin": .2, "calibration": .1},
                                           "draws": 40, "warmup": 25, "step_size": .008}}
            assert listing["sample_and_predict"].inputSchema == sample_predict_schema()
            Draft202012Validator(sample_predict_schema()).validate(sample_request)
            samples = await session.call_tool("sample_and_predict", sample_request)
            assert not samples.isError
            posterior = samples.structuredContent["posterior"]
            assert min(posterior["acceptance_rate"]) > .5
            assert posterior["coefficients"]["rate"]["mean"] == pytest.approx(2., abs=.25)
            nuts_request = {**sample_request, "sampling": {**sample_request["sampling"], "method": "nuts",
                                                           "max_tree_depth": 6, "adapt_mass": True,
                                                           "warmup": 100, "draws": 100}}
            Draft202012Validator(sample_predict_schema()).validate(nuts_request)
            dynamic = await session.call_tool("sample_and_predict", nuts_request)
            assert not dynamic.isError
            estimate = dynamic.structuredContent["posterior"]
            assert estimate["method"] == "nuts" and len(estimate["mean_trajectory_steps"]) == 2
            metric = estimate["mass_matrix"]
            assert metric["kind"] == "diagonal"
            assert len(metric["inverse_mass_min"]) == 2 and min(metric["inverse_mass_min"]) > 0
            assert estimate["coefficients"]["rate"]["mean"] == pytest.approx(2., abs=.3)
            for name in ("bayesian_correlated.json", "bayesian_dense.json"):
                path = Path(__file__).resolve().parents[1] / "examples" / name
                correlated = json.loads(path.read_text(encoding="utf-8"))
                Draft202012Validator(listing["sample_and_predict"].inputSchema).validate(correlated)
                result = await session.call_tool("sample_and_predict", correlated)
                assert not result.isError
                posterior = result.structuredContent["posterior"]
                assert min(posterior["acceptance_rate"]) > .5
                if name == "bayesian_dense.json":
                    assert posterior["mass_matrix"]["kind"] == "dense"
            path = Path(__file__).resolve().parents[1] / "examples" / "bayesian_noise.json"
            inferred = json.loads(path.read_text(encoding="utf-8"))
            inferred["sampling"].update(draws=60, warmup=45)
            Draft202012Validator(listing["sample_and_predict"].inputSchema).validate(inferred)
            result = await session.call_tool("sample_and_predict", inferred)
            assert not result.isError
            uncertainty = result.structuredContent["posterior"]["noise"]["measurements"]
            assert .08 < uncertainty["mean"] < .3 and uncertainty["std"] > 0
            bad_sampling = await session.call_tool("sample_and_predict", {**sample_request, "sampling": {"noise": {}}})
            assert bad_sampling.isError
            bad = await session.call_tool("fit_and_predict", {**_request(), "points": []})
            assert bad.isError

    asyncio.run(asyncio.wait_for(exercise(), timeout=30))
