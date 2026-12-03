"""Local stdio MCP tools for discovering, validating, and fitting NeXDE problems."""

import json
from functools import partial
import sys

from ._version import __version__
from .backend import DEVICE_CHOICES, device_info
from .problem import EXAMPLES, example, problem_schema, validate_problem
from .tooling import (capabilities, fit_and_predict, fit_grid_and_predict, fit_grid_predict_schema,
                      fit_mesh_and_predict, fit_mesh_predict_schema, fit_predict_schema, sample_and_predict,
                      sample_predict_schema)


def create_server():
    """Create the optional MCP server and register its JSON tools."""
    from anyio import to_thread
    from mcp import types
    from mcp.server.lowlevel import Server

    server = Server("nexde", version=__version__)
    fit_schema = fit_predict_schema()
    problem_input = {"$defs": fit_schema["$defs"], "type": "object", "required": ["problem"],
                     "properties": {"problem": {"$ref": "#/$defs/problem"}}, "additionalProperties": False}

    def tool(name, description, operation, properties=None, required=(), schema=None):
        if schema is None:
            schema = {"type": "object", "properties": properties or {}, "additionalProperties": False}
            if required:
                schema["required"] = list(required)
        return types.Tool(name=name, description=description, inputSchema=schema), operation

    registrations = (
        tool("capabilities", "List examples, devices, point generators, and Python builders.", capabilities),
        tool("problem_schema", "Return the JSON Schema for a NeXDE problem.", problem_schema),
        tool("example_problem", "Return a runnable ODE, PDE, inverse, or bundle example.", example,
             {"name": {"enum": list(EXAMPLES)}}, ("name",)),
        tool("validate_problem", "Check a problem and return its coordinate layout and sample counts.",
             validate_problem, schema=problem_input),
        tool("device_info", "Probe a requested device and numerical precision.",
             device_info, {"device": {"type": "string", "description": DEVICE_CHOICES},
                           "dtype": {"enum": ["float32", "float64"]}}, ("device",)),
        tool("fit_and_predict", "Fit a problem and return predictions, loss and held-out diagnostics.",
             fit_and_predict, schema=fit_schema),
        tool("fit_grid_and_predict", "Fit a physics-informed Fourier operator and evaluate complete input grids.",
             fit_grid_and_predict, schema=fit_grid_predict_schema()),
        tool("fit_mesh_and_predict", "Fit a physics-informed graph operator on variable simplex meshes.",
             fit_mesh_and_predict, schema=fit_mesh_predict_schema()),
        tool("sample_and_predict", "Sample a Gaussian-residual posterior and return field and coefficient uncertainty.",
             sample_and_predict, schema=sample_predict_schema()),
    )
    operations = {spec.name: operation for spec, operation in registrations}

    @server.list_tools()
    async def list_tools():
        return [spec for spec, _ in registrations]

    @server.call_tool()
    async def call_tool(name, arguments):
        try:
            result = await to_thread.run_sync(partial(operations[name], **arguments))
            payload = json.dumps(result, allow_nan=False)
        except (OSError, ValueError, SyntaxError, TypeError, RuntimeError, ArithmeticError) as error:
            result = {"version": 1, "status": "error", "error_type": type(error).__name__, "message": str(error)}
            return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(result))],
                                        structuredContent=result, isError=True)
        return types.CallToolResult(content=[types.TextContent(type="text", text=payload)],
                                    structuredContent=json.loads(payload))

    return server


def main():
    """Run the server over standard input and output."""
    try:
        import anyio
        from mcp.server.stdio import stdio_server
    except ModuleNotFoundError:
        print("Install nexde[mcp] to run the NeXDE MCP connector.", file=sys.stderr)
        return 2

    async def serve():
        server = create_server()
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(serve)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
