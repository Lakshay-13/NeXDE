"""Report standalone tensor timings and the disjoint-grid custom PINN comparison."""
from statistics import median
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def read(kind, version):
    run = json.loads((ROOT/"verification"/f"{kind}-{version}.json").read_text())
    if run["nexde"] != {"old":"0.14.2", "new":"0.15.0"}[version] or run["threads"] != 1:
        raise ValueError("unexpected package version or threads")
    data = {}
    for r in run["records"]:
        key = r.get("case", "pinn"), r["n"], r["route"], r["seed"]
        if key in data:
            raise ValueError(f"duplicate row {key}")
        if kind == "disjoint" and (r["overlap"] != 0 or r["evaluation_points"] != 258):
            raise ValueError("invalid evaluation points")
        if r.get("failed") and (kind != "autodiff" or r["route"] != "inductor" or key[0] != "pinn"):
            raise ValueError("unexpected unavailable control")
        data[key] = r
    if len(data) != (84 if kind == "autodiff" else 36):
        raise ValueError("missing trial data")
    return data


def render(kind):
    old, new = (read(kind, v) for v in ("old", "new"))
    tensor = kind == "autodiff"
    timescale = 1e6 if tensor else 1e3
    rows = ["| Task | Rows | 0.14.2 | 0.15.0 | Eager Torch | Inductor | vs eager | vs Inductor | Max delta |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, n in sorted({(k[0],k[1]) for k in new if k[0] != "pinn" or not tensor}):
        def values(data, route, field="warm"):
            return [data[name, n, route, seed][field] for seed in (7,19,41)]

        def timing(data, route):
            return " / ".join(f"{median(values(data, route, measure))*timescale:,.2f}"
                              for measure in ("first","warm"))

        def speed(route):
            pairs = zip(values(new, route),values(new,"nexde"),strict=True)
            return f"{median(a/b for a,b in pairs):.2f}×"

        row = [name, f"{n:,}", timing(old, "nexde"), timing(new, "nexde"), timing(new,"torch"),
               timing(new,"inductor"), speed("torch"), speed("inductor"),
               f"{max(values(new,'nexde','max_difference')):.2g}"]
        rows.append("| "+" | ".join(row)+" |")
    return rows


if __name__ == "__main__":
    lines = ["# CPU differentiation checks", "",
             "Apple M3 Max, one numerical thread, float64 and seeds 7, 19 and 41. Each time cell shows the "
             "median first call / warm time. These are in-process clocks. Compilers can reuse work between "
             "seeds, with separate empty Inductor cache directories for each wheel. Speed is the median "
             "same-seed ratio of the corresponding PyTorch time to NeXDE 0.15.0 warm time. Max delta is the "
             "largest absolute discrepancy from eager PyTorch across all checked results and seeds.", "",
             "## Standalone value and gradient in microseconds", "",
             "Use the [tensor protocol](../autodiff-protocol.md) with PyTorch 2.12.0 and NumPy 2.4.6. "
             "PyTorch 2.12.0 could not compile the additional custom PINN control because its backward pass "
             "attempted to mutate a ZeroTensor. We keep those records without scoring the failed route.", "",
             *render("autodiff"), "", "## Custom PINN in milliseconds", "",
             "For the [disjoint-grid replay](../disjoint-pinn.md) use PyTorch 2.15.0 and NumPy 2.5.5. "
             "A fit uses a skip connection, a second spatial derivative and an extra observation loss. "
             "The warm block is 80 further updates on the same trainer. Both trajectories are checked "
             "against PyTorch at 258 points disjoint from the training sites.", "", *render("disjoint"), "",
             "[Version 0.14.2 tensors](verification/autodiff-old.json) · [0.15.0 tensors](verification/autodiff-new.json) · "
             "[0.14.2 custom networks](verification/disjoint-old.json) · [0.15.0 custom networks](verification/disjoint-new.json)", ""]
    (ROOT/"TENSORS.md").write_text("\n".join(lines))
