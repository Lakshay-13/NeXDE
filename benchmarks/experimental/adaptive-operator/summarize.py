"""Render per-method timings and same-seed qualification for the adaptive operator."""

from argparse import ArgumentParser
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
NAMES = {"nexde": "NeXDE", "nexde-xla": "NeXDE XLA", "deepxde": "DeepXDE 1.15.1",
         "jax-jvp": "Compiled JAX JVP", "mlx-jvp": "Compiled MLX JVP"}


def cell(values, pattern, scale=1.):
    numbers = [value*scale for value in values if value is not None]
    return format(median(numbers), pattern) if numbers else "—"


def rows_at_budget(path, plan):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    meta, done = rows[0], rows[-1]
    plan_hash = hashlib.sha256((HERE / "plan.json").read_bytes()).hexdigest()
    if (meta["kind"] != "metadata" or not meta["frozen_run"] or done["kind"] != "complete"
            or meta["inputs_sha256"]["plan.json"] != plan_hash):
        raise ValueError(f"{path.name} is not a complete frozen run")
    settings = plan["platforms"][meta["device"]]
    cases = [case["name"] for case in plan["cases"]]
    seeds = plan["seeds"]
    methods = settings["candidates"]+settings["comparators"]
    if (meta["seeds"], meta["cases"], meta["methods"]) != (seeds, plan["cases"], methods):
        raise ValueError(f"{path.name} differs from the frozen roster")
    results, pairs = {}, {}
    for row in rows[1:-1]:
        if row["kind"] not in ("result", "pair") or row["device"] != meta["device"]:
            raise ValueError(f"{path.name} has an unexpected record")
        items, key = (
            (results, (row["case"], row["seed"], row["method"])) if row["kind"] == "result" else
            (pairs, (row["case"], row["seed"], row["candidate"], row["comparator"])))
        if key in items:
            raise ValueError(f"{path.name} has duplicate evidence for {key}")
        items[key] = row
    if (set(results) != set(product(cases, seeds, methods)) or done["trials"] != len(results)
            or set(pairs) != set(product(cases, seeds, settings["candidates"], settings["comparators"]))):
        raise ValueError(f"{path.name} has incomplete evidence")
    if done["errors"] != sum(row["status"] != "ok" for row in results.values()):
        raise ValueError(f"{path.name} has an inconsistent run error count")
    for row in results.values():
        if row["status"] == "ok" and (row["dtype"] != settings["dtype"] or row["steps"] != plan["steps"]
                                      or row["observed_updates"] != plan["steps"]
                                      or row["validation"][-1]["updates"] != plan["steps"]):
            raise ValueError(f"{path.name} contains a result outside the fixed budget")
    return meta, results, pairs


def render(path, plan):
    meta, results, pairs = rows_at_budget(path, plan)
    settings = plan["platforms"][meta["device"]]
    seeds = plan["seeds"]
    name = {"cpu": "Apple CPU" if meta["system"].startswith("macOS") else "Linux CPU",
            "metal": "Apple Metal", "cuda": "NVIDIA CUDA"}[meta["device"]]
    lines = [f"## {name}", "",
             "| Collocation rows | Solver | Fresh s | Warm s | Final loss | Held-out L2 | Worst profile L2 |"
             " Target s | Target passed | Host MiB | Device MiB |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for case in plan["cases"]:
        points = case["coordinates"]*case["profiles"]
        for method in meta["methods"]:
            group = [results[case["name"], seed, method] for seed in seeds]
            valid = [row for row in group if row["status"] == "ok"]
            target = [row["time_to_target"]["elapsed_s"] for row in valid if row["time_to_target"] is not None]
            metrics = [cell((row[metric] for row in valid), pattern, scale) for metric, pattern, scale in (
                ("total_s", ".3f", 1.), ("warm_s", ".3f", 1.), ("final_loss", ".6g", 1.))]
            accuracy = [row["validation"][-1] for row in valid]
            worst = [max(row["field_relative_by_component"]) for row in accuracy]
            metrics.extend((cell((row["field_relative_l2"] for row in accuracy), ".3%"),
                            cell(worst, ".3%"), cell(target, ".3f"), f"{len(target)}/{len(group)}"))
            metrics.extend(cell((row[key] for row in valid), ".1f", 2**-20) for key in (
                "host_peak_rss_bytes", "device_peak_allocated_bytes"))
            label = NAMES[method] + (f" ({len(group)-len(valid)} errors)" if len(valid) < len(group) else "")
            lines.append("| " + " | ".join((f"{points:,}", label, *metrics)) + " |")
    lines.extend(("", "| Collocation rows | Candidate | Comparator | Fresh change | Warm change |"
                  " Target change | Largest loss difference | Final-loss passes | Qualified |",
                  "|---:|---|---|---:|---:|---:|---:|---:|---:|"))
    for case, a, b in product(plan["cases"], settings["candidates"], settings["comparators"]):
        name = case["name"]
        entries = [pairs[name, seed, a, b] for seed in seeds]
        valid = [row for row in entries if row.get("initial_matched") and row.get("same_updates")]
        metrics = [cell((row[key]-1 for row in valid if row[key] is not None), "+.1%") for key in (
            "total_ratio", "warm_ratio", "target_ratio")]
        differences = []
        for row in valid:
            loss = results[name, row["seed"], a]["final_loss"]
            reference = results[name, row["seed"], b]["final_loss"]
            if reference > 0:
                differences.append(abs(loss/reference-1))
        metrics.append(format(max(differences), ".3%") if differences else "—")
        metrics.extend(f"{sum(row.get(key, False) for row in valid)}/{len(entries)}" for key in (
            "matched_final_loss", "qualified"))
        points = case["coordinates"]*case["profiles"]
        lines.append("| " + " | ".join((f"{points:,}", NAMES[a], NAMES[b], *metrics)) + " |")
    return "\n".join(lines)


def release_table(current, previous, plan):
    meta, current_rows, _ = rows_at_budget(current, plan)
    old_meta, previous_rows, _ = rows_at_budget(previous, plan)
    if any(meta[key] != old_meta[key] for key in ("system", "device", "inputs_sha256", "compiler_caches")):
        raise ValueError("the previews must use the same machine and benchmark inputs")
    pairs = plan["platforms"][meta["device"]]["candidates"]
    lines = ["| Collocation rows | Solver | Fresh change | Warm change | Largest loss difference |",
             "|---:|---|---:|---:|---:|"]
    for case, method in product(plan["cases"], pairs):
        matching = [(current_rows[case["name"], seed, method], previous_rows[case["name"], seed, method])
                    for seed in plan["seeds"]]
        valid = [(now, old) for now, old in matching if now["status"] == old["status"] == "ok"]
        clocks = [cell((now[key]/old[key]-1 for now, old in valid), "+.1%") for key in ("total_s", "warm_s")]
        differences = [abs(now["final_loss"]/old["final_loss"]-1) for now, old in valid if old["final_loss"] > 0]
        loss = format(max(differences), ".3%") if differences else "—"
        points = case["coordinates"]*case["profiles"]
        lines.append("| " + " | ".join((f"{points:,}", NAMES[method], *clocks, loss)) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path, nargs="+")
    cli.add_argument("--against", type=Path, help="render changes against a previous wheel from the same device")
    args = cli.parse_args()
    plan = json.loads((HERE / "plan.json").read_text())
    if args.against:
        if len(args.records) != 1:
            cli.error("--against takes one current run")
        print(release_table(args.records[0], args.against, plan))
    else:
        print("\n\n".join(render(path, plan) for path in args.records))
