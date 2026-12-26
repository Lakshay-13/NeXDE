"""Validate per-seed traces, recompute gates and render CPU/GPU comparison tables."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from panel import CASES, CFG, FULL, HERE, WORK, adam, arms, jobs, lb, np
from audit_cpu_lbfgs import assess_pair, audit_trial, require
from compare_neuralpde_lbfgs import audit_julia

ROOT = Path(__file__).resolve().parent
SEEDS = CFG["seeds"]
SCOPES = {"apple": ("core", "diagnostic", "controls", "metal", "metal-controls"),
          "linux": ("core", "diagnostic", "linux-xla", "cuda", "cuda-default", "cuda-lbfgs", "cuda-controls")}
LABELS = {"base": "NeXDE 0.14.2", "candidate": "NeXDE 0.15.0", "nexde-xla": "NeXDE CPU-XLA",
          "base-native": "NeXDE 0.14.2 Armijo", "candidate-native": "NeXDE 0.15.0 Armijo",
          "nexde-xla-native": "NeXDE CPU-XLA Armijo", "base-default": "NeXDE 0.14.2 torch",
          "nexde-cuda-torch": "NeXDE 0.15.0 torch", "deepxde": "DeepXDE", "neurodiffeq": "NeuroDiffEq",
          "pina": "PINA", "torchphysics": "TorchPhysics", "physicsnemo": "PhysicsNeMo",
          "pinnx": "PINNx", "neuralpde": "NeuralPDE.jl", "deepxde-native": "DeepXDE strong Wolfe",
          "jax-jvp": "JAX JVP", "jax-jet-ad": "JAX jet AD", "mlx-ad": "MLX AD", "mlx-jet-ad": "MLX jet AD"}


def pack(folder, output):
    """Preserve worker records, complete gradients and metadata, without local environment paths."""
    records = []
    for directory in sorted(folder.glob("*/*/metadata.json")):
        info = json.loads(directory.read_text())
        keys = directory.relative_to(folder).parts
        host, scope = keys[:2]
        require(host in SCOPES and scope == info["scope"], f"invalid folder {keys}")
        records.append(dict(host=host, scope=scope, metadata=info))
        for path in sorted(directory.parent.glob("*.json")):
            if path == directory:
                continue
            record = json.loads(path.read_text())
            records.append(dict(host=host, scope=scope, trial=record))
    data = "".join(json.dumps(x, separators=(",", ":"), allow_nan=False)+"\n" for x in records)
    output.write_bytes(gzip.compress(data.encode(), compresslevel=9, mtime=0))


def read(archive, partial=False, *, expected_version="0.15.0"):
    groups = defaultdict(dict)
    scopes = {}
    with gzip.open(archive, "rt") as stream:
        for line in stream:
            wrapper = json.loads(line)
            host, scope = wrapper["host"], wrapper["scope"]
            if "metadata" in wrapper:
                meta = wrapper["metadata"]
                require((host, scope) not in scopes and meta["threads"] == 1 and
                        meta["seeds"] == SEEDS and meta["scope"] == scope, "invalid metadata")
                for name in ("compare_nexde.py", "compare_cpu_lbfgs.py", "matched_suite.json",
                             "nexde_compare.json", "matched_adapters.py", "target_cases.py"):
                    require(meta["sha256"][name] == sha256((HERE/name).read_bytes()).hexdigest(),
                            f"changed worker input {name}")
                if scope == "core":
                    for name, version in [("candidate", expected_version), ("base", "0.14.2")]:
                        info = meta["versions"][name]
                        require(len(info["sha256"]) == 64 and info["versions"]["nexde"] == version,
                                f"unverified wheel {name}")
                scopes[host, scope] = (meta["device"], set())
                continue
            row = wrapper["trial"]
            device, observed = scopes[host, scope]
            case, budget, name, seed = (row[k] for k in ("case", "budget", "method", "seed"))
            require(row["device"] == device and seed in SEEDS, "trial does not match metadata")
            data = groups[host, device, case, budget]
            require((name, seed) not in data, "duplicate trial")
            observed.add((case, budget, name, seed))
            validate(row)
            data[name, seed] = row
    if not partial:
        for host, names in SCOPES.items():
            for name in names:
                expected = {(case, n, label, s) for case, n in jobs(name)
                            for label in arms(name, n) for s in SEEDS}
                require((host, name) in scopes and scopes[host, name][1] == expected,
                        f"incomplete scope {host}/{name}")
    return groups


def validate(r):
    if r["status"] != "ok":
        require(r["status"] == "error" and r["reason"], "unexplained failure")
        return
    key = r["case"], r["method"], r["seed"]
    require(all(isfinite(r[k]) and r[k] > 0 for k in ("initial_loss", "final_loss", "host_peak_rss_bytes"))
            and len(r["gradient"]) and np.isfinite(r["gradient"]).all(), f"nonfinite measurement {key}")
    if r["budget"] != 1500:
        plan = json.loads((lb.PLAN if r["budget"] == 150 else FULL).read_text())
        (audit_julia if r["method"] == "neuralpde" else audit_trial)(r, plan)
        return
    require(r["steps"] == r.get("observed_updates") == CFG["steps"] and
            r["dtype"] == ("float64" if r["device"] == "cpu" else "float32"), f"unmatched Adam work {key}")
    times, checks = r["block_times_s"], r["validation"]
    require(len(times) == 30 and all(t > 0 for t in times) and
            isclose(times[0], r["first_block_s"]) and isclose(sum(times[1:]), r["warm_s"]) and
            r["process_wall_s"] >= r["total_s"] >= sum(times), f"invalid clock {key}")
    require([c["updates"] for c in checks] == list(range(100, 1501, 100)) and
            all(isfinite(c["field_relative_l2"]) for c in checks), f"invalid validation {key}")
    first = next((c for c in checks if adam.within_target(c, CASES[r["case"]])), None)
    hit = r["time_to_target"]
    require((hit is None and first is None) or
            (hit and first and hit["updates"] == first["updates"] and 0 < hit["elapsed_s"] <= r["total_s"]),
            f"incorrect target clock {key}")


def fresh(row):
    return row["total_s"] if row["budget"] == 1500 else row["elapsed_to_final_s"]


def compare(a, b):
    require(all(a[k] == b[k] for k in ("case", "seed", "device", "budget")), "mismatched pair")
    out = dict(device=a["device"], case=a["case"], budget=a["budget"], seed=a["seed"],
               candidate=a["method"], comparator=b["method"], qualified=False, issues="worker error")
    if any(row["status"] != "ok" for row in (a, b)):
        return out
    if a["budget"] == 1500:
        require(a["widths"] == b["widths"] and a["dtype"] == b["dtype"], "mismatched model or precision")
    da, db = np.array(a["gradient"]), np.array(b["gradient"])
    require(da.shape == db.shape and np.linalg.norm(db) > 0, "invalid gradient vectors")
    initial = dict(loss_relative_difference=abs(a["initial_loss"]/b["initial_loss"]-1),
                   gradient_relative_l2=float(np.linalg.norm(da-db)/np.linalg.norm(db)))
    if a["budget"] == 1500:
        check = adam._pair(a, b, {a["method"]: da, b["method"]: db},
                           CASES[a["case"]], CFG, require_observed=True)
        errors = [k for k in ("initial_matched", "candidate_within_accuracy", "comparator_within_accuracy",
                              "paired_accuracy", "same_updates", "matched_final_loss") if not check[k]]
        target = check.get("target_ratio")
    else:
        plan = json.loads((lb.PLAN if a["budget"] == 150 else FULL).read_text())
        check = assess_pair(a, b, [initial], plan)
        errors, target = check["fixed_issues"], check.get("target_ratio")
    warm = a.get("warm_s") and b.get("warm_s") and a["warm_s"]/b["warm_s"]
    if not warm:
        errors.append("no warm block")
    return {**out, **initial, "qualified": not errors, "issues": " / ".join(errors),
            "fresh": fresh(a)/fresh(b), "wall": a["process_wall_s"]/b["process_wall_s"],
            "warm": warm, "rss": a["host_peak_rss_bytes"]/b["host_peak_rss_bytes"], "target": target}


def decision(groups, host):
    pairs = []
    for case, budget in WORK[:4]:
        data = groups[host, "cpu", case, budget]
        for seed in SEEDS:
            pairs.append(compare(data["candidate", seed], data["base", seed]))
    require(len(pairs) == 12, "incomplete primary panel")
    if not all("fresh" in p and p["warm"] for p in pairs):
        return {"passed": False, "issues": "missing timings"}
    ratios = {k: geometric_mean(p[k] for p in pairs) for k in ("fresh", "wall", "warm", "rss")}
    ratios["adam"] = geometric_mean(p["fresh"] for p in pairs if p["budget"] == 1500)
    ratios["lbfgs"] = geometric_mean(p["fresh"] for p in pairs if p["budget"] != 1500)
    qualified = sum(p["qualified"] for p in pairs)
    warm = [median(p["warm"] for p in pairs if (p["case"], p["budget"]) == key) for key in WORK[:4]]
    passed = (qualified == 12 and max(ratios["fresh"], ratios["wall"]) <= CFG["maximum_total_ratio"]
              and max(ratios["adam"], ratios["lbfgs"]) < 1 and max(warm) <= 1)
    return dict(passed=passed, qualified=qualified, pairs=12, ratios=ratios, warm_medians=warm)


def summary(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    def mid(f):
        values = [f(r) for r in valid if f(r) is not None]
        return median(values) if values else None
    return dict(completed=len(valid), fresh=mid(fresh), process=mid(lambda r: r["process_wall_s"]),
                warm=mid(lambda r: r["warm_s"]), rss=mid(lambda r: r["host_peak_rss_bytes"]/2**20),
                gpu=mid(lambda r: (r.get("gpu_allocator_peak_bytes") or r.get("device_peak_allocated_bytes") or 0)
                        / 2**20 or None), loss=mid(lambda r: r["final_loss"]),
                error=mid(lambda r: 100*r["validation"][-1]["field_relative_l2"]),
                steps=mid(lambda r: r.get("observed_updates", r.get("accepted_iterations"))),
                calls=mid(lambda r: r.get("optimizer_value_gradient_calls", r.get("optimizer_evaluations"))),
                hits=sum(r["time_to_target"] is not None for r in valid),
                target=mid(lambda r: r["time_to_target"]["elapsed_s"] if r["time_to_target"] else None))


def number(value, spec=".3f"):
    return format(value, spec) if value is not None else "—"


def table(data):
    lines = ["| Method | Fresh s | Exit s | Warm s | RAM MiB | GPU MiB | Loss | L2 % | Steps | Calls | Hits | Hit s | Matched | Faster | Ratio |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    pairs = []
    for name in sorted({m for m, _ in data}, key=list(LABELS).index):
        candidate = ("candidate-native" if name.endswith("-native") or
                     (name == "neuralpde" and next(iter(data.values()))["budget"] != 1500) else
                     "nexde-cuda-torch" if name == "base-default" else "candidate")
        if name == "nexde-cuda-torch":
            candidate = name
        records = [compare(data[candidate, s], data[name, s]) for s in SEEDS
                   if name != candidate and (candidate, s) in data and (name, s) in data]
        pairs.extend(records)
        good = [r for r in records if r["qualified"]]
        wins = sum(r["fresh"] < 1 for r in good)
        ratio = geometric_mean(1/r["fresh"] for r in good) if len(good) == 3 else None
        stats = summary([data[name, s] for s in SEEDS if (name, s) in data])
        row = [LABELS[name]+("" if stats["completed"] == 3 else f' ({stats["completed"]}/3)')]
        row += [number(stats[k]) for k in ("fresh", "process", "warm")]
        row += [number(stats[k], ".1f") for k in ("rss", "gpu")]
        row += [number(stats["loss"], ".6g"), number(stats["error"], ".4f")]
        row += [number(stats[k], ".0f") for k in ("steps", "calls")]
        row += [str(stats["hits"]), number(stats["target"]), str(len(good)) if records else "—",
                str(wins) if records else "—", number(ratio, ".2f")+"×" if ratio else "—"]
        lines.append("| "+" | ".join(row)+" |")
    return lines, pairs


def supplement(groups, folder):
    """Keep the Julia evaluation-cap sensitivity check separate from fixed panels."""
    extra = folder / "optim600"
    if not extra.exists():
        return []
    settings = (extra/"options.json").read_bytes()
    options = json.loads(settings)["optimizer_options"]
    require(options["iterations"] == 600 and options["f_calls_limit"] == options["g_calls_limit"] == 2400,
            "unexpected supplemental budget")
    original = groups["apple", "cpu", "poisson2d", 600]
    data = {}
    for seed in SEEDS:
        row = json.loads((extra/f"{seed}.json").read_text())
        require(row["settings_sha256"] == sha256(settings).hexdigest() and row["seed"] == seed
                and row["method"] == "neuralpde", "invalid supplemental run")
        validate(row)
        data["candidate-native", seed] = original["candidate-native", seed]
        data["neuralpde", seed] = row
    section, pairs = table(data)
    (extra/"pairs.json").write_text(json.dumps(pairs, indent=2)+"\n")
    return ["## Apple CPU · Poisson · 600 iterations with a larger Optim.jl evaluation allowance", "",
            "The original Julia runs stopped at their evaluation limit. This [supplement](OPTIM600.md) "
            "allows 2,400 calls. It uses the same NeXDE Armijo runs and does not enter the release decision. "
            "See [each pair](optim600/pairs.json).", "", *section, ""]


def render(groups, folder):
    pairs, lines = [], ["# Measured performance by workload", "",
        "Each row reports medians across three seeds. Fresh includes process launch, preparation, compilation, "
        "training and validation. Exit includes teardown too. Warm excludes the first training block and "
        "validation. Julia Adam includes teardown in its fresh time and estimated hit clock. "
        "Memory is peak host RSS or a backend-specific allocator high-water mark in MiB. "
        "Allocator values from different backends are not directly comparable.", "",
        "L2 is relative held-out error in percent. Hits count runs reaching the scheduled common target. "
        "Hit time is the median among hits. Calls are optimizer evaluations, including line-search work. "
        "NeuralPDE.jl counts value-only, gradient-only and joint calls. A missing warm block has no speed claim.", "",
        "Matched counts seeds with verified starting gradients, the same completed budget and qualifying "
        "loss and field accuracy. Faster counts matched seeds where NeXDE used less fresh time. "
        "Ratio is the geometric mean of comparator / NeXDE fresh time, shown only for 3/3 matched seeds. "
        "Values above one favor NeXDE. Armijo, DeepXDE strong Wolfe and Julia Optim compare against the "
        "new Armijo implementation. Other L-BFGS rows use shared SciPy. The torch CUDA pair compares "
        "versions on that route. All other Adam comparisons use the default CPU, Metal or CUDA MLX route.", "",
        "CPU trials and CUDA L-BFGS use float64. GPU Adam uses float32. CUDA L-BFGS uses CUDA-XLA. "
        "CPU-XLA is a separate compiled route. The Adam reference is checked every 100 updates. "
        "L-BFGS checks every 10 iterations. See [the protocol](PROTOCOL.md) and the "
        "[reason for each unqualified comparison](pairs.csv).", ""]
    for (host, device, case, budget), data in sorted(groups.items()):
        title = {"apple": "Apple", "linux": "Linux"}[host]
        opt = "Adam" if budget == 1500 else "L-BFGS"
        section, records = table(data)
        lines += [f"## {title} {device.upper()} · {case} · {opt} {budget}", "", *section, ""]
        pairs.extend(dict(host=host, **r) for r in records)
    lines.extend(supplement(groups, folder))
    (folder/"RESULTS.md").write_text("\n".join(lines))
    with (folder/"pairs.csv").open("w", newline="") as stream:
        fields = list(dict.fromkeys(k for r in pairs for k in r))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, help="root containing host/scope/worker.json files")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / "trials.jsonl.gz"
    if args.pack:
        pack(args.pack, archive)
    groups = read(archive, args.partial)
    if not args.partial:
        require((args.output/"optim600/options.json").is_file(), "missing Julia supplement")
    comparisons = render(groups, args.output)
    verdict = {host: decision(groups, host) for host in SCOPES if (host, "cpu", *WORK[0]) in groups}
    verdict["sha256"] = sha256(archive.read_bytes()).hexdigest()
    (args.output/"release.json").write_text(json.dumps(verdict, indent=2)+"\n")
    print(json.dumps(verdict, indent=2))
    if not args.partial and not all(verdict[host]["passed"] for host in SCOPES):
        raise SystemExit("Primary decision failed")
