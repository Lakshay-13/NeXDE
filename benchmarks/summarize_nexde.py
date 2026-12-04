"""Summarize nexde timings with final loss and independent accuracy."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from matched_targets import roster
from summarize_matched import _matched_final_loss, _same_updates
from summarize_targets import _suite


HERE = Path(__file__).resolve().parent
NAMES = {"nexde": "nexde", "nexde-xla": "nexde CPU-XLA", "pina": "PINA", "deepxde": "DeepXDE",
         "neurodiffeq": "NeuroDiffEq", "torchphysics": "TorchPhysics", "physicsnemo": "PhysicsNeMo",
         "pinnx": "PINNx", "neuralpde": "NeuralPDE.jl"}


def read_records(path):
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    if not records or records[0]["kind"] != "metadata" or records[-1]["kind"] != "complete":
        raise ValueError(f"{path} does not contain a complete run")
    metadata = records[0]
    counted_direct = metadata.get("library") and metadata.get("require_observed_updates")
    if not metadata.get("frozen_run") and not counted_direct:
        raise ValueError(f"{path} requires a full frozen run or a counted direct comparison")
    return records


def _metrics(rows):
    result = {key: median(r[key] for r in rows) for key in
              ("total_s", "warm_s", "final_loss", "host_peak_rss_bytes")}
    result["field_relative_l2"] = median(r["validation"][-1]["field_relative_l2"] for r in rows)
    targets = [r["time_to_target"]["elapsed_s"] for r in rows if r["time_to_target"]]
    device = [r["device_peak_allocated_bytes"] for r in rows if r["device_peak_allocated_bytes"] is not None]
    return {**result, "target_s": median(targets) if targets else None,
            "device_peak_allocated_bytes": median(device) if device else None}


def published(records):
    meta = records[0]
    library = meta["library"]
    case_order = meta["cases"]
    require_observed = meta.get("require_observed_updates", False)
    frozen = json.loads((HERE/"nexde_compare.json").read_text())
    by_case = defaultdict(dict)
    for row in records:
        if row["kind"] == "result" and row["status"] == "ok":
            by_case[row["case"]][(row["seed"], row["method"])] = row
    pairs = {(r["case"], r["seed"]): r for r in records if r["kind"] == "pair"}
    results = []
    for case in case_order:
        samples = by_case[case]
        complete = [seed for seed in meta["seeds"] if (seed, "nexde") in samples and (seed, library) in samples]
        if complete:
            theirs = _metrics([samples[seed, library] for seed in complete])
            ours = _metrics([samples[seed, "nexde"] for seed in complete])
            details = []
            for seed in complete:
                test, control = samples[seed, "nexde"], samples[seed, library]
                qualified = (pairs.get((case, seed), {}).get("qualified", False)
                             and test["steps"] == frozen["steps"]
                             and _same_updates(test, control, require_observed=require_observed)
                             and _matched_final_loss(test, control, frozen))
                details.append({"seed": seed, "qualified": qualified,
                                "observed_updates": [arm.get("observed_updates") for arm in (test, control)],
                                "total_s": [test["total_s"], control["total_s"]],
                                "warm_s": [test["warm_s"], control["warm_s"]],
                                "final_loss": [test["final_loss"], control["final_loss"]],
                                "field_relative_l2": [arm["validation"][-1]["field_relative_l2"]
                                                      for arm in (test, control)]})
            eligible = [row for row in details if row["qualified"]]
            ratios = {}
            for name, key in (("total_ratio", "total_s"), ("warm_ratio", "warm_s")):
                values = [row[key][0] / row[key][1] for row in eligible if row[key][1] > 0]
                ratios[name] = median(values) if values else None
            results.append({"case": case, "library": library, "qualified": len(eligible), "runs": len(complete),
                            "planned": len(meta["seeds"]), "candidate": ours, "comparator": theirs,
                            "paired_seeds": details, **ratios})
        else:
            results.append({"case": case, "library": library, "qualified": 0, "runs": 0,
                            "planned": len(meta["seeds"])})
    return results


def suite(records, *, base=None, frozen=None, roster_for=None):
    meta = records[0]
    require_observed = meta.get("require_observed_updates", False)
    if base is None:
        base = json.loads((HERE/"target_suite.json").read_text())
    if frozen is None:
        frozen = json.loads((HERE/"nexde_compare.json").read_text())
    if roster_for is None:
        roster_for = roster
    trials, pairs = {}, defaultdict(list)
    for row in records:
        if row["kind"] == "result":
            trials[row["case"], row["seed"], row["method"]] = row
        elif row["kind"] == "pair":
            pairs[row["case"], row["seed"], row["candidate"]].append(row)
    details, primary = [], []
    clock = {"fixed_total": "total_s", "warm": "warm_s", "target": "target_s"}
    for spec in base["cases"]:
        name = spec["name"]
        main, diagnostic, _, _ = roster_for(base, meta["device"], spec)
        candidate_names = [s.replace("pinnfit", "nexde") for s in (main, *diagnostic)]
        if meta["device"] == "cuda":
            candidate_names.append("nexde-cuda-torch")
        for i, method in enumerate(candidate_names):
            rows = []
            for seed in meta["seeds"]:
                test = trials[name, seed, method]
                result = {"case": name, "seed": seed, "method": method, "fixed_qualified": False}
                eligible = [p for p in pairs[name, seed, method] if p.get("initial_matched")]
                accuracy = [p for p in eligible if p["comparator_within_accuracy"] and test["steps"] == frozen["steps"]
                            and _same_updates(test, trials[name, seed, p["comparator"]],
                                              require_observed=require_observed)]
                if accuracy:
                    selected = min(accuracy, key=lambda r: trials[name, seed, r["comparator"]]["total_s"])
                    fixed_control = trials[name, seed, selected["comparator"]]
                    result["fixed_qualified"] = selected["qualified"] and _matched_final_loss(test, fixed_control, frozen)
                for label, ratios in (("fixed_total", accuracy), ("warm", accuracy),
                                      ("target", [p for p in eligible if p["target_qualified"]])):
                    if ratios:
                        key = clock[label]
                        if label == "target":
                            fastest = min(ratios, key=lambda r: trials[name, seed, r["comparator"]]
                                          ["time_to_target"]["elapsed_s"])
                            ratio = fastest["target_ratio"]
                        else:
                            fastest = min(ratios, key=lambda r: trials[name, seed, r["comparator"]][key])
                            ratio = fastest["total_ratio" if label == "fixed_total" else "warm_ratio"]
                        ref = trials[name, seed, fastest["comparator"]]
                        matched_loss = _matched_final_loss(test, ref, frozen)
                        qualifies = label == "target" or (fastest["qualified"] and matched_loss)
                        result[label] = {"ratio": ratio, "qualifies": qualifies, "matched_final_loss": matched_loss,
                                         "comparator": ref["method"], "candidate_loss": test["final_loss"],
                                         "comparator_loss": ref["final_loss"],
                                         "field_l2": [arm["validation"][-1]["field_relative_l2"] for arm in (test, ref)],
                                         "host_peak_bytes": [arm["host_peak_rss_bytes"] for arm in (test, ref)],
                                         "device_peak_bytes": [arm["device_peak_allocated_bytes"] for arm in (test, ref)]}
                rows.append(result)
                details.append(result)
            if not i:
                primary.append(rows)
    expected = len(base["cases"]) * len(meta["seeds"])
    complete = records[-1]["errors"] == 0
    summaries = {}
    for label in clock:
        # Each clock uses its own fastest eligible reference and its paired checks.
        filtered = [[{label: row[label], "fixed_qualified": True} if row.get(label, {}).get("qualifies") else {}
                     for row in case] for case in primary]
        summaries[label] = _suite(filtered, expected, label, complete, frozen["maximum_total_ratio"])
    return {"device": meta["device"], "summary": summaries, "pairs": details}


def markdown(rows):
    head = ("| Example | Library | Total s | Warm fit s | Paired total / warm ratio | Final loss | "
            "Held-out relative L2 | Qualified |\n|---|---|---:|---:|---:|---:|---:|---:|")
    labels = {"poisson2d": "2D Poisson (1,024)", "heat1d-large": "1D heat (4,096)"}
    lines = [head]
    for row in rows:
        library = NAMES[row["library"]]
        label = labels.get(row["case"], row["case"])
        score = f'{row["qualified"]}/{row["planned"]}'
        if not row["runs"]:
            lines.append(f"| {label} | {library} | — | — | — | — | — | {score} |")
            continue
        a, b = row["candidate"], row["comparator"]
        ratios = " / ".join(f"{r:.3f}" if r is not None else "—"
                            for r in (row["total_ratio"], row["warm_ratio"]))
        lines.append(f"| {label} | {library} | {a['total_s']:.3f} / {b['total_s']:.3f} | "
                     f"{a['warm_s']:.3f} / {b['warm_s']:.3f} | {ratios} | "
                     f"{a['final_loss']:.6g} / {b['final_loss']:.6g} | "
                     f"{a['field_relative_l2']:.3%} / {b['field_relative_l2']:.3%} | {score} |")
    return "\n".join(lines)


def suite_markdown(data):
    lines = [f'### {data["device"]}', "", "| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |",
             "|---|---:|---:|---:|---|"]
    labels = {"fixed_total": "Fixed-budget total", "warm": "Warm fit", "target": "Time to target"}
    for key, row in data["summary"].items():
        ratio, upper = (f'{row[name]:.3f}' if row[name] is not None else "—"
                        for name in ("median_ratio", "upper_ratio"))
        decision = "Passed" if row["passes_15_percent"] else "Missed or incomplete"
        lines.append(f'| {labels[key]} | {row["qualified"]}/{row["planned"]} | {ratio} | {upper} | {decision} |')
    lines.extend(("", "| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | "
                  "Peak host MiB | Peak device MiB |", "|---|---|---|---|---|---:|---:|---:|---:|"))
    groups = defaultdict(list)
    for row in data["pairs"]:
        groups[row["case"], row["method"]].append(row)

    def paired(rows, key, index, style, scale=1):
        values = [r[key][index] / scale for r in rows if r[key][index] is not None]
        return format(median(values), style) if values else "—"

    for (case, method), reps in groups.items():
        fields = [case, method]
        for key in labels:
            rows = [r[key] for r in reps if key in r]
            if not rows:
                fields.append(f'— (0/{len(reps)})')
                continue
            control_counts = defaultdict(int)
            for row in rows:
                control_counts[row["comparator"]] += 1
            controls = ", ".join(f"{name} ×{count}" for name, count in sorted(control_counts.items()))
            ratio = median(row["ratio"] for row in rows)
            fields.append(f'{ratio:.3f} ({sum(row["qualifies"] for row in rows)}/{len(reps)} · {controls})')
        fixed = [r["fixed_total"] for r in reps if "fixed_total" in r]
        fields.append(" / ".join(f'{median(r[key] for r in fixed):.3g}' for key in
                                 ("candidate_loss", "comparator_loss")) if fixed else "—")
        fields.append(" / ".join(paired(fixed, "field_l2", i, ".3%") for i in (0, 1)))
        for key in ("host_peak_bytes", "device_peak_bytes"):
            fields.append(" / ".join(paired(fixed, key, i, ".1f", 2**20) for i in (0, 1)))
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def scoped_cuda(records):
    meta = records[0]
    require_observed = meta.get("require_observed_updates", False)
    frozen = json.loads((HERE/"nexde_compare.json").read_text())
    pairs = {(r["case"], r["comparator"], r["seed"]): r for r in records if r["kind"] == "pair"}
    trials = {(r["case"], r["method"], r["seed"]): r for r in records if r["kind"] == "result"}
    results = []
    for case in meta["cases"]:
        for method in meta["methods"]:
            rows = [trials[case, method, seed] for seed in meta["seeds"]
                    if trials[case, method, seed]["status"] == "ok"]
            matches = [pairs[case, method, seed] for seed in meta["seeds"] if (case, method, seed) in pairs]
            qualified = 0
            for pair in matches:
                candidate = trials[case, pair["candidate"], pair["seed"]]
                control = trials[case, method, pair["seed"]]
                if (pair["qualified"] and _same_updates(candidate, control, require_observed=require_observed)
                        and _matched_final_loss(candidate, control, frozen)):
                    qualified += 1
            summary = {"case": case, "method": method, "runs": len(rows), "planned": len(meta["seeds"]),
                       "qualified": qualified if matches else None,
                       "target_qualified": sum(r["target_qualified"] for r in matches) if matches else None,
                       "median": _metrics(rows) if rows else None,
                       "median_paired_ratios": {key: median(r[key] for r in matches if r.get(key) is not None)
                                                for key in ("total_ratio", "warm_ratio", "target_ratio")
                                                if any(r.get(key) is not None for r in matches)}}
            results.append(summary)
    return results


def cuda_markdown(rows):
    lines = ["| Workload | Method | Total s | Warm fit s | Target s | Final loss | Held-out L2 | "
             "Peak host MiB | Peak device MiB | Matched fixed / target |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        values = row["median"] or {}
        timings, memory = ([values.get(key) for key in keys] for keys in
                           (("total_s", "warm_s", "target_s"), ("host_peak_rss_bytes", "device_peak_allocated_bytes")))
        fields = [row["case"], row["method"], *(f"{t:.3f}" if t is not None else "—" for t in timings),
                  f'{values["final_loss"]:.3g}' if values else "—",
                  f'{values["field_relative_l2"]:.3%}' if values else "—",
                  *(f"{n/2**20:.1f}" if n is not None else "—" for n in memory)]
        n = row["planned"]
        if row["qualified"] is None:
            fields.append("—")
        else:
            fields.append(f'{row["qualified"]}/{n} / {row["target_qualified"]}/{n}')
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    aggregate, direct, cuda = [], [], []
    for path in args.records:
        rows = read_records(path)
        if rows[0].get("library"):
            direct.extend(published(rows))
        elif "nexde-cuda-xla" in rows[0].get("methods", ()):
            cuda.append({"source": path.name, "rows": scoped_cuda(rows)})
        else:
            aggregate.append(suite(rows))
    direct.sort(key=lambda r: (r["case"] != "poisson2d", list(NAMES).index(r["library"])))
    if args.markdown:
        tables = ([markdown(direct)] if direct else []) + [suite_markdown(item) for item in aggregate]
        tables.extend(f'### {item["source"]}\n\n{cuda_markdown(item["rows"])}' for item in cuda)
        print("\n\n".join(tables))
    else:
        print(json.dumps({"suites": aggregate, "published": direct, "scoped_cuda": cuda}, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
