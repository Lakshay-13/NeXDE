"""Independently recompute the CPU Adam measurements published in the README."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


BENCHMARKS = Path(__file__).resolve().parent
DATA = BENCHMARKS / "data"
MEASURES = ("total_s", "process_wall_s", "warm_s", "host_peak_rss_bytes", "final_loss")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verified_rows(archive, filename, wheels, *, frozen=True):
    directory = DATA / archive
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        require(Path(name).name == name and digest(directory / name) == expected,
                f"Checksum mismatch in {archive}: {name}")
    with (directory / filename).open() as source:
        header, *rows, end = map(json.loads, source)
    require(header["kind"] == "metadata" and header["device"] == "cpu"
            and header["cpu_threads"] == 1 and header["frozen_run"] is frozen and header["require_observed_updates"],
            f"Unexpected CPU run metadata in {filename}")
    require(end["kind"] == "complete" and end["errors"] == 0
            and end["trials"] == sum(row["kind"] == "result" for row in rows), f"Incomplete archive: {filename}")
    for name, expected in header["inputs_sha256"].items():
        path = BENCHMARKS / "neuralpde-env" / name if name == "Manifest.toml" else BENCHMARKS / name
        require(digest(path) == expected, f"Frozen source mismatch in {filename}: {name}")
    if wheels:
        require(digest(wheels / header["wheel"]) == header["wheel_sha256"], f"Wheel mismatch: {filename}")
    return header, rows


def check_trial(trial, steps, case):
    label = (trial["case"], trial["seed"], trial["method"])
    require(trial["status"] == "ok" and trial["dtype"] == "float64"
            and trial["observed_updates"] == trial["steps"] == steps
            and trial["validation"][-1]["updates"] == steps, f"Invalid trial: {label}")
    tail = trial["validation"][-1]
    require(math.isfinite(tail["field_relative_l2"]) and 0 <= tail["field_relative_l2"] <= case["field_error"]
            and all(math.isfinite(error) and 0 <= error <= case["field_error"]
                    for error in tail["field_relative_by_component"]), f"Held-out accuracy miss: {label}")
    require(all(math.isfinite(trial[k]) and trial[k] > 0 for k in MEASURES)
            and trial["process_wall_s"] >= trial["total_s"] > trial["warm_s"]
            and math.isclose(sum(trial["block_times_s"][1:]), trial["warm_s"], rel_tol=1e-10)
            and math.isclose(trial["block_times_s"][0], trial["first_block_s"], rel_tol=1e-10),
            f"Invalid timing, loss or memory: {label}")


def check_pair(row, trial_index, config, spec):
    key = row["case"], row["seed"]
    a, b = (trial_index[(*key, row[k])] for k in ("candidate", "comparator"))
    for item in (a, b):
        check_trial(item, config["steps"], spec)
    require(a["widths"] == b["widths"], f"Network mismatch: {key}")
    initial_delta = abs(a["initial_loss"] / b["initial_loss"] - 1)
    require(initial_delta <= 1e-10 and row["initial_gradient_delta"] <= 2e-9
            and math.isclose(initial_delta, row["initial_loss_delta"], abs_tol=1e-15), f"Starting objective mismatch: {key}")
    x, y = (item["validation"][-1] for item in (a, b))
    tolerance = config["paired_relative_error_multiplier"]
    floor = config["paired_relative_error_floor"]
    ours = [x["field_relative_l2"], *x["field_relative_by_component"]]
    theirs = [y["field_relative_l2"], *y["field_relative_by_component"]]
    require(len(ours) == len(theirs) and all(u <= tolerance * v + floor for u, v in zip(ours, theirs))
            and not x["coefficient_relative_error"] and not y["coefficient_relative_error"],
            f"Paired held-out accuracy mismatch: {key}")
    limit = max(config["final_loss_absolute_tolerance"]["float64"], config["final_loss_relative_tolerance"] * b["final_loss"])
    require(a["final_loss"] <= b["final_loss"] + limit and row["qualified"]
            and all(math.isclose(a[column] / b[column], row[field], rel_tol=1e-10)
                    for column, field in (("total_s", "total_ratio"), ("warm_s", "warm_ratio"))),
            f"Reported pair or score mismatch: {key}")
    return a, b


def indexed(rows):
    results = [row for row in rows if row["kind"] == "result"]
    index = {(row["case"], row["seed"], row["method"]): row for row in results}
    require(len(index) == len(results), "Archive contains duplicate trials")
    return index


def metrics(trials):
    values = {key: median(row[key] for row in trials) for key in MEASURES}
    return {**values, "held_out_l2": median(row["validation"][-1]["field_relative_l2"] for row in trials)}


def audit(wheels=None):
    config = json.loads((BENCHMARKS / "nexde_compare.json").read_text())
    arch = "published-dev64-three-seed"
    matched = {row["name"]: row for row in json.loads((BENCHMARKS / "matched_suite.json").read_text())["cases"]}
    cases = config["published_cases"]
    seeds = config["seeds"]
    libraries = [*config["published_controls"], "neuralpde"]
    all_pairs, direct = [], []
    for library in libraries:
        metadata, rows = verified_rows(arch, f"{library}.jsonl", wheels)
        require(metadata["seeds"] == seeds and metadata["cases"] == cases
                and metadata["library"] == library, f"Unexpected direct roster: {library}")
        if library != "neuralpde":
            package, version = config["published_controls"][library]
            require(metadata["versions"][package] == version, f"Wrong released control: {library}")
        else:
            require(metadata["versions"]["NeuralPDE.jl"] == "7.5.0", "Wrong NeuralPDE control")
        index = indexed(rows)
        for case in cases:
            selected = [row for row in rows if row["kind"] == "pair" and row["case"] == case]
            require(len(selected) == len(seeds) and {row["seed"] for row in selected} == set(seeds)
                    and all((row["candidate"], row["comparator"]) == ("nexde", library) for row in selected),
                    f"Incomplete case: {library}/{case}")
            pairs = [check_pair(row, index, config, matched[case]) for row in selected]
            a, b = zip(*pairs)
            ratios = {key: median(x[key] / y[key] for x, y in pairs) for key in ("total_s", "warm_s")}
            direct.append({"library": library, "case": case, "qualified_pairs": len(pairs),
                           "nexde": metrics(a), "control": metrics(b), "ratios": ratios})
            all_pairs.extend(pairs)

    case = "poisson2d-8192"
    profiles = {row["name"]: row for row in json.loads((BENCHMARKS / "target_suite.json").read_text())["cases"]}
    _, rows = verified_rows("representative-dev64-linux-cpu", "linux-cpu.jsonl", wheels)
    index = indexed(rows)
    linux = {}
    for method in ("nexde", "nexde-xla", "pinnx", "jax-jvp", "jax-jet-ad"):
        selected = [index[case, seed, method] for seed in seeds]
        for trial in selected:
            check_trial(trial, config["steps"], profiles[case])
        linux[method] = metrics(selected)
    for row in rows:
        if row["kind"] == "pair" and row["case"] == case:
            check_pair(row, index, config, profiles[case])
    wins = {key: sum(a[key] < b[key] for a, b in all_pairs) for key in MEASURES[:-1]}
    return {"qualified_pairs": len(all_pairs), "wins": wins,
            "max_relative_final_loss_difference": max(abs(a["final_loss"] / b["final_loss"] - 1) for a, b in all_pairs),
            "median_paired_peak_ram_saving": 1 - median(a["host_peak_rss_bytes"] / b["host_peak_rss_bytes"] for a, b in all_pairs),
            "direct": direct, "linux_poisson2d_8192": linux}


def audit_replay(wheels=None):
    config = json.loads((BENCHMARKS / "nexde_compare.json").read_text())
    cases = {row["name"]: row for row in json.loads((BENCHMARKS / "matched_suite.json").read_text())["cases"]}
    versions = {**config["published_controls"], "neuralpde": ("NeuralPDE.jl", "7.5.0")}
    seed = config["seeds"][1]
    pairs = []
    for library, (package, release) in versions.items():
        metadata, rows = verified_rows("workshop-adam-recheck", f"{library}.jsonl", wheels, frozen=False)
        require(metadata["seeds"] == [seed] and metadata["cases"] == config["published_cases"]
                and metadata["library"] == library and metadata["versions"][package] == release,
                f"Unexpected replay conditions for {library}")
        index = indexed(rows)
        selected = [row for row in rows if row["kind"] == "pair"]
        require(len(selected) == len(config["published_cases"])
                and {row["case"] for row in selected} == set(config["published_cases"])
                and all((row["seed"], row["candidate"], row["comparator"]) == (seed, "nexde", library) for row in selected),
                f"Incomplete replay for {library}")
        for row in selected:
            a, b = check_pair(row, index, config, cases[row["case"]])
            pairs.append({"library": library, "case": row["case"], "seed": seed,
                          "ratios": {name: a[name] / b[name] for name in MEASURES},
                          "nexde": metrics([a]), "control": metrics([b])})
    return {"qualified_pairs": len(pairs), "wins": {name: sum(row["ratios"][name] < 1 for row in pairs) for name in MEASURES[:-1]},
            "max_relative_final_loss_difference": max(abs(row["ratios"]["final_loss"] - 1) for row in pairs), "direct": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels", type=Path, help="Also verify the exact measured wheel files in this directory")
    parser.add_argument("--replay", action="store_true", help="Check the new middle-seed run of the two PDEs")
    options = parser.parse_args()
    report = audit_replay if options.replay else audit
    print(json.dumps(report(options.wheels), indent=2, allow_nan=False))
