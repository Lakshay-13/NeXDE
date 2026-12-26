"""Compute workload summaries from all pairs, retaining unqualified trials."""
from collections import defaultdict
import gzip
import json
from statistics import geometric_mean

from ablate import SEEDS as EXTRA
from audit import (CFG, ROOT, SCOPES, SEEDS, WORK, compare, decision, read,
                   require, summary, validate)


def ratio(rows, key):
    return geometric_mean(p[key] for p in rows)


def ablations(host, signature):
    data = {}
    with gzip.open(ROOT/f"{host}-ablation.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            validate(row)
            key = row["case"], row["budget"], row["method"], row["seed"]
            require(row["device"] == "cpu" and row["wheel_sha256"] == signature
                    and key not in data, f"invalid ablation {key}")
            data[key] = row
    require(len(data) == len(EXTRA)*8, "incomplete ablation")
    return data


def detail(lhs, rhs):
    rows = [compare(a, b) for a, b in zip(lhs, rhs, strict=True)]
    require(len(rows) == 3 and all("fresh" in r for r in rows), "incomplete trial group")
    return dict(first=summary(lhs), second=summary(rhs), pairs=rows,
                qualified=sum(r["qualified"] for r in rows),
                ratios={k:ratio(rows, k) for k in ("fresh", "warm", "rss", "wall")})


def rollup(host, groups, signature):
    result = {}
    extra = ablations(host, signature)
    for case, steps in WORK[:4]:
        current = groups[host, "cpu", case, steps]
        primary = detail(*[[current[label, s] for s in SEEDS] for label in ("candidate", "base")])
        separate = detail(*[[extra[case, steps, label, s] for s in EXTRA] for label in ("cpp", "numpy")])
        result[f"{case}-{steps}"] = dict(primary=primary, ablation=separate)
    return result


def history():
    prior = {}
    for i in (1, 2):
        groups = read(ROOT/f"prior/attempt-{i}.jsonl.gz", partial=True)
        prior[str(i)] = {host:decision(groups, host) for host in SCOPES
                         if (host, "cpu", *WORK[0]) in groups}
    return prior


def controls(groups):
    panel = defaultdict(list)
    for (host, device, case, steps), rows in groups.items():
        if (case, steps) not in WORK[:4]:
            continue
        names = [*CFG["published_controls"], "neuralpde"]
        for name in names:
            for seed in SEEDS:
                if (name, seed) not in rows:
                    continue
                key = "candidate-native" if name == "neuralpde" and steps != 1500 else "candidate"
                label = f"{host}-{device}-" + ("Adam" if steps == 1500 else
                                               "Optim" if key == "candidate-native" else "SciPy")
                panel[label].append(compare(rows[key, seed], rows[name, seed]))
    result = {}
    for key, rows in panel.items():
        valid = [p for p in rows if p["qualified"]]
        result[key] = dict(pairs=len(rows), matched=len(valid),
                           lower={k:sum(p[k]<1 for p in valid) for k in ("fresh","wall","warm","rss")},
                           hits=sum(p.get("target") is not None for p in rows),
                           first=sum(p["target"] < 1 for p in rows if p.get("target") is not None))
    return result


if __name__ == "__main__":
    archive = ROOT / "trials.jsonl.gz"
    groups = read(archive)
    with gzip.open(archive, "rt") as f:
        wheels = {r["host"]: r["metadata"]["versions"]["candidate"]["sha256"]
                  for r in map(json.loads, f) if r["scope"]=="core" and "metadata" in r}
    results = {host:rollup(host, groups, wheels[host]) for host in SCOPES}
    results.update(prior=history(), controls=controls(groups))
    (ROOT/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print(json.dumps(results["controls"], indent=2))
    table = ["# CPU execution with the same wheel", "",
             "Each line uses three additional seeds on the same 0.15.0 wheel. Times are median seconds. "
             "The ratio is the geometric mean of C++ / NumPy launch-to-validation time across all seeds. "
             "Lower is faster. A speed claim requires 3/3 matched pairs. See the [protocol](ABLATION.md) "
             "and [per-seed checks](summary.json).", "",
             "| Host | Equation | Updates | C++ fresh | NumPy fresh | C++ warm | NumPy warm | Ratio | Matched |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for host in SCOPES:
        for case, info in results[host].items():
            row = info["ablation"]
            a, b = row["first"], row["second"]
            name, count = case.rsplit("-", 1)
            opt = "Adam" if count=="1500" else "L-BFGS"
            table += [f"| {host.title()} | {name} | {opt} {count} | {a['fresh']:.3f} | {b['fresh']:.3f} | "
                      f"{a['warm']:.3f} | {b['warm']:.3f} | {row['ratios']['fresh']:.3f} | {row['qualified']}/3 |"]
    (ROOT/"ABLATION_RESULTS.md").write_text("\n".join(table)+"\n")
