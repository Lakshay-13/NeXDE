"""Summarize a warm Nsight Systems CUDA trace from its SQLite export."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from statistics import median


def summarize(path):
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute("""
            select k.start, k.end, k.streamId, s.value
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName
            order by k.start
        """).fetchall()
        runtime = dict(connection.execute("""
            select s.value, count(*)
            from CUPTI_ACTIVITY_KIND_RUNTIME k join StringIds s on s.id = k.nameId
            group by s.value
        """))
    while_gaps = [max(0, following[0] - current[1]) for current, following in zip(rows, rows[1:])
                  if current[3] == "set_while_condition"]
    return dict(trace=path.stem, raw_sqlite_sha256=sha256(path.read_bytes()).hexdigest(), kernels=len(rows),
                streams=len({row[2] for row in rows}), kernel_ns=sum(end - start for start, end, _, _ in rows),
                span_ns=max(row[1] for row in rows) - rows[0][0],
                cuda_graph_launches=runtime.get("cuGraphLaunch", 0),
                while_gaps=len(while_gaps), median_while_gap_ns=median(while_gaps) if while_gaps else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("trace_directory", type=Path)
    args = parser.parse_args()
    traces = [summarize(path.resolve()) for path in sorted(args.trace_directory.glob("*.sqlite"))]
    if not traces:
        parser.error("provide at least one exported CUDA trace")
    print(json.dumps({"dtype": "float32", "seed": 74231, "updates_profiled": 50, "preceding_updates": 150,
                      "wheel": args.wheel.name, "wheel_sha256": sha256(args.wheel.read_bytes()).hexdigest(),
                      "gpu": "NVIDIA RTX PRO 5000 Blackwell", "nsys": "2025.3.2.474", "traces": traces}, indent=2))


if __name__ == "__main__":
    main()
