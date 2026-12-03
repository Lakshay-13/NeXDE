"""Summarize synchronized phase spans and CUDA API time from an Nsight export."""
import argparse
import json
from pathlib import Path
import sqlite3


PHASES = ("imports", "build_problem", "import_mlx", "bind_model", "gradient_construct",
          "gradient_eval", "gradient_host", "first_updates", "second_updates", "validate")


def summarize(database, trace):
    measured = next(json.loads(line) for line in trace.read_text().splitlines() if line.startswith("{"))
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as connection:
        result = {}
        for phase in PHASES:
            start, stop = connection.execute(
                "SELECT start, end FROM NVTX_EVENTS WHERE text = ?", (phase,)).fetchone()
            api = connection.execute("""
                SELECT strings.value, count(*), sum(runtime.end - runtime.start)
                FROM CUPTI_ACTIVITY_KIND_RUNTIME AS runtime
                JOIN StringIds AS strings ON strings.id = runtime.nameId
                WHERE runtime.start >= ? AND runtime.end <= ?
                GROUP BY strings.value ORDER BY 3 DESC LIMIT 12
                """, (start, stop)).fetchall()
            result[phase] = {"elapsed_ms": (stop - start) / 1e6,
                             "cuda_api": [{"name": name, "calls": count, "sum_ms": elapsed / 1e6}
                                          for name, count, elapsed in api]}
    return {**measured, "profiled_phases": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.sqlite, args.trace), indent=2))


if __name__ == "__main__":
    main()
