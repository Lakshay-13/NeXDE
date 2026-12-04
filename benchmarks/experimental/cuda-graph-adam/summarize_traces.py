"""Extract CUDA API and kernel totals for one warmed 50-update block."""

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
CASES = ("inverse-diffusion", "heat1d-4096")
METHODS = ("torch-compiled-graph", "jax-jet-ad-cuda")

def read(case, method):
    prefix = ROOT / f"{case}-{method}"
    worker = [json.loads(line) for line in prefix.with_suffix(".profile.log").read_text().splitlines()
              if line.startswith('{"status":')]
    assert len(worker) == 1 and worker[0]["status"] == "ok" and worker[0]["observed_updates"] == 200
    with sqlite3.connect(f"file:{prefix}.sqlite?mode=ro", uri=True) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        kernel = "CUPTI_ACTIVITY_KIND_KERNEL"
        count, span, total = db.execute(f"SELECT COUNT(*), MAX(end)-MIN(start), SUM(end-start) FROM {kernel}").fetchone()
        assert count > 0
        top_kernels = db.execute(f"""SELECT s.value, COUNT(*), SUM(k.end-k.start)
                                     FROM {kernel} k JOIN StringIds s ON s.id = k.shortName
                                     GROUP BY s.value ORDER BY SUM(k.end-k.start) DESC LIMIT 8""").fetchall()
        api = []
        for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            if name not in tables:
                continue
            query = f"""SELECT s.value, COUNT(*), SUM(a.end-a.start)
                        FROM {name} a JOIN StringIds s ON s.id=a.nameId
                        WHERE s.value LIKE '%GraphLaunch%' OR s.value LIKE '%Memcpy%' OR s.value LIKE '%LaunchKernel%'
                        GROUP BY s.value ORDER BY SUM(a.end-a.start) DESC"""
            api.extend(dict(name=label, calls=calls, duration_ms=ns / 1e6) for label, calls, ns in db.execute(query))
        copies = []
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            rows = db.execute("""SELECT copyKind, COUNT(*), SUM(bytes), SUM(end-start)
                                 FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind""")
            copies = [dict(kind=kind, calls=calls, bytes=size, duration_ms=ns/1e6)
                      for kind, calls, size, ns in rows]
    return {"case": case, "method": method, "seed": 108379, "captured_first_update": 151, "captured_last_update": 200,
            "kernels": count, "kernel_span_ms": span/1e6, "kernel_sum_ms": total/1e6,
            "api": api, "memory_copies": copies,
            "top_kernels": [dict(name=n, launches=k,duration_ms=t/1e6) for n,k,t in top_kernels]}

print(json.dumps([read(case, method) for case in CASES for method in METHODS], indent=2))
