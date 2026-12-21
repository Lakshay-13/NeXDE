"""Rebuild tables from the archived records, with one observation per route, case and seed."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
SEEDS = (7, 19, 41)
SOURCES = {"cpu": "Apple M3 Max CPU", "apple": "Apple M3 Max Metal", "nvidia": "NVIDIA RTX PRO 5000",
           "nvidia-shared": "Shared RTX PRO 6000 Max-Q"}
ROUTES = {"nexde": "NeXDE native", "torch": "PyTorch eager", "inductor": "PyTorch Inductor",
          "nexde-torch": "NeXDE PyTorch backend", "nexde-eager": "NeXDE eager"}


def rows(key):
    data = json.loads((ROOT/f"{key}.json").read_text())
    for file, field in (("autodiff.py" if key == "cpu" else "autodiff_gpu.py", "script_sha256"),
                        ("autodiff-protocol.md" if key == "cpu" else "autodiff-gpu-protocol.md", "protocol_sha256")):
        assert sha256((ROOT.parent/file).read_bytes()).hexdigest() == data[field]
    assert len(data["records"]) == (84 if key == "cpu" else 18)
    for case, n in dict.fromkeys((r["case"], r["n"]) for r in data["records"]):
        records = {(r["route"], r["seed"]): r for r in data["records"] if (r["case"], r["n"]) == (case, n)}
        yield case, n, records


def typical(records, route, field):
    return median(records[route, s][field] for s in SEEDS)


def ratio(records, route, field):
    return median(records[route, s][field]/records["nexde", s][field] for s in SEEDS)


def main():
    summary = []
    print("# Direct PyTorch comparisons for NeXDE 0.13.0\n")
    print((ROOT/"methods.md").read_text())
    for key, title in SOURCES.items():
        print(f"## {title}\n")
        for section in ("tensor", "pinn") if key == "cpu" else ("pinn",):
            unit, scale = ("ms", 1000) if section == "pinn" else ("µs", 1000000)
            print(f"### {'PINN' if section == 'pinn' else 'Tensor'} times in {unit}\n")
            print("| Case | Rows | Implementation | First use | Median setup + run | Warm | Warm ratio | "
                  "Loss or value | Held-out RMSE |")
            print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
            for case, n, rec in rows(key):
                if (case == "pinn") != (section == "pinn"):
                    continue
                for route, label in ROUTES.items():
                    if (route, 7) not in rec:
                        continue
                    value = typical(rec, route, "loss" if case == "pinn" else "value")
                    error = f'{typical(rec, route, "rmse"):.8g}' if case == "pinn" else "—"
                    print(f"| {case} | {n:,} | {label} | {scale*rec[route,7]['first']:.2f} | "
                          f"{scale*typical(rec, route, 'first'):.2f} | {scale*typical(rec, route, 'warm'):.2f} | "
                          f"{ratio(rec, route, 'warm'):.2f}× | {value:.8g} | {error} |")
                if case == "pinn" and key != "nvidia-shared":
                    def pair(field, first=False):
                        return " / ".join(f"{1000*(rec[r, 7][field] if first else typical(rec, r, field)):.2f}"
                                          for r in ("nexde", "torch"))
                    summary.append(f"| {title} | {n:,} | {pair('first', True)} | {pair('first')} | "
                                   f"{pair('warm')} | {ratio(rec, 'torch', 'warm'):.2f}× | "
                                   f"{typical(rec, 'nexde', 'loss'):.6f} | {typical(rec, 'nexde', 'rmse'):.6f} |")
            if key != "nvidia-shared":
                print()
    return "\n".join(summary)


if __name__ == "__main__":
    main()
