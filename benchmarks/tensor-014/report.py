"""Verify and render the matched tables from installed-wheel measurements."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
SEEDS = (7, 19, 41)


def load(name):
    data = json.loads((ROOT/name).read_text())
    for source, digest in data.get("files", {}).items():
        assert sha256((ROOT.parent/source).read_bytes()).hexdigest() == digest
    return data


def ratio(records, route, field="warm"):
    return median(records[route, s][field]/records["nexde", s][field] for s in SEEDS)


def timing(name):
    data = load(name)
    assert data["threads"] == 1 and data["nexde"] == "0.14.0"
    control = name == "control.json"
    if control:
        for k, file in (("script", "autodiff.py"), ("protocol", "autodiff-protocol.md")):
            assert sha256((ROOT.parent/file).read_bytes()).hexdigest() == data[k+"_sha256"]
    rows = data["records"]
    assert len(rows) == (84 if control else 72)
    for case, n in dict.fromkeys((r["case"], r["n"]) for r in rows):
        pair = {(r["route"], r["seed"]): r for r in rows if (r["case"], r["n"]) == (case, n)}
        assert len(pair) == 12 and all("failed" not in r for r in pair.values())
        yield case, n, pair


def table(name, pinn=False):
    print("Each cell gives first observed / warm time in " + ("ms." if pinn else "µs."))
    print()
    alternate = "NeXDE Torch" if pinn else "NeXDE eager"
    print(f"| Case | Rows | NeXDE | {alternate} | PyTorch eager | Inductor | vs eager | vs Inductor | Max Δ |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case, n, pair in timing(name):
        if (case == "pinn") != pinn:
            continue
        values = []
        for r in ("nexde", "nexde-torch" if pinn else "nexde-eager", "torch", "inductor"):
            first = pair[r, SEEDS[0]]["first"]
            warm = median(pair[r, s]["warm"] for s in SEEDS)
            scale = 1e3 if pinn else 1e6
            values.append(f"{scale*first:,.2f} / {scale*warm:,.2f}")
        err = max(r["max_difference"] for r in pair.values())
        print(f"| {case} | {n:,} | " + " | ".join(values)
              + f" | {ratio(pair, 'torch'):.2f}× | {ratio(pair, 'inductor'):.2f}× | {err:.2g} |")
    print()


def disjoint():
    data = load("disjoint.json")
    assert data["steps"] == 80 and data["threads"] == 1 and len(data["records"]) == 36
    print("## Disjoint evaluation\n")
    print("We repeated the Apple M3 Max CPU PINN comparison with the published 0.14.0 wheel. "
          "The new grid has 258 points and zero training-site overlap at every size. All training losses "
          "matched the original records at both checkpoints within the protocol tolerances. First use "
          "includes the first 80 updates and endpoint checks on seed 7. Warm time covers the next 80 updates. "
          "Loss and held-out RMSE are medians after the first block. The ratio is the median paired warm "
          "time divided by native NeXDE time. [Protocol](../disjoint-pinn.md) · [Driver](../disjoint_pinn.py) "
          "· [Raw results](disjoint.json)\n")
    print("| Points | Route | First (ms) | Warm (ms) | Ratio | Loss | Held-out RMSE |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for n in (128, 1024, 4096):
        pairs = {(r["route"], r["seed"]): r for r in data["records"] if r["n"] == n}
        assert len(pairs) == 12
        for route, label in (("nexde", "NeXDE"), ("nexde-torch", "NeXDE Torch"),
                             ("torch", "PyTorch eager"), ("inductor", "Inductor")):
            rows = [pairs[route, s] for s in SEEDS]
            assert all(r["overlap"] == 0 and r["evaluation_points"] == 258 for r in rows)
            warm, loss, rmse = (median(r[k] for r in rows) for k in ("warm", "loss", "rmse"))
            print(f"| {n:,} | {label} | {rows[0]['first']*1000:.2f} | {warm*1000:.2f} | "
                  f"{ratio(pairs, route):.2f}× | {loss:.8f} | {rmse:.8f} |")
    print()


def main():
    print((ROOT/"methods.md").read_text().rstrip(), end="\n\n")
    for title, file in [("Apple M3 Max", "mac"), ("Intel Xeon w7-2475X", "linux")]:
        print(f"## {title} CPU\n")
        table(file+"-tensors.json")
        rows = load(file+"-startup.json")["records"]
        assert len(rows) == 3
        for r in rows:
            for k in ("loss", "error"):
                assert abs(r["prepared"][k]-r["cold"][k]) < 1e-9
        cold, prepared = (median(r[label]["seconds"] for r in rows) for label in ("cold", "prepared"))
        setup = median(r["prepare"] for r in rows)
        speed = median(r["cold"]["seconds"]/r["prepared"]["seconds"] for r in rows)
        print(f"**CPU-XLA startup** took {cold:.3f} s with an empty cache and {prepared:.3f} s after preparation "
              f"({speed:.2f}× median paired ratio). Preparation itself took {setup:.3f} s. The median combined "
              f"cost was {median(r['prepare']+r['prepared']['seconds'] for r in rows):.3f} s. "
              f"The prepared cache contained {median(r['cache_entries'] for r in rows)} entries "
              f"({median(r['cache_bytes'] for r in rows):,} bytes). The 80-step loss was "
              f"{rows[0]['cold']['loss']:.8f} and the relative L2 error was {rows[0]['cold']['error']:.8f}.\n")
    print("## Existing tensor and PINN controls on Apple CPU\n")
    table("control.json")
    table("control.json", pinn=True)
    print("Median loss / grid RMSE after the first 80 steps across the same three seeds.\n")
    print("| Rows | NeXDE | NeXDE Torch | PyTorch eager | Inductor |")
    print("|---:|---:|---:|---:|---:|")
    for case, n, pair in timing("control.json"):
        if case != "pinn":
            continue
        cells = [" / ".join(f"{median(pair[r, s][k] for s in SEEDS):.7f}" for k in ("loss", "rmse"))
                 for r in ("nexde", "nexde-torch", "torch", "inductor")]
        print(f"| {n:,} | " + " | ".join(cells) + " |")
    print()
    disjoint()
    print("## Installed device checks\n")
    print("A four-feature head uses SiLU, Softplus, GELU, softmax, a reversed cumulative sum and log-softmax. "
          "Fit a mixed derivative with an extra derivative loss in float32. Compare two Adam steps with one "
          "step plus a saved and resumed step at two held-out points. The final column checks an independent "
          "PyTorch-only penalty on supported devices. These are correctness checks.\n")
    print("| Host | Device | Loss | Max prediction change on resume | Torch penalty fit loss |")
    print("|---|---|---:|---:|---:|")
    for host in ("mac", "linux"):
        for r in load(host+"-devices.json")["records"]:
            loss = f"{r['torch_loss']:.7f}" if "torch_loss" in r else "—"
            print(f"| {host} | {r['device']} | {r['loss']:.7f} | {r['resume_error']:.3g} | {loss} |")


if __name__ == "__main__":
    main()
