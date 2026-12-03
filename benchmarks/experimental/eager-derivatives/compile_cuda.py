"""Compile the prototype with the same PTX target as the published CUDA artifacts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from build_cuda_activations import NVRTC


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("generated", type=Path)
    args = parser.parse_args()
    toolkit = NVRTC(args.library)
    layouts = json.loads((args.generated / "layouts.json").read_text())
    built = {}
    for label, entry in layouts.items():
        source = (args.generated / entry["source"]).read_bytes()
        assert sha256(source).hexdigest() == entry["source_sha256"]
        ptx = toolkit.compile(source.decode(), label, extra_options=(b"--fmad=false",))
        assert b".version 8.4" in ptx and b".target sm_75" in ptx
        actual_names = tuple(value.decode() for value in re.findall(rb"\.entry\s+(\w+)\(", ptx))
        assert actual_names == tuple(entry["names"]), actual_names
        assert not re.search(rb"\b(?:fma|mad)\.[a-z.]*f32\b", ptx)
        path = args.generated / f"{label}.ptx"
        path.write_bytes(ptx)
        built[label] = {**entry, "ptx_sha256": sha256(ptx).hexdigest(), "ptx_bytes": len(ptx),
                        "entrypoints": actual_names}
    print(json.dumps({"target": "compute_75", "version": "8.4", "separate_rounding": True,
                      "nvrtc_sha256": sha256(args.library.read_bytes()).hexdigest(), "programs": built}, indent=2))


if __name__ == "__main__":
    main()
