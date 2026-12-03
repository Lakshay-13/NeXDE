"""Diagnose the fixed CUDA XLA training executable on the matched suite."""

from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

from compare_cuda_xla import _worker
from nexde.backend import Backend

inspect = Backend.compile

def compile_graph(self, function, enabled):
    executable = inspect(self, function, enabled)
    if not enabled or not self.device.startswith("cuda-xla") or function.__name__ != "block":
        return executable
    compiled = None
    def call(*args, **kwargs):
        nonlocal compiled
        if compiled is not None:
            return compiled(*args, **kwargs)
        start = perf_counter()
        lowered = executable.lower(*args, **kwargs)
        lowered_s = perf_counter() - start
        start = perf_counter()
        compiled = lowered.compile()
        compile_s = perf_counter() - start
        hlo = compiled.as_text()
        saved = Path(os.environ["NEXDE_HLO_FILE"])
        saved.write_text(hlo)
        opcodes = Counter(re.findall(r"= [^ ]+ ([a-z-]+)\(", hlo))
        memory = compiled.memory_analysis()
        diagnostic = dict(lowered_s=lowered_s, compile_s=compile_s, text_lines=len(hlo.splitlines()),
                          operations=opcodes, compile_memory=str(memory),
                          fusions=hlo.count("fusion("), dots=hlo.count(" dot("), while_ops=hlo.count(" while("),
                          conditionals=hlo.count(" conditional("))
        print("PROFILE", json.dumps(diagnostic), file=sys.stderr, flush=True)
        return compiled(*args, **kwargs)
    return call

Backend.compile = compile_graph
raise SystemExit(_worker())
