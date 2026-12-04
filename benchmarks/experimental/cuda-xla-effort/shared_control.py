"""Recheck CUDA timing with an independent JAX control that reuses its executable."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import compare as screen
import matched_adapters


CANDIDATES = ("xla-default", "xla-untuned", "xla-untuned-capture")
CONTROLS = ("jax-default", "jax-untuned", "jax-shared-default", "jax-shared-untuned", "jax-shared-untuned-capture")
CASES = tuple((case, seed) for case, _ in screen.CASES
              for seed in (108601, 80329 if case == "inverse-diffusion" else 108611))
BLOCK = json.loads(screen.matched.FROZEN.read_text())["batch_updates"]


class SharedInspection(matched_adapters.ArrayAD):
    """Keep JAX's autodiff objective and share its optimizer executable with inspection."""

    def __init__(self, case, device, method, dtype):
        super().__init__(case, device, method, dtype)
        value_and_grad = self._vg.__wrapped__
        xp, lax = self.xp, self.backend.jax.lax

        def repeat(state, corrections, count):
            def advance(carry):
                index, (parameters, old_m, old_v), _, _ = carry
                loss, grad = value_and_grad(parameters)
                scale, correction = corrections[index]
                m = tuple(.9 * old + (1 - .9)*g for old, g in zip(old_m, grad))
                v = tuple(.999 * old + (1 - .999)*(g*g) for old, g in zip(old_v, grad))
                p = tuple(old - scale*a / (xp.sqrt(b)/correction + 1e-8) for old, a, b in zip(parameters, m, v))
                return index + 1, (p, m, v), loss, grad

            start = 0, state, xp.zeros_like(corrections[0, 0]), state[1]
            return lax.while_loop(lambda carry: carry[0] < count, advance, start)

        self._shared = self.backend.compile(repeat, True)
        with self.backend.scope():
            self._inspect = self.backend.array([(0., 1.)] * BLOCK)

    def initial(self):
        with self.backend.scope():
            _, _, loss, grad = self._shared((self.params, self.m, self.v), self._inspect, 1)
            self.backend.evaluate(loss, grad)
            return float(self.backend.host(loss)), tuple(self.backend.host(g) for g in grad)

    def fit(self, steps, rate):
        if steps > BLOCK:
            raise ValueError("the shared inspection control needs a block within the frozen update count")
        corrections = [(rate/(1-.9**i), math.sqrt(1-.999**i))
                       for i in range(self.iteration + 1, self.iteration + steps + 1)]
        corrections.extend([(0., 1.)] * (BLOCK - steps))
        with self.backend.scope():
            observed, (self.params, self.m, self.v), loss, _ = self._shared(
                (self.params, self.m, self.v), self.backend.array(corrections), steps)
            self.backend.evaluate(observed, self.params, self.m, self.v, loss)
            self.iteration += int(self.backend.host(observed))


def main():
    screen.POLICIES["untuned-capture"] = "UNKNOWN", screen.UNTUNED, True
    if "--worker" in sys.argv:
        slot = sys.argv.index("--method") + 1
        if sys.argv[slot].startswith("jax-shared-"):
            sys.argv[slot] = sys.argv[slot].replace("jax-shared-", "jax-", 1)
            matched_adapters.ArrayAD = SharedInspection
        return screen.worker()

    original_script = Path(screen.__file__)
    screen.__file__ = __file__
    screen.CANDIDATES, screen.CONTROLS, screen.CASES = CANDIDATES, CONTROLS, CASES
    screen.METHODS = (*CANDIDATES, *CONTROLS)
    emit = screen.matched.emit

    def record(row):
        if row["kind"] == "metadata":
            extra = (original_script, Path(screen.compact_probe.__file__).with_name("state_probe.py"),
                     screen.compact_probe.AFFINE_REPLAY / "replay_wheels.py")
            row["inputs_sha256"].update({file.name: sha256(file.read_bytes()).hexdigest() for file in extra})
            row["ambient_xla_flags"] = os.environ.get("XLA_FLAGS")
        emit(row)

    screen.matched.emit = record
    return screen.main()


if __name__ == "__main__":
    raise SystemExit(main())
