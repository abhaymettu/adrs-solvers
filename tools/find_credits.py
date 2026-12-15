"""Find integer lower bounds by solving one linear program per instance.

Only the discovery step uses floating point. Verify the resulting fractions
and the integer deficit using the independent, exact checker before printing.
"""

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adrs.credits import DATA, check  # noqa: E402
from adrs.optimality import Model, validate  # noqa: E402


def discover(case, placement):
    gpus = case["gpus"]
    models = [Model(*row) for row in case["models"]]
    t = validate(gpus, models, placement)
    weights = [m.model_size + m.load / t for m in models]
    n = len(weights)

    def allowed(start=0, room=Fraction(80), group=()):
        yield group
        for i in range(start, n):
            if weights[i] < room:
                yield from allowed(i + 1, room - weights[i], group + (i,))

    # Let each strictly feasible group spend at most one unit. Maximize
    # the total across the items, then clear the denominators.
    rows = np.array([[int(i in group) for i in range(n)] for group in allowed()])
    sol = linprog(-np.ones(n), A_ub=rows, b_ub=np.ones(len(rows)), bounds=(0, 1), method="highs")
    if not sol.success:
        raise RuntimeError(sol.message)
    rational = [Fraction(x).limit_denominator(10000) for x in sol.x]
    bound = math.lcm(*(v.denominator for v in rational))
    values = [int(v * bound) for v in rational]
    check(gpus, models, placement, values, bound)
    return {"bound": bound, "values": values}


if __name__ == "__main__":
    cases = json.loads((DATA / "placement.json").read_text())
    groups = json.loads((DATA / "witnesses.json").read_text())
    results = [discover(c, g) for c, g in zip(cases, groups, strict=True)]
    print("[\n" + ",\n".join("  " + json.dumps(r, separators=(",", ":")) for r in results) + "\n]")
