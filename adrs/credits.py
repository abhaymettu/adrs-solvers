"""Small integer certificates for the 50 fixed instances.

The prices were found by a linear program. This checker uses only exact
arithmetic. It does not import the solver or an optimization library.
"""

import json
from fractions import Fraction
from pathlib import Path

from .optimality import Model, validate

DATA = Path(__file__).resolve().parents[1] / "data"


def check(gpus, models, placement, prices, bound):
    if type(bound) is not int or bound < 0 or len(prices) != len(models):
        raise ValueError("invalid certificate dimensions")
    if any(type(p) is not int or p < 0 for p in prices):
        raise ValueError("credits must be nonnegative integers")
    if sum(prices) <= gpus * bound:
        raise ValueError("the prices do not prove a deficit")
    t = validate(gpus, models, placement)
    weights = [m.model_size + m.load / t for m in models]

    def enumerate_subsets(start, room, credit):
        if credit > bound:
            raise ValueError("a feasible group violates the proposed credit limit")
        total = 1
        for i in range(start, len(models)):
            if weights[i] < room:
                total += enumerate_subsets(i + 1, room - weights[i], credit + prices[i])
        return total

    return t, enumerate_subsets(0, Fraction(80), 0)


def certificates():
    cases, groups, prices = [
        json.loads((DATA / f"{stem}.json").read_text())
        for stem in ("placement", "witnesses", "credits")
    ]
    if len(cases) != 50:
        raise ValueError("incomplete benchmark")
    for i, (case, placement, price) in enumerate(zip(cases, groups, prices, strict=True)):
        models = [Model(*row) for row in case["models"]]
        values = price["values"]
        t, n = check(case["gpus"], models, placement, values, price["bound"])
        yield i, case, placement, price, t, n


if __name__ == "__main__":
    total = 0
    for i, case, groups, price, t, n in certificates():
        k = case["gpus"]
        print(
            f"Case {i:2d}   pressure {t!s:>10s}    {sum(price['values'])} > {k} × {price['bound']}"
        )
        total += n
    print(f"50 certificates verified, {total} feasible subsets including empty sets")
