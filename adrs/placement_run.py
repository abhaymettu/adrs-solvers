"""Solve or verify the public placement instances, with per-case witnesses."""

import json
from fractions import Fraction
from pathlib import Path

from .optimality import Model, certify, validate

DATA = Path(__file__).resolve().parents[1] / "data"


def solve(gpus, models):
    from .placement import compute_model_placement

    positions = {id(m): i for i, m in enumerate(models)}
    result = compute_model_placement(gpus, list(models))
    if any(type(k) is not int for k in result) or set(result) != set(range(gpus)):
        raise ValueError("expected a result for every GPU")
    return [[positions[id(m)] for m in result[i]] for i in range(gpus)]


def score(pressures):
    """The success term is one because incomplete runs are rejected."""
    return 1 + len(pressures) / sum(pressures, Fraction(0))


def replay(*, saved=False, count=False, case=None):
    cases = json.loads((DATA / "placement.json").read_text())
    if len(cases) != 50:
        raise ValueError("the pinned suite has 50 cases")
    if case is not None and not 0 <= case < len(cases):
        raise ValueError("case index must be 0 through 49")
    if saved:
        witnesses = json.loads((DATA / "witnesses.json").read_text())
        if len(witnesses) != len(cases):
            raise ValueError("expected one witness per case")
    rows = []
    for i, inputs in enumerate(cases):
        if case is not None and i != case:
            continue
        gpus = inputs["gpus"]
        models = [Model(*record) for record in inputs["models"]]
        groups = witnesses[i] if saved else solve(gpus, models)
        optimum = certify(gpus, models, groups, count=count)
        row = {"case": i, "gpus": gpus, "groups": groups, "pressure": str(optimum)}
        for key in ("initial_program", "best_program"):
            row[key] = str(validate(gpus, models, inputs[key]))
        rows.append(row)
    results = {"cases": rows}
    if case is None:
        results["scores"] = {
            key: str(score([Fraction(r[key]) for r in rows]))
            for key in ("initial_program", "best_program", "pressure")
        }
    return results
