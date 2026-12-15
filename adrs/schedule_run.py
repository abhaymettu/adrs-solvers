"""Replay an order from operations alone. Positions include idle (*) steps."""

import json
from pathlib import Path


class Workload:
    def __init__(self, records):
        self.txns = []
        self.lengths = []
        for text in records:
            steps = text.split()
            if not steps:
                raise ValueError("empty transaction")
            operations = []
            for pos, step in enumerate(steps, 1):
                if step == "*":
                    continue
                kind, _, key = step.partition("-")
                if kind not in {"r", "w"} or not key:
                    raise ValueError(f"invalid access {step!r}")
                operations.append((kind, key, pos, len(steps)))
            if not operations:
                raise ValueError("each transaction needs a read or write")
            self.txns.append(operations)
            self.lengths.append(len(steps))
        self.num_txns = len(self.txns)

    def get_opt_seq_cost(self, order):
        """A read waits for the last write. A write waits for every prior access."""
        if any(type(i) is not int for i in order) or sorted(order) != list(range(self.num_txns)):
            raise ValueError("expected a permutation of the transactions")
        latest_write = {}
        latest_access = {}
        makespan = 0
        for i in order:
            start = 0
            for kind, key, pos, _ in self.txns[i]:
                blocked = latest_access if kind == "w" else latest_write
                # A previous access at t makes the next legal time t + 1.
                # Positions are one-based, so start + pos - 1 >= t + 1.
                start = max(start, blocked.get(key, -1) + 2 - pos)
            for kind, key, pos, _ in self.txns[i]:
                when = start + pos - 1
                latest_access[key] = max(when, latest_access.get(key, -1))
                if kind == "w":
                    latest_write[key] = when
            makespan = max(makespan, start + self.lengths[i])
        return makespan


def scheduling():
    from .scheduling import get_best_schedule

    records = json.loads(
        (Path(__file__).resolve().parents[1] / "data/transactions.json").read_text()
    )
    if len(records) != 3 or any(len(r) != 100 for r in records):
        raise ValueError("incomplete workload suite")
    costs, schedules = [], []
    for rows in records:
        claimed, order = get_best_schedule(Workload(rows))
        actual = Workload(rows).get_opt_seq_cost(order)
        if claimed != actual:
            raise ValueError("makespan mismatch")
        costs.append(actual)
        schedules.append(order)
    return {"costs": costs, "schedules": schedules}
