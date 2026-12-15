"""Run the public ADRS scoring code from a digest-verified checkout.

The benchmark imports siblings by bare module name and writes under its
working directory. Stage only the verified files in a temporary directory.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import math
import random
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from inputs import ROOT, load

sys.path.insert(0, str(ROOT))
from adrs import scheduling  # noqa: E402
from adrs.placement_run import replay  # noqa: E402
from adrs.routing_run import multicast  # noqa: E402
from adrs.schedule_run import scheduling as local_schedule  # noqa: E402


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def placement(path):
    evaluator = module(path / "evaluator.py", "placement_eval")
    scores = replay(saved=True)["scores"]
    for key in ["initial_program", "best_program", "pressure"]:
        program = ROOT / "adrs/placement.py" if key == "pressure" else path / f"{key}.py"
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = evaluator.evaluate(str(program))
        expected = float(Fraction(scores[key]))
        if metrics.get("success_rate") != 1 or not math.isclose(
            metrics["combined_score"], expected, rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError(f"PRISM scores disagree for {key}: {metrics}")
        print(f"PRISM  {program.name:20}  {expected:.12f}")


def transactions(path):
    sys.path.insert(0, str(path))
    baseline = module(path / "initial_program.py", "starting_order")
    from txn_simulator import Workload
    from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3

    sys.path.pop(0)
    local = local_schedule()
    for name, program in (("initial", baseline), ("solver", scheduling)):
        random.seed(42)
        costs = []
        for i, rows in enumerate((WORKLOAD_1, WORKLOAD_2, WORKLOAD_3)):
            claimed, order = program.get_best_schedule(Workload(rows), 10)
            if sorted(order) != list(range(len(json.loads(rows)))):
                raise ValueError("Invalid order")
            cost = Workload(rows).get_opt_seq_cost(order)
            if claimed != cost or (
                name == "solver" and (local["schedules"][i] != order or local["costs"][i] != cost)
            ):
                raise ValueError(f"Schedule {i} did not replay")
            costs.append(int(cost))
        print(f"Transactions  {name:8}  {costs}  total {sum(costs)}")


def cloudcast(path):
    local = multicast()
    with contextlib.chdir(path):
        sys.path.insert(0, str(path))
        evaluator = module(path / "evaluator.py", "cloudcast_eval")
        for name, program in (
            ("initial", path / "initial_program.py"),
            ("solver", ROOT / "adrs/multicast.py"),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                metrics = evaluator.evaluate(str(program))
            if metrics.get("successful_configs") != 5 or metrics.get("failed_configs") != 0:
                raise ValueError(f"Incomplete evaluation for {name}: {metrics}")
            if name == "solver":
                for case, row in local.items():
                    cfg = json.loads((path / "examples/config" / f"{case}.json").read_text())
                    answer = path / "paths" / case / "search_algorithm.json"
                    with contextlib.redirect_stdout(io.StringIO()):
                        seconds, cost = evaluator.BCSimulator(2, str(path)).evaluate_path(
                            str(answer), cfg
                        )
                    if round(cost, 6) != row["cost"] or not math.isclose(
                        seconds, row["seconds"], rel_tol=0, abs_tol=1e-10
                    ):
                        raise ValueError(f"Cloudcast results disagree for {case}")
            print(f"Cloudcast  {name:8}  {metrics['total_cost']:.6f}  (5 of 5)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    inputs = load(args.checkout)
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        for filename, source in inputs.items():
            target = root / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.encode())
        placement(root / "prism")
        transactions(root / "txn_scheduling")
        cloudcast(root / "cloudcast")
