"""Rebuild only the public problem data from a pinned UCB-ADRS checkout.

The default operation compares bytes. Use --write to refresh a local copy.
The two placement baselines and case generator run from verified source.
"""

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads(Path(__file__).with_name("inputs.lock.json").read_text())


def load(checkout):
    inputs = {}
    for name, expected in LOCK["sha256"].items():
        raw = (checkout / "openevolve/examples/ADRS" / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Wrong digest for {name}. Expected ADRS at {LOCK['commit']}")
        inputs[name] = raw.decode()
    return inputs


def placement(inputs):
    def upstream(stem):
        mod = ModuleType(stem)
        source = inputs[f"prism/{stem}.py"]
        exec(compile(source, f"{stem}.py", "exec"), mod.__dict__)
        return mod

    generate = upstream("evaluator").generate_test_gpu_models
    references = {
        k: upstream(k).compute_model_placement for k in ("initial_program", "best_program")
    }
    cases = []
    for count, models in generate():
        index = {id(m): i for i, m in enumerate(models)}
        row = {
            "gpus": int(count),
            "models": [[int(m.model_size), int(m.req_rate), int(m.slo)] for m in models],
        }
        for label, solve in references.items():
            placed = solve(count, models.copy())
            row[label] = [[index[id(m)] for m in placed[g]] for g in range(count)]
        cases.append(row)
    return cases


def transactions(inputs):
    tree = ast.parse(inputs["txn_scheduling/workloads.py"])
    assignments = {
        s.targets[0].id: ast.literal_eval(s.value) for s in tree.body if isinstance(s, ast.Assign)
    }
    return [list(json.loads(assignments[f"WORKLOAD_{i}"]).values()) for i in range(1, 4)]


def links(inputs):
    # Only region names and numeric measurements enter the public table.
    def read(key):
        return csv.DictReader(io.StringIO(inputs[f"cloudcast/profiles/{key}.csv"]))

    costs = {(r["src"], r["dest"]): float(r["cost"]) for r in read("cost")}
    rows = io.StringIO()
    writer = csv.writer(rows, lineterminator="\n")
    writer.writerow(("source", "destination", "bps_per_vm", "usd_per_gb"))
    for r in read("throughput"):
        a, b = r["src_region"], r["dst_region"]
        if a == b:
            continue
        if not all(re.fullmatch(r"(aws|azure|gcp):[a-z0-9-]+", k) for k in (a, b)):
            raise ValueError("invalid region name")
        speed, price = float(r["throughput_sent"]), costs[a, b]
        if not (math.isfinite(speed) and speed > 0 and math.isfinite(price) and price >= 0):
            raise ValueError("invalid profile measurement")
        writer.writerow((a, b, speed, price))
    return rows.getvalue()


def payloads(inputs):
    cases = {
        Path(k).stem: json.loads(v)
        for k, v in inputs.items()
        if k.startswith("cloudcast/examples/config/")
    }

    def lines(items):
        return (
            "[\n"
            + ",\n".join("  " + json.dumps(row, separators=(",", ":")) for row in items)
            + "\n]\n"
        )

    return {
        "placement.json": lines(placement(inputs)),
        "transactions.json": lines(transactions(inputs)),
        "regions.csv": links(inputs),
        "transfers.json": json.dumps(cases, indent=2, sort_keys=True) + "\n",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, text in payloads(load(args.checkout)).items():
        target = ROOT / "data" / name
        raw = text.encode("utf-8")
        if args.write:
            target.write_bytes(raw)
        if raw != target.read_bytes():
            raise ValueError(f"{name} differs from upstream inputs")
        print(f"{hashlib.sha256(raw).hexdigest()}  {name}")


if __name__ == "__main__":
    main()
