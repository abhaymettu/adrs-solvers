"""Run the offline benchmark. Use python -m adrs --help for options."""

import argparse
import json
from fractions import Fraction

from .credits import DATA, check
from .optimality import Model
from .placement_run import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        nargs="?",
        choices=["placement", "verify", "scheduling", "multicast", "all"],
        default="placement",
    )
    parser.add_argument(
        "--count", action="store_true", help="also certify placement by inclusion-exclusion"
    )
    parser.add_argument("--case", type=int, help="inspect one placement case (0 to 49)")
    parser.add_argument(
        "--json", action="store_true", help="include each placement, schedule or route"
    )
    args = parser.parse_args()
    if args.case is not None and args.task not in ("placement", "verify"):
        parser.error("--case applies to placement or verify")
    if args.count and args.task in ("multicast", "scheduling"):
        parser.error("--count applies to placement, verify or all")
    if args.case is not None and not 0 <= args.case < 50:
        parser.error("--case must be between 0 and 49")
    output = {}
    if args.task in ("placement", "verify", "all"):
        result = replay(saved=args.task == "verify", count=args.count, case=args.case)
        output["placement"] = result
        if args.case is not None:
            row = result["cases"][0]
            inputs = json.loads((DATA / "placement.json").read_text())[args.case]
            prices = json.loads((DATA / "credits.json").read_text())[args.case]
            models = [Model(*v) for v in inputs["models"]]
            t, n = check(row["gpus"], models, row["groups"], prices["values"], prices["bound"])
            row["certificate"] = {**prices, "feasible_subsets": n}
        if not args.json:
            rows = result["cases"]
            how = "integer search and inclusion-exclusion" if args.count else "integer search"
            if args.case is not None:
                print(f"Case {args.case}, GPU groups by model index: {rows[0]['groups']}")
                print(f"Optimal worst pressure {t} ({how})")
                print("Model   Size   Rate    SLO    Effective size    Credits")
                for i, (m, v) in enumerate(zip(models, prices["values"], strict=True)):
                    w = m.model_size + m.load / t
                    print(f"{i:5} {m.model_size:6} {m.req_rate:6} {m.slo:6} {w!s:>17} {v:10}")
                b = prices["bound"]
                print(f"Each of {n} groups with pressure below {t} carries at most {b} credits.")
                print(
                    f"The models require {sum(prices['values'])} credits. "
                    f"The GPUs could take only {row['gpus']} × {b} = {row['gpus'] * b}."
                )
            else:
                print(f"Placement    {len(rows)}/50 optimal by {how}")
                for key, label in [
                    ("initial_program", "ADRS initial"),
                    ("best_program", "ADRS best_program"),
                    ("pressure", "solver"),
                ]:
                    ties = sum(Fraction(r[key]) == Fraction(r["pressure"]) for r in rows)
                    print(
                        f"  {label:18s} {ties:2d}/50 optimal    score {float(Fraction(result['scores'][key])):.12f}"
                    )
                print(f"  Exact ceiling {result['scores']['pressure']}")
    if args.task in ("scheduling", "all"):
        from .schedule_run import scheduling

        output["scheduling"] = data = scheduling()
        if not args.json:
            print(f"Scheduling   {data['costs']}    total makespan {sum(data['costs'])}")
    if args.task in ("multicast", "all"):
        from .routing_run import multicast

        output["multicast"] = data = multicast()
        if not args.json:
            for name, row in data.items():
                print(f"  {name:14s} {row['split']:12s} {row['cost']:.6f}")
            total = sum(r["cost"] for r in data.values())
            unseen = sum(r["cost"] for r in data.values() if r["split"] == "held out")
            print(
                f"Multicast    {total:.6f} simulated dollars, including {unseen:.6f} on two held-out cases"
            )
    if args.json:
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
