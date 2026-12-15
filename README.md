# ADRS solvers

I found optimal placements for all 50 GPU problems in [UCB-ADRS](https://github.com/UCB-ADRS/ADRS/tree/2139fd86c0be3fb41c75768033fa8af5e4872c1a/openevolve/examples/ADRS/prism). You can check every one without running my solver or installing a package.

```sh
git clone https://github.com/abhaymettu/adrs-solvers.git
cd adrs-solvers
python3 -m adrs.credits
```

With Python 3.11 or newer, the last line should read `50 certificates verified, 4526 feasible subsets including empty sets`. Everything runs on a CPU.

## Why does the last credit matter?

Try `python3 -m adrs verify --case 22`. Ten models have to fit on five GPUs. Each model takes up space and serves requests using the memory left over. I want to minimize the pressure on the busiest GPU.

![Five GPUs at pressure 8/343. GPU 1 contains models 6 and 2, with total effective size exactly 80 and four credits. The other four rows carry three credits each.](docs/case-22.png)

At a proposed pressure, I can convert each model's traffic into the amount of cache it needs. Add that to the model's size. Now the problem is packing these **effective sizes** into bins of size 80.

Models 6 and 2 take up exactly `62.875 + 17.125 = 80` at pressure `8/343`. To beat my assignment, every GPU would need to come in **strictly below 80** at that same pressure. Maybe you can split the pair and rearrange everything else.

Here is a way to rule that out. Give models 0 through 9 these credits, in order.

```text
model    0  1  2  3  4  5  6  7  8  9
credits  3  1  1  2  1  0  3  3  1  1
```

Every group below 80 carries at most three credits. There are only 52 such groups to check, including the empty one. So five GPUs could carry at most 15 credits. The models have 16. At equality, GPU 1 can take four. That's where the last credit goes.

[Work it out by hand](docs/proof.md) or [read the Lean proof](lean/Optimality.lean). I found certificates of this form for all 50 fixed instances. The assignment needn't be unique.

## Run the search

```sh
python3 -m adrs placement           # solve, validate and prove each optimum by integer search
python3 -m adrs verify --count      # stored assignments, plus a second check by inclusion-exclusion
python3 -m adrs placement --case 22 # inspect the models and the credit bound
```

| Program | Optimal placements | ADRS score, higher is better |
| --- | ---: | ---: |
| Upstream `initial_program.py` | 0/50 | 21.891622105209 |
| Upstream `best_program.py` | 31/50 | 25.718064969213 |
| [My solver](adrs/placement.py) | 50/50 | 26.255971749535 |

The score is one plus the reciprocal of the mean worst pressure over **all** cases. I require every model exactly once, on a valid GPU with room for its cache. The score above is the ceiling for complete valid assignments on this suite. The search itself has a node budget. I wouldn't assume it solves a new instance optimally.

## Check the proof in Lean

The [theorem](lean/Cases.lean) states that in each of the 50 instances the proposed placement meets its pressure bound and no assignment beats it. Lean checks the arithmetic in its kernel. The JSON-to-Lean comparison is separate.

```sh
python3 tools/lean_cases.py
cd lean
lean -o Optimality.olean Optimality.lean
LEAN_PATH=. lean Cases.lean
cd ..
```

Use [Lean via elan](https://lean-lang.org/install/). The toolchain is pinned to 4.36.0. The final line lists `[propext, Quot.sound]`. There is no mathlib dependency.

## Two other systems problems

I also wrote a [transaction scheduler](adrs/scheduling.py) and a [multicast router](adrs/multicast.py). Both come with independent replay code. These are measured results. The optimality proof above applies only to placement.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m adrs all
python -m unittest discover -v
```

| Problem | Upstream initial program | My result |
| --- | ---: | ---: |
| Three transaction workloads, total makespan | 352 | 221 |
| Five Cloudcast transfers, simulated dollars | 1,045.860405 | 622.067793 |

For transactions I used the unconstrained ordering problem. The initial program uses random sampling with seed 42. The three new makespans are 157, 33 and 31. For Cloudcast I used three configurations during development. The two set aside then account for 303.402861 of the new total. The simulation runs locally and never contacts a cloud provider.

Add `--json` to any solver command to inspect every assignment, transaction order or route. [Rebuild the data and run the original evaluators](docs/provenance.md) to check the comparisons, including the distinction between the released benchmark and the paper.

## Sources and license

I used the problems and simulator conventions from [Barbarians at the Gate](https://arxiv.org/abs/2510.06189). The idea of pricing items against all feasible groups goes back to work on [cutting stock](https://doi.org/10.1287/opre.9.6.849). [Apache 2.0](LICENSE) applies to this repository. See [NOTICE](NOTICE) for the upstream credits and changes.
