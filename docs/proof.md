# An optimal placement in two inequalities

For each model let `s` be its size in GB, `r` its request rate and `d` the latency target used by the benchmark. Write `a = r/d`. For a group of models on one GPU, the benchmark measures

```text
pressure = sum(a) / (80 - sum(s)).
```

Require positive space for cache. Fix a candidate pressure `t > 0`. Then

```text
pressure < t    iff    sum(s + a/t) < 80.
```

The same equivalence holds with equality allowed. Every load is positive, so a nonempty group satisfying either packing inequality already leaves cache space. Effective size depends on the proposed pressure. It isn't the memory occupied by the model weights alone.

## Check case 22 by hand

For `t = 8/343`, the exact effective sizes and one valid assignment are below. Model and GPU indices start at zero.

| Model | Size | Rate | Target | Effective size | Credit | GPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 20 | 6 | 6 | 503/8 | 3 | 2 |
| 1 | 16 | 2 | 7 | 113/4 | 1 | 3 |
| 2 | 11 | 1 | 7 | 137/8 | 1 | 1 |
| 3 | 21 | 3 | 5 | 1869/40 | 2 | 3 |
| 4 | 16 | 4 | 9 | 631/18 | 1 | 4 |
| 5 | 10 | 1 | 9 | 1063/72 | 0 | 2 |
| 6 | 20 | 6 | 6 | 503/8 | 3 | 1 |
| 7 | 27 | 5 | 5 | 559/8 | 3 | 0 |
| 8 | 16 | 1 | 8 | 1367/64 | 1 | 4 |
| 9 | 18 | 1 | 8 | 1495/64 | 1 | 4 |

Every row group fits. GPU 1 has `(6/6 + 1/7) / (80 - 20 - 11) = 8/343`. So the optimal worst pressure is at most that value.

Now try to put at least four credits on one GPU while staying strictly under 80. You can ignore the zero-credit model. Removing it only helps.

1. **With a three-credit model**, the lightest such model and the lightest other positive-credit model weigh `503/8 + 137/8 = 80`. Even that pair is too heavy for a strict improvement.
2. **With a two-credit model and no three**, there is only one two. Add the two lightest ones and you get `1869/40 + 137/8 + 1367/64 > 80`.
3. **With ones alone**, even the four lightest weigh `137/8 + 1367/64 + 1495/64 + 113/4 > 80`.

This exhausts the possibilities. If the worst pressure were smaller, all five GPUs together could carry at most 15 credits. The ten models require 16. Thus the optimal worst pressure is at least `8/343`.

## How I found the credits

For each case, I first found a complete placement. At its worst pressure I enumerated the groups that would strictly improve on that threshold, including the empty group. I gave each model a nonnegative price and solved the linear program

```text
maximize   sum(price[i]) over all models
subject to sum(price[i]) over each allowed group <= 1.
```

If the sum exceeds the number of GPUs, no partition into that many allowed groups exists. Clearing denominators turns the prices into credits, with an integer bound per GPU. This is the dual of the fractional cover by feasible groups. I used the same idea as the pattern formulation of [Gilmore and Gomory](https://doi.org/10.1287/opre.9.6.849). These instances are small enough to list the groups explicitly.

In every saved certificate, the total exceeds the budget by exactly one credit. The largest per-GPU bound is eight. A different optimum of the linear program can give different credits. A failure to find prices would leave the question open. Some packing problems have a gap between fractional and integer covers.

```sh
python -m pip install -r tools/requirements.txt
python tools/find_credits.py > recovered.json
```

The discovery script checks the proposed integers with exact fractions before printing them. The [standalone checker](../adrs/credits.py) needs only the standard library. Try lowering the per-GPU bound in case 22 from three to two. The checker will exhibit the failure by rejecting a feasible group.

## Three ways to reject a better solution

- [Credits](../adrs/credits.py) tests each allowed group against its integer budget. The recursion discards a branch once the next positive weight cannot fit. It counts 4,526 allowed subsets across the suite, counting one empty set per case.
- [Integer search](../adrs/optimality.py) clears denominators, subtracts one unit from every capacity to enforce strictness and tries to assign every model. Bins with equal free space are interchangeable.
- [Inclusion-exclusion](../adrs/optimality.py) compares the original numerator directly against the free space for every subset. Let `A(S)` count feasible groups contained in set `S`. The sum of `(-1)^(n-|S|) A(S)^g` over all subsets counts ordered covers of all `n` items by `g` feasible groups. A model appearing twice can be removed from one group without hurting feasibility. Thus a positive count implies a partition. The count is zero for strict improvement and positive at equality.

## The formal statement

[Optimality.lean](../lean/Optimality.lean) uses demand units of 1/2520. The checker requires every latency target to divide 2520. A threshold `p/q` gives integer weight `2520 p s + q (2520/d) r`. A strictly better group uses at most `80 × 2520 × p - 1` units.

The theorem `one_bin` bounds the credits on any one GPU by a knapsack recurrence. The theorem `conserve` says that summing credits over a valid assignment counts each item once. The theorem `sound` combines them and rewrites the weight inequality as a comparison of demand against remaining cache space.

[Cases.lean](../lean/Cases.lean) contains 50 concrete instances with distinct model IDs within each case. `decide +kernel` checks each certificate. The final theorem quantifies over all assignments of the models in each instance to in-range GPU labels.

Lean checks these finite inputs. Python separately checks that the table matches the JSON, that the JSON matches the pinned benchmark and that the computed score follows from the placements. Neither the upstream generator nor the optimizer is part of the formal proof.
