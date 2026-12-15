import itertools
import random
import unittest
from fractions import Fraction

from adrs.optimality import Model, can_improve, certify, cover_count, validate
from adrs.placement_run import replay, solve


def brute_force(gpus, items):
    """Independent assignment enumeration, with no pruning or symmetry reduction."""
    best = None
    for assignment in itertools.product(range(gpus), repeat=len(items)):
        loads = [Fraction(0)] * gpus
        sizes = [0] * gpus
        for gpu, m in zip(assignment, items, strict=True):
            loads[gpu] += Fraction(m.req_rate, m.slo)
            sizes[gpu] += m.model_size
        if max(sizes) >= 80:
            continue
        value = max(loads[i] / (80 - sizes[i]) for i in range(gpus))
        if best is None or value < best:
            best = value
    return best


class ExactPlacement(unittest.TestCase):
    def test_both_proofs_agree_with_enumeration(self):
        rng = random.Random(317)
        for trial in range(45):
            g = rng.randint(1, 3)
            items = [
                Model(rng.choice([10, 18, 23, 40, 50, 70]), rng.randint(1, 7), rng.randint(2, 9))
                for _ in range(rng.randint(1, 6))
            ]
            with self.subTest(trial=trial):
                best = brute_force(g, items)
                t = best if best is not None else Fraction(100)
                self.assertFalse(can_improve(g, items, t))
                self.assertEqual(cover_count(g, items, t, strict=True), 0)
                self.assertEqual(cover_count(g, items, t, strict=False) > 0, best is not None)
                self.assertEqual(can_improve(g, items, t + Fraction(1, 10**18)), best is not None)

    def test_fresh_small_inputs_against_every_assignment(self):
        rng = random.Random(701)
        for g in (2, 3):
            for trial in range(12):
                items = [
                    Model(rng.randrange(10, 30), rng.randrange(1, 10), rng.randrange(5, 10))
                    for _ in range(2 * g)
                ]
                with self.subTest(gpus=g, trial=trial):
                    groups = solve(g, items)
                    self.assertEqual(validate(g, items, groups), brute_force(g, items))

    def test_missing_or_spurious_gpu(self):
        with self.assertRaisesRegex(ValueError, "GPU or model count"):
            validate(2, [Model(10, 1, 5)], [[0]])

    def test_duplicate_or_omitted_model(self):
        models = [Model(10, 1, 5)] * 2
        for bad in ([[0], [0]], [[1], []], [[False], [1]], [[0, 1]], [[0], [1, 2]]):
            with self.assertRaises(ValueError):
                validate(2, models, bad)

    def test_distinct_models_with_the_same_fields(self):
        self.assertEqual(certify(2, [Model(20, 1, 1)] * 2, [[0], [1]], count=True), Fraction(1, 60))

    def test_equal_is_not_better(self):
        items = [Model(20, 1, 1)] * 3
        optimum = Fraction(1, 20)
        self.assertEqual(certify(2, items, [[0, 2], [1]], count=True), optimum)
        with self.assertRaisesRegex(ValueError, "strictly better"):
            certify(2, items, [[0, 1, 2], []])

    def test_no_cache_is_infeasible(self):
        with self.assertRaisesRegex(ValueError, "free memory"):
            certify(1, [Model(40, 1, 5)] * 2, [[0, 1]])

    def test_public_witnesses_and_fresh_solver(self):
        saved = replay(saved=True)
        fresh = replay()
        self.assertEqual(saved["scores"], fresh["scores"])
        rows = saved["cases"]
        self.assertEqual([r["pressure"] for r in rows], [r["pressure"] for r in fresh["cases"]])
        self.assertEqual(len(rows), 50)
        self.assertEqual(sum(r["pressure"] == r["best_program"] for r in rows), 31)
        self.assertEqual(sum(r["pressure"] == r["initial_program"] for r in rows), 0)
        self.assertEqual(
            saved["scores"]["pressure"], "2002817806752694643403779/76280467767800167563779"
        )
        self.assertEqual(rows[22]["pressure"], "8/343")
        self.assertEqual(rows[22]["best_program"], "9/352")
