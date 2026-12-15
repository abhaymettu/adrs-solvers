import json
import unittest
from fractions import Fraction

from adrs.credits import DATA, certificates, check
from adrs.optimality import Model


class IntegerCertificates(unittest.TestCase):
    def setUp(self):
        case = json.loads((DATA / "placement.json").read_text())[22]
        self.groups = json.loads((DATA / "witnesses.json").read_text())[22]
        self.models = [Model(*row) for row in case["models"]]
        self.values = [3, 1, 1, 2, 1, 0, 3, 3, 1, 1]

    def test_suite(self):
        rows = list(certificates())
        self.assertEqual(len(rows), 50)
        self.assertEqual(sum(row[-1] for row in rows), 4526)
        self.assertEqual(max(row[3]["bound"] for row in rows), 8)
        for _, case, _, prices, _, _ in rows:
            self.assertEqual(sum(prices["values"]), case["gpus"] * prices["bound"] + 1)

    def test_equality_is_the_witness(self):
        t, count = check(5, self.models, self.groups, self.values, 3)
        self.assertEqual((t, count), (Fraction(8, 343), 52))
        weights = [m.model_size + m.load / t for m in self.models]
        self.assertEqual(weights[6] + weights[2], 80)
        self.assertEqual(self.values[6] + self.values[2], 4)
        ones = sorted(w for w, v in zip(weights, self.values) if v == 1)
        threes = sorted(w for w, v in zip(weights, self.values) if v == 3)
        self.assertGreaterEqual(threes[0] + ones[0], 80)
        self.assertGreater(weights[3] + sum(ones[:2]), 80)
        self.assertGreater(sum(ones[:4]), 80)

    def test_cannot_understate_bound_or_raise_a_price(self):
        for bound, prices in ((2, self.values), (3, [4, *self.values[1:]])):
            with self.assertRaisesRegex(ValueError, "feasible group"):
                check(5, self.models, self.groups, prices, bound)

    def test_rejects_no_deficit(self):
        with self.assertRaisesRegex(ValueError, "deficit"):
            check(5, self.models, self.groups, self.values, 4)

    def test_rejects_invalid_credits(self):
        for price in (-1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "nonnegative integers"):
                check(5, self.models, self.groups, [price, *self.values[1:]], 3)

    def test_does_not_trust_the_assignment(self):
        with self.assertRaisesRegex(ValueError, "exactly once"):
            check(5, self.models, self.groups[:-1] + [[2]], self.values, 3)
