import itertools
import unittest

from adrs.schedule_run import Workload, scheduling
from adrs.scheduling import TxnGraphEngine, get_best_schedule


class Schedules(unittest.TestCase):
    def test_reads_overlap_and_write_waits(self):
        tasks = Workload(["r-1", "r-1", "w-1"])
        self.assertEqual(tasks.get_opt_seq_cost([0, 1, 2]), 2)
        self.assertEqual(tasks.get_opt_seq_cost([0, 2, 1]), 3)

    def test_leading_and_trailing_idle_steps(self):
        tasks = Workload(["* * w-7", "r-7 * *"])
        self.assertEqual(tasks.get_opt_seq_cost([0, 1]), 6)
        self.assertEqual(tasks.get_opt_seq_cost([1, 0]), 3)

    def test_bad_order(self):
        tasks = Workload(["w-1", "r-1"])
        for order in ([1], [0, 0], [0, 2], [False, 1]):
            with self.assertRaises(ValueError):
                tasks.get_opt_seq_cost(order)

    def test_conflict_graph_matches_event_replay_for_every_order(self):
        tasks = Workload(["r-1 w-3", "w-1 r-1", "r-3 * w-1", "w-1 * *", "r-1 r-3"])
        engine = TxnGraphEngine(tasks)
        costs = []
        for order in itertools.permutations(range(tasks.num_txns)):
            actual = tasks.get_opt_seq_cost(order)
            costs.append(actual)
            self.assertEqual(engine.eval_fb(list(order))[0], actual)
        self.assertLessEqual(engine.exact_lb, min(costs))
        self.assertEqual(get_best_schedule(tasks)[0], min(costs))

    def test_suite(self):
        self.assertEqual(scheduling()["costs"], [157, 33, 31])
