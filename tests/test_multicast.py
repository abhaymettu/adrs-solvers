import unittest

import networkx as nx

from adrs.multicast import BroadCastTopology
from adrs.routing_run import cost, multicast, paths


class Routes(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "source_node": "aws:a",
            "dest_nodes": ["aws:b", "aws:c"],
            "data_vol": 10,
            "num_partitions": 1,
            "ingress_limit": {"aws": 10},
            "egress_limit": {"aws": 5},
        }
        self.graph = nx.DiGraph()
        self.graph.add_edge("aws:a", "aws:b", cost=0.1, throughput=20)
        self.graph.add_edge("aws:b", "aws:c", cost=0.2, throughput=20)
        self.given = BroadCastTopology("aws:a", ["aws:b", "aws:c"], 1)
        # The checker ignores caller-supplied link prices.
        self.first = ["aws:a", "aws:b", {"cost": 0}]
        self.second = ["aws:b", "aws:c", {"cost": 0}]
        self.given.paths = {"aws:b": {"0": [self.first]}, "aws:c": {"0": [self.first, self.second]}}

    def test_shared_copy_billed_once(self):
        actual = cost(paths(self.given, self.cfg, self.graph), self.cfg, self.graph)
        self.assertEqual(actual["egress"], 3)
        self.assertEqual(actual["seconds"], 8)
        self.assertEqual(actual["cost"], 3.0072)

    def test_missing_partition(self):
        self.given.paths["aws:c"].clear()
        with self.assertRaisesRegex(ValueError, "partition"):
            paths(self.given, self.cfg, self.graph)

    def test_disconnected_cycle_wrong_destination(self):
        for invalid in (
            [self.second],
            [self.first],
            [],
            [self.first, self.first],
            [["aws:a", "aws:c", {}]],
        ):
            self.given.paths["aws:c"]["0"] = invalid
            with self.assertRaises(ValueError):
                paths(self.given, self.cfg, self.graph)

    def test_suite(self):
        result = multicast()
        self.assertEqual(
            {k: v["cost"] for k, v in result.items()},
            {
                "inter_agz": 161.363982,
                "inter_gaz2": 161.94,
                "intra_aws": 57.9072,
                "intra_azure": 99.39375,
                "intra_gcp": 141.462861,
            },
        )
        self.assertAlmostEqual(sum(v["cost"] for v in result.values()), 622.067793)
        self.assertAlmostEqual(
            sum(v["cost"] for v in result.values() if v["split"] == "held out"), 303.402861
        )
