"""Validate paths against a fresh link table and replay the Cloudcast cost model.

This implementation uses only the destination and edge sequence from the
router. Prices, capacity, volume and the number of VMs come from the inputs.
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import networkx as nx

DATA = Path(__file__).resolve().parents[1] / "data"
VMS = 2
DOLLARS_PER_VM_HOUR = 0.54
DEV = {"intra_aws", "intra_azure", "inter_agz"}
HELD_OUT = {"intra_gcp", "inter_gaz2"}


def graph():
    network = nx.DiGraph()
    with (DATA / "regions.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            a, b = row["source"], row["destination"]
            speed = float(row["bps_per_vm"]) * VMS / 1e9
            price = float(row["usd_per_gb"])
            if not (math.isfinite(speed) and speed > 0 and math.isfinite(price) and price >= 0):
                raise ValueError("invalid link")
            if a == b or network.has_edge(a, b):
                raise ValueError("unexpected duplicate or self link")
            network.add_edge(a, b, throughput=speed, cost=price)
    return network


def paths(topology, cfg, network):
    """Convert a complete set of simple paths into edge lists without metadata."""
    root, endpoints, count = cfg["source_node"], cfg["dest_nodes"], cfg["num_partitions"]
    if (topology.src, topology.dsts, topology.num_partitions) != (root, endpoints, count):
        raise ValueError("topology does not match request")
    if set(topology.paths) != set(endpoints):
        raise ValueError("destination mismatch")
    routes = {}
    for dst in endpoints:
        pieces = topology.paths[dst]
        if set(pieces) != {str(i) for i in range(count)}:
            raise ValueError("partition mismatch")
        routes[dst] = []
        for i in range(count):
            node, seen = root, {root}
            route = []
            for a, b, _ in pieces[str(i)]:
                if a != node or b in seen or not network.has_edge(a, b):
                    raise ValueError("invalid hop")
                route.append((a, b))
                node = b
                seen.add(b)
            if node != dst:
                raise ValueError("route ends at the wrong region")
            routes[dst].append(route)
    return routes


def cost(routes, cfg, network):
    """Follow the benchmark's sequential flow caps and centisecond billing."""
    parts = defaultdict(set)
    incoming, outgoing = defaultdict(list), defaultdict(list)
    nodes = {}
    for sequences in routes.values():
        for partition, route in enumerate(sequences):
            for edge in route:
                if edge not in parts:
                    a, b = edge
                    nodes[a] = nodes[b] = None
                    outgoing[a].append(edge)
                    incoming[b].append(edge)
                parts[edge].add(partition)
    flow = {e: network.edges[e]["throughput"] for e in parts}
    # The upstream simulator visits each region in edge insertion order.
    # A capped link can affect the next region's flow total.
    for node in nodes:
        provider = node.split(":")[0]
        for links, field in ((incoming[node], "ingress_limit"), (outgoing[node], "egress_limit")):
            limit = VMS * cfg[field][provider]
            if sum(flow[e] for e in links) > limit:
                share = limit * (1 / len(links))
                for e in links:
                    flow[e] = min(flow[e], share)
    volume = cfg["data_vol"] / cfg["num_partitions"]
    time = max(8 * volume * len(parts[e]) / flow[e] for e in parts)
    transfer = sum(volume * len(parts[e]) * network.edges[e]["cost"] for e in parts)
    compute = len(nodes) * VMS * DOLLARS_PER_VM_HOUR * round(time, 2) / 3600
    return {
        "cost": round(transfer + compute, 6),
        "egress": round(transfer, 6),
        "instances": round(compute, 6),
        "seconds": time,
    }


def multicast():
    from .multicast import search_algorithm

    configs = json.loads((DATA / "transfers.json").read_text())
    if set(configs) != DEV | HELD_OUT:
        raise ValueError("expected five transfer configurations")
    network = graph()
    results = {}
    for name, cfg in configs.items():
        answer = search_algorithm(
            cfg["source_node"], cfg["dest_nodes"].copy(), network.copy(), cfg["num_partitions"]
        )
        routes = paths(answer, cfg, network)
        results[name] = {
            "split": "development" if name in DEV else "held out",
            **cost(routes, cfg, network),
            "routes": routes,
        }
    return results
