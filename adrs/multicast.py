"""Route partitions of one data transfer to multiple regions.

Build candidate trees with directed Steiner search. Allocate partitions
across them and adjust branches whose throughput limits the transfer.
The surrogate ranks proposals. A separate simulator computes the bill.

Adapted for UCB-ADRS Cloudcast. The topology interface is simplified and
the profile loader and scoring code are separate. See NOTICE.
"""

import math
import random
from collections import defaultdict, deque
from collections.abc import Sequence

import networkx as nx
import numpy as np

# ---------------------------------------------------------------------------
# Constants (physics from simulator.py and 1-VM profile medians)
# ---------------------------------------------------------------------------
_REF_TPUT_1VM = {
    "aws": 4.986400,
    "azure": 14.669739,
    "gcp": 22.946818,
}
_REF_TPUT_1VM_MAX = 33.673404

_BASE_INGRESS_LIMIT = {"aws": 10.0, "gcp": 16.0, "azure": 16.0}
_BASE_EGRESS_LIMIT = {"aws": 5.0, "gcp": 7.0, "azure": 16.0}
_DEFAULT_INGRESS = 16.0
_DEFAULT_EGRESS = 10.0

# Exact unit-cost instance coefficient: (0.54 $/hr / 3600 s/hr) * 8 Gbit/GB = 0.0012
_INSTANCE_UNIT_COEFF = (0.54 / 3600.0) * 8.0

_EPS_COST = 1e-9
_EPS_HOP = 1e-8
_EPS_TPUT = 1e-10
_EXACT_DW_MAX_K = 10
_EXACT_DW_WORK_CAP = 6_000_000
_INF = float("inf")

_POOL_CAP = 144
_TABU_ITERS = 160
_TABU_TENURE = 4
_TARGET_FRACS = (0.95, 0.90, 0.85, 0.80)


# ---------------------------------------------------------------------------
# 1. GraphContext & Robust Multi-Provider num_vms Inference
# ---------------------------------------------------------------------------
def infer_num_vms(G: nx.DiGraph) -> float:
    """Infer effective num_vms scaling baked into G edge throughputs."""
    intra_t: dict[str, list[float]] = {"aws": [], "azure": [], "gcp": []}
    all_t: list[float] = []

    for u, v, data in G.edges(data=True):
        if u == v:
            continue
        t = data.get("throughput")
        if t is None:
            continue
        tf = float(t)
        if not (math.isfinite(tf) and tf > 0.0):
            continue
        all_t.append(tf)
        pu = u.split(":")[0] if ":" in u else ""
        pv = v.split(":")[0] if ":" in v else ""
        if pu == pv and pu in intra_t:
            intra_t[pu].append(tf)

    prov_ests: list[float] = []
    for p in ("aws", "azure", "gcp"):
        vals = intra_t[p]
        if len(vals) >= 5:
            prov_ests.append(float(np.median(vals)) / _REF_TPUT_1VM[p])

    if not prov_ests:
        for p in ("aws", "azure", "gcp"):
            vals = intra_t[p]
            if vals:
                prov_ests.append(float(np.median(vals)) / _REF_TPUT_1VM[p])

    if prov_ests:
        raw_est = float(np.median(prov_ests))
    elif all_t:
        raw_est = float(max(all_t)) / _REF_TPUT_1VM_MAX
    else:
        return 1.0

    est = max(1.0, raw_est)
    nearest = max(1, int(round(est)))
    if abs(est - nearest) <= 0.12 * nearest:
        return float(nearest)
    return est


class GraphContext:
    """Deterministic integer-indexed graph view, provider caps, and APSP."""

    def __init__(self, src: str, dsts: Sequence[str], G: nx.DiGraph, num_partitions: int):
        self.src_name = src
        self.dst_names = list(dsts)
        self.G = G
        self.P = int(num_partitions)

        self.nodes: list[str] = sorted(G.nodes())
        self.n: int = len(self.nodes)
        self.node_to_idx: dict[str, int] = {node: i for i, node in enumerate(self.nodes)}
        self.src: int = self.node_to_idx[src]

        self.dst_ids_all: list[int] = [self.node_to_idx[d] for d in self.dst_names]
        unique_dsts: list[int] = []
        seen_d: set[int] = set()
        for di in self.dst_ids_all:
            if di != self.src and di not in seen_d:
                seen_d.add(di)
                unique_dsts.append(di)
        self.dsts: list[int] = unique_dsts
        self.dst_set: set[int] = set(self.dsts)
        self.term_set: set[int] = self.dst_set | {self.src}
        self.k: int = len(self.dsts)

        n = self.n
        cost = np.full((n, n), np.inf, dtype=np.float64)
        tput = np.zeros((n, n), dtype=np.float64)

        for u, v, data in G.edges(data=True):
            if u == v:
                continue
            c = data.get("cost")
            t = data.get("throughput")
            if c is None or t is None:
                continue
            cf = float(c)
            tf = float(t)
            if not (math.isfinite(cf) and cf >= 0.0 and math.isfinite(tf) and tf > 0.0):
                continue
            ui = self.node_to_idx[u]
            vi = self.node_to_idx[v]
            if vi == self.src:
                continue
            cost[ui, vi] = cf
            tput[ui, vi] = tf

        self.cost = cost
        self.tput = tput
        self.cost_l: list[list[float]] = cost.tolist()
        self.tput_l: list[list[float]] = tput.tolist()

        self.nvm: float = infer_num_vms(G)
        self.provs: list[str] = [
            node.split(":")[0] if ":" in node else "default" for node in self.nodes
        ]
        self.ing = np.array(
            [_BASE_INGRESS_LIMIT.get(p, _DEFAULT_INGRESS) * self.nvm for p in self.provs],
            dtype=np.float64,
        )
        self.egr = np.array(
            [_BASE_EGRESS_LIMIT.get(p, _DEFAULT_EGRESS) * self.nvm for p in self.provs],
            dtype=np.float64,
        )
        self.ing_l: list[float] = self.ing.tolist()
        self.egr_l: list[float] = self.egr.tolist()

        self.prov_nodes: dict[str, list[int]] = {}
        for u, p in enumerate(self.provs):
            self.prov_nodes.setdefault(p, []).append(u)

        self.dst_out_rank: list[tuple[float, float]] = []
        if self.dsts:
            dst_arr = np.array(self.dsts, dtype=np.int32)
            for u in range(n):
                row = self.cost[u, dst_arr]
                valid = row[np.isfinite(row)]
                if valid.size:
                    s_val = np.sort(valid)
                    top2 = float(np.mean(s_val[: min(2, s_val.size)]))
                    self.dst_out_rank.append((top2, float(np.mean(valid))))
                else:
                    self.dst_out_rank.append((_INF, _INF))
        else:
            self.dst_out_rank = [(_INF, _INF)] * n

        self.dist, self.nxt = compute_apsp(self.cost, self.tput, self.src)
        self._peer_cache: dict[tuple[int, int, tuple[int, ...], float], list[int]] = {}

    def find_peer_relays(
        self,
        parent: int,
        children: tuple[int, ...],
        tol: float = _EPS_COST,
        allow_terminals: bool = False,
    ) -> list[int]:
        """Find candidate relays h connecting parent -> h -> children within tol of min cost."""
        key = (parent, int(allow_terminals), children, round(tol, 9))
        cached = self._peer_cache.get(key)
        if cached is not None:
            return cached

        cost_l = self.cost_l
        tput_l = self.tput_l
        p_cost = cost_l[parent]
        p_tput = tput_l[parent]
        eg_lim = self.egr_l
        in_lim = self.ing_l
        term_set = self.term_set
        child_set = set(children)
        deg_c = max(1, len(children))

        best_c = _INF
        raw: list[tuple[float, float, int]] = []
        for h in range(self.n):
            if h == self.src or h == parent or h in child_set:
                continue
            if not allow_terminals and h in term_set:
                continue
            c_in = p_cost[h]
            if not math.isfinite(c_in):
                continue
            total_c = c_in
            h_cost = cost_l[h]
            h_tput = tput_l[h]
            min_tp = min(p_tput[h], in_lim[h])
            eg_share = eg_lim[h] / deg_c
            ok = True
            for c in children:
                cc = h_cost[c]
                if not math.isfinite(cc):
                    ok = False
                    break
                total_c += cc
                ct = h_tput[c]
                eff_tp = ct if ct < eg_share else eg_share
                if eff_tp < min_tp:
                    min_tp = eff_tp
            if not ok:
                continue
            if total_c < best_c:
                best_c = total_c
            raw.append((total_c, min_tp, h))

        cutoff = best_c + tol
        scored = [
            (round(total_c, 9), -min_tp, h) for total_c, min_tp, h in raw if total_c <= cutoff
        ]
        scored.sort()
        res = [h for _, _, h in scored]
        self._peer_cache[key] = res
        return res


# ---------------------------------------------------------------------------
# 2. APSP, Chu-Liu/Edmonds MSA, and Dual-Mode Directed Steiner Arborescence
# ---------------------------------------------------------------------------
def compute_apsp(
    weight_mat: np.ndarray,
    tput_mat: np.ndarray,
    src_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Floyd-Warshall APSP with exact cost primary key and hop/tput tie-breaks."""
    n = weight_mat.shape[0]
    work = weight_mat.copy()
    work[:, src_idx] = np.inf
    np.fill_diagonal(work, np.inf)

    valid = np.isfinite(work) & (tput_mat > 0.0)
    dist = np.full((n, n), np.inf, dtype=np.float64)
    dist[valid] = work[valid] + _EPS_HOP + _EPS_TPUT / (tput_mat[valid] + 0.1)

    nxt = np.full((n, n), -1, dtype=np.int32)
    rows, cols = np.where(valid)
    nxt[rows, cols] = cols.astype(np.int32)
    np.fill_diagonal(dist, 0.0)
    np.fill_diagonal(nxt, np.arange(n, dtype=np.int32))

    for mid in range(n):
        if mid == src_idx:
            continue
        cand = dist[:, mid : mid + 1] + dist[mid : mid + 1, :]
        better = cand < (dist - 1e-15)
        if np.any(better):
            dist = np.where(better, cand, dist)
            nxt = np.where(better, nxt[:, mid : mid + 1], nxt)

    return dist, nxt


def reconstruct_apsp_edges(u: int, v: int, nxt: np.ndarray) -> list[tuple[int, int]]:
    """Expand shortest path u -> v from Floyd-Warshall next-hop matrix."""
    if u == v:
        return []
    edges: list[tuple[int, int]] = []
    cur = int(u)
    steps = 0
    limit = nxt.shape[0] + 1
    while cur != v:
        nv = int(nxt[cur, v])
        if nv < 0 or steps > limit:
            raise ValueError(f"Disconnected APSP path from {u} to {v}")
        edges.append((cur, nv))
        cur = nv
        steps += 1
    return edges


def chu_liu_edmonds_msa(W: np.ndarray, root: int) -> list[tuple[int, int]]:
    """Exact Chu-Liu / Edmonds minimum spanning arborescence rooted at `root`."""
    n = W.shape[0]
    if n <= 1:
        return []

    work = W.copy()
    np.fill_diagonal(work, np.inf)
    work[:, root] = np.inf

    in_parent = np.full(n, -1, dtype=np.int32)
    in_cost = np.zeros(n, dtype=np.float64)
    for v in range(n):
        if v == root:
            continue
        col = work[:, v]
        u = int(np.argmin(col))
        c = float(col[u])
        if not math.isfinite(c):
            raise ValueError(f"No incoming edge to node {v} in MSA")
        in_parent[v] = u
        in_cost[v] = c

    vis = np.full(n, -1, dtype=np.int32)
    comp = np.full(n, -1, dtype=np.int32)
    comp_cnt = 0

    for v in range(n):
        cur = v
        while cur != root and vis[cur] == -1 and comp[cur] == -1:
            vis[cur] = v
            cur = int(in_parent[cur])
        if cur != root and vis[cur] == v:
            node = cur
            while comp[node] == -1:
                comp[node] = comp_cnt
                node = int(in_parent[node])
            comp_cnt += 1

    if comp_cnt == 0:
        return [(int(in_parent[v]), v) for v in range(n) if v != root]

    for v in range(n):
        if comp[v] == -1:
            comp[v] = comp_cnt
            comp_cnt += 1

    new_root = int(comp[root])
    W_new = np.full((comp_cnt, comp_cnt), np.inf, dtype=np.float64)
    best_orig_u = np.full((comp_cnt, comp_cnt), -1, dtype=np.int32)
    best_orig_v = np.full((comp_cnt, comp_cnt), -1, dtype=np.int32)

    for u in range(n):
        cu = int(comp[u])
        for v in range(n):
            if v == root:
                continue
            cv = int(comp[v])
            if cu == cv:
                continue
            w = float(work[u, v])
            if not math.isfinite(w):
                continue
            red = w - float(in_cost[v])
            if red < W_new[cu, cv] - 1e-15:
                W_new[cu, cv] = red
                best_orig_u[cu, cv] = u
                best_orig_v[cu, cv] = v

    sub_edges = chu_liu_edmonds_msa(W_new, new_root)
    parent = in_parent.copy()
    for cu, cv in sub_edges:
        u_orig = int(best_orig_u[cu, cv])
        v_orig = int(best_orig_v[cu, cv])
        parent[v_orig] = u_orig

    return [(int(parent[v]), v) for v in range(n) if v != root]


def extract_clean_arborescence(
    src_idx: int,
    dst_set: set[int],
    raw_edges: Sequence[tuple[int, int]],
    weight_mat: np.ndarray,
    tput_mat: np.ndarray,
) -> dict[int, int]:
    """Extract a cycle-free, leaf-pruned minimum-weight arborescence from raw_edges."""
    adj: dict[int, list[int]] = defaultdict(list)
    unique_edges: set[tuple[int, int]] = set()
    for u, v in raw_edges:
        if u == v or v == src_idx:
            continue
        if (
            (u, v) not in unique_edges
            and math.isfinite(float(weight_mat[u, v]))
            and tput_mat[u, v] > 0.0
        ):
            unique_edges.add((u, v))
            adj[u].append(v)

    reachable: set[int] = {src_idx}
    q = deque([src_idx])
    while q:
        cur = q.popleft()
        for nb in sorted(adj.get(cur, [])):
            if nb not in reachable:
                reachable.add(nb)
                q.append(nb)

    if not dst_set.issubset(reachable):
        raise ValueError("Not all destinations reachable in extracted subgraph")

    nodes_sub = sorted(reachable)
    local_idx = {node: i for i, node in enumerate(nodes_sub)}
    m = len(nodes_sub)
    W_sub = np.full((m, m), np.inf, dtype=np.float64)
    for u, v in unique_edges:
        if u in local_idx and v in local_idx and v != src_idx:
            ui = local_idx[u]
            vi = local_idx[v]
            W_sub[ui, vi] = (
                float(weight_mat[u, v]) + _EPS_HOP + _EPS_TPUT / (float(tput_mat[u, v]) + 0.1)
            )

    msa_edges = chu_liu_edmonds_msa(W_sub, local_idx[src_idx])
    parent_map: dict[int, int] = {}
    out_deg: dict[int, int] = defaultdict(int)
    for ui, vi in msa_edges:
        u = nodes_sub[ui]
        v = nodes_sub[vi]
        parent_map[v] = u
        out_deg[u] += 1

    leaf_q = deque(sorted(v for v in parent_map if v not in dst_set and out_deg[v] == 0))
    while leaf_q:
        v = leaf_q.popleft()
        if v not in parent_map or v in dst_set or out_deg[v] > 0:
            continue
        p = parent_map.pop(v)
        out_deg[p] -= 1
        if p != src_idx and p not in dst_set and out_deg[p] == 0:
            leaf_q.append(p)

    return parent_map


def prune_tree(parent: dict[int, int], src_idx: int, dst_set: set[int]) -> dict[int, int]:
    kept: dict[int, int] = {}
    for d in dst_set:
        cur = d
        while cur != src_idx and cur not in kept:
            par = parent[cur]
            kept[cur] = par
            cur = par
    return kept


def tree_valid(
    parent: dict[int, int], src_idx: int, dsts: Sequence[int], cost_l: list[list[float]], n: int
) -> bool:
    for d in dsts:
        cur = d
        steps = 0
        while cur != src_idx:
            p = parent.get(cur)
            if p is None or not math.isfinite(cost_l[p][cur]):
                return False
            cur = p
            steps += 1
            if steps > n:
                return False
    return True


def tree_weight_sum(parent_map: dict[int, int], weight_mat: np.ndarray) -> float:
    return float(sum(float(weight_mat[u, v]) for v, u in parent_map.items()))


def _children_map(parent_map: dict[int, int]) -> dict[int, list[int]]:
    ch: dict[int, list[int]] = defaultdict(list)
    for v, u in parent_map.items():
        ch[u].append(v)
    return ch


def _subtree_nodes(root: int, ch_map: dict[int, list[int]]) -> set[int]:
    sub: set[int] = {root}
    stack = [root]
    while stack:
        cur = stack.pop()
        for nb in ch_map.get(cur, ()):
            if nb not in sub:
                sub.add(nb)
                stack.append(nb)
    return sub


def is_descendant(parent: dict[int, int], src_idx: int, node: int, maybe_ancestor: int) -> bool:
    cur = node
    steps = 0
    limit = len(parent) + 2
    while cur != src_idx and steps < limit:
        if cur == maybe_ancestor:
            return True
        cur = parent.get(cur, src_idx)
        steps += 1
    return cur == maybe_ancestor


_SUBMASK_CACHE: dict[int, list[tuple[np.ndarray, np.ndarray] | None]] = {}


def _get_submasks(k: int) -> list[tuple[np.ndarray, np.ndarray] | None]:
    tab = _SUBMASK_CACHE.get(k)
    if tab is None:
        full = (1 << k) - 1
        tab = [None] * (full + 1)
        for mask in range(1, full + 1):
            if (mask & (mask - 1)) == 0:
                continue
            lsb = mask & -mask
            rem = mask ^ lsb
            subs: list[int] = []
            s = rem
            while s > 0:
                subs.append(mask ^ s)
                s = (s - 1) & rem
            arr = np.array(subs, dtype=np.int32)
            tab[mask] = (arr, mask ^ arr)
        _SUBMASK_CACHE[k] = tab
    return tab


def solve_dsa_dreyfus_wagner(
    src_idx: int,
    dst_indices: Sequence[int],
    dist: np.ndarray,
    nxt: np.ndarray,
    weight_mat: np.ndarray,
    tput_mat: np.ndarray,
    cand_nodes: Sequence[int] | None = None,
) -> dict[int, int]:
    """Exact vectorized NumPy Dreyfus-Wagner Directed Steiner Arborescence."""
    k = len(dst_indices)
    if k == 0:
        return {}
    if k == 1:
        edges = reconstruct_apsp_edges(src_idx, dst_indices[0], nxt)
        return extract_clean_arborescence(src_idx, {dst_indices[0]}, edges, weight_mat, tput_mat)

    if cand_nodes is None:
        n = dist.shape[0]
        D_use = dist
        global_map = None
        src_l = src_idx
        dst_l = list(dst_indices)
    else:
        global_map = list(cand_nodes)
        pos = {u: i for i, u in enumerate(global_map)}
        n = len(global_map)
        idx_arr = np.array(global_map, dtype=np.int32)
        D_use = dist[np.ix_(idx_arr, idx_arr)]
        src_l = pos[src_idx]
        dst_l = [pos[d] for d in dst_indices]

    num_masks = 1 << k
    full_mask = num_masks - 1
    dp = np.full((num_masks, n), np.inf, dtype=np.float64)
    split_sub = np.full((num_masks, n), -1, dtype=np.int32)
    ext_node = np.full((num_masks, n), -1, dtype=np.int32)
    node_arange = np.arange(n, dtype=np.int32)
    sub_tab = _get_submasks(k)

    for i, d_idx in enumerate(dst_l):
        dp[1 << i] = D_use[:, d_idx]

    for mask in range(1, num_masks):
        if (mask & (mask - 1)) == 0:
            continue
        subs_arr, comps_arr = sub_tab[mask]
        sums = dp[subs_arr] + dp[comps_arr]
        best_pos = np.argmin(sums, axis=0)
        g = sums[best_pos, node_arange]
        split_sub[mask] = subs_arr[best_pos]

        if mask == full_mask:
            cand_src = D_use[src_l] + g
            best_v = int(np.argmin(cand_src))
            dp[mask, src_l] = cand_src[best_v]
            ext_node[mask, src_l] = best_v
        else:
            cand = D_use + g[None, :]
            best_v_arr = np.argmin(cand, axis=1)
            dp[mask] = cand[node_arange, best_v_arr]
            ext_node[mask] = best_v_arr

    raw_edges: list[tuple[int, int]] = []
    stack: list[tuple[int, int]] = [(full_mask, src_l)]
    while stack:
        mask, u_l = stack.pop()
        u_g = u_l if global_map is None else global_map[u_l]
        if (mask & (mask - 1)) == 0:
            bit_idx = mask.bit_length() - 1
            raw_edges.extend(reconstruct_apsp_edges(u_g, dst_indices[bit_idx], nxt))
            continue
        v_l = int(ext_node[mask, u_l])
        if v_l < 0:
            v_l = u_l
        v_g = v_l if global_map is None else global_map[v_l]
        if v_g != u_g:
            raw_edges.extend(reconstruct_apsp_edges(u_g, v_g, nxt))
        sub = int(split_sub[mask, v_l])
        stack.append((sub, v_l))
        stack.append((mask ^ sub, v_l))

    return extract_clean_arborescence(src_idx, set(dst_indices), raw_edges, weight_mat, tput_mat)


def _msa_expanded_subset(
    src_idx: int,
    dst_set: set[int],
    subset_nodes: Sequence[int],
    dist: np.ndarray,
    nxt: np.ndarray,
    weight_mat: np.ndarray,
    tput_mat: np.ndarray,
    memo: dict[frozenset, tuple[dict[int, int], float, float] | None] | None = None,
) -> tuple[dict[int, int], float, float] | None:
    """Compute metric-closure MSA on subset_nodes, expand shortest paths, and prune."""
    key = frozenset(subset_nodes) if memo is not None else None
    if memo is not None and key in memo:
        return memo[key]

    idx_arr = np.array(subset_nodes, dtype=np.int32)
    W_sub = dist[np.ix_(idx_arr, idx_arr)]
    root_local = subset_nodes.index(src_idx)
    try:
        msa_edges = chu_liu_edmonds_msa(W_sub, root_local)
        raw_edges: list[tuple[int, int]] = []
        for ui, vi in msa_edges:
            raw_edges.extend(reconstruct_apsp_edges(subset_nodes[ui], subset_nodes[vi], nxt))
        pmap = extract_clean_arborescence(src_idx, dst_set, raw_edges, weight_mat, tput_mat)
    except ValueError:
        if memo is not None and key is not None:
            memo[key] = None
        return None
    wsum = tree_weight_sum(pmap, weight_mat)
    tie = len(pmap) * _EPS_HOP + sum(
        _EPS_TPUT / (float(tput_mat[u, v]) + 0.1) for v, u in pmap.items()
    )
    res = (pmap, wsum, tie)
    if memo is not None and key is not None:
        memo[key] = res
    return res


def _select_candidate_steiner_hubs(
    src_idx: int,
    dst_indices: Sequence[int],
    dist: np.ndarray,
    tput_mat: np.ndarray,
    egress_limits: np.ndarray,
    max_candidates: int = 24,
) -> list[int]:
    """Discover high-value non-terminal Steiner relays (sparse-graph safe)."""
    n = dist.shape[0]
    term_set = {src_idx} | set(dst_indices)
    non_term = [v for v in range(n) if v not in term_set]
    if not non_term:
        return []

    term_list = sorted(term_set)
    dst_arr = np.array(dst_indices, dtype=np.int32)
    base_in = np.empty(len(dst_indices), dtype=np.float64)
    for i, d in enumerate(dst_indices):
        best = _INF
        for u in term_list:
            if u != d and dist[u, d] < best:
                best = float(dist[u, d])
        base_in[i] = best

    profile_best: dict[tuple, tuple[tuple[float, float, int], int]] = {}
    for h in non_term:
        if not math.isfinite(float(dist[src_idx, h])):
            continue
        to_dsts = dist[h, dst_arr]
        finite_mask = np.isfinite(to_dsts)
        if not np.any(finite_mask):
            continue
        key = (
            round(float(dist[src_idx, h]), 4),
            tuple(round(float(x), 4) if math.isfinite(float(x)) else -1.0 for x in to_dsts),
        )
        t_vals = tput_mat[h, dst_arr[finite_mask]]
        med_tput = float(np.median(t_vals)) if t_vals.size > 0 else 0.0
        score = (float(egress_limits[h]), med_tput, -h)
        prev = profile_best.get(key)
        if prev is None or score > prev[0]:
            profile_best[key] = (score, h)

    dedup_hubs = [item[1] for item in profile_best.values()]
    if not dedup_hubs:
        return []

    star_scores: list[tuple[float, int]] = []
    cluster_scores: list[tuple[float, int]] = []
    for h in dedup_hubs:
        to_dsts = dist[h, dst_arr]
        fmask = np.isfinite(to_dsts) & np.isfinite(base_in)
        savings = (
            float(np.sum(np.maximum(0.0, base_in[fmask] - to_dsts[fmask])))
            if np.any(fmask)
            else 0.0
        )
        src_enter = float(dist[src_idx, h])
        col_finite = dist[:, h]
        col_finite = col_finite[np.isfinite(col_finite) & (col_finite > 0.0)]
        low_enter = (
            min(src_enter, float(np.percentile(col_finite, 20)))
            if col_finite.size > 0
            else src_enter
        )
        star_scores.append((savings - src_enter, h))
        cluster_scores.append((savings - low_enter, h))

    star_scores.sort(key=lambda x: (-x[0], x[1]))
    cluster_scores.sort(key=lambda x: (-x[0], x[1]))

    selected: list[int] = []
    seen: set[int] = set()

    def _add(h_id: int) -> None:
        if h_id not in seen and len(selected) < max_candidates:
            seen.add(h_id)
            selected.append(h_id)

    for _, h in star_scores[:10]:
        _add(h)
    for _, h in cluster_scores[:10]:
        _add(h)

    cluster_rank = {h: s for s, h in cluster_scores}
    for d in dst_indices:
        reach_h = [h for h in dedup_hubs if math.isfinite(float(dist[h, d]))]
        if not reach_h:
            continue
        min_d = min(float(dist[h, d]) for h in reach_h)
        best_h = max(
            (h for h in reach_h if float(dist[h, d]) <= min_d + 1e-5),
            key=lambda h: (cluster_rank.get(h, -1e9), float(egress_limits[h]), -h),
        )
        _add(best_h)

    return selected


def solve_dsa_poly(
    ctx: GraphContext,
    dist: np.ndarray,
    nxt: np.ndarray,
    weight_mat: np.ndarray,
    max_hub_rounds: int = 6,
    max_candidates: int = 24,
) -> dict[int, int]:
    """Polynomial-time Directed Steiner Arborescence for |dsts| > 10 (wide fan-out)."""
    src_idx = ctx.src
    dst_indices = ctx.dsts
    dst_set = ctx.dst_set
    base_nodes = [src_idx] + sorted(dst_set)
    memo: dict[frozenset, tuple[dict[int, int], float, float] | None] = {}

    base_res = _msa_expanded_subset(
        src_idx, dst_set, base_nodes, dist, nxt, weight_mat, ctx.tput, memo
    )
    if base_res is None:
        return _shortest_path_fallback(ctx, nxt)
    best_tree, best_w, best_tie = base_res

    cand_hubs = _select_candidate_steiner_hubs(
        src_idx, dst_indices, dist, ctx.tput, ctx.egr, max_candidates=max_candidates
    )
    if not cand_hubs:
        return best_tree

    def _run_hub_pass(init_hubs: list[int]) -> tuple[dict[int, int], float, float]:
        active = list(init_hubs)
        res0 = _msa_expanded_subset(
            src_idx, dst_set, base_nodes + active, dist, nxt, weight_mat, ctx.tput, memo
        )
        if res0 is None:
            return best_tree, best_w, best_tie
        cur_t, cur_w, cur_tie = res0

        for _ in range(max_hub_rounds):
            best_h: int | None = None
            cand_t, cand_w, cand_tie = cur_t, cur_w, cur_tie
            for h in cand_hubs:
                if h in active:
                    continue
                res = _msa_expanded_subset(
                    src_idx,
                    dst_set,
                    base_nodes + active + [h],
                    dist,
                    nxt,
                    weight_mat,
                    ctx.tput,
                    memo,
                )
                if res is None:
                    continue
                pmap, wsum, tie = res
                if wsum < cand_w - _EPS_COST or (
                    abs(wsum - cand_w) <= _EPS_COST and tie < cand_tie - 1e-13
                ):
                    best_h = h
                    cand_t, cand_w, cand_tie = pmap, wsum, tie
            if best_h is None or cand_w >= cur_w - _EPS_COST:
                break
            active.append(best_h)
            cur_t, cur_w, cur_tie = cand_t, cand_w, cand_tie

        if len(active) >= 1:
            improved = True
            while improved and active:
                improved = False
                for idx_h in range(len(active)):
                    trial = active[:idx_h] + active[idx_h + 1 :]
                    res = _msa_expanded_subset(
                        src_idx, dst_set, base_nodes + trial, dist, nxt, weight_mat, ctx.tput, memo
                    )
                    if res is None:
                        continue
                    pmap, wsum, tie = res
                    if wsum < cur_w - _EPS_COST or (
                        abs(wsum - cur_w) <= _EPS_COST and len(pmap) < len(cur_t)
                    ):
                        active = trial
                        cur_t, cur_w, cur_tie = pmap, wsum, tie
                        improved = True
                        break

        if active:
            for idx_h in range(len(active)):
                for alt_h in cand_hubs[:12]:
                    if alt_h in active:
                        continue
                    trial = active[:idx_h] + [alt_h] + active[idx_h + 1 :]
                    res = _msa_expanded_subset(
                        src_idx, dst_set, base_nodes + trial, dist, nxt, weight_mat, ctx.tput, memo
                    )
                    if res is None:
                        continue
                    pmap, wsum, tie = res
                    if wsum < cur_w - _EPS_COST:
                        active[idx_h] = alt_h
                        cur_t, cur_w, cur_tie = pmap, wsum, tie

        return cur_t, cur_w, cur_tie

    t_a, w_a, tie_a = _run_hub_pass([])
    if w_a < best_w - _EPS_COST or (abs(w_a - best_w) <= _EPS_COST and tie_a < best_tie):
        best_tree, best_w, best_tie = t_a, w_a, tie_a

    # Pass B (exact-lns multi-provider synergy seed)
    prov_seeds: list[int] = []
    for prov in sorted(ctx.prov_nodes.keys()):
        p_cands = [
            u
            for u in ctx.prov_nodes[prov]
            if u not in ctx.term_set and math.isfinite(float(dist[src_idx, u]))
        ]
        if p_cands:
            p_cands.sort(key=lambda u: (ctx.dst_out_rank[u], -ctx.egr_l[u], u))
            prov_seeds.append(p_cands[0])
    if len(prov_seeds) >= 2:
        t_b, w_b, tie_b = _run_hub_pass(prov_seeds)
        if w_b < best_w - _EPS_COST or (abs(w_b - best_w) <= _EPS_COST and tie_b < best_tie):
            best_tree, best_w, best_tie = t_b, w_b, tie_b

    return best_tree


def solve_dsa(
    ctx: GraphContext,
    dist: np.ndarray,
    nxt: np.ndarray,
    weight_mat: np.ndarray,
    fast_poly: bool = False,
) -> dict[int, int]:
    """Dispatch exact DW when k <= 10 and work fits comfortably in Tier 1, else poly DSA."""
    use_dw = (ctx.k <= _EXACT_DW_MAX_K) and ((3**ctx.k) * ctx.n <= _EXACT_DW_WORK_CAP)
    if use_dw and not fast_poly:
        try:
            return solve_dsa_dreyfus_wagner(ctx.src, ctx.dsts, dist, nxt, weight_mat, ctx.tput)
        except ValueError:
            pass
    if fast_poly:
        return solve_dsa_poly(ctx, dist, nxt, weight_mat, max_hub_rounds=3, max_candidates=12)
    return solve_dsa_poly(ctx, dist, nxt, weight_mat)


def _shortest_path_fallback(ctx: GraphContext, nxt: np.ndarray) -> dict[int, int]:
    raw_edges: list[tuple[int, int]] = []
    for d in ctx.dsts:
        raw_edges.extend(reconstruct_apsp_edges(ctx.src, d, nxt))
    return extract_clean_arborescence(ctx.src, ctx.dst_set, raw_edges, ctx.cost, ctx.tput)


# ---------------------------------------------------------------------------
# 3. Tree Column Representation & Cached ExactPhysicsEvaluator
# ---------------------------------------------------------------------------
class TreeCol:
    __slots__ = ("par", "edges", "edge_set", "cost", "key", "paths")

    def __init__(self, ctx: GraphContext, par: dict[int, int]):
        self.par = dict(par)
        self.edges = tuple(sorted((u, v) for v, u in self.par.items()))
        self.edge_set = frozenset(self.edges)
        cost_l = ctx.cost_l
        self.cost = float(sum(cost_l[u][v] for u, v in self.edges))
        self.key = self.edges
        paths: dict[int, tuple[int, ...]] = {}
        src = ctx.src
        for d in ctx.dsts:
            seq = [d]
            cur = d
            while cur != src:
                cur = self.par[cur]
                seq.append(cur)
            seq.reverse()
            paths[d] = tuple(seq)
        self.paths = paths


class ExactPhysicsEvaluator:
    """Exact data_vol-invariant mirror of BCSimulator with column-alloc memoization."""

    def __init__(self, ctx: GraphContext, init_trees: Sequence[dict[int, int]] = ()):
        self.ctx = ctx
        self.P = ctx.P
        self.pool: list[TreeCol] = []
        self.keys: dict[tuple[tuple[int, int], ...], int] = {}
        self.cache: dict[tuple[tuple[int, int], ...], tuple[float, float, float]] = {}
        self.tcache: dict[tuple[tuple[int, int], ...], tuple[float, float, tuple[float, ...]]] = {}
        self.eval_work: int = 0
        for par in init_trees:
            self.add_tree(par)

    def add_tree(self, par: dict[int, int] | None, cap: int | None = None) -> int | None:
        if par is None:
            return None
        ctx = self.ctx
        if not tree_valid(par, ctx.src, ctx.dsts, ctx.cost_l, ctx.n):
            return None
        pruned = prune_tree(par, ctx.src, ctx.dst_set)
        key = tuple(sorted((u, v) for v, u in pruned.items()))
        existing = self.keys.get(key)
        if existing is not None:
            return existing
        if cap is not None and len(self.pool) >= cap:
            return None
        col = TreeCol(ctx, pruned)
        tid = len(self.pool)
        self.pool.append(col)
        self.keys[key] = tid
        return tid

    def trees_to_alloc(self, trees: Sequence[dict[int, int]]) -> tuple[tuple[int, int], ...] | None:
        counts: dict[int, int] = {}
        for t in trees:
            tid = self.add_tree(t)
            if tid is None:
                return None
            counts[tid] = counts.get(tid, 0) + 1
        return normalize_alloc(counts)

    def detail(self, alloc: tuple[tuple[int, int], ...]):
        """Exact simulator.py evaluation returning full diagnostics."""
        ctx = self.ctx
        P_f = float(self.P)
        pool = self.pool
        cnt: dict[tuple[int, int], int] = {}
        egress = 0.0
        for tid, c in alloc:
            col = pool[tid]
            egress += col.cost * c
            for e in col.edges:
                cnt[e] = cnt.get(e, 0) + c
        egress /= P_f

        order: list[int] = []
        seen: set[int] = set()
        for d in ctx.dsts:
            for tid, _ in alloc:
                for x in pool[tid].paths[d]:
                    if x not in seen:
                        seen.add(x)
                        order.append(x)

        ins: dict[int, list[tuple[int, int]]] = {}
        outs: dict[int, list[tuple[int, int]]] = {}
        flow: dict[tuple[int, int], float] = {}
        tput_l = ctx.tput_l
        for e in cnt:
            u, v = e
            flow[e] = tput_l[u][v]
            outs.setdefault(u, []).append(e)
            ins.setdefault(v, []).append(e)

        ing_l = ctx.ing_l
        egr_l = ctx.egr_l
        for u in order:
            ie = ins.get(u)
            if ie:
                s = 0.0
                for e in ie:
                    s += flow[e]
                lim = ing_l[u]
                if s > lim:
                    q = lim * (1.0 / len(ie))
                    for e in ie:
                        if flow[e] > q:
                            flow[e] = q
            oe = outs.get(u)
            if oe:
                s = 0.0
                for e in oe:
                    s += flow[e]
                lim = egr_l[u]
                if s > lim:
                    q = lim * (1.0 / len(oe))
                    for e in oe:
                        if flow[e] > q:
                            flow[e] = q

        tmax = 0.0
        bott: tuple[int, int] | None = None
        times: dict[tuple[int, int], float] = {}
        for e, c in cnt.items():
            t = c / flow[e]
            times[e] = t
            if t > tmax or (t == tmax and (bott is None or e < bott)):
                tmax = t
                bott = e

        soft = 0.0
        if tmax > 0.0:
            inv_t = 1.0 / tmax
            for t in times.values():
                r = t * inv_t
                r2 = r * r
                r4 = r2 * r2
                soft += r4 * r4

        max_unit_t = tmax / P_f
        unit_inst = _INSTANCE_UNIT_COEFF * float(len(order)) * ctx.nvm * max_unit_t
        unit_total = egress + unit_inst
        self.eval_work += ctx.k * len(alloc) + 3 * len(cnt)

        return {
            "total": unit_total,
            "egress": egress,
            "inst": unit_inst,
            "max_unit_t": max_unit_t,
            "tmax_p": tmax,
            "soft": soft,
            "bott": bott,
            "cnt": cnt,
            "flow": flow,
            "times": times,
            "nodes": order,
            "outs": outs,
            "ins": ins,
        }

    def score(self, alloc: tuple[tuple[int, int], ...]) -> tuple[float, float, float]:
        r = self.cache.get(alloc)
        if r is None:
            info = self.detail(alloc)
            r = (round(info["total"], 11), round(info["max_unit_t"], 11), info["soft"])
            self.cache[alloc] = r
            self.tcache[alloc] = (
                round(info["egress"], 11),
                info["inst"],
                tuple(info["times"].values()),
            )
        return r

    def target_score(
        self, alloc: tuple[tuple[int, int], ...], tau: float
    ) -> tuple[float, float, float]:
        s = self.score(alloc)
        eg, _inst, ts = self.tcache[alloc]
        ex = 0.0
        for t in ts:
            if t > tau:
                ex += t - tau
        return (eg, round(ex, 11), s[2])


def normalize_alloc(counts: dict[int, int]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted((t, c) for t, c in counts.items() if c > 0))


def balanced_counts(total: int, k: int) -> list[int]:
    q, r = divmod(total, k)
    return [q + (1 if i < r else 0) for i in range(k)]


def balanced_alloc(tids: Sequence[int], P: int) -> tuple[tuple[int, int], ...]:
    q, r = divmod(P, len(tids))
    return normalize_alloc({t: q + (1 if i < r else 0) for i, t in enumerate(tids)})


def _expand_tree_counts(
    trees: Sequence[dict[int, int]], counts: Sequence[int]
) -> list[dict[int, int]]:
    out: list[dict[int, int]] = []
    for t, c in zip(trees, counts):
        for _ in range(c):
            out.append(t)
    return out


# ---------------------------------------------------------------------------
# 4. Single-Tree Optimization & Structured Multi-Tree Generators
# ---------------------------------------------------------------------------
def _upgrade_non_terminal_relays(
    ctx: GraphContext,
    ev: ExactPhysicsEvaluator,
    parent_map: dict[int, int],
) -> dict[int, int]:
    cur = dict(parent_map)
    tid0 = ev.add_tree(cur)
    if tid0 is None:
        return cur
    cur_score = ev.score(((tid0, ctx.P),))
    cost_l = ctx.cost_l
    tput_l = ctx.tput_l

    for _ in range(3):
        changed = False
        relays = sorted(v for v in cur if v not in ctx.dst_set)
        for r in relays:
            if r not in cur:
                continue
            p = cur[r]
            children = sorted(v for v, u in cur.items() if u == r)
            used = {ctx.src} | set(cur.keys())
            old_cost = cost_l[p][r] + sum(cost_l[r][c] for c in children)
            best_r = r
            best_score = cur_score
            best_tree = cur

            for alt in range(ctx.n):
                if alt == r or alt in used:
                    continue
                if not (math.isfinite(cost_l[p][alt]) and tput_l[p][alt] > 0.0):
                    continue
                new_cost = cost_l[p][alt]
                ok = True
                for c in children:
                    cc = cost_l[alt][c]
                    if not (math.isfinite(cc) and tput_l[alt][c] > 0.0):
                        ok = False
                        break
                    new_cost += cc
                if not ok or new_cost > old_cost + _EPS_COST:
                    continue
                trial = dict(cur)
                del trial[r]
                trial[alt] = p
                for c in children:
                    trial[c] = alt
                tid = ev.add_tree(trial)
                if tid is None:
                    continue
                sc = ev.score(((tid, ctx.P),))
                if sc < best_score:
                    best_r = alt
                    best_score = sc
                    best_tree = trial

            if best_r != r:
                cur = best_tree
                cur_score = best_score
                changed = True
        if not changed:
            break
    return cur


def optimize_single_arborescence(
    ctx: GraphContext,
    ev: ExactPhysicsEvaluator,
    parent_map: dict[int, int],
) -> dict[int, int]:
    """Optimize a single arborescence inside its exact-egress equivalence class."""
    cur = _upgrade_non_terminal_relays(ctx, ev, parent_map)
    if len(cur) <= 1:
        return cur

    tid0 = ev.add_tree(cur)
    if tid0 is None:
        return cur
    cur_score = ev.score(((tid0, ctx.P),))
    cur_eg = ev.pool[tid0].cost
    cost_l = ctx.cost_l
    tput_l = ctx.tput_l

    nodes_t = sorted([ctx.src] + list(cur.keys()))
    max_rounds = min(18, 2 * len(cur))
    for _ in range(max_rounds):
        ch_map = _children_map(cur)
        best_move: dict[int, int] | None = None
        best_score = cur_score

        for v in sorted(cur.keys()):
            old_p = cur[v]
            old_c = cost_l[old_p][v]
            sub_v = _subtree_nodes(v, ch_map)
            for w in nodes_t:
                if w == old_p or w in sub_v:
                    continue
                new_c = cost_l[w][v]
                if not (math.isfinite(new_c) and tput_l[w][v] > 0.0) or new_c > old_c + _EPS_COST:
                    continue
                trial = dict(cur)
                trial[v] = w
                tid = ev.add_tree(trial)
                if tid is None or ev.pool[tid].cost > cur_eg + _EPS_COST:
                    continue
                sc = ev.score(((tid, ctx.P),))
                if sc < best_score:
                    best_score = sc
                    best_move = trial

        verts = sorted(cur.keys())
        if len(verts) <= 12:
            for i in range(len(verts)):
                v1 = verts[i]
                p1 = cur[v1]
                sub1 = _subtree_nodes(v1, ch_map)
                for j in range(i + 1, len(verts)):
                    v2 = verts[j]
                    p2 = cur[v2]
                    if p1 == p2 or p2 in sub1:
                        continue
                    sub2 = _subtree_nodes(v2, ch_map)
                    if p1 in sub2:
                        continue
                    c_old = cost_l[p1][v1] + cost_l[p2][v2]
                    c_new = cost_l[p2][v1] + cost_l[p1][v2]
                    if not (math.isfinite(c_new) and tput_l[p2][v1] > 0.0 and tput_l[p1][v2] > 0.0):
                        continue
                    if c_new > c_old + _EPS_COST:
                        continue
                    trial = dict(cur)
                    trial[v1] = p2
                    trial[v2] = p1
                    tid = ev.add_tree(trial)
                    if tid is None or ev.pool[tid].cost > cur_eg + _EPS_COST:
                        continue
                    sc = ev.score(((tid, ctx.P),))
                    if sc < best_score:
                        best_score = sc
                        best_move = trial

        src_children = ch_map.get(ctx.src, [])
        if len(src_children) == 1:
            h1 = src_children[0]
            for h2 in sorted(ch_map.get(h1, [])):
                c_old = cost_l[ctx.src][h1] + cost_l[h1][h2]
                c_new = cost_l[ctx.src][h2] + cost_l[h2][h1]
                if not (
                    math.isfinite(c_new) and tput_l[ctx.src][h2] > 0.0 and tput_l[h2][h1] > 0.0
                ):
                    continue
                if c_new > c_old + _EPS_COST:
                    continue
                trial = dict(cur)
                trial[h2] = ctx.src
                trial[h1] = h2
                tid = ev.add_tree(trial)
                if tid is None or ev.pool[tid].cost > cur_eg + _EPS_COST:
                    continue
                sc = ev.score(((tid, ctx.P),))
                if sc < best_score:
                    best_score = sc
                    best_move = trial

        if best_move is None:
            break
        cur = best_move
        cur_score = best_score

    return _upgrade_non_terminal_relays(ctx, ev, cur)


def build_relay_cloned_candidates(
    ctx: GraphContext,
    base_tree: dict[int, int],
) -> list[list[dict[int, int]]]:
    """Clone suffixes & branches of non-terminal Steiner relays into K disjoint copies."""
    if ctx.P < 2:
        return []
    relays = sorted(v for v in base_tree if v not in ctx.dst_set)
    if not relays:
        return []

    depth: dict[int, int] = {ctx.src: 0}
    ch_map = _children_map(base_tree)
    q = deque([ctx.src])
    while q:
        u = q.popleft()
        for v in ch_map.get(u, ()):
            depth[v] = depth[u] + 1
            q.append(v)

    base_eg = tree_weight_sum(base_tree, ctx.cost)
    distinct_depths = sorted({depth[r] for r in relays})
    max_k = min(ctx.P, 6)
    candidates: list[list[dict[int, int]]] = []

    clone_sets: list[list[int]] = []
    seen_sets: set[tuple[int, ...]] = set()
    for d_cut in distinct_depths:
        rs = sorted((r for r in relays if depth[r] >= d_cut), key=lambda r: (depth[r], r))
        key = tuple(rs)
        if rs and key not in seen_sets:
            seen_sets.add(key)
            clone_sets.append(rs)
    for r in relays:
        sub_r = sorted(
            (x for x in _subtree_nodes(r, ch_map) if x not in ctx.dst_set and x != ctx.src),
            key=lambda x: (depth[x], x),
        )
        key = tuple(sub_r)
        if sub_r and key not in seen_sets:
            seen_sets.add(key)
            clone_sets.append(sub_r)

    cost_l = ctx.cost_l
    tput_l = ctx.tput_l
    egr_l = ctx.egr_l

    for r_clone in clone_sets:
        r_clone_set = set(r_clone)
        copy_trees: list[dict[int, int]] = [dict(base_tree)]
        used_nodes: set[int] = {ctx.src} | set(base_tree.keys())

        for _copy_idx in range(1, max_k):
            mapping: dict[int, int] = {}
            feasible = True
            for r in r_clone:
                p_orig = base_tree[r]
                p_mapped = mapping.get(p_orig, p_orig)
                c_orig = ch_map.get(r, [])
                c_fixed = [c for c in c_orig if c not in r_clone_set]
                c_cloned = [c for c in c_orig if c in r_clone_set]
                orig_in_c = cost_l[p_orig][r]
                orig_fixed_c = sum(cost_l[r][c] for c in c_fixed)

                best_alt: int | None = None
                best_sc = (-1.0, -1.0, -1)
                for alt in range(ctx.n):
                    if alt in used_nodes:
                        continue
                    in_c = cost_l[p_mapped][alt]
                    in_t = tput_l[p_mapped][alt]
                    if not (math.isfinite(in_c) and in_t > 0.0) or in_c > orig_in_c + _EPS_COST:
                        continue
                    fixed_c = 0.0
                    min_t = in_t
                    ok = True
                    for c in c_fixed:
                        cc = cost_l[alt][c]
                        ct = tput_l[alt][c]
                        if not (math.isfinite(cc) and ct > 0.0):
                            ok = False
                            break
                        fixed_c += cc
                        if ct < min_t:
                            min_t = ct
                    if not ok or fixed_c > orig_fixed_c + _EPS_COST:
                        continue
                    for c in c_cloned:
                        cc = cost_l[alt][c]
                        if not (math.isfinite(cc) and cc <= cost_l[r][c] + _EPS_COST):
                            ok = False
                            break
                    if not ok:
                        continue
                    sc = (min_t, egr_l[alt], -alt)
                    if sc > best_sc:
                        best_sc = sc
                        best_alt = alt

                if best_alt is None:
                    feasible = False
                    break
                mapping[r] = best_alt
                used_nodes.add(best_alt)

            if not feasible:
                break

            new_tree = {mapping.get(v, v): mapping.get(u, u) for v, u in base_tree.items()}
            if tree_weight_sum(new_tree, ctx.cost) <= base_eg + _EPS_COST:
                copy_trees.append(new_tree)
            else:
                break

        for k in range(2, len(copy_trees) + 1):
            candidates.append(_expand_tree_counts(copy_trees[:k], balanced_counts(ctx.P, k)))

    return candidates


def _discover_equivalent_terminal_hubs(ctx: GraphContext, base_tree: dict[int, int]) -> list[int]:
    v_nodes = sorted(base_tree.keys())
    base_eg = tree_weight_sum(base_tree, ctx.cost)
    m = len(v_nodes)
    local = {v: i for i, v in enumerate(v_nodes)}
    cost_l = ctx.cost_l
    tput_l = ctx.tput_l

    W_v = np.full((m, m), np.inf, dtype=np.float64)
    for ui, u in enumerate(v_nodes):
        for vi, v in enumerate(v_nodes):
            if ui != vi and math.isfinite(cost_l[u][v]) and tput_l[u][v] > 0.0:
                W_v[ui, vi] = cost_l[u][v] + _EPS_HOP + _EPS_TPUT / (tput_l[u][v] + 0.1)

    equiv: list[tuple[float, int]] = []
    for h in sorted(ctx.dst_set):
        if h not in local:
            continue
        c_src = cost_l[ctx.src][h]
        if not (math.isfinite(c_src) and tput_l[ctx.src][h] > 0.0):
            continue
        try:
            msa = chu_liu_edmonds_msa(W_v, local[h])
        except ValueError:
            continue
        eg = c_src + sum(cost_l[v_nodes[ui]][v_nodes[vi]] for ui, vi in msa)
        if eg <= base_eg + _EPS_COST:
            equiv.append((tput_l[ctx.src][h], h))

    equiv.sort(key=lambda x: (-x[0], x[1]))
    return [h for _, h in equiv]


def _capacity_guided_leaf_assignment(
    ctx: GraphContext,
    hubs: Sequence[int],
    hub_trees_skeleton: Sequence[dict[int, int]],
    leaves: Sequence[int],
    leaf_subtrees: dict[int, dict[int, int]],
    avail_hubs: dict[int, list[int]],
) -> list[dict[int, int]] | None:
    """Assign each leaf's P partitions to equal-cost hubs to minimize max(out_deg * max_c / egr)."""
    num_p = len(hub_trees_skeleton)
    if not leaves:
        return [dict(t) for t in hub_trees_skeleton]

    deg0 = {h: 0 for h in hubs}
    max_c0 = {h: 0 for h in hubs}
    skel_cnt: dict[tuple[int, int], int] = defaultdict(int)
    for t in hub_trees_skeleton:
        for v, u in t.items():
            if u in deg0:
                skel_cnt[(u, v)] += 1
    for (u, _v), c in skel_cnt.items():
        deg0[u] += 1
        if c > max_c0[u]:
            max_c0[u] = c

    num_leaves = len(leaves)
    egr_l = ctx.egr_l
    tput_l = ctx.tput_l

    def _try_cap(load_cap: float) -> list[dict[int, int]] | None:
        hub_slots: dict[int, tuple[int, int]] = {}
        for h in hubs:
            e_lim = egr_l[h]
            best_total = -1
            best_pair = (0, 0)
            for extra in range(0, num_leaves + 1):
                tot_deg = deg0[h] + extra
                if tot_deg == 0:
                    continue
                cap_c = int(math.floor((load_cap * e_lim) / float(tot_deg) + 1e-9))
                if cap_c < max_c0[h]:
                    continue
                cap_c = min(cap_c, num_p)
                supply = extra * cap_c
                if supply > best_total:
                    best_total = supply
                    best_pair = (extra, cap_c)
            if best_total < 0:
                return None
            hub_slots[h] = best_pair

        rem_edges = {h: hub_slots[h][0] for h in hubs}
        edge_cap = {h: hub_slots[h][1] for h in hubs}
        leaf_order = sorted(leaves, key=lambda lv: (len(avail_hubs[lv]), lv))
        leaf_assign: dict[int, list[tuple[int, int]]] = {}

        for lv in leaf_order:
            need = num_p
            assigned: list[tuple[int, int]] = []
            used_h: set[int] = set()
            while need > 0:
                cands = [
                    h
                    for h in avail_hubs[lv]
                    if h not in used_h and rem_edges[h] > 0 and edge_cap[h] > 0
                ]
                if not cands:
                    return None
                fit = [h for h in cands if edge_cap[h] >= need]
                if fit:
                    fit.sort(key=lambda h: (edge_cap[h], -rem_edges[h], -tput_l[h][lv], h))
                    h_pick = fit[0]
                else:
                    cands.sort(key=lambda h: (-rem_edges[h], -edge_cap[h], -tput_l[h][lv], h))
                    h_pick = cands[0]
                take = min(need, edge_cap[h_pick])
                assigned.append((h_pick, take))
                used_h.add(h_pick)
                rem_edges[h_pick] -= 1
                need -= take
            leaf_assign[lv] = assigned

        full_trees = [dict(t) for t in hub_trees_skeleton]
        for lv in leaves:
            pid = 0
            sub = leaf_subtrees[lv]
            for h, cnt in leaf_assign[lv]:
                for _ in range(cnt):
                    full_trees[pid][lv] = h
                    for sv, su in sub.items():
                        full_trees[pid][sv] = su
                    pid += 1
        return full_trees

    cand_loads_set: set[float] = set()
    for h in hubs:
        e_lim = egr_l[h]
        for d in range(max(1, deg0[h]), deg0[h] + num_leaves + 1):
            for c in range(max(1, max_c0[h]), num_p + 1):
                cand_loads_set.add(float(d * c) / e_lim)
    cand_loads = sorted(cand_loads_set)
    if not cand_loads:
        return None

    lo, hi = 0, len(cand_loads) - 1
    best_trees: list[dict[int, int]] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        res = _try_cap(cand_loads[mid])
        if res is not None:
            best_trees = res
            hi = mid - 1
        else:
            lo = mid + 1
    return best_trees


def _msa_rotated_hub_candidates(
    ctx: GraphContext,
    equiv_hubs: Sequence[int],
    base_tree: dict[int, int],
    max_k: int = 4,
) -> list[list[dict[int, int]]]:
    v_nodes = sorted(base_tree.keys())
    local = {v: i for i, v in enumerate(v_nodes)}
    m = len(v_nodes)
    cost_l = ctx.cost_l
    tput_l = ctx.tput_l
    W_v = np.full((m, m), np.inf, dtype=np.float64)
    for ui, u in enumerate(v_nodes):
        for vi, v in enumerate(v_nodes):
            if ui != vi and math.isfinite(cost_l[u][v]) and tput_l[u][v] > 0.0:
                W_v[ui, vi] = cost_l[u][v] + _EPS_HOP + _EPS_TPUT / (tput_l[u][v] + 0.1)

    rot_trees: list[dict[int, int]] = []
    for h in equiv_hubs[:max_k]:
        try:
            msa = chu_liu_edmonds_msa(W_v, local[h])
        except ValueError:
            continue
        t = {h: ctx.src}
        for ui, vi in msa:
            t[v_nodes[vi]] = v_nodes[ui]
        rot_trees.append(t)

    cands: list[list[dict[int, int]]] = []
    for k in range(2, min(len(rot_trees), ctx.P) + 1):
        cands.append(_expand_tree_counts(rot_trees[:k], balanced_counts(ctx.P, k)))
    return cands


def build_terminal_hub_balanced_candidates(
    ctx: GraphContext,
    base_tree: dict[int, int],
) -> list[list[dict[int, int]]]:
    """Construct exact-OPT_DSA terminal-hub-rotated and capacity-balanced multi-tree candidates."""
    if ctx.P < 2:
        return []
    equiv_hubs = _discover_equivalent_terminal_hubs(ctx, base_tree)
    if len(equiv_hubs) < 2:
        return []

    hub_set = set(equiv_hubs)
    v_set = set(base_tree.keys())
    base_ch = _children_map(base_tree)
    cost_l = ctx.cost_l
    tput_l = ctx.tput_l

    leaves: list[int] = []
    leaf_subtrees: dict[int, dict[int, int]] = {}
    covered: set[int] = {ctx.src} | hub_set
    clean_decomp = True
    for v in sorted(v_set - hub_set):
        if base_tree[v] in hub_set:
            sub_nodes = _subtree_nodes(v, base_ch)
            if sub_nodes & hub_set:
                clean_decomp = False
                break
            leaves.append(v)
            leaf_subtrees[v] = {sv: base_tree[sv] for sv in sub_nodes if sv != v}
            covered |= sub_nodes

    candidates: list[list[dict[int, int]]] = _msa_rotated_hub_candidates(ctx, equiv_hubs, base_tree)
    if not clean_decomp or covered != ({ctx.src} | v_set):
        return candidates

    avail_hubs: dict[int, list[int]] = {}
    for lv in leaves:
        base_c = cost_l[base_tree[lv]][lv]
        ah = [
            h
            for h in equiv_hubs
            if math.isfinite(cost_l[h][lv])
            and tput_l[h][lv] > 0.0
            and cost_l[h][lv] <= base_c + _EPS_COST
        ]
        if not ah:
            return candidates
        avail_hubs[lv] = ah

    # Use median inter-hub cost as tier reference so a single $0.01 pair inside a $0.02 tier does not abort
    inter_costs = [
        cost_l[u][v]
        for u in equiv_hubs
        for v in equiv_hubs
        if u != v and math.isfinite(cost_l[u][v])
    ]
    if not inter_costs:
        return candidates
    tier_ref = float(np.median(inter_costs))
    all_pairs_tier = all(
        math.isfinite(cost_l[u][v]) and tput_l[u][v] > 0.0 and cost_l[u][v] <= tier_ref + _EPS_COST
        for u in equiv_hubs
        for v in equiv_hubs
        if u != v
    )
    if not all_pairs_tier:
        return candidates

    h_count = len(equiv_hubs)

    # Family A: Star-rotated hub skeletons
    for k in range(2, min(h_count, ctx.P, 6) + 1):
        chosen = equiv_hubs[:k]
        counts = balanced_counts(ctx.P, k)
        skel_trees: list[dict[int, int]] = []
        pure_stars: list[dict[int, int]] = []
        for h_root, cnt in zip(chosen, counts):
            t_skel = {h_root: ctx.src}
            for h_other in equiv_hubs:
                if h_other != h_root:
                    t_skel[h_other] = h_root
            t_full = dict(t_skel)
            for lv in leaves:
                parent_lv = h_root if h_root in avail_hubs[lv] else avail_hubs[lv][0]
                t_full[lv] = parent_lv
                for sv, su in leaf_subtrees[lv].items():
                    t_full[sv] = su
            for _ in range(cnt):
                skel_trees.append(t_skel)
                pure_stars.append(t_full)
        candidates.append(pure_stars)

        cap_trees = _capacity_guided_leaf_assignment(
            ctx, equiv_hubs, skel_trees, leaves, leaf_subtrees, avail_hubs
        )
        if cap_trees is not None:
            candidates.append(cap_trees)

    # Family B: Chain + Reverse-Star skeleton
    if h_count >= 3:
        chain_t = {equiv_hubs[0]: ctx.src}
        for i in range(1, h_count):
            chain_t[equiv_hubs[i]] = equiv_hubs[i - 1]
        rev_star_t = {equiv_hubs[-1]: ctx.src}
        for i in range(h_count - 1):
            rev_star_t[equiv_hubs[i]] = equiv_hubs[-1]

        low_c0 = max(1, ctx.P // 2)
        high_c0 = min(ctx.P - 1, (ctx.P * 3) // 4 + 1)
        step = max(1, (high_c0 - low_c0 + 1) // 6)
        for c0 in range(low_c0, high_c0 + 1, step):
            c1 = ctx.P - c0
            skel_trees = [chain_t] * c0 + [rev_star_t] * c1
            cap_trees = _capacity_guided_leaf_assignment(
                ctx, equiv_hubs, skel_trees, leaves, leaf_subtrees, avail_hubs
            )
            if cap_trees is not None:
                candidates.append(cap_trees)

        if ctx.P >= h_count and h_count <= 8:
            counts = balanced_counts(ctx.P, h_count)
            skel_trees = []
            for start_i, cnt in enumerate(counts):
                t_cyc = {equiv_hubs[start_i]: ctx.src}
                for s_idx in range(1, h_count):
                    prev_h = equiv_hubs[(start_i + s_idx - 1) % h_count]
                    cur_h = equiv_hubs[(start_i + s_idx) % h_count]
                    t_cyc[cur_h] = prev_h
                for _ in range(cnt):
                    skel_trees.append(t_cyc)
            cap_trees = _capacity_guided_leaf_assignment(
                ctx, equiv_hubs, skel_trees, leaves, leaf_subtrees, avail_hubs
            )
            if cap_trees is not None:
                candidates.append(cap_trees)

    return candidates


def build_bottleneck_subtree_rotation_candidates(
    ctx: GraphContext,
    base_tree: dict[int, int],
    bottleneck_edge: tuple[int, int] | None,
) -> list[list[dict[int, int]]]:
    """Rotate equal-egress entry hubs and pack leaves inside the bottleneck subtree at any depth.

    Walks up the ancestor chain of bn_u to locate the enclosing equal-cost hub
    cluster (e.g. a regional or provider sub-cluster entered from an upstream node),
    then emits both disjoint-edge rotated sub-trees and capacity-guided sub-cluster
    multi-tree schedules.
    """
    if ctx.P < 2 or bottleneck_edge is None:
        return []
    bn_u = bottleneck_edge[0]
    if bn_u == ctx.src or bn_u not in base_tree:
        return []

    base_ch = _children_map(base_tree)
    cost_l = ctx.cost_l
    tput_l = ctx.tput_l

    # Collect ancestor chain from bn_u upward (up to 5 levels, stopping below src)
    cand_roots: list[int] = []
    cur_r = bn_u
    seen_r: set[int] = set()
    while cur_r != ctx.src and cur_r in base_tree and cur_r not in seen_r and len(cand_roots) < 5:
        seen_r.add(cur_r)
        cand_roots.append(cur_r)
        cur_r = base_tree[cur_r]

    all_candidates: list[list[dict[int, int]]] = []

    for r_sub in cand_roots:
        p_star = base_tree[r_sub]
        sub_nodes = sorted(_subtree_nodes(r_sub, base_ch))
        if len(sub_nodes) < 3 or len(sub_nodes) > ctx.n - 1:
            continue

        sub_eg = cost_l[p_star][r_sub] + sum(
            cost_l[base_tree[x]][x] for x in sub_nodes if x != r_sub
        )

        m = len(sub_nodes)
        local = {v: i for i, v in enumerate(sub_nodes)}
        W_sub = np.full((m, m), np.inf, dtype=np.float64)
        for ui, u in enumerate(sub_nodes):
            for vi, v in enumerate(sub_nodes):
                if ui != vi and math.isfinite(cost_l[u][v]) and tput_l[u][v] > 0.0:
                    W_sub[ui, vi] = cost_l[u][v] + _EPS_HOP + _EPS_TPUT / (tput_l[u][v] + 0.1)

        equiv_entries: list[tuple[float, int]] = []
        for h in sub_nodes:
            c_enter = cost_l[p_star][h]
            if not (math.isfinite(c_enter) and tput_l[p_star][h] > 0.0):
                continue
            try:
                msa = chu_liu_edmonds_msa(W_sub, local[h])
            except ValueError:
                continue
            eg = c_enter + sum(cost_l[sub_nodes[ui]][sub_nodes[vi]] for ui, vi in msa)
            if eg <= sub_eg + _EPS_COST:
                equiv_entries.append((tput_l[p_star][h], h))

        if len(equiv_entries) < 2:
            continue

        equiv_entries.sort(key=lambda x: (-x[0], x[1]))
        equiv_hubs = [h for _, h in equiv_entries]
        hub_set = set(equiv_hubs)

        # Check if p_star has outside children (adding a 2nd edge out of p_star would raise its 1/deg cliff)
        sub_set = set(sub_nodes)
        outside_nodes = sorted((set(base_tree.keys()) | {ctx.src}) - sub_set)
        p_star_has_outside_kids = any(c not in sub_set for c in base_ch.get(p_star, ()))

        def _entry_parent_for(
            h_node: int, use_alt: bool, p_star=p_star, outside_nodes=outside_nodes
        ) -> int:
            if not use_alt:
                return p_star
            c_ref = cost_l[p_star][h_node]
            best_p = p_star
            best_key = (
                len(base_ch.get(p_star, ())) / max(1e-9, ctx.egr_l[p_star]),
                -tput_l[p_star][h_node],
                p_star,
            )
            for u_out in outside_nodes:
                if u_out == p_star:
                    continue
                cu = cost_l[u_out][h_node]
                tu = tput_l[u_out][h_node]
                if math.isfinite(cu) and tu > 0.0 and cu <= c_ref + _EPS_COST:
                    k_u = (len(base_ch.get(u_out, ())) / max(1e-9, ctx.egr_l[u_out]), -tu, u_out)
                    if k_u < best_key:
                        best_key = k_u
                        best_p = u_out
            return best_p

        # Sub-Family 1: Disjoint-edge rotated sub-trees (penalize previously used sub-edges)
        used_edge_count: dict[tuple[int, int], int] = defaultdict(int)
        for x in sub_nodes:
            if x != r_sub:
                used_edge_count[(base_tree[x], x)] += 1

        rot_trees: list[dict[int, int]] = []
        rot_trees_alt: list[dict[int, int]] = []
        for idx_h, h in enumerate(equiv_hubs[: min(len(equiv_hubs), 5)]):
            ent_p_alt = _entry_parent_for(h, p_star_has_outside_kids and idx_h > 0)
            # Direct star check first (guarantees zero shared hub->child edges across hubs)
            star_ok = True
            star_eg = cost_l[p_star][h]
            for x in sub_nodes:
                if x == h:
                    continue
                cx = cost_l[h][x]
                if not (math.isfinite(cx) and tput_l[h][x] > 0.0):
                    star_ok = False
                    break
                star_eg += cx
            if star_ok and star_eg <= sub_eg + _EPS_COST:
                t_star = dict(base_tree)
                t_star[h] = p_star
                for x in sub_nodes:
                    if x != h:
                        t_star[x] = h
                rot_trees.append(t_star)
                if p_star_has_outside_kids:
                    t_star_a = dict(t_star)
                    t_star_a[h] = ent_p_alt
                    rot_trees_alt.append(t_star_a)
                continue

            # Otherwise MSA with slight penalty on already-used edges so leaves switch parents
            W_rot = W_sub.copy()
            for (u_e, v_e), cnt_e in used_edge_count.items():
                if u_e in local and v_e in local:
                    W_rot[local[u_e], local[v_e]] += 1e-6 * cnt_e
            try:
                msa = chu_liu_edmonds_msa(W_rot, local[h])
            except ValueError:
                continue
            eg = cost_l[p_star][h] + sum(cost_l[sub_nodes[ui]][sub_nodes[vi]] for ui, vi in msa)
            if eg <= sub_eg + _EPS_COST:
                t_full = dict(base_tree)
                t_full[h] = p_star
                for ui, vi in msa:
                    u_g = sub_nodes[ui]
                    v_g = sub_nodes[vi]
                    t_full[v_g] = u_g
                    used_edge_count[(u_g, v_g)] += 1
                rot_trees.append(t_full)
                if p_star_has_outside_kids:
                    t_full_a = dict(t_full)
                    t_full_a[h] = ent_p_alt
                    rot_trees_alt.append(t_full_a)

        for k in range(2, min(len(rot_trees), ctx.P) + 1):
            all_candidates.append(_expand_tree_counts(rot_trees[:k], balanced_counts(ctx.P, k)))
        if p_star_has_outside_kids:
            for k in range(2, min(len(rot_trees_alt), ctx.P) + 1):
                all_candidates.append(
                    _expand_tree_counts(rot_trees_alt[:k], balanced_counts(ctx.P, k))
                )

        # Sub-Family 2: Capacity-guided sub-cluster leaf packing inside sub_nodes
        sub_leaves: list[int] = []
        sub_leaf_trees: dict[int, dict[int, int]] = {}
        sub_covered: set[int] = set(hub_set)
        clean_sub = True
        for v in sorted(sub_set - hub_set):
            if base_tree[v] in hub_set:
                lv_nodes = _subtree_nodes(v, base_ch)
                if lv_nodes & hub_set:
                    clean_sub = False
                    break
                sub_leaves.append(v)
                sub_leaf_trees[v] = {sv: base_tree[sv] for sv in lv_nodes if sv != v}
                sub_covered |= lv_nodes

        if clean_sub and sub_covered == sub_set and sub_leaves:
            avail_sub: dict[int, list[int]] = {}
            ok_sub = True
            for lv in sub_leaves:
                bc_lv = cost_l[base_tree[lv]][lv]
                ah = [
                    h
                    for h in equiv_hubs
                    if math.isfinite(cost_l[h][lv])
                    and tput_l[h][lv] > 0.0
                    and cost_l[h][lv] <= bc_lv + _EPS_COST
                ]
                if not ah:
                    ok_sub = False
                    break
                avail_sub[lv] = ah

            inter_c = [
                cost_l[u][v]
                for u in equiv_hubs
                for v in equiv_hubs
                if u != v and math.isfinite(cost_l[u][v])
            ]
            if ok_sub and inter_c:
                t_ref = float(np.median(inter_c))
                all_tier = all(
                    math.isfinite(cost_l[u][v])
                    and tput_l[u][v] > 0.0
                    and cost_l[u][v] <= t_ref + _EPS_COST
                    for u in equiv_hubs
                    for v in equiv_hubs
                    if u != v
                )
                if all_tier:
                    outside_base = {v: u for v, u in base_tree.items() if v not in sub_set}
                    h_cnt = len(equiv_hubs)
                    alt_modes = (False, True) if p_star_has_outside_kids else (False,)
                    for use_alt_ent in alt_modes:
                        for k in range(2, min(h_cnt, ctx.P, 5) + 1):
                            chosen = equiv_hubs[:k]
                            cnts = balanced_counts(ctx.P, k)
                            skel_trees: list[dict[int, int]] = []
                            for idx_hr, (h_root, cnt) in enumerate(zip(chosen, cnts)):
                                t_sk = dict(outside_base)
                                t_sk[h_root] = _entry_parent_for(h_root, use_alt_ent and idx_hr > 0)
                                for h_other in equiv_hubs:
                                    if h_other != h_root:
                                        t_sk[h_other] = h_root
                                for _ in range(cnt):
                                    skel_trees.append(t_sk)
                            cap_t = _capacity_guided_leaf_assignment(
                                ctx, equiv_hubs, skel_trees, sub_leaves, sub_leaf_trees, avail_sub
                            )
                            if cap_t is not None:
                                all_candidates.append(cap_t)

                        if h_cnt >= 3:
                            chain_t = dict(outside_base)
                            chain_t[equiv_hubs[0]] = p_star
                            for i in range(1, h_cnt):
                                chain_t[equiv_hubs[i]] = equiv_hubs[i - 1]
                            rev_t = dict(outside_base)
                            rev_t[equiv_hubs[-1]] = _entry_parent_for(equiv_hubs[-1], use_alt_ent)
                            for i in range(h_cnt - 1):
                                rev_t[equiv_hubs[i]] = equiv_hubs[-1]
                            for frac_num, frac_den in ((1, 2), (3, 5), (2, 3)):
                                c0 = max(1, min(ctx.P - 1, (ctx.P * frac_num) // frac_den))
                                skel_trees = [chain_t] * c0 + [rev_t] * (ctx.P - c0)
                                cap_t = _capacity_guided_leaf_assignment(
                                    ctx,
                                    equiv_hubs,
                                    skel_trees,
                                    sub_leaves,
                                    sub_leaf_trees,
                                    avail_sub,
                                )
                                if cap_t is not None:
                                    all_candidates.append(cap_t)

    return all_candidates


def bottleneck_hub_peer_split(
    ctx: GraphContext,
    ev: ExactPhysicsEvaluator,
    alloc: tuple[tuple[int, int], ...],
    max_rounds: int = 6,
) -> tuple[tuple[int, int], ...]:
    """O(k) cliff-jumping bottleneck-hub peer offload.

    When a bottleneck node u* has out_deg >= 2, offloading all (or half) of u*'s
    children simultaneously onto an equal-cost peer node h2 in the tree for a
    split of partitions immediately jumps across the 1/deg cliff at any depth
    and any fan-out k (e.g. k = 12..25).
    """
    cur = alloc
    cur_sc = ev.score(cur)
    if ctx.P < 2:
        return cur

    cost_l = ctx.cost_l
    tput_l = ctx.tput_l

    for _ in range(max_rounds):
        info = ev.detail(cur)
        bott = info["bott"]
        if bott is None:
            break
        u_star, _v_star = bott
        counts = dict(cur)
        improved = False

        for tid in sorted(counts.keys()):
            if bott not in ev.pool[tid].edge_set:
                continue
            par = ev.pool[tid].par
            ch = _children_map(par)
            kids = sorted(ch.get(u_star, []))
            if not kids:
                continue
            tree_nodes = sorted(set(par.keys()) | {ctx.src})
            # Rank candidate peer hubs inside the tree by low load and takeable equal-cost kids
            peer_cands_full: list[tuple[float, int, int, int, list[int]]] = []
            for h2 in tree_nodes:
                if h2 == u_star:
                    continue
                takeable = [
                    c
                    for c in kids
                    if c != h2
                    and not is_descendant(par, ctx.src, h2, c)
                    and math.isfinite(cost_l[h2][c])
                    and tput_l[h2][c] > 0.0
                    and cost_l[h2][c] <= cost_l[u_star][c] + _EPS_COST
                ]
                if takeable:
                    out_h2 = len(info["outs"].get(h2, ()))
                    peer_cands_full.append(
                        (
                            out_h2 / max(1e-9, ctx.egr_l[h2]),
                            -len(takeable),
                            h2,
                            len(takeable),
                            takeable,
                        )
                    )
            peer_cands_full.sort()

            na = counts[tid]
            qs = sorted({max(1, na // 2), max(1, (2 * na) // 5), max(1, (3 * na) // 5), na})

            # Variant 1: Offload all takeable children of u* to peer h2 (or split across 2 peers)
            for _ld, _neg, h2, _nt, takeable in peer_cands_full[:6]:
                t_new = dict(par)
                for c in takeable:
                    t_new[c] = h2
                nj = ev.add_tree(t_new, cap=_POOL_CAP * 6)
                if nj is not None and nj != tid:
                    for q in qs:
                        if q <= 0 or q > na:
                            continue
                        nc = dict(counts)
                        nc[tid] -= q
                        nc[nj] = nc.get(nj, 0) + q
                        mv = normalize_alloc(nc)
                        sc = ev.score(mv)
                        if sc < cur_sc:
                            cur = _rebalance_alloc_counts(ev, mv)
                            cur_sc = ev.score(cur)
                            improved = True
                            break
                if improved:
                    break

                # Also try offloading HALF of takeable children to h2
                if len(takeable) >= 2:
                    t_half = dict(par)
                    for c in takeable[: len(takeable) // 2]:
                        t_half[c] = h2
                    nj2 = ev.add_tree(t_half, cap=_POOL_CAP * 6)
                    if nj2 is not None and nj2 != tid:
                        for q in qs:
                            if q <= 0 or q > na:
                                continue
                            nc = dict(counts)
                            nc[tid] -= q
                            nc[nj2] = nc.get(nj2, 0) + q
                            mv = normalize_alloc(nc)
                            sc = ev.score(mv)
                            if sc < cur_sc:
                                cur = _rebalance_alloc_counts(ev, mv)
                                cur_sc = ev.score(cur)
                                improved = True
                                break
                if improved:
                    break

            # Variant 2: Multi-peer round-robin offload of u*'s children across top equal-cost peers
            if not improved and len(peer_cands_full) >= 2 and len(kids) >= 2:
                top_peers = [item[2] for item in peer_cands_full[: min(4, len(peer_cands_full))]]
                t_rr = dict(par)
                moved_any = False
                for idx_c, c in enumerate(kids):
                    for step_p in range(len(top_peers)):
                        h2 = top_peers[(idx_c + step_p) % len(top_peers)]
                        if (
                            h2 != c
                            and not is_descendant(t_rr, ctx.src, h2, c)
                            and cost_l[h2][c] <= cost_l[u_star][c] + _EPS_COST
                        ):
                            t_rr[c] = h2
                            moved_any = True
                            break
                if moved_any:
                    nj_rr = ev.add_tree(t_rr, cap=_POOL_CAP * 6)
                    if nj_rr is not None and nj_rr != tid:
                        for q in qs:
                            if q <= 0 or q > na:
                                continue
                            nc = dict(counts)
                            nc[tid] -= q
                            nc[nj_rr] = nc.get(nj_rr, 0) + q
                            mv = normalize_alloc(nc)
                            sc = ev.score(mv)
                            if sc < cur_sc:
                                cur = _rebalance_alloc_counts(ev, mv)
                                cur_sc = ev.score(cur)
                                improved = True
                                break

            if improved:
                break
        if not improved:
            break

    return cur


# ---------------------------------------------------------------------------
# 5. Pool Enrichment, Lagrangian Column Generation & Cliff-Crossing Tabu
# ---------------------------------------------------------------------------
def _relay_clones_single(
    ctx: GraphContext,
    par: dict[int, int],
    limit: int = 3,
    tol: float = _EPS_COST,
) -> list[dict[int, int]]:
    out: list[dict[int, int]] = []
    ch = _children_map(par)
    used = set(par.keys()) | {ctx.src}
    cost_l = ctx.cost_l
    tput_l = ctx.tput_l

    for r in sorted(par.keys()):
        if r in ctx.dst_set:
            continue
        p = par[r]
        kids = ch.get(r, [])
        if not kids:
            continue
        base = cost_l[p][r] + sum(cost_l[r][c] for c in kids)
        cands: list[tuple[float, float, int]] = []
        for r2 in range(ctx.n):
            if r2 in used:
                continue
            c2 = cost_l[p][r2]
            if not math.isfinite(c2):
                continue
            bt = tput_l[p][r2]
            ok = True
            for c in kids:
                cc = cost_l[r2][c]
                if not math.isfinite(cc):
                    ok = False
                    break
                c2 += cc
                if tput_l[r2][c] < bt:
                    bt = tput_l[r2][c]
            if ok and c2 <= base + tol:
                cands.append((round(c2 - base, 9), -bt, r2))
        cands.sort()
        for _, _, r2 in cands[:limit]:
            np_ = dict(par)
            del np_[r]
            np_[r2] = p
            for c in kids:
                np_[c] = r2
            out.append(np_)
    return out


def _reparent_moves_single(
    ctx: GraphContext,
    par: dict[int, int],
    tol: float = _EPS_COST,
    max_out: int = 24,
) -> list[dict[int, int]]:
    out: list[dict[int, int]] = []
    nodes = sorted(set(par.keys()) | {ctx.src})
    ch = _children_map(par)
    cost_l = ctx.cost_l
    owners = sorted(nodes, key=lambda h: (-len(ch.get(h, ())), h))
    for h in owners:
        for c in sorted(ch.get(h, [])):
            sub = _subtree_nodes(c, ch)
            base = cost_l[h][c]
            for h2 in nodes:
                if h2 == h or h2 in sub:
                    continue
                if cost_l[h2][c] <= base + tol:
                    np_ = dict(par)
                    np_[c] = h2
                    out.append(np_)
                    if len(out) >= max_out:
                        return out
    return out


def _tree_variants(ev: ExactPhysicsEvaluator, tid: int, cap: int = 24) -> list[int]:
    vc = getattr(ev, "_variants", None)
    if vc is None:
        vc = {}
        ev._variants = vc
    if tid in vc:
        return vc[tid]
    ctx = ev.ctx
    tr = ev.pool[tid]
    pars = _reparent_moves_single(ctx, tr.par, tol=_EPS_COST, max_out=18)
    pars.extend(_relay_clones_single(ctx, tr.par, limit=3, tol=_EPS_COST))
    out: list[int] = []
    for par in pars:
        b = ev.add_tree(par, cap=_POOL_CAP * 4)
        if b is not None and b != tid and b not in out:
            out.append(b)
        if len(out) >= cap:
            break
    vc[tid] = out
    return out


class _LazyRank:
    __slots__ = ("k", "ev", "mv")

    def __init__(
        self, k: tuple[float, ...], ev: ExactPhysicsEvaluator, mv: tuple[tuple[int, int], ...]
    ):
        self.k, self.ev, self.mv = k, ev, mv

    def __lt__(self, o: "_LazyRank") -> bool:
        if self.k != o.k:
            return self.k < o.k
        return self.ev.score(self.mv) < self.ev.score(o.mv)


def _load_rank(ev: ExactPhysicsEvaluator, alloc: tuple[tuple[int, int], ...]) -> _LazyRank:
    """Cliff-free fan-out + raw-link load surrogate: (egress, max_load, sum_load^2)."""
    node_load: dict[int, float] = {}
    edge_cnt: dict[tuple[int, int], int] = {}
    eg = 0.0
    egr_l = ev.ctx.egr_l
    tput_l = ev.ctx.tput_l
    pool = ev.pool
    for t, c in alloc:
        tr = pool[t]
        eg += tr.cost * c
        for e in tr.edges:
            u = e[0]
            node_load[u] = node_load.get(u, 0.0) + c / egr_l[u]
            edge_cnt[e] = edge_cnt.get(e, 0) + c
    max_e = 0.0
    for (u, v), cnt in edge_cnt.items():
        et = cnt / tput_l[u][v]
        if et > max_e:
            max_e = et
    vals = sorted(node_load.values(), reverse=True)
    max_n = vals[0] if vals else 0.0
    max_l = max_n if max_n >= max_e else max_e
    sum_sq = sum(x * x for x in vals)
    return _LazyRank((round(eg, 9), round(max_l, 9), round(sum_sq, 9)), ev, alloc)


def _total_surrogate_rank(
    ev: ExactPhysicsEvaluator, alloc: tuple[tuple[int, int], ...]
) -> _LazyRank:
    """Physics-weighted surrogate allowing controlled egress-for-instance trades across cliffs."""
    node_load: dict[int, float] = {}
    edge_cnt: dict[tuple[int, int], int] = {}
    nodes: set[int] = set()
    eg = 0.0
    egr_l = ev.ctx.egr_l
    tput_l = ev.ctx.tput_l
    pool = ev.pool
    for t, c in alloc:
        tr = pool[t]
        eg += tr.cost * c
        for e in tr.edges:
            u, v = e
            node_load[u] = node_load.get(u, 0.0) + c / egr_l[u]
            edge_cnt[e] = edge_cnt.get(e, 0) + c
            nodes.add(u)
            nodes.add(v)
    P_f = float(ev.P)
    max_n = max(node_load.values()) if node_load else 0.0
    max_e = max((cnt / tput_l[u][v] for (u, v), cnt in edge_cnt.items()), default=0.0)
    max_l = max_n if max_n >= max_e else max_e
    surr_total = (eg / P_f) + _INSTANCE_UNIT_COEFF * float(len(nodes)) * ev.ctx.nvm * (max_l / P_f)
    sum_sq = sum(x * x for x in node_load.values())
    return _LazyRank((round(surr_total, 9), round(max_l, 9), round(sum_sq, 9)), ev, alloc)


def tabu_split(
    ev: ExactPhysicsEvaluator,
    alloc: tuple[tuple[int, int], ...],
    extra: Sequence[int],
    iters: int = _TABU_ITERS,
    tenure: int = _TABU_TENURE,
    tau: float | None = None,
    budget: int = 2400,
    rankf=None,
) -> tuple[tuple[int, int], ...]:
    """Deterministic tabu search over partition counts with fixed eval budget."""
    counts = dict(alloc)
    best_a = alloc
    best_s = ev.score(alloc)
    if rankf is not None:

        def rank(mv):
            return rankf(ev, mv)
    elif tau is None:
        rank = ev.score
    else:

        def rank(mv):
            return ev.target_score(mv, tau)

    best_r = rank(alloc)
    tabu: dict[int, int] = {}
    visited: set[tuple[tuple[int, int], ...]] = {alloc}
    evals = 0

    for it in range(iters):
        used = sorted(counts)
        bm = None
        fb = None
        for a in used:
            targets = sorted(set(used) | set(_tree_variants(ev, a)) | set(extra))
            na = counts[a]
            if na >= 6 and it < 4:
                step_qs = tuple(sorted({1, max(1, na // 4), na // 2}))
            elif na >= 4 and it == 0:
                step_qs = (1, na // 2)
            else:
                step_qs = (1,)
            for b in targets:
                if b == a:
                    continue
                for q in step_qs:
                    nc = dict(counts)
                    nc[a] -= q
                    nc[b] = nc.get(b, 0) + q
                    mv = normalize_alloc(nc)
                    evals += 1
                    if mv in visited:
                        continue
                    r = rank(mv)
                    if tabu.get(b, -1) >= it and not (r < best_r):
                        if fb is None or r < fb[0]:
                            fb = (r, mv, a, b)
                        continue
                    if bm is None or r < bm[0]:
                        bm = (r, mv, a, b)
                    if evals >= budget:
                        break
                if evals >= budget:
                    break
            if evals >= budget:
                break
        if bm is None:
            bm = fb
        if bm is None:
            break
        r, mv, a, b = bm
        counts = dict(mv)
        tabu[a] = it + tenure
        visited.add(mv)
        if r < best_r:
            best_r = r
        s = ev.score(mv)
        if s < best_s:
            best_s, best_a = s, mv
        if tau is not None and r[1] == 0.0:
            break
        if evals >= budget:
            break
    return best_a


def lagrangian_column_boost(
    ctx: GraphContext,
    ev: ExactPhysicsEvaluator,
    init_alloc: tuple[tuple[int, int], ...],
    n_rounds: int = 5,
) -> tuple[tuple[int, int], ...]:
    """Compact Lagrangian/MWU congestion-priced column generation.

    Targets raw-link-throttled and slow-link regimes by pricing congested edges
    (mu[u,v]) and congested nodes (lam_out[u], lam_in[v]) and solving priced DSA
    on a restricted high-value node set.
    """
    if ctx.P < 2 or n_rounds <= 0:
        return init_alloc

    cur_alloc = init_alloc
    cur_sc = ev.score(cur_alloc)
    info = ev.detail(cur_alloc)
    if info["inst"] < 0.0015:
        return cur_alloc

    n = ctx.n
    lam_out = np.zeros(n, dtype=np.float64)
    lam_in = np.zeros(n, dtype=np.float64)
    mu = np.zeros((n, n), dtype=np.float64)

    # Pre-select restricted node set for ultra-fast DW when k <= 9
    use_dw = ctx.k <= 9
    cand_dw: list[int] | None = None
    if use_dw:
        base_set = {ctx.src} | ctx.dst_set
        others = [v for v in range(n) if v not in base_set]
        dst_arr = np.array(ctx.dsts, dtype=np.int32)
        others.sort(
            key=lambda h: (float(ctx.dist[ctx.src, h]) + float(np.mean(ctx.dist[h, dst_arr])), h)
        )
        max_m = n
        while max_m > ctx.k + 1 and (3**ctx.k) * max_m * 0.5 + (2**ctx.k) * max_m * max_m > 900_000:
            max_m -= 1
        cand_dw = sorted(base_set | set(others[: max(0, max_m - len(base_set))]))

    etas = (0.5, 1.5, 3.0, 6.0, 12.0)
    for r in range(n_rounds):
        tmax = info["tmax_p"]
        if tmax <= 0.0:
            break
        U = _INSTANCE_UNIT_COEFF * ctx.nvm * float(len(info["nodes"]))
        eta = etas[r % len(etas)]
        lam_out *= 0.6
        lam_in *= 0.6
        mu *= 0.6

        tnode_out: dict[int, float] = {}
        tnode_in: dict[int, float] = {}
        for (u, v), c in info["cnt"].items():
            s = (c / info["flow"][(u, v)]) / tmax
            s4 = (s * s) * (s * s)
            mu[u, v] += eta * s4 * U / max(info["flow"][(u, v)], 1e-9)
            if s > tnode_out.get(u, 0.0):
                tnode_out[u] = s
            if s > tnode_in.get(v, 0.0):
                tnode_in[v] = s
        for u, s in tnode_out.items():
            d = max(1, len(info["outs"].get(u, ())))
            lam_out[u] += eta * (s**4) * U * tmax / float(d)
        for v, s in tnode_in.items():
            d = max(1, len(info["ins"].get(v, ())))
            lam_in[v] += eta * (s**4) * U * tmax / float(d)

        in_v = set(info["nodes"])
        nn = np.full(
            n,
            _INSTANCE_UNIT_COEFF * ctx.nvm * info["max_unit_t"] * float(ctx.P) * 0.5,
            dtype=np.float64,
        )
        for u in in_v:
            nn[u] = 0.0

        W = ctx.cost + lam_out[:, None] + lam_in[None, :] + mu + nn[None, :]
        W[:, ctx.src] = np.inf
        np.fill_diagonal(W, np.inf)

        dp, np_ = compute_apsp(W, ctx.tput, ctx.src)
        try:
            if use_dw and cand_dw is not None:
                par = solve_dsa_dreyfus_wagner(
                    ctx.src, ctx.dsts, dp, np_, W, ctx.tput, cand_nodes=cand_dw
                )
            else:
                par = solve_dsa_poly(ctx, dp, np_, W, max_hub_rounds=1, max_candidates=6)
        except ValueError:
            continue

        nid = ev.add_tree(par, cap=_POOL_CAP * 4)
        if nid is None:
            continue

        # Test inserting the new column into current allocation (1, half, or all partitions)
        counts = dict(cur_alloc)
        best_mv = None
        best_mv_sc = cur_sc
        for a in sorted(counts.keys()):
            if a == nid:
                continue
            na = counts[a]
            for q in sorted({1, (na + 1) // 2, na}):
                nc = dict(counts)
                nc[a] -= q
                nc[nid] = nc.get(nid, 0) + q
                mv = normalize_alloc(nc)
                sc = ev.score(mv)
                if sc < best_mv_sc:
                    best_mv_sc = sc
                    best_mv = mv
        # Also try balanced K-way split adding nid to all currently active columns
        active_tids = sorted(counts.keys())
        if nid not in active_tids and len(active_tids) + 1 <= ctx.P:
            mv_bal = balanced_alloc(active_tids + [nid], ctx.P)
            sc_bal = ev.score(mv_bal)
            if sc_bal < best_mv_sc:
                best_mv_sc = sc_bal
                best_mv = mv_bal

        if best_mv is not None:
            cur_alloc = _rebalance_alloc_counts(ev, best_mv, max_steps=6)
            cur_sc = ev.score(cur_alloc)
            info = ev.detail(cur_alloc)

    return cur_alloc


def enrich_pool_with_perturbed_solves(
    ctx: GraphContext,
    ev: ExactPhysicsEvaluator,
    base_single: dict[int, int],
    base_info: dict,
) -> None:
    """Enrich TreePool with physics-aware slow-link DSA, hub-rotated solves, and clones."""
    bott = base_info["bott"]
    has_slow_link = False
    if bott is not None:
        bu, bv = bott
        if ctx.tput_l[bu][bv] < 0.70 * min(ctx.egr_l[bu], ctx.ing_l[bv]):
            has_slow_link = True
    if has_slow_link or (base_info["inst"] > 0.025 * max(1e-9, base_info["egress"])):
        inst_scale = _INSTANCE_UNIT_COEFF * float(ctx.k + 1) * ctx.nvm
        safe_t = np.where(ctx.tput > 0.0, ctx.tput, 1e-9)
        inst_mat = np.where(np.isfinite(ctx.cost) & (ctx.tput > 0.0), inst_scale / safe_t, np.inf)
        alphas = (0.2, 0.8) if ctx.k > _EXACT_DW_MAX_K else (0.15, 0.5, 1.0)
        for alpha in alphas:
            W_phys = ctx.cost + alpha * inst_mat
            d_p, n_p = compute_apsp(W_phys, ctx.tput, ctx.src)
            try:
                t_phys = solve_dsa(ctx, d_p, n_p, W_phys, fast_poly=(ctx.k > 8))
                t_phys = optimize_single_arborescence(ctx, ev, t_phys)
                ev.add_tree(t_phys, cap=_POOL_CAP)
            except ValueError:
                pass

    rng = np.random.default_rng(0)
    finite = np.isfinite(ctx.cost)
    t_safe = np.where(ctx.tput > 0.0, ctx.tput, 1.0)
    tinv = np.where(finite, 1.0 / t_safe, 0.0)
    tinv /= max(float(tinv.max()), 1e-12)
    load = np.zeros(ctx.n, dtype=np.float64)
    for _v, u in base_single.items():
        load[u] += 1.0

    if ctx.k <= 8 and (3**ctx.k) * ctx.n <= 800_000:
        n_runs = 5 if ctx.k <= 7 else 3
        for _ in range(n_runs):
            noise = rng.random(ctx.cost.shape)
            Cp = ctx.cost + 1e-7 * (noise + 2.0 * load[:, None] + tinv)
            dp, np_ = compute_apsp(Cp, ctx.tput, ctx.src)
            try:
                par = solve_dsa_dreyfus_wagner(ctx.src, ctx.dsts, dp, np_, Cp, ctx.tput)
                tid = ev.add_tree(par, cap=_POOL_CAP)
                if tid is not None:
                    for u, _v in ev.pool[tid].edges:
                        load[u] += 1.0
            except ValueError:
                pass

    best_eg = min(col.cost for col in ev.pool)
    seeds = [
        col for col in sorted(ev.pool, key=lambda c: (c.cost, c.key)) if col.cost <= best_eg + 1e-6
    ][:4]
    for col in seeds:
        for par in _relay_clones_single(ctx, col.par, limit=3, tol=_EPS_COST):
            ev.add_tree(par, cap=_POOL_CAP)
        for par in _reparent_moves_single(ctx, col.par, tol=_EPS_COST, max_out=16):
            ev.add_tree(par, cap=_POOL_CAP)


# ---------------------------------------------------------------------------
# 6. Adaptive Bottleneck Repair & Bounded Exact-Physics LNS Polish
# ---------------------------------------------------------------------------
def _repair_bottleneck_variants(
    ctx: GraphContext,
    par: dict[int, int],
    bott: tuple[int, int],
    inst_unit: float,
    max_relays: int = 5,
) -> list[dict[int, int]]:
    """Generate bottleneck-relief tree variants allowing controlled egress-for-instance trades."""
    u_star, v_star = bott
    if v_star not in par or par[v_star] != u_star:
        return []

    cost_l = ctx.cost_l
    tput_l = ctx.tput_l
    eg_limit = max(_EPS_COST, inst_unit * float(ctx.P)) + 1e-12
    tree_nodes = set(par.keys()) | {ctx.src}
    ch = _children_map(par)
    out: list[dict[int, int]] = []

    # (a) Re-parent v_star to another node w in tree
    sub_v = _subtree_nodes(v_star, ch)
    reparent_cands: list[tuple[float, float, int]] = []
    for w in sorted(tree_nodes - sub_v - {u_star}):
        if math.isfinite(cost_l[w][v_star]) and tput_l[w][v_star] > 0.0:
            delta = cost_l[w][v_star] - cost_l[u_star][v_star]
            if delta <= eg_limit:
                reparent_cands.append((round(delta, 9), -tput_l[w][v_star], w))
    reparent_cands.sort()
    for _, _, w in reparent_cands[:8]:
        np_ = dict(par)
        np_[v_star] = w
        out.append(np_)

    # (b) Slow-link 2-hop bypass
    raw_t = tput_l[u_star][v_star]
    if raw_t < 0.85 * min(ctx.egr_l[u_star], ctx.ing_l[v_star]):
        bypass_cands: list[tuple[float, float, int]] = []
        for w in range(ctx.n):
            if w in tree_nodes:
                continue
            if not (math.isfinite(cost_l[u_star][w]) and math.isfinite(cost_l[w][v_star])):
                continue
            bt = min(tput_l[u_star][w], tput_l[w][v_star])
            if bt <= raw_t * 1.15:
                continue
            delta = cost_l[u_star][w] + cost_l[w][v_star] - cost_l[u_star][v_star]
            if delta <= eg_limit:
                bypass_cands.append((round(delta, 9), -bt, w))
        bypass_cands.sort()
        for _, _, w in bypass_cands[:4]:
            np_ = dict(par)
            np_[w] = u_star
            np_[v_star] = w
            out.append(np_)

    # (c) Insert fresh relay r off parent(u*) or src
    children = sorted(ch.get(u_star, []))
    gp = par.get(u_star)
    anchors = [a for a in ([gp] if gp is not None else []) + [ctx.src] if a is not None]
    relays: list[tuple[float, float, int, int]] = []
    for r in range(ctx.n):
        if r in tree_nodes:
            continue
        for a in anchors:
            if not (math.isfinite(cost_l[a][r]) and math.isfinite(cost_l[r][v_star])):
                continue
            delta = cost_l[a][r] + cost_l[r][v_star] - cost_l[u_star][v_star]
            if delta <= eg_limit:
                relays.append((round(delta, 9), -min(tput_l[a][r], tput_l[r][v_star]), r, a))
    relays.sort()
    for _, _, r, a in relays[:max_relays]:
        np_ = dict(par)
        np_[r] = a
        np_[v_star] = r
        out.append(np_)
        others = [c for c in children if c != v_star]
        if others:
            np2 = dict(np_)
            for c in others[: len(others) // 2]:
                if math.isfinite(cost_l[r][c]) and cost_l[r][c] <= cost_l[u_star][c] + eg_limit:
                    np2[c] = r
            out.append(np2)

    # (d) Full non-terminal relay clone for u*
    if u_star != ctx.src and u_star not in ctx.dst_set and gp is not None and children:
        base_c = cost_l[gp][u_star] + sum(cost_l[u_star][c] for c in children)
        clones: list[tuple[float, float, int]] = []
        for r in range(ctx.n):
            if r in tree_nodes or not math.isfinite(cost_l[gp][r]):
                continue
            if any(not math.isfinite(cost_l[r][c]) for c in children):
                continue
            delta = cost_l[gp][r] + sum(cost_l[r][c] for c in children) - base_c
            if delta <= eg_limit:
                bt = min([tput_l[gp][r]] + [tput_l[r][c] for c in children])
                clones.append((round(delta, 9), -bt, r))
        clones.sort()
        for _, _, r in clones[:max_relays]:
            np_ = {v: (r if p == u_star else p) for v, p in par.items() if v != u_star}
            np_[r] = gp
            out.append(np_)

    # (e) Move sibling children of u* to alternative tree nodes
    for c in children[:6]:
        if c == v_star:
            continue
        sub_c = _subtree_nodes(c, ch)
        sib_cands: list[tuple[float, float, int]] = []
        for w in sorted(tree_nodes - sub_c - {u_star}):
            if math.isfinite(cost_l[w][c]) and tput_l[w][c] > 0.0:
                delta = cost_l[w][c] - cost_l[u_star][c]
                if delta <= eg_limit:
                    sib_cands.append((round(delta, 9), -tput_l[w][c], w))
        sib_cands.sort()
        for _, _, w in sib_cands[:3]:
            np_ = dict(par)
            np_[c] = w
            out.append(np_)

    return out


def _rebalance_alloc_counts(
    ev: ExactPhysicsEvaluator,
    alloc: tuple[tuple[int, int], ...],
    max_steps: int = 8,
) -> tuple[tuple[int, int], ...]:
    cur = alloc
    cur_sc = ev.score(cur)
    if len(cur) < 2 or ev.P < 2:
        return cur

    for _ in range(max_steps):
        counts = dict(cur)
        tids = sorted(counts.keys())
        best_mv = None
        best_sc = cur_sc
        for a in tids:
            na = counts[a]
            if na <= 1:
                continue
            for b in tids:
                if b == a:
                    continue
                nc = dict(counts)
                nc[a] -= 1
                nc[b] += 1
                mv = normalize_alloc(nc)
                sc = ev.score(mv)
                if sc < best_sc:
                    best_sc = sc
                    best_mv = mv
        if best_mv is None:
            break
        cur = best_mv
        cur_sc = best_sc
    return cur


def adaptive_bottleneck_repair(
    ctx: GraphContext,
    ev: ExactPhysicsEvaluator,
    alloc: tuple[tuple[int, int], ...],
    max_rounds: int = 14,
    work_limit: int = 300_000,
) -> tuple[tuple[int, int], ...]:
    """Iterative bottleneck contention repair accepting any strict exact-physics improvement."""
    cur = _rebalance_alloc_counts(ev, alloc)
    cur_sc = ev.score(cur)
    start_work = ev.eval_work

    for _ in range(max_rounds):
        if ev.eval_work - start_work >= work_limit:
            break
        info = ev.detail(cur)
        bott = info["bott"]
        if bott is None:
            break
        improved = False
        counts = dict(cur)
        for tid in sorted(counts.keys()):
            if bott not in ev.pool[tid].edge_set:
                continue
            variants = _repair_bottleneck_variants(ctx, ev.pool[tid].par, bott, info["inst"])
            na = counts[tid]
            qs = sorted({1, (na + 1) // 2, na})
            for var_par in variants:
                if ev.eval_work - start_work >= work_limit:
                    break
                nj = ev.add_tree(var_par, cap=_POOL_CAP * 6)
                if nj is None or nj == tid:
                    continue
                for q in qs:
                    if q <= 0 or q > na:
                        continue
                    nc = dict(counts)
                    nc[tid] -= q
                    nc[nj] = nc.get(nj, 0) + q
                    mv = normalize_alloc(nc)
                    sc = ev.score(mv)
                    if sc < cur_sc:
                        cur = _rebalance_alloc_counts(ev, mv)
                        cur_sc = ev.score(cur)
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break

    return cur


def _lns_hub_rebuild_alloc(
    ctx: GraphContext,
    ev: ExactPhysicsEvaluator,
    alloc: tuple[tuple[int, int], ...],
    rng: random.Random,
    egress_tol: float,
) -> tuple[tuple[int, int], ...] | None:
    """LNS Hub-Tier Destroy & Repair with asymmetric hub-role specialization."""
    info = ev.detail(alloc)
    bott = info["bott"]
    if bott is None:
        return None

    cost_l = ctx.cost_l
    tput_l = ctx.tput_l
    egr_l = ctx.egr_l
    src_id = ctx.src
    P = ctx.P

    bn_u = bott[0]
    outs = info["outs"]
    if bn_u == src_id or bn_u not in outs:
        non_src = [u for u in outs if u != src_id and len(outs[u]) > 0]
        if not non_src:
            return None
        bn_u = max(non_src, key=lambda u: (len(outs[u]), -u))

    active_nodes = sorted(u for u in info["nodes"] if u != src_id)
    bn_children = sorted(v for (_u, v) in outs.get(bn_u, ()))
    if not bn_children:
        return None

    hub_tier: list[int] = []
    for h in active_nodes:
        ok = True
        for c in bn_children:
            if c == h:
                continue
            if cost_l[h][c] > cost_l[bn_u][c] + egress_tol:
                ok = False
                break
        if ok:
            hub_tier.append(h)

    if len(hub_tier) < 2:
        return None
    hub_set = set(hub_tier)

    entry_pool = [h for h in hub_tier if math.isfinite(cost_l[src_id][h])]
    if not entry_pool:
        return None
    min_ec = min(cost_l[src_id][h] for h in entry_pool)
    entry_pool = [h for h in entry_pool if cost_l[src_id][h] <= min_ec + egress_tol]
    if not entry_pool:
        return None

    leaves = [d for d in ctx.dsts if d not in hub_set]
    for d in leaves:
        if not any(math.isfinite(cost_l[h][d]) for h in hub_tier):
            return None

    if P >= 2 and len(entry_pool) >= 2:
        if len(entry_pool) >= 3 and P >= 3 and rng.random() < 0.25:
            sizes = balanced_counts(P, 3)
        elif P >= 4 and rng.random() < 0.55:
            c0 = max(1, (2 * P) // 5)
            sizes = [c0, P - c0]
        else:
            c0 = P // 2
            sizes = [c0, P - c0]
    else:
        sizes = [P]

    K = len(sizes)
    rng.shuffle(entry_pool)
    tpl_entries = [entry_pool[j % len(entry_pool)] for j in range(K)]

    edge_cnt: dict[tuple[int, int], int] = {}
    out_set: dict[int, set[int]] = {}
    tpl_trees: list[dict[int, int] | None] = [None] * K
    order_tpls = sorted(range(K), key=lambda j: (-sizes[j], j))
    if rng.random() < 0.40:
        order_tpls.reverse()

    specialize = K >= 2 and len(hub_tier) >= 2 and rng.random() < 0.60
    hub_w_assigned: dict[int, int] = {}

    for step_idx, j in enumerate(order_tpls):
        entry = tpl_entries[j]
        w_cnt = sizes[j]
        t_new: dict[int, int] = {entry: src_id}
        edge_cnt[(src_id, entry)] = edge_cnt.get((src_id, entry), 0) + w_cnt
        out_set.setdefault(src_id, set()).add(entry)

        attached = [entry]
        rem_hubs = [h for h in hub_tier if h != entry]
        rng.shuffle(rem_hubs)
        prefer_entry = rng.random() < 0.70

        for h in rem_hubs:
            best_p = -1
            best_sc = (_INF, _INF, _INF, _INF)
            for p_node in attached:
                c = cost_l[p_node][h]
                if not math.isfinite(c):
                    continue
                cur_o = out_set.get(p_node, set())
                new_d = len(cur_o) + (0 if h in cur_o else 1)
                new_m = edge_cnt.get((p_node, h), 0) + w_cnt
                worst_m = max([new_m] + [edge_cnt.get((p_node, ch_n), 0) for ch_n in cur_o])
                load = (worst_m * new_d) / max(1e-9, egr_l[p_node])
                bias = 0.0 if (not prefer_entry or p_node == entry) else 0.015
                sc = (round(c, 9), round(load + bias, 9), float(new_d), -tput_l[p_node][h])
                if sc < best_sc:
                    best_sc = sc
                    best_p = p_node
            if best_p == -1:
                return None
            t_new[h] = best_p
            edge_cnt[(best_p, h)] = edge_cnt.get((best_p, h), 0) + w_cnt
            out_set.setdefault(best_p, set()).add(h)
            hub_w_assigned[best_p] = max(hub_w_assigned.get(best_p, 0), w_cnt)
            attached.append(h)

        rem_leaves = list(leaves)
        rng.shuffle(rem_leaves)
        if specialize:
            zero_out = [h for h in hub_tier if len(out_set.get(h, set())) == 0]
            if zero_out and step_idx == 0 and rng.random() < 0.70:
                leaf_hubs = [zero_out[rng.randrange(len(zero_out))]]
            else:
                other_heavy = [
                    h
                    for h in hub_tier
                    if h != entry
                    and hub_w_assigned.get(h, 0) > w_cnt
                    and len(out_set.get(h, set())) >= 2
                ]
                leaf_hubs = [h for h in hub_tier if h not in other_heavy] or list(hub_tier)
        else:
            leaf_hubs = list(hub_tier)

        # If src itself sits in the same cheap egress tier as bn_u, allow direct src->leaf offloading
        if all(
            math.isfinite(cost_l[src_id][c]) and cost_l[src_id][c] <= cost_l[bn_u][c] + egress_tol
            for c in bn_children
            if c != src_id
        ):
            leaf_hubs = list(leaf_hubs) + [src_id]

        for d in rem_leaves:
            best_p = -1
            best_sc = (_INF, _INF, _INF)
            for p_node in leaf_hubs:
                c = cost_l[p_node][d]
                if not math.isfinite(c):
                    continue
                cur_o = out_set.get(p_node, set())
                new_d = len(cur_o) + (0 if d in cur_o else 1)
                new_m = edge_cnt.get((p_node, d), 0) + w_cnt
                worst_m = max([new_m] + [edge_cnt.get((p_node, ch_n), 0) for ch_n in cur_o])
                load = (worst_m * new_d) / max(1e-9, egr_l[p_node])
                sc = (round(c, 9), round(load, 9), -tput_l[p_node][d])
                if sc < best_sc:
                    best_sc = sc
                    best_p = p_node
            if best_p == -1:
                return None
            t_new[d] = best_p
            edge_cnt[(best_p, d)] = edge_cnt.get((best_p, d), 0) + w_cnt
            out_set.setdefault(best_p, set()).add(d)
            hub_w_assigned[best_p] = max(hub_w_assigned.get(best_p, 0), w_cnt)

        tpl_trees[j] = prune_tree(t_new, src_id, ctx.dst_set)

    counts: dict[int, int] = {}
    for j in range(K):
        tid = ev.add_tree(tpl_trees[j], cap=_POOL_CAP * 6)
        if tid is None:
            return None
        counts[tid] = counts.get(tid, 0) + sizes[j]
    return _rebalance_alloc_counts(ev, normalize_alloc(counts), max_steps=4)


def bounded_lns_polish(
    ctx: GraphContext,
    ev: ExactPhysicsEvaluator,
    init_alloc: tuple[tuple[int, int], ...],
    seed: int = 0,
) -> tuple[tuple[int, int], ...]:
    """Compact deterministic LNS/SA polish with fixed iteration count (zero wall-clock)."""
    rng = random.Random(seed)
    scale = max(1, ctx.k * ctx.P)
    n_iters = max(75, min(140, int(12000 // scale)))

    best_alloc = init_alloc
    best_sc = ev.score(best_alloc)
    cur_alloc = init_alloc
    cur_sc = best_sc

    t_start = max(1e-4, 0.004 * cur_sc[0])
    t_end = 1e-6
    cool = (t_end / t_start) ** (1.0 / max(1, n_iters))
    temp = t_start

    for step in range(n_iters):
        cur_info = ev.detail(cur_alloc)
        eg_tol = min(0.02, cur_info["inst"] * 1.5) if step < n_iters // 3 else _EPS_COST
        r = rng.random()
        cand: tuple[tuple[int, int], ...] | None = None

        if r < 0.38:
            cand = _lns_hub_rebuild_alloc(ctx, ev, cur_alloc, rng, eg_tol)
        elif r < 0.72:
            # Template-level or half-bundle bottleneck re-parent + count rebalance
            counts = dict(cur_alloc)
            tids = sorted(counts.keys())
            bott = cur_info["bott"]
            hot = [t for t in tids if bott is not None and bott in ev.pool[t].edge_set]
            tid = (
                hot[rng.randrange(len(hot))]
                if (hot and rng.random() < 0.75)
                else tids[rng.randrange(len(tids))]
            )
            par = ev.pool[tid].par
            if par:
                nodes_p = sorted(par.keys())
                v = (
                    bott[1]
                    if (bott is not None and bott[1] in par and rng.random() < 0.6)
                    else nodes_p[rng.randrange(len(nodes_p))]
                )
                old_u = par[v]
                alts = [
                    w
                    for w in ([ctx.src] + nodes_p)
                    if w != v
                    and w != old_u
                    and ctx.cost_l[w][v] <= ctx.cost_l[old_u][v] + eg_tol
                    and not is_descendant(par, ctx.src, w, v)
                ]
                if alts:
                    w = alts[rng.randrange(len(alts))]
                    t_new = dict(par)
                    t_new[v] = w
                    nj = ev.add_tree(t_new, cap=_POOL_CAP * 6)
                    if nj is not None and nj != tid:
                        nc = dict(counts)
                        na = nc[tid]
                        # Move half bundle (splits single-tree bottlenecks!) or full template
                        q = (
                            max(1, na // 2)
                            if (na >= 2 and (len(counts) == 1 or rng.random() < 0.55))
                            else na
                        )
                        nc[tid] -= q
                        nc[nj] = nc.get(nj, 0) + q
                        cand = _rebalance_alloc_counts(ev, normalize_alloc(nc), max_steps=4)
        else:
            # Split or swap a non-terminal relay in one template
            counts = dict(cur_alloc)
            tids = sorted(counts.keys())
            tid = tids[rng.randrange(len(tids))]
            par = ev.pool[tid].par
            relays = sorted(u for u in par if u not in ctx.dst_set)
            if relays:
                rel = relays[rng.randrange(len(relays))]
                p_rel = par[rel]
                ch_rel = tuple(sorted(v for v, u in par.items() if u == rel))
                if ch_rel:
                    peers = ctx.find_peer_relays(p_rel, ch_rel, tol=eg_tol, allow_terminals=False)
                    used_all = set(cur_info["nodes"])
                    fresh = [h for h in peers if h not in used_all]
                    if fresh:
                        new_r = fresh[0]
                        t_new = {v: (new_r if u == rel else u) for v, u in par.items() if v != rel}
                        t_new[new_r] = p_rel
                        nj = ev.add_tree(t_new, cap=_POOL_CAP * 6)
                        if nj is not None and nj != tid:
                            nc = dict(counts)
                            q = max(1, nc[tid] // 2) if nc[tid] >= 2 else nc[tid]
                            nc[tid] -= q
                            nc[nj] = nc.get(nj, 0) + q
                            cand = _rebalance_alloc_counts(ev, normalize_alloc(nc), max_steps=4)

        if cand is not None:
            sc = ev.score(cand)
            delta = sc[0] - cur_sc[0]
            accept = False
            if sc < cur_sc:
                accept = True
            elif delta <= 0.0:
                accept = rng.random() < 0.30
            elif temp > 1e-6:
                if rng.random() < math.exp(-delta / temp):
                    accept = True
            if accept:
                cur_alloc = cand
                cur_sc = sc
                if sc < best_sc:
                    best_alloc = cand
                    best_sc = sc

        temp *= cool
        if step == (n_iters * 2) // 3 and cur_sc[0] > best_sc[0] + 1e-4:
            cur_alloc = best_alloc
            cur_sc = best_sc

    return _rebalance_alloc_counts(ev, best_alloc, max_steps=8)


# ---------------------------------------------------------------------------
# 7. Allocate partitions and return routes
# ---------------------------------------------------------------------------
def _serialize_alloc(
    ctx: GraphContext, ev: ExactPhysicsEvaluator, alloc: tuple[tuple[int, int], ...]
) -> "BroadCastTopology":
    bc = BroadCastTopology(ctx.src_name, list(ctx.dst_names), ctx.P)
    nodes = ctx.nodes
    G = ctx.G
    src_idx = ctx.src

    p = 0
    for tid, cnt in alloc:
        col = ev.pool[tid]
        for _ in range(cnt):
            for d_name, d_idx in zip(ctx.dst_names, ctx.dst_ids_all):
                if d_idx == src_idx:
                    bc.set_dst_partition_paths(d_name, p, [])
                    continue
                path_nodes = col.paths[d_idx]
                edges = [
                    [nodes[a], nodes[b], G[nodes[a]][nodes[b]]]
                    for a, b in zip(path_nodes, path_nodes[1:])
                ]
                bc.set_dst_partition_paths(d_name, p, edges)
            p += 1
    return bc


def search_algorithm(src, dsts, G, num_partitions):
    """Return a path for every destination and partition."""
    P = int(num_partitions)
    bc_empty = BroadCastTopology(src, list(dsts), P)
    if not dsts or P <= 0:
        return bc_empty

    ctx = GraphContext(src, dsts, G, P)
    if ctx.k == 0:
        for d_name in ctx.dst_names:
            for p in range(P):
                bc_empty.set_dst_partition_paths(d_name, p, [])
        return bc_empty

    ev = ExactPhysicsEvaluator(ctx)

    # Stage A: Exact (k <= 10) or Polynomial (k > 10) Directed Steiner Arborescence
    raw_tree = solve_dsa(ctx, ctx.dist, ctx.nxt, ctx.cost)
    best_single = optimize_single_arborescence(ctx, ev, raw_tree)
    tid0 = ev.add_tree(best_single)
    if tid0 is None:
        best_single = _shortest_path_fallback(ctx, ctx.nxt)
        tid0 = ev.add_tree(best_single)

    best_alloc: tuple[tuple[int, int], ...] = ((tid0, P),)
    best_sc = ev.score(best_alloc)
    base_info = ev.detail(best_alloc)

    # Stage B: Physics-aware slow-link DSA + perturbed hub-rotation pool enrichment
    enrich_pool_with_perturbed_solves(ctx, ev, best_single, base_info)

    singles = sorted(range(len(ev.pool)), key=lambda t: (ev.score(((t, P),)), t))
    top_single_alloc = ((singles[0], P),)
    if ev.score(top_single_alloc) < best_sc:
        best_alloc = top_single_alloc
        best_sc = ev.score(best_alloc)

    if P >= 2:
        # Stage C: Constructive exact-OPT_DSA multi-tree generators (steiner-relay)
        seed_trees = [ev.pool[singles[0]].par]
        if best_single != seed_trees[0]:
            seed_trees.append(best_single)
        for st_par in seed_trees:
            st_tid = ev.add_tree(st_par)
            st_info = ev.detail(((st_tid, P),)) if st_tid is not None else base_info
            struct_cands: list[list[dict[int, int]]] = []
            struct_cands.extend(build_relay_cloned_candidates(ctx, st_par))
            struct_cands.extend(build_terminal_hub_balanced_candidates(ctx, st_par))
            struct_cands.extend(
                build_bottleneck_subtree_rotation_candidates(ctx, st_par, st_info["bott"])
            )
            for c_trees in struct_cands:
                if len(c_trees) != P:
                    continue
                alloc = ev.trees_to_alloc(c_trees)
                if alloc is None:
                    continue
                sc = ev.score(alloc)
                if sc < best_sc:
                    best_alloc = alloc
                    best_sc = sc

        # Stage C2: O(k) cliff-jumping bottleneck-hub peer split (works for wide k=12..25)
        peer_split = bottleneck_hub_peer_split(ctx, ev, best_alloc, max_rounds=6)
        if ev.score(peer_split) < best_sc:
            best_alloc = peer_split
            best_sc = ev.score(best_alloc)

        # Follow-up bottleneck-subtree rotation if the bottleneck shifted to a second sub-cluster
        post_c_info = ev.detail(best_alloc)
        if post_c_info["bott"] is not None:
            dom_tid = max(best_alloc, key=lambda x: (x[1], -x[0]))[0]
            if post_c_info["bott"] in ev.pool[dom_tid].edge_set:
                sub_cands2 = build_bottleneck_subtree_rotation_candidates(
                    ctx, ev.pool[dom_tid].par, post_c_info["bott"]
                )
                for c_trees in sub_cands2:
                    if len(c_trees) != P:
                        continue
                    alloc2 = ev.trees_to_alloc(c_trees)
                    if alloc2 is None:
                        continue
                    sc2 = ev.score(alloc2)
                    if sc2 < best_sc:
                        best_alloc = alloc2
                        best_sc = sc2

        # Stage C3: Compact Lagrangian congestion-priced column boost (raw-link & slow-link regimes)
        lag_rounds = 5 if ctx.k <= 9 else 2
        lag_alloc = lagrangian_column_boost(ctx, ev, best_alloc, n_rounds=lag_rounds)
        if ev.score(lag_alloc) < best_sc:
            best_alloc = lag_alloc
            best_sc = ev.score(best_alloc)

        # Stage D: Balanced K-way greedy + cliff-crossing load_rank tabu + level_descent (multitree-split)
        singles = sorted(range(len(ev.pool)), key=lambda t: (ev.score(((t, P),)), t))
        cand_ids = singles[: min(20, len(singles))]
        top_pair_ids = cand_ids[: min(12, len(cand_ids))]
        pairs: list[tuple[tuple[float, float, float], tuple[tuple[int, int], ...]]] = []
        for i in range(len(top_pair_ids)):
            for j in range(i + 1, len(top_pair_ids)):
                a = balanced_alloc((top_pair_ids[i], top_pair_ids[j]), P)
                pairs.append((ev.score(a), a))
        pairs.sort()

        k_max = min(P, len(cand_ids), 8)
        greedy_starts = [((singles[0], P),)] + [a for _, a in pairs[:2]]
        greedy_best = best_alloc
        for st in greedy_starts:
            if ev.score(st) < ev.score(greedy_best):
                greedy_best = st
            chosen = [t for t, _ in st]
            for _ in range(len(chosen) + 1, k_max + 1):
                bk = None
                for t in cand_ids:
                    if t in chosen:
                        continue
                    a = balanced_alloc(chosen + [t], P)
                    s = ev.score(a)
                    if bk is None or s < bk[0]:
                        bk = (s, t, a)
                if bk is None:
                    break
                chosen.append(bk[1])
                if bk[0] < ev.score(greedy_best):
                    greedy_best = bk[2]
        if ev.score(greedy_best) < best_sc:
            best_alloc = greedy_best
            best_sc = ev.score(best_alloc)

        extra = cand_ids[:6]
        tabu_budget = max(1200, min(4200, int(24000 // max(1, ctx.k))))
        starts_for_tabu = [best_alloc]
        if ((singles[0], P),) != best_alloc:
            starts_for_tabu.append(((singles[0], P),))

        for st in starts_for_tabu:
            cand_a = tabu_split(ev, st, extra, budget=tabu_budget // 2, rankf=_load_rank)
            sc = ev.score(cand_a)
            if sc < best_sc:
                best_alloc = cand_a
                best_sc = sc

        cur_det = ev.detail(best_alloc)
        if cur_det["inst"] > 0.005:
            cand_tr = tabu_split(
                ev, best_alloc, extra, budget=tabu_budget // 3, rankf=_total_surrogate_rank
            )
            sc = ev.score(cand_tr)
            if sc < best_sc:
                best_alloc = cand_tr
                best_sc = sc

        ld_budget = max(500, tabu_budget // 3)
        for frac in _TARGET_FRACS:
            ev.score(best_alloc)
            cur_tmax = max(ev.tcache[best_alloc][2])
            cand_ld = tabu_split(
                ev,
                best_alloc,
                extra,
                iters=60,
                tau=cur_tmax * frac,
                budget=ld_budget // len(_TARGET_FRACS),
            )
            sc = ev.score(cand_ld)
            if sc < best_sc:
                best_alloc = cand_ld
                best_sc = sc

    # Stage E: Adaptive Bottleneck Repair (flow-pack) + Bounded Exact-Physics LNS Polish (exact-lns)
    repaired = adaptive_bottleneck_repair(ctx, ev, best_alloc, max_rounds=14)
    if ev.score(repaired) < best_sc:
        best_alloc = repaired
        best_sc = ev.score(best_alloc)

    if P >= 2:
        polished = bounded_lns_polish(ctx, ev, best_alloc, seed=0)
        if ev.score(polished) < best_sc:
            best_alloc = polished
            best_sc = ev.score(best_alloc)

        peer_post = bottleneck_hub_peer_split(ctx, ev, best_alloc, max_rounds=3)
        if ev.score(peer_post) < best_sc:
            best_alloc = peer_post
            best_sc = ev.score(best_alloc)

        repaired2 = adaptive_bottleneck_repair(
            ctx, ev, best_alloc, max_rounds=8, work_limit=120_000
        )
        if ev.score(repaired2) < best_sc:
            best_alloc = repaired2
            best_sc = ev.score(best_alloc)

    return _serialize_alloc(ctx, ev, best_alloc)


class BroadCastTopology:
    """The subset of the upstream interface the solver returns."""

    def __init__(self, src, dsts, num_partitions):
        self.src = src
        self.dsts = dsts
        self.num_partitions = num_partitions
        self.paths = {dst: {} for dst in dsts}

    def set_dst_partition_paths(self, dst, partition, path):
        self.paths[dst][str(partition)] = path

    def set_num_partitions(self, num_partitions):
        if num_partitions != self.num_partitions:
            raise ValueError("cannot change the partition count after routing")
