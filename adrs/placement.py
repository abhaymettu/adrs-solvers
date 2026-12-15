"""PRISM model placement for 80 GB GPUs.

Try a pressure threshold with vector packing. Repack the busiest GPUs, then
search small instances under a node budget. The search can stop early.
The separate exact checks in optimality.py establish the result.
"""

import math
import random

GPU_MEM_SIZE = 80


def _gpu_kvpr(w, s):
    rem = GPU_MEM_SIZE - s
    if rem > 0:
        return w / rem
    return 1000000.0


def _eval_bins(bins, ws, ss):
    best = 0.0
    for b in bins:
        k = _gpu_kvpr(sum(ws[i] for i in b), sum(ss[i] for i in b))
        if k > best:
            best = k
    return best


def _lex_key(bw, bs):
    return tuple(sorted((_gpu_kvpr(w, s) for w, s in zip(bw, bs)), reverse=True))


def _lex_better(a, b, tol=1e-12):
    for x, y in zip(a, b):
        if x < y - tol:
            return True
        if x > y + tol:
            return False
    return False


def _analytical_lb(gpu_num, ws, ss):
    n = len(ws)
    if n == 0:
        return 0.0
    total_w = sum(ws)
    total_s = sum(ss)
    free_total = gpu_num * GPU_MEM_SIZE - total_s
    lb = total_w / free_total if free_total > 0 else 0.0
    for i in range(n):
        k = _gpu_kvpr(ws[i], ss[i])
        if k > lb:
            lb = k
    if n > gpu_num:
        for key_fn in (
            lambda i, price=lb: (ws[i] + price * ss[i], ss[i]),
            lambda i: (ss[i], ws[i]),
            lambda i: (ws[i], ss[i]),
        ):
            top = sorted(range(n), key=key_fn, reverse=True)[: gpu_num + 1]
            min_pair = float("inf")
            for a_idx in range(len(top)):
                ia = top[a_idx]
                for b_idx in range(a_idx + 1, len(top)):
                    ib = top[b_idx]
                    s_ab = ss[ia] + ss[ib]
                    k_ab = (
                        (ws[ia] + ws[ib]) / (GPU_MEM_SIZE - s_ab)
                        if s_ab < GPU_MEM_SIZE
                        else 1000000.0
                    )
                    if k_ab < min_pair:
                        min_pair = k_ab
            if min_pair < 1000000.0 and min_pair > lb:
                lb = min_pair
    return lb


def _pack_2d_vector(T, num_bins, items, ws, ss, rng, trials=12):
    """2D vector bin packing (L2-residual, Panigrahy dot-product, BFD) on `items`."""
    n = len(items)
    if n == 0:
        return [[] for _ in range(num_bins)]
    K = T * GPU_MEM_SIZE
    if K <= 0.0:
        if any(ws[i] > 0.0 for i in items):
            return None
        K = 1e-9
    eps = 1e-12 * max(1.0, K)
    inv_K = 1.0 / K
    inv_C = 1.0 / GPU_MEM_SIZE

    vs = {i: ws[i] + T * ss[i] for i in items}
    if any(vs[i] > K + eps or ss[i] >= GPU_MEM_SIZE for i in items):
        return None
    if sum(vs.values()) > num_bins * K + eps:
        return None

    nv = {i: vs[i] * inv_K for i in items}
    ns = {i: ss[i] * inv_C for i in items}
    avg_v = sum(nv.values()) / num_bins
    avg_s = sum(ns.values()) / num_bins

    base_orders = [
        sorted(items, key=lambda i: (nv[i], ns[i], i), reverse=True),
        sorted(items, key=lambda i: (nv[i] + ns[i], nv[i], i), reverse=True),
        sorted(items, key=lambda i: (ns[i], nv[i], i), reverse=True),
        sorted(items, key=lambda i: (avg_v * nv[i] + avg_s * ns[i], i), reverse=True),
        sorted(items, key=lambda i: (ws[i], ss[i], i), reverse=True),
    ]

    for t in range(len(base_orders) + trials):
        if t < len(base_orders):
            order = base_orders[t]
            mode = t % 3  # 0: BFD, 1: L2-residual, 2: dot-product
        else:
            mode = t % 3
            alpha = 0.25 + 0.55 * rng.random()
            scored = {
                i: (alpha * nv[i] + (1.0 - alpha) * ns[i]) * (0.88 + 0.24 * rng.random())
                for i in items
            }
            order = sorted(items, key=lambda i: (scored[i], i), reverse=True)

        rem_v = [K] * num_bins
        rem_s = [GPU_MEM_SIZE] * num_bins
        bins = [[] for _ in range(num_bins)]
        ok = True
        for idx in order:
            v = vs[idx]
            s = ss[idx]
            vi = nv[idx]
            si = ns[idx]
            best_g = -1
            best_score = float("inf")
            for g in range(num_bins):
                rv = rem_v[g]
                rs = rem_s[g]
                if rv + eps >= v and rs > s:
                    if mode == 0:
                        sc = rv - v
                    elif mode == 1:
                        dv = (rv - v) * inv_K
                        ds = (rs - s) * inv_C
                        sc = dv * dv + ds * ds
                    else:
                        sc = -(vi * (rv * inv_K) + si * (rs * inv_C))
                    if sc < best_score:
                        best_score = sc
                        best_g = g
            if best_g < 0:
                ok = False
                break
            bins[best_g].append(idx)
            rem_v[best_g] -= v
            rem_s[best_g] -= s
        if ok:
            if _eval_bins(bins, ws, ss) <= T + 1e-11 * max(1.0, T):
                return bins
    return None


def _exact_pack_at_T(T, num_bins, items, ws, ss, node_limit=25000):
    """Exact leaf-verified integer-scaled symmetry-broken DFS for packing `items` into `num_bins` with max_kvpr <= T."""
    n = len(items)
    if n == 0:
        return "SAT", [[] for _ in range(num_bins)], 1
    K_f = T * GPU_MEM_SIZE
    if K_f <= 0.0:
        if any(ws[i] > 0.0 for i in items):
            return "UNSAT", None, 1
        K_f = 1e-9

    all_int = all(isinstance(ss[i], int) for i in items)
    mem_eps = 1 if all_int else 1e-9

    scale = 1000000000000.0 / max(1e-9, K_f)
    K = int(math.floor(K_f * scale)) + 4
    order = sorted(items, key=lambda i: (ws[i] + T * ss[i], ss[i], i), reverse=True)
    ov = [int(math.floor((ws[i] + T * ss[i]) * scale + 0.5)) for i in order]
    os_ = [ss[i] for i in order]
    ow = [ws[i] for i in order]

    if ov[0] > K or max(os_) >= GPU_MEM_SIZE:
        return "UNSAT", None, 1
    if sum(ov) > num_bins * K or sum(os_) > num_bins * (GPU_MEM_SIZE - mem_eps) + 1e-9:
        return "UNSAT", None, 1

    suf_v = [0] * (n + 1)
    suf_s = [0] * (n + 1)
    min_v = [0] * (n + 1)
    min_s = [GPU_MEM_SIZE] * (n + 1)
    for i in range(n - 1, -1, -1):
        suf_v[i] = suf_v[i + 1] + ov[i]
        suf_s[i] = suf_s[i + 1] + os_[i]
        min_v[i] = ov[i] if (i == n - 1 or ov[i] < min_v[i + 1]) else min_v[i + 1]
        min_s[i] = os_[i] if (i == n - 1 or os_[i] < min_s[i + 1]) else min_s[i + 1]

    half_K = K // 2
    big_end = 0
    while big_end < n and ov[big_end] > half_K:
        big_end += 1
    if big_end > num_bins:
        return "UNSAT", None, 1

    same_prev = [False] * n
    for i in range(1, n):
        if ov[i] == ov[i - 1] and os_[i] == os_[i - 1]:
            same_prev[i] = True

    rem_v = [K] * num_bins
    rem_s = [GPU_MEM_SIZE] * num_bins
    bin_w = [0.0] * num_bins
    bin_s = [0] * num_bins
    assign = [0] * n
    nodes = 0
    hit_limit = False

    start_idx = max(1, big_end)
    for i in range(start_idx):
        if _gpu_kvpr(ow[i], os_[i]) > T:
            return "UNSAT", None, 1
        rem_v[i] -= ov[i]
        rem_s[i] -= os_[i]
        bin_w[i] += ow[i]
        bin_s[i] += os_[i]
        assign[i] = i

    def _leaf_valid():
        for g in range(num_bins):
            if _gpu_kvpr(bin_w[g], bin_s[g]) > T:
                return False
        return True

    def dfs(idx):
        nonlocal nodes, hit_limit
        if idx == n:
            return _leaf_valid()
        if idx == n - 1:
            v, s, w = ov[idx], os_[idx], ow[idx]
            sg = assign[idx - 1] if same_prev[idx] else 0
            for g in range(sg, num_bins):
                if rem_v[g] >= v and rem_s[g] > s:
                    if _gpu_kvpr(bin_w[g] + w, bin_s[g] + s) <= T:
                        bin_w[g] += w
                        bin_s[g] += s
                        if _leaf_valid():
                            assign[idx] = g
                            return True
                        bin_w[g] -= w
                        bin_s[g] -= s
            return False

        nodes += 1
        if nodes > node_limit:
            hit_limit = True
            return False

        v, s, w = ov[idx], os_[idx], ow[idx]
        mv_next, ms_next = min_v[idx + 1], min_s[idx + 1]
        sv_next, ss_next = suf_v[idx + 1], suf_s[idx + 1]
        next_v, next_s = ov[idx + 1], os_[idx + 1]
        sg = assign[idx - 1] if same_prev[idx] else 0

        cands = []
        seen = set()
        for g in range(sg, num_bins):
            rv, rs = rem_v[g], rem_s[g]
            if rv >= v and rs > s:
                if _gpu_kvpr(bin_w[g] + w, bin_s[g] + s) > T:
                    continue
                key = (rv, rs)
                if key in seen:
                    continue
                seen.add(key)
                cands.append((rv - v, rs - s, g))
        if not cands:
            return False
        if len(cands) > 1:
            cands.sort()

        for _, _, g in cands:
            rem_v[g] -= v
            rem_s[g] -= s
            bin_w[g] += w
            bin_s[g] += s
            assign[idx] = g

            usable_v = 0
            usable_s = 0
            can_fit_next = False
            for b in range(num_bins):
                rvb, rsb = rem_v[b], rem_s[b]
                if rvb >= mv_next and rsb > ms_next:
                    usable_v += rvb
                    usable_s += rsb - mem_eps
                    if not can_fit_next and rvb >= next_v and rsb > next_s:
                        can_fit_next = True

            if can_fit_next and usable_v >= sv_next and usable_s + 1e-9 >= ss_next:
                if dfs(idx + 1):
                    return True

            rem_v[g] += v
            rem_s[g] += s
            bin_w[g] -= w
            bin_s[g] -= s
            if hit_limit:
                return False
        return False

    if dfs(start_idx):
        bins = [[] for _ in range(num_bins)]
        for i in range(n):
            bins[assign[i]].append(order[i])
        return "SAT", bins, nodes
    if hit_limit:
        return "LIMIT", None, nodes
    return "UNSAT", None, nodes


def _exact_2bin_repack(items, ws, ss, cur_pair_max):
    k = len(items)
    if k == 0 or k > 14:
        return None
    ordered = sorted(items, key=lambda i: (ss[i], ws[i], i), reverse=True)
    if sum(ss[i] for i in ordered) > 2 * GPU_MEM_SIZE:
        return None
    best_obj = cur_pair_max - 1e-12
    best_mask = -1
    w0, s0 = ws[ordered[0]], ss[ordered[0]]
    if s0 > GPU_MEM_SIZE:
        return None

    def dfs(pos, wA, sA, wB, sB, maskA):
        nonlocal best_obj, best_mask
        if _gpu_kvpr(wA, sA) >= best_obj or _gpu_kvpr(wB, sB) >= best_obj:
            return
        if pos == k:
            obj = max(_gpu_kvpr(wA, sA), _gpu_kvpr(wB, sB))
            if obj < best_obj:
                best_obj = obj
                best_mask = maskA
            return
        it = ordered[pos]
        wi, si = ws[it], ss[it]
        if sA + si <= GPU_MEM_SIZE:
            dfs(pos + 1, wA + wi, sA + si, wB, sB, maskA | (1 << pos))
        if sB + si <= GPU_MEM_SIZE:
            dfs(pos + 1, wA, sA, wB + wi, sB + si, maskA)

    dfs(1, w0, s0, 0.0, 0, 1)
    if best_mask < 0:
        return None
    bA, bB = [], []
    for pos, it in enumerate(ordered):
        (bA if (best_mask >> pos) & 1 else bB).append(it)
    return bA, bB


def _local_polish(bins, bw, bs, ws, ss, gpu_num):
    """Lexicographic multi-bottleneck polish: Exact 2-bin + Exact 3-bin BnB + 2-step ejection chains."""
    for _ in range(160):
        kvprs = [_gpu_kvpr(bw[g], bs[g]) for g in range(gpu_num)]
        cur_max = max(kvprs)
        hot_gpus = [g for g in range(gpu_num) if kvprs[g] >= cur_max - 1e-11]
        improved = False

        # 1) Exact 2-bin repacking for any hot GPU paired with any lower-load partner
        for worst_g in hot_gpus:
            partners = sorted(
                (g for g in range(gpu_num) if g != worst_g and kvprs[g] < kvprs[worst_g] - 1e-12),
                key=lambda g: kvprs[g],
            )
            for g2 in partners:
                res = _exact_2bin_repack(bins[worst_g] + bins[g2], ws, ss, kvprs[worst_g])
                if res is not None:
                    bA, bB = res
                    bins[worst_g], bins[g2] = bA, bB
                    bw[worst_g], bs[worst_g] = sum(ws[i] for i in bA), sum(ss[i] for i in bA)
                    bw[g2], bs[g2] = sum(ws[i] for i in bB), sum(ss[i] for i in bB)
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # 2) Exact 3-bin BnB repacking of (worst_g, g1, g2)
        if gpu_num >= 3:
            for worst_g in hot_gpus[:2]:
                target = kvprs[worst_g] - max(1e-11, kvprs[worst_g] * 1e-10)
                partners = sorted(
                    (g for g in range(gpu_num) if g != worst_g), key=lambda g: kvprs[g]
                )
                cand_partners = partners[: min(7, len(partners))]
                for idx_a in range(len(cand_partners)):
                    g1 = cand_partners[idx_a]
                    for idx_b in range(idx_a + 1, len(cand_partners)):
                        g2 = cand_partners[idx_b]
                        pool = bins[worst_g] + bins[g1] + bins[g2]
                        if len(pool) > 15:
                            continue
                        st, sub_bins, _ = _exact_pack_at_T(target, 3, pool, ws, ss, node_limit=3000)
                        if st == "SAT":
                            for loc_i, g in enumerate((worst_g, g1, g2)):
                                bins[g] = sub_bins[loc_i]
                                bw[g] = sum(ws[i] for i in sub_bins[loc_i])
                                bs[g] = sum(ss[i] for i in sub_bins[loc_i])
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                continue

        # 3) 2-step ejection chain from hot GPU: worst_g -> g1 -> g2
        worst_g = hot_gpus[0]
        best_sub_max = kvprs[worst_g] - 1e-12
        best_chain = None
        for p0, i0 in enumerate(bins[worst_g]):
            w0, s0 = ws[i0], ss[i0]
            k_w_new = _gpu_kvpr(bw[worst_g] - w0, bs[worst_g] - s0)
            if k_w_new >= best_sub_max:
                continue
            for g1 in range(gpu_num):
                if g1 == worst_g:
                    continue
                for p1, i1 in enumerate(bins[g1]):
                    w1, s1 = ws[i1], ss[i1]
                    ns1 = bs[g1] - s1 + s0
                    if ns1 > GPU_MEM_SIZE:
                        continue
                    k1_new = _gpu_kvpr(bw[g1] - w1 + w0, ns1)
                    if k1_new >= best_sub_max:
                        continue
                    for g2 in range(gpu_num):
                        if g2 == worst_g or g2 == g1:
                            continue
                        ns2 = bs[g2] + s1
                        if ns2 > GPU_MEM_SIZE:
                            continue
                        k2_new = _gpu_kvpr(bw[g2] + w1, ns2)
                        if k2_new >= best_sub_max:
                            continue
                        sub_max = max(k_w_new, k1_new, k2_new)
                        if sub_max < best_sub_max:
                            best_sub_max = sub_max
                            best_chain = (worst_g, p0, g1, p1, g2)
        if best_chain is not None:
            gw, p0, g1, p1, g2 = best_chain
            i0 = bins[gw].pop(p0)
            i1 = bins[g1].pop(p1)
            bins[g1].append(i0)
            bins[g2].append(i1)
            bw[gw] -= ws[i0]
            bs[gw] -= ss[i0]
            bw[g1] += ws[i0] - ws[i1]
            bs[g1] += ss[i0] - ss[i1]
            bw[g2] += ws[i1]
            bs[g2] += ss[i1]
            continue
        break
    return max(_gpu_kvpr(bw[g], bs[g]) for g in range(gpu_num))


def compute_model_placement(gpu_num, models):
    """Return GPU indices mapped to the original model objects."""
    if gpu_num < 1 or any(
        m.model_size <= 0 or m.model_size >= GPU_MEM_SIZE or m.req_rate <= 0 or m.slo <= 0
        for m in models
    ):
        raise ValueError("expected positive load, GPU count and sizes below 80 GB")
    if sum(m.model_size for m in models) >= gpu_num * GPU_MEM_SIZE:
        raise ValueError("no room for a cache")
    n = len(models)
    if n == 0:
        return {g: [] for g in range(gpu_num)}
    if gpu_num == 1:
        return {0: list(models)}

    ws = [m.req_rate / m.slo for m in models]
    ss = [m.model_size for m in models]
    all_items = list(range(n))
    rng = random.Random(2026)

    lb = _analytical_lb(gpu_num, ws, ss)

    # Stage 1: Multi-rule 2D Vector Bin Packing parametric bisection
    hi = max(lb * 1.05, 1e-6)
    best_bins = None
    for _ in range(55):
        cand = _pack_2d_vector(hi, gpu_num, all_items, ws, ss, rng, trials=6)
        if cand is not None:
            best_bins = cand
            hi = _eval_bins(cand, ws, ss)
            break
        hi *= 2.0

    if best_bins is None:
        raise ValueError("no finite placement found")

    lo_h = lb
    vec_trials = 18 if n > 20 else 8
    for _ in range(32):
        if hi - lo_h <= 1e-11 * max(1.0, hi):
            break
        mid = 0.5 * (lo_h + hi)
        cand = _pack_2d_vector(mid, gpu_num, all_items, ws, ss, rng, trials=vec_trials)
        if cand is not None:
            best_bins = cand
            actual = _eval_bins(cand, ws, ss)
            hi = actual if actual < mid else mid
        else:
            lo_h = mid

    # Stage 2: Lexicographic Exact 2-bin & 3-bin Bottleneck Polish
    bw = [sum(ws[i] for i in b) for b in best_bins]
    bs = [sum(ss[i] for i in b) for b in best_bins]
    hi = _local_polish(best_bins, bw, bs, ws, ss, gpu_num)
    best_lex = _lex_key(bw, bs)

    # Stage 3: Lexicographic Ruin-and-Recreate LNS (k=3, 4, 5 GPUs with exact sub-BnB + 2D Vector Repack)
    if gpu_num >= 3 and hi > lb + 1e-11 * max(1.0, lb):
        cur_bins = [list(b) for b in best_bins]
        cur_bw = list(bw)
        cur_bs = list(bs)
        lns_iters = 90 if n > 20 else 50
        for it in range(lns_iters):
            if hi <= lb + 1e-11 * max(1.0, lb):
                break
            kvprs = [_gpu_kvpr(cur_bw[g], cur_bs[g]) for g in range(gpu_num)]
            cur_max = max(kvprs)
            worst_g = kvprs.index(cur_max)
            others = [g for g in range(gpu_num) if g != worst_g]
            if gpu_num >= 5 and it % 3 == 2:
                k_ruin = 5
            elif gpu_num >= 4 and it % 2 == 0:
                k_ruin = 4
            else:
                k_ruin = 3
            if it % 4 == 0:
                others.sort(key=lambda g: kvprs[g])
                chosen = [worst_g] + others[: k_ruin - 1]
            else:
                chosen = [worst_g] + rng.sample(others, k_ruin - 1)
            pool = []
            for g in chosen:
                pool.extend(cur_bins[g])
            target_T = cur_max - max(1e-11, cur_max * 1e-10)
            repacked = None
            if len(pool) <= 16:
                st, sub_b, _ = _exact_pack_at_T(target_T, k_ruin, pool, ws, ss, node_limit=3500)
                if st == "SAT":
                    repacked = sub_b
            if repacked is None:
                repacked = _pack_2d_vector(target_T, k_ruin, pool, ws, ss, rng, trials=10)
            if repacked is not None:
                cand_bins = [list(b) for b in cur_bins]
                cand_bw = list(cur_bw)
                cand_bs = list(cur_bs)
                for loc_i, g in enumerate(chosen):
                    cand_bins[g] = repacked[loc_i]
                    cand_bw[g] = sum(ws[i] for i in repacked[loc_i])
                    cand_bs[g] = sum(ss[i] for i in repacked[loc_i])
                cand_obj = _local_polish(cand_bins, cand_bw, cand_bs, ws, ss, gpu_num)
                cand_lex = _lex_key(cand_bw, cand_bs)
                if _lex_better(cand_lex, best_lex):
                    best_lex = cand_lex
                    hi = cand_obj
                    best_bins = [list(b) for b in cand_bins]
                    cur_bins, cur_bw, cur_bs = cand_bins, cand_bw, cand_bs

        # Global 2D-vector restart below current hi for larger instances
        if n > 20 and hi > lb + 1e-11 * max(1.0, lb):
            for _ in range(5):
                target_T = hi - max(1e-11, hi * 1e-10)
                cand = _pack_2d_vector(target_T, gpu_num, all_items, ws, ss, rng, trials=40)
                if cand is None:
                    break
                cbw = [sum(ws[i] for i in b) for b in cand]
                cbs = [sum(ss[i] for i in b) for b in cand]
                cobj = _local_polish(cand, cbw, cbs, ws, ss, gpu_num)
                if cobj < hi - 1e-12:
                    hi = cobj
                    best_bins = cand
                else:
                    break

    # Stage 4: Scale-Aware Global Exact UB-Decrement Branch-and-Bound
    if n <= 34 and hi > lb + 1e-11 * max(1.0, lb):
        total_budget = 100000 if n <= 24 else 35000
        per_probe = 25000 if n <= 24 else 15000
        used = 0
        for _ in range(25):
            if hi <= lb + 1e-11 * max(1.0, lb) or used >= total_budget:
                break
            target = hi - max(1e-11, hi * 1e-10)
            if target < lb:
                target = lb
            st, cand, nd = _exact_pack_at_T(
                target, gpu_num, all_items, ws, ss, node_limit=min(per_probe, total_budget - used)
            )
            used += nd
            if st == "SAT":
                cbw = [sum(ws[i] for i in b) for b in cand]
                cbs = [sum(ss[i] for i in b) for b in cand]
                actual = _local_polish(cand, cbw, cbs, ws, ss, gpu_num)
                if actual < hi - 1e-12:
                    best_bins = cand
                    hi = actual
                else:
                    break
            else:
                break

    return {g: [models[i] for i in best_bins[g]] for g in range(gpu_num)}
