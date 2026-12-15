"""Order transactions by searching a graph of pairwise start-time constraints.

The schedule starts with a portfolio of constructive heuristics. Improve
the best order by moving blocks on the critical path and removing and
reinserting groups of conflicting transactions. The input implements
the UCB-ADRS Workload interface.
"""

import math
import random

import numpy as np

NEG_INF = -10000000
POS_INF = 1000000000


class TxnGraphEngine:
    """Track the earliest and latest starts allowed by conflicting key accesses."""

    def __init__(self, workload):
        n = workload.num_txns
        self.n = n
        raw_txns = workload.txns

        key_txns_set = {}
        key_w_cnt = {}
        key_tot_cnt = {}
        for tid, ops in enumerate(raw_txns):
            seen = set()
            for op_type, key, _, _ in ops:
                seen.add(key)
                key_tot_cnt[key] = key_tot_cnt.get(key, 0) + 1
                if op_type == "w":
                    key_w_cnt[key] = key_w_cnt.get(key, 0) + 1
            for key in seen:
                s = key_txns_set.get(key)
                if s is None:
                    key_txns_set[key] = {tid}
                else:
                    s.add(tid)

        active_keys = sorted(
            k for k, s in key_txns_set.items() if len(s) >= 2 and key_w_cnt.get(k, 0) >= 1
        )
        k2i = {k: i for i, k in enumerate(active_keys)}
        K = len(active_keys)
        self.K = K

        key_weight = [key_w_cnt[k] * 3 + key_tot_cnt[k] for k in active_keys]
        key_txns = [sorted(key_txns_set[k]) for k in active_keys]

        cw = [None] * n
        cr = [None] * n
        uw = [None] * n
        ur = [None] * n
        tlen_m1 = [0] * n
        txn_w_cnt = [0] * n
        txn_r_cnt = [0] * n
        contention_score = [0] * n
        tot_load = [0] * n
        txn_keys = [[] for _ in range(n)]
        txn_key_rw = [None] * n

        key_touches = [[] for _ in range(K)]
        key_w_txns = [[] for _ in range(K)]
        key_r_txns = [[] for _ in range(K)]
        key_pos_map = [{} for _ in range(K)]
        key_w_info = [[] for _ in range(K)]

        key_w_ops = [key_w_cnt[k] for k in active_keys]
        key_r_ops = [key_tot_cnt[k] - key_w_cnt[k] for k in active_keys]

        total_active_ops = 0
        total_active_writes = 0
        op_cost_sum = 0

        for tid, ops in enumerate(raw_txns):
            tlen = ops[0][3] if ops else 0
            tlen_m1[tid] = tlen - 1
            min_w = {}
            max_w = {}
            min_r = {}
            max_r = {}
            wc = 0
            rc = 0
            cscore = 0

            for op_type, key, pos, _ in ops:
                kid = k2i.get(key)
                if kid is None:
                    continue
                total_active_ops += 1
                if op_type == "w":
                    wc += 1
                    total_active_writes += 1
                    cscore += key_weight[kid] * 2
                    if kid not in min_w or pos < min_w[kid]:
                        min_w[kid] = pos
                    if kid not in max_w or pos > max_w[kid]:
                        max_w[kid] = pos
                else:
                    rc += 1
                    cscore += key_weight[kid]
                    if kid not in min_r or pos < min_r[kid]:
                        min_r[kid] = pos
                    if kid not in max_r or pos > max_r[kid]:
                        max_r[kid] = pos

            cw_t = tuple((k, p - 1) for k, p in min_w.items())
            cr_t = tuple((k, p - 1) for k, p in min_r.items() if k not in min_w or p < min_w[k])
            uw_t = tuple((k, p) for k, p in max_w.items())
            ur_t = tuple((k, p) for k, p in max_r.items() if k not in max_w or p > max_w[k])

            cw[tid] = cw_t
            cr[tid] = cr_t
            uw[tid] = uw_t
            ur[tid] = ur_t
            txn_w_cnt[tid] = wc
            txn_r_cnt[tid] = rc
            contention_score[tid] = cscore
            op_cost_sum += len(cw_t) + len(cr_t) + len(uw_t) + len(ur_t) + 2

            # Exact tot_load priority metric (includes all distinct touched keys)
            tl_val = 0
            for k in min_w:
                tl_val += key_w_ops[k] + key_r_ops[k]
            for k in min_r:
                tl_val += key_w_ops[k]
            tot_load[tid] = tl_val

            krw = []
            tk_list = txn_keys[tid]
            all_k = set(min_w.keys()) | set(min_r.keys())
            for k in all_k:
                has_w = k in min_w
                wmi = min_w[k] if has_w else POS_INF
                wma = max_w[k] if has_w else -1
                rmi = min_r[k] if k in min_r else POS_INF
                rma = max_r[k] if k in max_r else -1
                a_min = wmi if wmi < rmi else rmi
                a_max = wma if wma > rma else rma
                key_touches[k].append((tid, a_max, a_min, wma, wmi, rmi, has_w))
                key_pos_map[k][tid] = a_min
                tk_list.append((k, has_w, a_min, a_max))
                if has_w:
                    krw.append((k, 1))
                    key_w_txns[k].append(tid)
                    key_w_info[k].append((a_min - 1, wma - a_min + 1, tlen - wma, tid))
                else:
                    krw.append((k, 0))
                    key_r_txns[k].append(tid)
            txn_key_rw[tid] = tuple(krw)

        # Exact provable per-key disjoint-interval makespan lower bound
        exact_lb = max((t + 1 for t in tlen_m1), default=0)
        for k in range(K):
            info = key_w_info[k]
            if not info:
                continue
            if len(info) == 1:
                h, sp, tl, _ = info[0]
                cand_lb = h + sp + tl
            else:
                tot_span = sum(x[1] for x in info)
                by_h = sorted(info, key=lambda x: x[0])[:2]
                by_t = sorted(info, key=lambda x: x[2])[:2]
                best_ht = POS_INF
                for h, _, _, ta in by_h:
                    for _, _, tl, tb in by_t:
                        if ta != tb and h + tl < best_ht:
                            best_ht = h + tl
                cand_lb = tot_span + best_ht
            if cand_lb > exact_lb:
                exact_lb = cand_lb

        # Exact pairwise LAG[N, N] and live blocking-key attribution lag_key[N, N]
        lag = np.full((n, n), NEG_INF, dtype=np.int32)
        lag_key = np.full((n, n), -1, dtype=np.int16)

        for kid, touches in enumerate(key_touches):
            if len(touches) <= 1:
                continue
            tids = np.array([x[0] for x in touches], dtype=np.int32)
            max_any_arr = np.array([x[1] for x in touches], dtype=np.int32)
            max_w_arr = np.array([x[3] for x in touches], dtype=np.int32)
            min_w_arr = np.array([x[4] for x in touches], dtype=np.int32)
            min_r_arr = np.array([x[5] for x in touches], dtype=np.int32)
            has_w_arr = np.array([x[6] for x in touches], dtype=np.bool_)

            if np.any(has_w_arr):
                w_tids = tids[has_w_arr]
                any_to_w = max_any_arr[:, None] - min_w_arr[has_w_arr][None, :] + 1
                ix1 = np.ix_(tids, w_tids)
                sub = lag[ix1]
                better = any_to_w > sub
                if np.any(better):
                    sub[better] = any_to_w[better]
                    lag[ix1] = sub
                    lk = lag_key[ix1]
                    lk[better] = kid
                    lag_key[ix1] = lk

                r_mask = min_r_arr < POS_INF // 2
                if np.any(r_mask):
                    r_tids = tids[r_mask]
                    w_to_r = max_w_arr[has_w_arr][:, None] - min_r_arr[r_mask][None, :] + 1
                    ix2 = np.ix_(w_tids, r_tids)
                    sub2 = lag[ix2]
                    better2 = w_to_r > sub2
                    if np.any(better2):
                        sub2[better2] = w_to_r[better2]
                        lag[ix2] = sub2
                        lk2 = lag_key[ix2]
                        lk2[better2] = kid
                        lag_key[ix2] = lk2

        np.fill_diagonal(lag, NEG_INF)
        np.fill_diagonal(lag_key, -1)
        lag_t = np.ascontiguousarray(lag.T)
        pos_lag = np.maximum(0, lag).astype(np.int32)
        pos_lag_t = np.ascontiguousarray(pos_lag.T)

        lag_sym = np.maximum(lag, lag_t)
        top_nbrs = []
        for i in range(n):
            row = lag_sym[i]
            valid = np.where(row > NEG_INF)[0]
            if valid.size > 0:
                order_v = valid[np.argsort(-row[valid], kind="mergesort")]
                top_nbrs.append(order_v.tolist())
            else:
                top_nbrs.append([])

        self.cw = cw
        self.cr = cr
        self.uw = uw
        self.ur = ur
        self.tlen_m1 = tlen_m1
        self.tlen_np = np.array(tlen_m1, dtype=np.int32)
        self.txn_w_cnt = txn_w_cnt
        self.txn_r_cnt = txn_r_cnt
        self.contention_score = contention_score
        self.tot_load = tot_load
        self.txn_keys = txn_keys
        self.txn_key_rw = txn_key_rw
        self.key_txns = key_txns
        self.key_w_txns = key_w_txns
        self.key_r_txns = key_r_txns
        self.key_pos_map = key_pos_map
        self.key_w_count = [len(x) for x in key_w_txns]
        self.key_r_count = [len(x) for x in key_r_txns]
        self.exact_lb = exact_lb
        self.lag = lag
        self.lag_t = lag_t
        self.pos_lag = pos_lag
        self.pos_lag_t = pos_lag_t
        self.lag_key = lag_key
        self.top_nbrs = top_nbrs
        self.avg_ops = total_active_ops / float(max(1, n))
        self.avg_op_cost = op_cost_sum / float(max(1, n))
        self.write_frac = total_active_writes / float(max(1, total_active_ops))

    def eval_fb(self, seq):
        """Ultra-lean exact O(m * ops) 2-array forward-backward returning (ms, st_np, q_np)."""
        m = len(seq)
        if m == 0:
            e = np.empty(0, dtype=np.int32)
            return 0, e, e
        K = self.K
        cw = self.cw
        cr = self.cr
        uw = self.uw
        ur = self.ur
        tm1 = self.tlen_m1

        fw = [0] * K
        fr = [0] * K
        sts = [0] * m
        ms = 0
        for i in range(m):
            tid = seq[i]
            st = 1
            for k, pm1 in cw[tid]:
                c = fw[k] - pm1
                if c > st:
                    st = c
            for k, pm1 in cr[tid]:
                c = fr[k] - pm1
                if c > st:
                    st = c
            sts[i] = st
            end = st + tm1[tid]
            if end > ms:
                ms = end
            for k, pos in uw[tid]:
                t1 = st + pos
                fw[k] = t1
                fr[k] = t1
            for k, pos in ur[tid]:
                t1 = st + pos
                if t1 > fw[k]:
                    fw[k] = t1

        ba = [NEG_INF] * K
        bw = [NEG_INF] * K
        qs = [0] * m
        for i in range(m - 1, -1, -1):
            tid = seq[i]
            q = tm1[tid]
            for k, pos in uw[tid]:
                c = pos + ba[k]
                if c > q:
                    q = c
            for k, pos in ur[tid]:
                c = pos + bw[k]
                if c > q:
                    q = c
            qs[i] = q
            for k, pm1 in cw[tid]:
                v = q - pm1
                if v > ba[k]:
                    ba[k] = v
                if v > bw[k]:
                    bw[k] = v
            for k, pm1 in cr[tid]:
                v = q - pm1
                if v > ba[k]:
                    ba[k] = v

        return ms, np.array(sts, dtype=np.int32), np.array(qs, dtype=np.int32)

    def eval_fb_with_states(self, seq):
        """Forward-backward saving prefix/suffix states + pref_ms for O(1) VND pruning."""
        m = len(seq)
        K = self.K
        cw = self.cw
        cr = self.cr
        uw = self.uw
        ur = self.ur
        tm1 = self.tlen_m1

        fw = [0] * K
        fr = [0] * K
        pref_fw = [fw.copy()]
        pref_fr = [fr.copy()]
        pref_ms = [0]
        sts = [0] * m
        ms = 0

        for i in range(m):
            tid = seq[i]
            st = 1
            for k, pm1 in cw[tid]:
                c = fw[k] - pm1
                if c > st:
                    st = c
            for k, pm1 in cr[tid]:
                c = fr[k] - pm1
                if c > st:
                    st = c
            sts[i] = st
            end = st + tm1[tid]
            if end > ms:
                ms = end
            for k, pos in uw[tid]:
                t1 = st + pos
                fw[k] = t1
                fr[k] = t1
            for k, pos in ur[tid]:
                t1 = st + pos
                if t1 > fw[k]:
                    fw[k] = t1
            pref_fw.append(fw.copy())
            pref_fr.append(fr.copy())
            pref_ms.append(ms)

        ba = [NEG_INF] * K
        bw = [NEG_INF] * K
        suff_ba = [None] * (m + 1)
        suff_bw = [None] * (m + 1)
        suff_ba[m] = ba.copy()
        suff_bw[m] = bw.copy()
        qs = [0] * m

        for i in range(m - 1, -1, -1):
            tid = seq[i]
            q = tm1[tid]
            for k, pos in uw[tid]:
                c = pos + ba[k]
                if c > q:
                    q = c
            for k, pos in ur[tid]:
                c = pos + bw[k]
                if c > q:
                    q = c
            qs[i] = q
            for k, pm1 in cw[tid]:
                v = q - pm1
                if v > ba[k]:
                    ba[k] = v
                if v > bw[k]:
                    bw[k] = v
            for k, pm1 in cr[tid]:
                v = q - pm1
                if v > ba[k]:
                    ba[k] = v
            suff_ba[i] = ba.copy()
            suff_bw[i] = bw.copy()

        st_np = np.array(sts, dtype=np.int32)
        q_np = np.array(qs, dtype=np.int32)
        return ms, st_np, q_np, sts, qs, (pref_fw, pref_fr, pref_ms, suff_ba, suff_bw)

    def remove_block_incremental(self, seq, start, blen, st_list, q_list, states, ms_prune=None):
        """Exact half-pass block removal with O(1) pref_ms check and forward early-abort."""
        pref_fw, pref_fr, pref_ms, suff_ba, suff_bw = states
        ms_b = pref_ms[start]
        if ms_prune is not None and ms_b >= ms_prune:
            return ms_b, None, None

        n = len(seq)
        m = n - blen
        cw = self.cw
        cr = self.cr
        uw = self.uw
        ur = self.ur
        tm1 = self.tlen_m1

        fw = pref_fw[start].copy()
        fr = pref_fr[start].copy()
        st_base = st_list[:start] + [0] * (m - start)

        for i in range(start, m):
            tid = seq[i + blen]
            st = 1
            for k, pm1 in cw[tid]:
                c = fw[k] - pm1
                if c > st:
                    st = c
            for k, pm1 in cr[tid]:
                c = fr[k] - pm1
                if c > st:
                    st = c
            st_base[i] = st
            end = st + tm1[tid]
            if end > ms_b:
                ms_b = end
                if ms_prune is not None and ms_b >= ms_prune:
                    return ms_b, None, None
            for k, pos in uw[tid]:
                t1 = st + pos
                fw[k] = t1
                fr[k] = t1
            for k, pos in ur[tid]:
                t1 = st + pos
                if t1 > fw[k]:
                    fw[k] = t1

        ba = suff_ba[start + blen].copy()
        bw = suff_bw[start + blen].copy()
        q_base = [0] * start + q_list[start + blen :]
        for i in range(start - 1, -1, -1):
            tid = seq[i]
            q = tm1[tid]
            for k, pos in uw[tid]:
                c = pos + ba[k]
                if c > q:
                    q = c
            for k, pos in ur[tid]:
                c = pos + bw[k]
                if c > q:
                    q = c
            q_base[i] = q
            for k, pm1 in cw[tid]:
                v = q - pm1
                if v > ba[k]:
                    ba[k] = v
                if v > bw[k]:
                    bw[k] = v
            for k, pm1 in cr[tid]:
                v = q - pm1
                if v > ba[k]:
                    ba[k] = v

        return ms_b, np.array(st_base, dtype=np.int32), np.array(q_base, dtype=np.int32)

    def eval_fwd_only(self, seq):
        """Exact O(m * ops) forward pass returning st_np."""
        m = len(seq)
        K = self.K
        cw = self.cw
        cr = self.cr
        uw = self.uw
        ur = self.ur
        fw = [0] * K
        fr = [0] * K
        sts = [0] * m
        for i in range(m):
            tid = seq[i]
            st = 1
            for k, pm1 in cw[tid]:
                c = fw[k] - pm1
                if c > st:
                    st = c
            for k, pm1 in cr[tid]:
                c = fr[k] - pm1
                if c > st:
                    st = c
            sts[i] = st
            for k, pos in uw[tid]:
                t1 = st + pos
                fw[k] = t1
                fr[k] = t1
            for k, pos in ur[tid]:
                t1 = st + pos
                if t1 > fw[k]:
                    fw[k] = t1
        return np.array(sts, dtype=np.int32)

    def eval_bwd_only(self, seq):
        """Exact O(m * ops) backward pass returning q_np."""
        m = len(seq)
        K = self.K
        cw = self.cw
        cr = self.cr
        uw = self.uw
        ur = self.ur
        tm1 = self.tlen_m1
        ba = [NEG_INF] * K
        bw = [NEG_INF] * K
        qs = [0] * m
        for i in range(m - 1, -1, -1):
            tid = seq[i]
            q = tm1[tid]
            for k, pos in uw[tid]:
                c = pos + ba[k]
                if c > q:
                    q = c
            for k, pos in ur[tid]:
                c = pos + bw[k]
                if c > q:
                    q = c
            qs[i] = q
            for k, pm1 in cw[tid]:
                v = q - pm1
                if v > ba[k]:
                    ba[k] = v
                if v > bw[k]:
                    bw[k] = v
            for k, pm1 in cr[tid]:
                v = q - pm1
                if v > ba[k]:
                    ba[k] = v
        return np.array(qs, dtype=np.int32)

    def hybrid_insert_update(self, seq, st_arr, q_arr, slot, item, st_item, q_item, base_idx=None):
        """Exact one-sided / two-sided O(m) fast-skip insert update; falls back to O(m*ops) 2-array pass."""
        m = len(seq)
        lag = self.lag
        if base_idx is None:
            base_idx = np.asarray(seq, dtype=np.int32)

        suf_unchanged = True
        if slot < m:
            if np.any(st_item + lag[item, base_idx[slot:]] > st_arr[slot:]):
                suf_unchanged = False

        pre_unchanged = True
        if slot > 0:
            if np.any(lag[base_idx[:slot], item] + q_item > q_arr[:slot]):
                pre_unchanged = False

        seq.insert(slot, item)
        n_new = m + 1

        if suf_unchanged and pre_unchanged:
            st_new = np.empty(n_new, dtype=np.int32)
            q_new = np.empty(n_new, dtype=np.int32)
            if slot > 0:
                st_new[:slot] = st_arr[:slot]
                q_new[:slot] = q_arr[:slot]
            st_new[slot] = st_item
            q_new[slot] = q_item
            if slot < m:
                st_new[slot + 1 :] = st_arr[slot:]
                q_new[slot + 1 :] = q_arr[slot:]
            return st_new, q_new

        if pre_unchanged:
            q_new = np.empty(n_new, dtype=np.int32)
            if slot > 0:
                q_new[:slot] = q_arr[:slot]
            q_new[slot] = q_item
            if slot < m:
                q_new[slot + 1 :] = q_arr[slot:]
            return self.eval_fwd_only(seq), q_new

        if suf_unchanged:
            st_new = np.empty(n_new, dtype=np.int32)
            if slot > 0:
                st_new[:slot] = st_arr[:slot]
            st_new[slot] = st_item
            if slot < m:
                st_new[slot + 1 :] = st_arr[slot:]
            return st_new, self.eval_bwd_only(seq)

        _, st_new, q_new = self.eval_fb(seq)
        return st_new, q_new

    def eval_swap_lb(self, seq, u, v, states):
        """Fast O((v-u+1)*ops) exact lower bound on makespan after swapping seq[u] and seq[v]."""
        pref_fw, pref_fr, _, suff_ba, suff_bw = states
        cw = self.cw
        cr = self.cr
        uw = self.uw
        ur = self.ur
        tm1 = self.tlen_m1

        d = v - u + 1
        win = seq[u : v + 1]
        win[0], win[-1] = win[-1], win[0]

        fw = pref_fw[u].copy()
        fr = pref_fr[u].copy()
        sts = [1] * d
        for i in range(d):
            tid = win[i]
            st = 1
            for k, pm1 in cw[tid]:
                c = fw[k] - pm1
                if c > st:
                    st = c
            for k, pm1 in cr[tid]:
                c = fr[k] - pm1
                if c > st:
                    st = c
            sts[i] = st
            for k, pos in uw[tid]:
                t1 = st + pos
                fw[k] = t1
                fr[k] = t1
            for k, pos in ur[tid]:
                t1 = st + pos
                if t1 > fw[k]:
                    fw[k] = t1

        ba = suff_ba[v + 1].copy()
        bw = suff_bw[v + 1].copy()
        max_path = 0
        for i in range(d - 1, -1, -1):
            tid = win[i]
            q = tm1[tid]
            for k, pos in uw[tid]:
                c = pos + ba[k]
                if c > q:
                    q = c
            for k, pos in ur[tid]:
                c = pos + bw[k]
                if c > q:
                    q = c
            p_len = sts[i] + q
            if p_len > max_path:
                max_path = p_len
            for k, pm1 in cw[tid]:
                val = q - pm1
                if val > ba[k]:
                    ba[k] = val
                if val > bw[k]:
                    bw[k] = val
            for k, pm1 in cr[tid]:
                val = q - pm1
                if val > ba[k]:
                    ba[k] = val
        return max_path


def surrogate_from_st_q(st_np, q_np, ms):
    """Exact slack surrogate tuple (ms, crit_cnt, near_p, sum_path)."""
    pl = st_np + q_np
    crit_cnt = int(np.count_nonzero(pl == ms))
    diff = pl - (ms - 4)
    near_mask = diff > 0
    near_p = int(np.dot(diff[near_mask], diff[near_mask])) if np.any(near_mask) else 0
    sum_path = int(pl.sum())
    return ms, crit_cnt, near_p, sum_path


def extract_crit_edges_vec(seq, st, crit_indices, lag):
    """Vectorized NumPy extraction of tight critical edges (lag, u_idx, v_idx)."""
    if len(crit_indices) < 2:
        return []
    c_arr = np.asarray(crit_indices, dtype=np.int32)
    c_tids = np.asarray([seq[i] for i in crit_indices], dtype=np.int32)
    c_st = st[c_arr]
    sub_l = lag[np.ix_(c_tids, c_tids)]
    tight = (c_st[:, None] + sub_l) == c_st[None, :]
    iu, iv = np.nonzero(np.triu(tight, k=1))
    if len(iu) == 0:
        return []
    lags = sub_l[iu, iv]
    order = np.argsort(-lags, kind="mergesort")
    return [(int(lags[idx]), int(c_arr[iu[idx]]), int(c_arr[iv[idx]])) for idx in order]


def best_insert_slot_exact(x, base_idx, base_st, base_q, ms_base, eng, forbid_pos=-1):
    """Exact O(m) all-slots eval with unclamped path_x + pos_lag triangle-lag tie-break."""
    m = len(base_idx)
    tm1 = eng.tlen_m1[x]
    if m == 0:
        ms0 = tm1 + 1
        return ms0, ms0, 0, 1, tm1

    lag = eng.lag
    lag_t = eng.lag_t
    pos_lag = eng.pos_lag
    pos_lag_t = eng.pos_lag_t

    st_x = np.empty(m + 1, dtype=np.int32)
    st_x[0] = 1
    np.maximum.accumulate(base_st + lag_t[x, base_idx], out=st_x[1:])
    np.maximum(st_x[1:], 1, out=st_x[1:])

    q_x = np.empty(m + 1, dtype=np.int32)
    q_x[m] = tm1
    q_x[:m] = np.maximum.accumulate((lag[x, base_idx] + base_q)[::-1])[::-1]
    np.maximum(q_x[:m], tm1, out=q_x[:m])

    path_x = st_x + q_x
    if forbid_pos >= 0:
        path_x = path_x.copy()
        path_x[forbid_pos] = POS_INF

    min_path = int(np.min(path_x))
    ties = np.flatnonzero(path_x == min_path)
    if len(ties) == 1:
        best_slot = int(ties[0])
    else:
        best_slot = int(ties[0])
        best_key = (POS_INF, POS_INF)
        for p in ties:
            pi = int(p)
            left_c = int(pos_lag_t[x, base_idx[pi - 1]]) if pi > 0 else 0
            right_c = int(pos_lag[x, base_idx[pi]]) if pi < m else 0
            old_c = int(pos_lag[base_idx[pi - 1], base_idx[pi]]) if (0 < pi < m) else 0
            key = (left_c + right_c - old_c, int(st_x[pi]))
            if key < best_key:
                best_key = key
                best_slot = pi

    best_ms = ms_base if ms_base > min_path else min_path
    return best_ms, min_path, best_slot, int(st_x[best_slot]), int(q_x[best_slot])


def best_block_insert_exact(blk, base_idx, base_st, base_q, ms_base, eng, try_reverse=True):
    """Exact O(b^2 * m) max-plus block transfer M[u, v] for fwd & reversed block."""
    m = len(base_idx)
    b = len(blk)
    lag = eng.lag
    lag_t = eng.lag_t
    tm1 = eng.tlen_m1

    E = np.empty((b, m + 1), dtype=np.int32)
    Q = np.empty((b, m + 1), dtype=np.int32)
    for u in range(b):
        xu = blk[u]
        E[u, 0] = 1
        if m > 0:
            np.maximum.accumulate(base_st + lag_t[xu, base_idx], out=E[u, 1:])
            np.maximum(E[u, 1:], 1, out=E[u, 1:])
            Q[u, :m] = np.maximum.accumulate((lag[xu, base_idx] + base_q)[::-1])[::-1]
            np.maximum(Q[u, :m], tm1[xu], out=Q[u, :m])
        Q[u, m] = tm1[xu]

    def _eval_ord(ord_idx):
        M = np.full((b, b), NEG_INF, dtype=np.int32)
        for u in range(b):
            M[u, u] = 0
            for v in range(u + 1, b):
                xv = blk[ord_idx[v]]
                best_d = NEG_INF
                for w in range(u, v):
                    mw = int(M[u, w])
                    if mw > NEG_INF // 2:
                        d = mw + int(lag[blk[ord_idx[w]], xv])
                        if d > best_d:
                            best_d = d
                M[u, v] = best_d

        path_p = np.full(m + 1, NEG_INF, dtype=np.int32)
        for u in range(b):
            eu = E[ord_idx[u]]
            for v in range(u, b):
                muv = int(M[u, v])
                if muv > NEG_INF // 2:
                    np.maximum(path_p, eu + muv + Q[ord_idx[v]], out=path_p)
        best_slot = int(np.argmin(path_p))
        best_path = int(path_p[best_slot])
        best_ms = ms_base if ms_base > best_path else best_path
        return best_ms, best_path, best_slot

    fwd_ord = list(range(b))
    best_ms, best_path, best_slot = _eval_ord(fwd_ord)
    best_rev = False
    if try_reverse and b >= 2:
        r_ms, r_path, r_slot = _eval_ord(fwd_ord[::-1])
        if (r_ms, r_path) < (best_ms, best_path):
            best_ms, best_path, best_slot, best_rev = r_ms, r_path, r_slot, True
    return best_ms, best_path, best_slot, best_rev


# ---------------------------------------------------------------------------
# Stage 1 Constructors: FRB2-NEH + Key-MFAS Push + Bwd Beam
# ---------------------------------------------------------------------------


def chrono_stateful_beam_bwd(eng, bw=16):
    """Vectorized backward own_plus_delta stateful beam search."""
    n = eng.n
    M_mat = eng.lag_t
    init_v = eng.tlen_np + 1
    bits = [1 << i for i in range(n)]
    beam = [(init_v, np.arange(n, dtype=np.int32), 0, 0, [])]
    top_k_base = bw + 4

    for _ in range(n):
        best_by_mask = {}
        for p_idx, (v, rem, ms, mask, _) in enumerate(beam):
            R = len(rem)
            starts = v[rem]
            new_v = np.maximum(starts[None, :], starts[:, None] + M_mat[rem][:, rem])
            new_ms = np.maximum(ms, starts)
            lb = np.maximum(ms, new_v.max(axis=1))
            delta = (new_v - starts[None, :]).sum(axis=1)
            s1 = starts * max(1, R - 1) + delta

            top_k = min(R, top_k_base)
            idxs = np.argpartition(s1, top_k - 1)[:top_k].tolist() if top_k < R else range(R)
            rem_l = rem.tolist()
            s1_l = s1.tolist()
            lb_l = lb.tolist()
            nms_l = new_ms.tolist()
            for i in idxs:
                tid = rem_l[i]
                nm = mask | bits[tid]
                sc = (s1_l[i], lb_l[i], nms_l[i], tid)
                prev = best_by_mask.get(nm)
                if prev is None or sc < prev[0]:
                    best_by_mask[nm] = (sc, p_idx, i, tid, nms_l[i], nm)

        cands = sorted(best_by_mask.values(), key=lambda x: x[0])[:bw]
        next_beam = []
        for _, p_idx, rp, tid, nms, nm in cands:
            v_p, rem_p, _, _, seq_p = beam[p_idx]
            nrem = np.concatenate((rem_p[:rp], rem_p[rp + 1 :]))
            next_beam.append(
                (np.maximum(v_p, int(v_p[tid]) + M_mat[tid]), nrem, nms, nm, seq_p + [tid])
            )
        beam = next_beam

    best = min(beam, key=lambda s: s[2])
    return best[2], list(reversed(best[4]))


def compute_key_mfas_order(eng):
    """Weighted key-level Minimum Feedback Arc Set ordering for asymmetric R->W DAG."""
    n = eng.n
    K = eng.K
    active = [k for k in range(K) if eng.key_w_count[k] > 0 and eng.key_r_count[k] > 0]
    if len(active) <= 1:
        return np.zeros(n, dtype=np.float64)

    active_set = set(active)
    edges = {}
    for tid in range(n):
        reads = []
        writes = []
        for kid, has_w, min_p, max_p in eng.txn_keys[tid]:
            if kid in active_set:
                if has_w:
                    writes.append((kid, max_p))
                else:
                    reads.append((kid, min_p))
        for rk, rp in reads:
            for wk, wp in writes:
                if rk == wk:
                    continue
                diff = wp - rp
                if diff > 0:
                    edges[(wk, rk)] = edges.get((wk, rk), 0.0) + float(diff)
                elif diff < 0:
                    edges[(rk, wk)] = edges.get((rk, wk), 0.0) + float(-diff)

    if not edges:
        return np.zeros(n, dtype=np.float64)

    out_w = {k: 0.0 for k in active}
    in_w = {k: 0.0 for k in active}
    adj_out = {k: [] for k in active}
    adj_in = {k: [] for k in active}
    for (u, v), w in edges.items():
        out_w[u] += w
        in_w[v] += w
        adj_out[u].append((v, w))
        adj_in[v].append((u, w))

    rem = set(active)
    cur_out = dict(out_w)
    cur_in = dict(in_w)
    left = []
    right = []
    while rem:
        chosen = None
        for k in sorted(rem):
            if cur_in[k] <= 1e-9:
                chosen = (k, True)
                break
        if chosen is None:
            for k in sorted(rem):
                if cur_out[k] <= 1e-9:
                    chosen = (k, False)
                    break
        if chosen is None:
            best_k = max(rem, key=lambda k: (cur_out[k] - cur_in[k], cur_out[k], -k))
            chosen = (best_k, True)
        k, to_left = chosen
        rem.remove(k)
        (left if to_left else right).append(k)
        for v, w in adj_out[k]:
            if v in rem:
                cur_in[v] -= w
        for u, w in adj_in[k]:
            if u in rem:
                cur_out[u] -= w

    order = left + right[::-1]
    pos_map = {k: idx for idx, k in enumerate(order)}
    in_d = {k: dict(adj_in[k]) for k in active}
    out_d = {k: dict(adj_out[k]) for k in active}
    for _ in range(10):
        improved = False
        for k in list(order):
            old_idx = pos_map[k]
            orig_cost = sum(w for v, w in adj_out[k] if pos_map[v] < old_idx) + sum(
                w for u, w in adj_in[k] if pos_map[u] > old_idx
            )
            cur_cost = sum(in_d[k].values())
            best_cost = cur_cost
            best_slot = 0
            others = [x for x in order if x != k]
            id_k, od_k = in_d[k], out_d[k]
            for slot, x in enumerate(others):
                cur_cost += od_k.get(x, 0.0) - id_k.get(x, 0.0)
                if cur_cost < best_cost - 1e-9:
                    best_cost = cur_cost
                    best_slot = slot + 1
            if best_cost < orig_cost - 1e-9:
                order.pop(old_idx)
                order.insert(best_slot, k)
                for idx, x in enumerate(order):
                    pos_map[x] = idx
                improved = True
        if not improved:
            break

    max_r = float(max(1, len(order)))
    key_rank = [len(order)] * K
    for idx, k in enumerate(order):
        key_rank[k] = idx

    txn_rank = np.zeros(n, dtype=np.float64)
    for tid in range(n):
        wr = []
        rr = []
        for kid, has_w, _, _ in eng.txn_keys[tid]:
            if kid in active_set:
                (wr if has_w else rr).append(key_rank[kid])
        if wr and rr:
            wm, rm = max(wr), min(rr)
            txn_rank[tid] = (0.5 * (wm + rm)) / max_r if wm < rm else (wm / max_r + 0.6)
        elif rr:
            txn_rank[tid] = (min(rr) - 0.5) / max_r
        elif wr:
            txn_rank[tid] = (max(wr) + 0.5) / max_r
        else:
            txn_rank[tid] = 0.5
    return txn_rank


def construct_conflict_push(eng, txn_rank, reverse=False, w_dag=3.0, node_w=None):
    """Construct an order by minimizing the delay imposed on remaining transactions."""
    n = eng.n
    M_mat = eng.lag_t if reverse else eng.lag
    tm1 = eng.tlen_np
    w_node = np.ones(n, dtype=np.float64) if node_w is None else node_w

    v = tm1.copy() if reverse else np.ones(n, dtype=np.int32)
    rem = np.arange(n, dtype=np.int32)
    seq = []
    cur_ms = 0

    for step in range(n):
        r = len(rem)
        if r == 1:
            chosen = int(rem[0])
            seq.append(chosen)
            en = (1 + int(v[chosen])) if reverse else (int(v[chosen]) + int(tm1[chosen]))
            if en > cur_ms:
                cur_ms = en
            break

        cand_v = v[rem]
        sub_m = M_mat[np.ix_(rem, rem)]
        new_v = np.maximum(cand_v[None, :], cand_v[:, None] + sub_m)
        diag_idx = np.arange(r)
        new_v[diag_idx, diag_idx] = cand_v
        push = np.sum((new_v - cand_v[None, :]) * w_node[rem], axis=1)

        if reverse:
            max_lb = np.max(new_v, axis=1) + 1
            new_ms = np.maximum(cur_ms, cand_v + 1)
            score = (
                0.5 * (new_ms - cur_ms)
                + 1.5 * (max_lb - cur_ms)
                + (9.0 / float(max(1, r - 1))) * push
                + 0.2 * cand_v
                - w_dag * txn_rank[rem]
            )
        else:
            rem_l = tm1[rem]
            max_lb = np.max(new_v + rem_l[None, :], axis=1)
            new_ms = np.maximum(cur_ms, cand_v + rem_l)
            frac = step / float(n)
            score = (
                0.6 * (new_ms - cur_ms)
                + 1.5 * (max_lb - cur_ms)
                + (8.0 / float(max(1, r - 1))) * push
                + 0.2 * cand_v
                + w_dag * txn_rank[rem]
                + 0.05 * (frac - 0.5) * rem_l
            )

        best_pos = int(np.argmin(score))
        chosen = int(rem[best_pos])
        vc = int(cand_v[best_pos])
        en = (1 + vc) if reverse else (vc + int(tm1[chosen]))
        if en > cur_ms:
            cur_ms = en
        seq.append(chosen)
        np.maximum(v, vc + M_mat[chosen], out=v)
        rem = np.delete(rem, best_pos)

    if reverse:
        seq.reverse()
    return cur_ms, seq


def lag_insert_construct(eng, order, frb2=False, frb2_plateau=False):
    """Exact insertion constructor with hybrid O(m) fast-skip updates + conditional FRB2."""
    first = int(order[0])
    seq = [first]
    ms_b = 1 + eng.tlen_m1[first]
    st_b = np.array([1], dtype=np.int32)
    q_b = np.array([eng.tlen_m1[first]], dtype=np.int32)

    for k_idx in range(1, len(order)):
        item = int(order[k_idx])
        old_ms = ms_b
        base_idx = np.asarray(seq, dtype=np.int32)
        new_ms, min_p, slot, st_x, q_x = best_insert_slot_exact(
            item, base_idx, st_b, q_b, ms_b, eng
        )
        ms_b = new_ms
        st_b, q_b = eng.hybrid_insert_update(
            seq, st_b, q_b, slot, item, st_x, q_x, base_idx=base_idx
        )

        if frb2 and min_p > old_ms and len(seq) >= 4:
            if frb2_plateau:
                # Exact conditional FRB2: always re-insert immediate neighbors to compress plateau
                m = len(seq)
                pos = slot
                for nb_off in (-1, 1):
                    ni = pos + nb_off
                    if 0 <= ni < m:
                        x = seq.pop(ni)
                        ms_t, t_st, t_q = eng.eval_fb(seq)
                        t_idx = np.asarray(seq, dtype=np.int32)
                        c_ms, _, bp, c_stx, c_qx = best_insert_slot_exact(
                            x, t_idx, t_st, t_q, ms_t, eng
                        )
                        st_b, q_b = eng.hybrid_insert_update(
                            seq, t_st, t_q, bp, x, c_stx, c_qx, base_idx=t_idx
                        )
                        ms_b = c_ms
                        if bp <= pos and ni > pos:
                            pos += 1
                        elif bp >= pos and ni < pos:
                            pos -= 1
            else:
                for nb_pos in (slot - 1, slot + 1):
                    if 0 <= nb_pos < len(seq):
                        nb = seq[nb_pos]
                        tmp = seq[:nb_pos] + seq[nb_pos + 1 :]
                        ms_t, t_st, t_q = eng.eval_fb(tmp)
                        if ms_t < ms_b:
                            t_idx = np.asarray(tmp, dtype=np.int32)
                            c_ms, _, c_slot, c_stx, c_qx = best_insert_slot_exact(
                                nb, t_idx, t_st, t_q, ms_t, eng
                            )
                            if c_ms < ms_b:
                                seq = tmp
                                ms_b = c_ms
                                st_b, q_b = eng.hybrid_insert_update(
                                    seq, t_st, t_q, c_slot, nb, c_stx, c_qx, base_idx=t_idx
                                )
                                break
    return ms_b, seq


# ---------------------------------------------------------------------------
# Stage 2 & 4: Unified Critical-Path VND
# ---------------------------------------------------------------------------


def critical_path_vnd(
    seq,
    eng,
    max_passes=12,
    allow_blocks=True,
    max_block=4,
    allow_swaps=True,
    plateau_budget=1,
    node_cap=None,
):
    """O(1) pref_ms + ms_prune incremental VND: 1-shift + plateau + Block M[u,v] + arc swaps."""
    lag = eng.lag
    tm1 = eng.tlen_m1
    exact_lb = eng.exact_lb
    seq = list(seq)
    n = len(seq)

    ms, st, q, st_list, q_list, states = eng.eval_fb_with_states(seq)
    if ms <= exact_lb:
        return ms, seq
    paths = st + q
    crit_cnt = int(np.count_nonzero(paths == ms))
    plateau_used = 0

    for _ in range(max_passes):
        if ms <= exact_lb:
            break
        improved = False
        crit_idx = np.flatnonzero(paths == ms).tolist()
        if not crit_idx:
            break

        crit_order = sorted(crit_idx, key=lambda i: (-tm1[seq[i]], i))
        scan_nodes = crit_order[:node_cap] if node_cap is not None else crit_order

        # Op 1a: Strict-descent critical 1-shift (O(1) pref_ms + ms_prune = ms)
        pref_ms = states[2]
        for pos in scan_nodes:
            if pref_ms[pos] >= ms:
                continue
            x = seq[pos]
            ms_b, b_st, b_q = eng.remove_block_incremental(
                seq, pos, 1, st_list, q_list, states, ms_prune=ms
            )
            if b_st is None:
                continue
            base_seq = seq[:pos] + seq[pos + 1 :]
            base_idx = np.asarray(base_seq, dtype=np.int32)
            cand_ms, _, best_slot, _, _ = best_insert_slot_exact(
                x, base_idx, b_st, b_q, ms_b, eng, forbid_pos=pos
            )
            if cand_ms < ms:
                seq = base_seq[:best_slot] + [x] + base_seq[best_slot:]
                ms, st, q, st_list, q_list, states = eng.eval_fb_with_states(seq)
                paths = st + q
                crit_cnt = int(np.count_nonzero(paths == ms))
                plateau_used = 0
                improved = True
                break

        if improved or ms <= exact_lb:
            continue

        # Op 1b: Compact plateau-breaking critical 1-shift BEFORE Op 2/3
        if plateau_used < plateau_budget and crit_cnt > 1:
            for pos in crit_order[:14]:
                x = seq[pos]
                ms_b, b_st, b_q = eng.remove_block_incremental(
                    seq, pos, 1, st_list, q_list, states, ms_prune=None
                )
                base_seq = seq[:pos] + seq[pos + 1 :]
                base_idx = np.asarray(base_seq, dtype=np.int32)
                cand_ms, cand_path, best_slot, _, _ = best_insert_slot_exact(
                    x, base_idx, b_st, b_q, ms_b, eng, forbid_pos=pos
                )
                if cand_ms == ms and cand_path < ms and best_slot != pos:
                    cand_seq = base_seq[:best_slot] + [x] + base_seq[best_slot:]
                    c_ms, c_st, c_q, c_stl, c_ql, c_states = eng.eval_fb_with_states(cand_seq)
                    c_paths = c_st + c_q
                    c_crit = int(np.count_nonzero(c_paths == c_ms))
                    if (c_ms, c_crit) < (ms, crit_cnt):
                        seq = cand_seq
                        ms, st, q, st_list, q_list, states = c_ms, c_st, c_q, c_stl, c_ql, c_states
                        paths, crit_cnt = c_paths, c_crit
                        plateau_used += 1
                        improved = True
                        break

        if improved or ms <= exact_lb:
            continue

        # Op 2: Exact O(b^2 * m) Critical Block Relocation + Reversal (b = 2..max_block)
        if allow_blocks:
            crit_set = set(crit_idx)
            for b in range(2, min(max_block, n - 1) + 1):
                starts_both = [i for i in range(n - b + 1) if i in crit_set and (i + 1) in crit_set]
                if not starts_both:
                    starts_both = [i for i in crit_idx if i + b <= n]
                cap = 22 if b <= 3 else 12
                for start in starts_both[:cap]:
                    if pref_ms[start] >= ms:
                        continue
                    ms_b, b_st, b_q = eng.remove_block_incremental(
                        seq, start, b, st_list, q_list, states, ms_prune=ms
                    )
                    if b_st is None:
                        continue
                    blk = seq[start : start + b]
                    base_seq = seq[:start] + seq[start + b :]
                    base_idx = np.asarray(base_seq, dtype=np.int32)
                    cand_ms, _, best_slot, is_rev = best_block_insert_exact(
                        blk, base_idx, b_st, b_q, ms_b, eng, try_reverse=True
                    )
                    if cand_ms < ms:
                        ins = blk[::-1] if is_rev else blk
                        seq = base_seq[:best_slot] + ins + base_seq[best_slot:]
                        ms, st, q, st_list, q_list, states = eng.eval_fb_with_states(seq)
                        paths = st + q
                        crit_cnt = int(np.count_nonzero(paths == ms))
                        plateau_used = 0
                        improved = True
                        break
                if improved:
                    break

        if improved or ms <= exact_lb:
            continue

        # Op 3: Window-pruned asymmetric critical-arc & nearby critical-pair swaps
        if allow_swaps:
            cand_pairs = []
            seen_p = set()
            c_edges = extract_crit_edges_vec(seq, st, crit_idx, lag)
            for l_uv, u, v in c_edges:
                if l_uv > 1:
                    asym = l_uv - max(0, int(lag[seq[v], seq[u]]))
                    if asym > 0:
                        cand_pairs.append((asym, u, v))
                        seen_p.add((u, v))
            for idx_a in range(len(crit_idx)):
                u = crit_idx[idx_a]
                for idx_b in range(idx_a + 1, len(crit_idx)):
                    v = crit_idx[idx_b]
                    if v - u > 10:
                        break
                    if (u, v) not in seen_p:
                        cand_pairs.append((0, u, v))
                        seen_p.add((u, v))
            cand_pairs.sort(key=lambda x: (-x[0], x[2] - x[1], x[1]))
            for _, u, v in cand_pairs[:28]:
                if eng.eval_swap_lb(seq, u, v, states) < ms:
                    cand_seq = list(seq)
                    cand_seq[u], cand_seq[v] = cand_seq[v], cand_seq[u]
                    c_ms, c_st, c_q, c_stl, c_ql, c_states = eng.eval_fb_with_states(cand_seq)
                    if c_ms < ms:
                        seq = cand_seq
                        ms, st, q, st_list, q_list, states = c_ms, c_st, c_q, c_stl, c_ql, c_states
                        paths = st + q
                        crit_cnt = int(np.count_nonzero(paths == ms))
                        plateau_used = 0
                        improved = True
                        break

        if not improved:
            break

    return ms, seq


# ---------------------------------------------------------------------------
# Stage 3A: Accelerated Conflict-Graph Subgraph Repair
# ---------------------------------------------------------------------------


def _reinsert_conflict_hybrid(eng, base_seq, removed, mode=0):
    """Exact 2D-batched unclamped path_all + triangle-lag Regret-2/3 accelerated via hybrid update."""
    seq = list(base_seq)
    rem = list(removed)
    lag = eng.lag
    lag_t = eng.lag_t
    pos_lag = eng.pos_lag
    pos_lag_t = eng.pos_lag_t
    tm1_np = eng.tlen_np

    if not seq:
        first = rem.pop(0)
        seq.append(first)
        ms_b = 1 + eng.tlen_m1[first]
        st_b = np.array([1], dtype=np.int32)
        q_b = np.array([eng.tlen_m1[first]], dtype=np.int32)
    else:
        ms_b, st_b, q_b = eng.eval_fb(seq)

    if mode == 2:
        for x in rem:
            base_idx = np.asarray(seq, dtype=np.int32)
            new_ms, _, slot, st_x, q_x = best_insert_slot_exact(x, base_idx, st_b, q_b, ms_b, eng)
            ms_b = new_ms
            st_b, q_b = eng.hybrid_insert_update(
                seq, st_b, q_b, slot, x, st_x, q_x, base_idx=base_idx
            )
        return ms_b, seq

    while rem:
        m = len(seq)
        base_idx = np.asarray(seq, dtype=np.int32)
        if len(rem) == 1:
            x = rem.pop(0)
            new_ms, _, slot, st_x, q_x = best_insert_slot_exact(x, base_idx, st_b, q_b, ms_b, eng)
            ms_b = new_ms
            st_b, q_b = eng.hybrid_insert_update(
                seq, st_b, q_b, slot, x, st_x, q_x, base_idx=base_idx
            )
            break

        r = len(rem)
        rem_arr = np.asarray(rem, dtype=np.int32)

        st_all = np.empty((r, m + 1), dtype=np.int32)
        st_all[:, 0] = 1
        np.maximum.accumulate(
            st_b[None, :] + lag_t[rem_arr][:, base_idx], axis=1, out=st_all[:, 1:]
        )
        np.maximum(st_all[:, 1:], 1, out=st_all[:, 1:])

        tm_r = tm1_np[rem_arr]
        q_all = np.empty((r, m + 1), dtype=np.int32)
        q_all[:, m] = tm_r
        out_vals = lag[rem_arr][:, base_idx] + q_b[None, :]
        q_all[:, :m] = np.maximum.accumulate(out_vals[:, ::-1], axis=1)[:, ::-1]
        np.maximum(q_all[:, :m], tm_r[:, None], out=q_all[:, :m])

        path_all = st_all + q_all

        tri_all = np.zeros((r, m + 1), dtype=np.int32)
        tri_all[:, 1:] += pos_lag_t[rem_arr][:, base_idx]
        tri_all[:, :m] += pos_lag[rem_arr][:, base_idx]
        if m >= 2:
            tri_all[:, 1:m] -= pos_lag[base_idx[:-1], base_idx[1:]][None, :]

        slot_score = path_all * 256 + np.clip(tri_all + 64, 0, 255)
        rows = np.arange(r)
        best_slots = np.argmin(slot_score, axis=1)
        best_path_r = path_all[rows, best_slots]

        if m >= 2:
            part = np.partition(path_all, 2, axis=1)
            sec_path_r = part[:, 1]
            thd_path_r = part[:, 2]
        elif m == 1:
            part = np.partition(path_all, 1, axis=1)
            sec_path_r = part[:, 1]
            thd_path_r = sec_path_r
        else:
            sec_path_r = best_path_r
            thd_path_r = best_path_r

        reg2 = sec_path_r - best_path_r

        if mode == 0:
            best_idx = int(np.argmax(2 * reg2 + best_path_r))
        elif mode == 1:
            reg3 = reg2 + (thd_path_r - best_path_r)
            bump = np.maximum(0, best_path_r - ms_b)
            sub = pos_lag[np.ix_(rem_arr, rem_arr)]
            rem_deg = np.sum(sub, axis=0) + np.sum(sub, axis=1)
            best_idx = int(
                np.argmin(bump * 10000 - reg3 * 16 - best_path_r * 2 - (rem_deg // max(1, r)))
            )
        else:
            best_idx = int(np.argmax(best_path_r * 100 + reg2))

        chosen_x = rem.pop(best_idx)
        chosen_slot = int(best_slots[best_idx])
        bp = int(best_path_r[best_idx])
        if bp > ms_b:
            ms_b = bp
        st_b, q_b = eng.hybrid_insert_update(
            seq,
            st_b,
            q_b,
            chosen_slot,
            chosen_x,
            int(st_all[best_idx, chosen_slot]),
            int(q_all[best_idx, chosen_slot]),
            base_idx=base_idx,
        )

    return ms_b, seq


def trace_critical_chain(seq, st, tm1, lag, ms_c, variant=0):
    """Exact sink-to-source critical path spine tracing."""
    n = len(seq)
    sinks = [i for i in range(n) if int(st[i]) + tm1[seq[i]] == ms_c]
    if not sinks:
        return []
    cur = sinks[variant % len(sinks)]
    chain = [cur]
    seq_arr = np.asarray(seq, dtype=np.int32)
    while int(st[cur]) > 1 and cur > 0:
        t_cur = seq[cur]
        s_cur = int(st[cur])
        prev_l = lag[seq_arr[:cur], t_cur]
        preds = np.flatnonzero(st[:cur] + prev_l == s_cur)
        if len(preds) == 0:
            break
        if variant % 2 == 0:
            cur = int(preds[int(np.argmax(prev_l[preds]))])
        else:
            cur = int(preds[-1])
        chain.append(cur)
    chain.reverse()
    return chain


def conflict_graph_subgraph_repair(seq, eng, initial_ms, iterations=40):
    """Stage 3A: Accelerated 5-mode Conflict-Graph Subgraph Repair."""
    lag = eng.lag
    lag_key = eng.lag_key
    tm1 = eng.tlen_m1
    n = eng.n
    exact_lb = eng.exact_lb
    dense = (n * max(2.0, eng.avg_ops)) > 900.0

    best_ms = initial_ms
    best_seq = list(seq)
    cur_ms = best_ms
    cur_seq = list(best_seq)
    stagnation = 0

    for it in range(iterations):
        if best_ms <= exact_lb:
            break
        ms_c, st, q = eng.eval_fb(cur_seq)
        paths = st + q
        crit_indices = np.flatnonzero(paths == ms_c).tolist()
        if not crit_indices:
            break

        crit_edges = extract_crit_edges_vec(cur_seq, st, crit_indices, lag)
        mode = it % 5
        base_k = 8 + (it % 4) * 3 + (4 if stagnation >= 5 else 0)
        k_size = min(n - 2, base_k)
        remove_pos = set()
        reinsert_mode = 0
        ordered_removed = None

        if mode == 0 and crit_edges:
            offset = (it // 5) % max(1, min(6, len(crit_edges)))
            for idx_e in range(offset, len(crit_edges)):
                _, u, v = crit_edges[idx_e]
                if len(remove_pos) >= k_size:
                    break
                sel = (idx_e + it) % 3
                if sel == 0:
                    remove_pos.add(u)
                elif sel == 1:
                    remove_pos.add(v)
                else:
                    remove_pos.add(u)
                    if len(remove_pos) < k_size:
                        remove_pos.add(v)
            for i in crit_indices:
                if len(remove_pos) >= k_size:
                    break
                remove_pos.add(i)
            reinsert_mode = 0 if (it % 10 < 5) else 1

        elif mode == 1 and crit_edges:
            live_key_lag = {}
            for l_uv, u, v in crit_edges:
                if l_uv > 1:
                    bk = int(lag_key[cur_seq[u], cur_seq[v]])
                    if bk >= 0:
                        live_key_lag[bk] = live_key_lag.get(bk, 0) + l_uv
            if live_key_lag:
                ranked_live_keys = sorted(live_key_lag.items(), key=lambda kv: (-kv[1], kv[0]))
                hk = ranked_live_keys[(it // 5) % min(4, len(ranked_live_keys))][0]
                r_set = set(eng.key_r_txns[hk])
                w_set = set(eng.key_w_txns[hk])
                pm = eng.key_pos_map[hk]

                cand_r = [i for i in range(n) if cur_seq[i] in r_set]
                cand_r.sort(key=lambda i: (-int(paths[i]), i))
                for i in cand_r[: max(4, (k_size * 2) // 3)]:
                    remove_pos.add(i)
                cand_w = [i for i in range(n) if cur_seq[i] in w_set]
                cand_w.sort(key=lambda i: (-int(paths[i]), i))
                for i in cand_w:
                    if len(remove_pos) >= k_size:
                        break
                    remove_pos.add(i)
                if len(remove_pos) < 5:
                    for i in crit_indices[:k_size]:
                        remove_pos.add(i)

                phase = (it // 5) % 3
                if phase == 0:
                    reinsert_mode = 1
                elif phase == 1:
                    rem_tids = [cur_seq[i] for i in sorted(remove_pos)]
                    w_rem = sorted(
                        [t for t in rem_tids if t in w_set],
                        key=lambda t: (pm.get(t, 0), -tm1[t], t),
                    )
                    r_rem = sorted(
                        [t for t in rem_tids if t not in w_set],
                        key=lambda t: (pm.get(t, 0), -tm1[t], t),
                    )
                    ordered_removed = w_rem + r_rem
                    reinsert_mode = 2
                else:
                    rem_tids = [cur_seq[i] for i in sorted(remove_pos)]
                    r_rem = sorted(
                        [t for t in rem_tids if t not in w_set],
                        key=lambda t: (pm.get(t, 0), -tm1[t], t),
                    )
                    w_rem = sorted(
                        [t for t in rem_tids if t in w_set],
                        key=lambda t: (pm.get(t, 0), -tm1[t], t),
                    )
                    ordered_removed = r_rem + w_rem
                    reinsert_mode = 2
            else:
                for i in crit_indices[:k_size]:
                    remove_pos.add(i)
                reinsert_mode = 0

        elif mode == 2:
            chain = trace_critical_chain(cur_seq, st, tm1, lag, ms_c, variant=it // 5)
            if len(chain) <= k_size:
                remove_pos.update(chain)
            else:
                if (it // 5) % 2 == 0:
                    start_c = ((it // 5) * 3) % (len(chain) - k_size + 1)
                    remove_pos.update(chain[start_c : start_c + k_size])
                else:
                    spine_edges = []
                    for j in range(len(chain) - 1):
                        u, v = chain[j], chain[j + 1]
                        spine_edges.append((int(lag[cur_seq[u], cur_seq[v]]), u, v))
                    spine_edges.sort(reverse=True)
                    for _, u, v in spine_edges:
                        if len(remove_pos) >= k_size:
                            break
                        remove_pos.add(u)
                        if len(remove_pos) < k_size:
                            remove_pos.add(v)
            reinsert_mode = 1 if (it % 2 == 0) else 0

        elif mode == 3 and crit_edges:
            asym_edges = []
            for l_uv, u, v in crit_edges:
                tu, tv = cur_seq[u], cur_seq[v]
                asym = l_uv - max(0, int(lag[tv, tu]))
                asym_edges.append((asym, l_uv, u, v))
            asym_edges.sort(reverse=True)
            shift = (it // 5) % max(1, min(4, len(asym_edges)))
            for idx_e in range(shift, len(asym_edges)):
                _, _, u, v = asym_edges[idx_e]
                if len(remove_pos) >= k_size:
                    break
                remove_pos.add(u)
                if len(remove_pos) < k_size:
                    remove_pos.add(v)
            _, _, u0, v0 = asym_edges[shift]
            if v0 - u0 <= 8:
                for p in range(u0, v0 + 1):
                    if len(remove_pos) < k_size:
                        remove_pos.add(p)
            reinsert_mode = 1

        else:
            if (it // 5) % 2 == 0:
                center = crit_indices[(it * 7 + 3) % len(crit_indices)]
                lo = max(0, center - k_size // 2)
                hi = min(n, lo + k_size)
                lo = max(0, hi - k_size)
                for i in range(lo, hi):
                    remove_pos.add(i)
            else:
                c1 = crit_indices[(it * 3) % len(crit_indices)]
                c2 = crit_indices[(it * 3 + len(crit_indices) // 2) % len(crit_indices)]
                h = max(2, k_size // 4)
                for c in (c1, c2):
                    for i in range(max(0, c - h), min(n, c + h + 1)):
                        if len(remove_pos) < k_size:
                            remove_pos.add(i)
            reinsert_mode = 0 if (it % 2 == 0) else 3

        base_seq = [cur_seq[i] for i in range(n) if i not in remove_pos]
        removed = (
            ordered_removed
            if ordered_removed is not None
            else [cur_seq[i] for i in sorted(remove_pos)]
        )

        cand_ms, cand_seq = _reinsert_conflict_hybrid(eng, base_seq, removed, mode=reinsert_mode)

        if not dense:
            if cand_ms <= best_ms + 1:
                cand_ms, cand_seq = critical_path_vnd(
                    cand_seq,
                    eng,
                    max_passes=4,
                    allow_blocks=False,
                    allow_swaps=False,
                    plateau_budget=0,
                    node_cap=None,
                )
        else:
            if cand_ms <= best_ms:
                cand_ms, cand_seq = critical_path_vnd(
                    cand_seq,
                    eng,
                    max_passes=4,
                    allow_blocks=False,
                    allow_swaps=False,
                    plateau_budget=0,
                    node_cap=36,
                )
            elif cand_ms == best_ms + 1 and (it % 2 == 0):
                cand_ms, cand_seq = critical_path_vnd(
                    cand_seq,
                    eng,
                    max_passes=3,
                    allow_blocks=False,
                    allow_swaps=False,
                    plateau_budget=0,
                    node_cap=20,
                )

        if cand_ms < best_ms:
            cand_ms, cand_seq = critical_path_vnd(
                cand_seq,
                eng,
                max_passes=8,
                allow_blocks=True,
                max_block=3,
                allow_swaps=True,
                plateau_budget=1,
            )

        if cand_ms < best_ms:
            best_ms = cand_ms
            best_seq = list(cand_seq)
            cur_ms = cand_ms
            cur_seq = list(cand_seq)
            stagnation = 0
        elif cand_ms <= cur_ms:
            cur_ms = cand_ms
            cur_seq = list(cand_seq)
            stagnation += 1
        elif cand_ms <= best_ms + 1 and stagnation >= 4:
            cur_ms = cand_ms
            cur_seq = list(cand_seq)
            stagnation = 0
        else:
            stagnation += 1
            if stagnation >= 8:
                cur_ms = best_ms
                cur_seq = list(best_seq)
                stagnation = 0

    return best_ms, best_seq


# ---------------------------------------------------------------------------
# Stage 3B: Pure Two-Phase Tabu-Guided Surrogate Descent + Tight RRT-1
# ---------------------------------------------------------------------------


def _regret_reinsert_tight(eng, base_seq, removed, mode=0):
    """Exact vectorized criticality-tightness Regret-k with hybrid O(m) fast-skip."""
    seq = list(base_seq)
    rem = list(removed)
    lag = eng.lag
    lag_t = eng.lag_t
    tm1_np = eng.tlen_np

    if not seq:
        first = rem.pop(0)
        seq.append(first)
        ms_b = 1 + eng.tlen_m1[first]
        st_b = np.array([1], dtype=np.int32)
        q_b = np.array([eng.tlen_m1[first]], dtype=np.int32)
    else:
        ms_b, st_b, q_b = eng.eval_fb(seq)

    while rem:
        m = len(seq)
        idx_arr = np.asarray(seq, dtype=np.int32)
        if len(rem) == 1:
            x = rem.pop(0)
            new_ms, _, slot, st_x, q_x = best_insert_slot_exact(x, idx_arr, st_b, q_b, ms_b, eng)
            ms_b = new_ms
            st_b, q_b = eng.hybrid_insert_update(
                seq, st_b, q_b, slot, x, st_x, q_x, base_idx=idx_arr
            )
            break

        rem_arr = np.asarray(rem, dtype=np.int32)
        k_rem = len(rem)

        st_x = np.empty((m + 1, k_rem), dtype=np.int32)
        st_x[0, :] = 1
        np.maximum.accumulate(st_b[:, None] + lag[idx_arr][:, rem_arr], axis=0, out=st_x[1:, :])
        np.maximum(st_x[1:, :], 1, out=st_x[1:, :])

        q_x = np.empty((m + 1, k_rem), dtype=np.int32)
        tm_rem = tm1_np[rem_arr]
        q_x[m, :] = tm_rem
        rev_in = (lag_t[idx_arr][:, rem_arr] + q_b[:, None])[::-1, :]
        np.maximum.accumulate(rev_in, axis=0, out=q_x[:m, :])
        q_x[:m, :] = np.maximum(q_x[:m, :][::-1, :], tm_rem[None, :])

        pl = st_x + q_x
        ms_mat = np.maximum(ms_b, pl)
        is_c = (pl == ms_mat).astype(np.int64)

        if mode == 1:
            local_pl = np.empty(m + 1, dtype=np.int32)
            bpl = st_b + q_b
            local_pl[0] = bpl[0]
            local_pl[m] = bpl[m - 1]
            if m > 1:
                local_pl[1:m] = np.maximum(bpl[: m - 1], bpl[1:])
            score_mat = (
                ms_mat.astype(np.int64) * 10000000
                + is_c * 5000000
                + (pl - local_pl[:, None] + 500).astype(np.int64) * 1000
                + pl.astype(np.int64)
            )
        else:
            score_mat = (
                ms_mat.astype(np.int64) * 1000000
                + is_c * 500000
                + pl.astype(np.int64) * 100
                + st_x.astype(np.int64)
            )

        if m >= 1:
            cols = np.arange(k_rem)
            use_k = 2 if (mode == 2 and m >= 2) else 1
            part = np.argpartition(score_mat, use_k, axis=0)
            if use_k == 1:
                j1, j2 = part[0], part[1]
                s1, s2 = score_mat[j1, cols], score_mat[j2, cols]
                swap = s2 < s1
                j1_f = np.where(swap, j2, j1)
                j2_f = np.where(swap, j1, j2)
                s1_f = np.where(swap, s2, s1)
                reg_ms = (ms_mat[j2_f, cols] - ms_mat[j1_f, cols]).astype(np.int64)
                reg_pl = (pl[j2_f, cols] - pl[j1_f, cols]).astype(np.int64)
            else:
                ja, jb, jc = part[0], part[1], part[2]
                sa, sb, sc = score_mat[ja, cols], score_mat[jb, cols], score_mat[jc, cols]
                sw1 = sb < sa
                ja, jb = np.where(sw1, jb, ja), np.where(sw1, ja, jb)
                sa, sb = np.where(sw1, sb, sa), np.where(sw1, sa, sb)
                sw2 = sc < sb
                jb, jc = np.where(sw2, jc, jb), np.where(sw2, jb, jc)
                sb, sc = np.where(sw2, sc, sb), np.where(sw2, sb, sc)
                sw3 = sb < sa
                j1_f, j2_f, j3_f = np.where(sw3, jb, ja), np.where(sw3, ja, jb), jc
                s1_f = np.where(sw3, sb, sa)
                reg_ms = (
                    (ms_mat[j2_f, cols] - ms_mat[j1_f, cols])
                    + (ms_mat[j3_f, cols] - ms_mat[j1_f, cols])
                ).astype(np.int64)
                reg_pl = (
                    (pl[j2_f, cols] - pl[j1_f, cols]) + (pl[j3_f, cols] - pl[j1_f, cols])
                ).astype(np.int64)

            pl1 = pl[j1_f, cols].astype(np.int64)
            tight_u = np.maximum(0, pl1 - (ms_b - 6))
            urgency = (
                reg_ms * 1000000000 + (tight_u + reg_pl) * 1000000 + pl1 * 1000 - (s1_f // 100000)
            )
            best_r = int(np.argmax(urgency))
            best_slot = int(j1_f[best_r])
        else:
            best_r = 0
            best_slot = 0

        chosen = rem.pop(best_r)
        ms_b = int(ms_mat[best_slot, best_r])
        st_b, q_b = eng.hybrid_insert_update(
            seq,
            st_b,
            q_b,
            best_slot,
            chosen,
            int(st_x[best_slot, best_r]),
            int(q_x[best_slot, best_r]),
            base_idx=idx_arr,
        )

    return seq, ms_b, st_b, q_b


def run_tabu_surrogate_search(eng, init_seq, n_iters, allow_rrt1, rng):
    """Stage 3B: Pure Tabu-Guided Surrogate Plateau Descent / Tight RRT-1 ILS."""
    n = eng.n
    K = eng.K
    lag = eng.lag
    exact_lb = eng.exact_lb

    seq = list(init_seq)
    cur_ms, st_np, q_np = eng.eval_fb(seq)
    cur_tuple = surrogate_from_st_q(st_np, q_np, cur_ms)
    if cur_ms <= exact_lb:
        return cur_tuple, seq

    def energy(tup):
        return tup[0] + 0.015 * tup[1] + 0.00012 * tup[2] + (1e-5 / n) * tup[3]

    cur_e = energy(cur_tuple)
    best_tuple = cur_tuple
    best_seq = seq.copy()

    op_w = [1.3, 1.3, 1.15, 1.15, 1.15]
    key_tabu = [0] * K
    seed_tabu = [0] * n
    move_freq = [0] * n

    stag = 0
    kicks = 0
    t_hi = 0.25
    t_lo = 0.02

    for step in range(1, n_iters + 1):
        if best_tuple[0] <= exact_lb:
            break

        c_pos = ((step / float(max(1, n_iters))) * 2.0) % 1.0
        temp = t_hi * ((t_lo / t_hi) ** c_pos)

        w_sum = op_w[0] + op_w[1] + op_w[2] + op_w[3] + op_w[4]
        r_pick = rng.random() * w_sum
        acc = 0.0
        op = 4
        for idx_op in range(5):
            acc += op_w[idx_op]
            if r_pick <= acc:
                op = idx_op
                break

        crit_indices = np.flatnonzero((st_np + q_np) == cur_ms).tolist()
        if not crit_indices:
            crit_indices = [rng.randrange(n)]

        k_hi = min(19, 13 + min(6, stag // 4))
        k_sz = max(1, min(n - 2, rng.randint(6, k_hi)))

        if op == 0:
            # Flat-array tabu-guided RW-barrier key destroy
            crit_score = [0] * K
            crit_keys = []
            crit_set = set()
            for ci in crit_indices:
                tid = seq[ci]
                crit_set.add(tid)
                for k, is_w in eng.txn_key_rw[tid]:
                    if crit_score[k] == 0:
                        crit_keys.append(k)
                    crit_score[k] += 2 if is_w else 1
            if not crit_keys:
                rem_set = {seq[ci] for ci in crit_indices[:k_sz]}
            else:
                last_mode = [-1] * K
                transitions = [0] * K
                for tid in seq:
                    for k, is_w in eng.txn_key_rw[tid]:
                        if crit_score[k] > 0:
                            prev = last_mode[k]
                            if prev != -1 and prev != is_w:
                                transitions[k] += 1
                            last_mode[k] = is_w
                crit_keys.sort(
                    key=lambda k: (
                        1 if key_tabu[k] > step else 0,
                        -(crit_score[k] + 3 * transitions[k]),
                        k,
                    )
                )
                pick_k = crit_keys[rng.randrange(min(3, len(crit_keys)))]
                key_tabu[pick_k] = step + 4
                if rng.random() < 0.55 and eng.key_w_txns[pick_k]:
                    writers = list(eng.key_w_txns[pick_k])
                    writers.sort(key=lambda t: (0 if t in crit_set else 1, rng.random()))
                    rem_set = set(writers[:k_sz])
                    if len(rem_set) < k_sz:
                        others = [t for t in eng.key_txns[pick_k] if t not in rem_set]
                        others.sort(key=lambda t: (0 if t in crit_set else 1, rng.random()))
                        for t in others:
                            rem_set.add(t)
                            if len(rem_set) >= k_sz:
                                break
                else:
                    pool = list(eng.key_txns[pick_k])
                    pool.sort(key=lambda t: (0 if t in crit_set else 1, rng.random()))
                    rem_set = set(pool[:k_sz])

        elif op == 1:
            c_edges = extract_crit_edges_vec(seq, st_np, crit_indices, lag)
            rem_set = set()
            for _, u, v in c_edges:
                tu, tv = seq[u], seq[v]
                if seed_tabu[tv] > step and rng.random() < 0.6:
                    continue
                rem_set.add(tv)
                if len(rem_set) >= k_sz:
                    break
                rem_set.add(tu)
                if len(rem_set) >= k_sz:
                    break
            while len(rem_set) < k_sz:
                rem_set.add(seq[rng.randrange(n)])

        elif op == 2:
            nt_crit = [ci for ci in crit_indices if seed_tabu[seq[ci]] <= step]
            pool_c = nt_crit if nt_crit else crit_indices
            center = pool_c[rng.randrange(len(pool_c))]
            seed_tabu[seq[center]] = step + 4
            start_w = max(0, min(n - k_sz, center - rng.randrange(k_sz)))
            rem_set = set(seq[start_w : start_w + k_sz])

        elif op == 3:
            nt_crit = [ci for ci in crit_indices if seed_tabu[seq[ci]] <= step]
            pool_c = nt_crit if nt_crit else crit_indices
            seed_tid = seq[pool_c[rng.randrange(len(pool_c))]]
            seed_tabu[seed_tid] = step + 5
            rem_set = {seed_tid}
            nbrs = eng.top_nbrs[seed_tid]
            pool_n = nbrs[: min(len(nbrs), k_sz * 2)]
            rng.shuffle(pool_n)
            for nt in pool_n:
                if len(rem_set) >= k_sz:
                    break
                rem_set.add(nt)
            while len(rem_set) < k_sz:
                rem_set.add(seq[rng.randrange(n)])

        else:
            n_crit_pick = min(len(crit_indices), max(2, k_sz // 2))
            chosen_c = rng.sample(crit_indices, n_crit_pick)
            rem_set = {seq[ci] for ci in chosen_c}
            while len(rem_set) < k_sz:
                rem_set.add(seq[rng.randrange(n)])

        for t_m in rem_set:
            move_freq[t_m] += 1

        cand_base = [t for t in seq if t not in rem_set]
        removed = [t for t in seq if t in rem_set]

        r_m = rng.random()
        rmode = 0 if r_m < 0.65 else (1 if r_m < 0.85 else 2)
        cand, cm, cst, cq = _regret_reinsert_tight(eng, cand_base, removed, mode=rmode)
        cand_tuple = surrogate_from_st_q(cst, cq, cm)
        cand_e = energy(cand_tuple)

        if cand_tuple < best_tuple:
            if cm < best_tuple[0]:
                cm, cand = critical_path_vnd(
                    cand,
                    eng,
                    max_passes=4,
                    allow_blocks=True,
                    max_block=2,
                    allow_swaps=False,
                    plateau_budget=1,
                    node_cap=32,
                )
                cm, cst, cq = eng.eval_fb(cand)
                cand_tuple = surrogate_from_st_q(cst, cq, cm)
                cand_e = energy(cand_tuple)
                op_w[op] = min(4.0, op_w[op] + 1.2)
                stag = 0
            else:
                op_w[op] = min(4.0, op_w[op] + 0.25)
                stag += 1
            best_tuple = cand_tuple
            best_seq = cand.copy()
            seq = cand
            cur_ms, st_np, q_np = cm, cst, cq
            cur_tuple = cand_tuple
            cur_e = cand_e
        elif cand_tuple <= cur_tuple:
            seq = cand
            cur_ms, st_np, q_np = cm, cst, cq
            cur_tuple = cand_tuple
            cur_e = cand_e
            op_w[op] = min(4.0, op_w[op] + 0.12)
            stag += 1
        elif (
            allow_rrt1
            and cm <= best_tuple[0] + 1
            and rng.random() < math.exp(-(cand_e - cur_e) / temp)
        ):
            seq = cand
            cur_ms, st_np, q_np = cm, cst, cq
            cur_tuple = cand_tuple
            cur_e = cand_e
            stag += 1
        else:
            op_w[op] = max(0.35, op_w[op] * 0.97)
            stag += 1

        if stag >= 26 and step < n_iters - 6:
            kicks += 1
            stag = 0
            seq = best_seq.copy()
            cur_ms, st_np, q_np = eng.eval_fb(seq)
            k_kick = min(n - 4, 14 + (kicks % 2) * 5)
            crit_b = np.flatnonzero((st_np + q_np) == cur_ms).tolist()
            crit_b.sort(key=lambda idx: (move_freq[seq[idx]], rng.random()))
            r_set = {seq[idx] for idx in crit_b[: max(4, k_kick // 2)]}
            while len(r_set) < k_kick:
                r_set.add(seq[rng.randrange(n)])
            cand_k = [t for t in seq if t not in r_set]
            rem_k = [t for t in seq if t in r_set]
            seq, cm, st_np, q_np = _regret_reinsert_tight(eng, cand_k, rem_k, mode=2)
            cur_ms = cm
            cur_tuple = surrogate_from_st_q(st_np, q_np, cur_ms)
            cur_e = energy(cur_tuple)
            if cur_tuple < best_tuple:
                best_tuple = cur_tuple
                best_seq = seq.copy()

    return best_tuple, best_seq


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------


def get_best_schedule(workload, num_seqs=10):
    """Return the simulated makespan and a permutation of transaction IDs."""
    n = workload.num_txns
    if n <= 1:
        seq = list(range(n))
        return (workload.get_opt_seq_cost(seq) if n == 1 else 0), seq

    eng = TxnGraphEngine(workload)
    if eng.K == 0:
        seq = list(range(n))
        return workload.get_opt_seq_cost(seq), seq

    exact_lb = eng.exact_lb
    rng = random.Random(4042)

    # --- Stage 1: Fast Orthogonal Multi-Family Seed Portfolio ---
    basins = []

    def _record(seq_cand):
        ms_c, st_c, q_c = eng.eval_fb(seq_cand)
        tup = surrogate_from_st_q(st_c, q_c, ms_c)
        basins.append((tup, seq_cand))
        return ms_c <= exact_lb

    # 1A. Start with FRB2-NEH in order of total load.
    ord_tot = sorted(
        range(n), key=lambda t: (-eng.tot_load[t], -eng.tlen_m1[t], -eng.txn_w_cnt[t], t)
    )
    _, s_tot = lag_insert_construct(eng, ord_tot, frb2=True, frb2_plateau=(eng.avg_ops < 6.0))
    if _record(s_tot):
        return workload.get_opt_seq_cost(s_tot), s_tot

    # 1B. Key-MFAS DAG + Vectorized Forward & Backward Conflict-Push
    txn_rank = compute_key_mfas_order(eng)
    out_p = np.sum(eng.pos_lag, axis=1).astype(np.float64)
    in_p = np.sum(eng.pos_lag, axis=0).astype(np.float64)
    crit_w = 0.5 + out_p / max(1e-6, float(np.mean(out_p)))

    for rev, wd, nw in ((False, 4.0, None), (True, 3.0, crit_w)):
        _, s_cp = construct_conflict_push(eng, txn_rank, reverse=rev, w_dag=wd, node_w=nw)
        if _record(s_cp):
            return workload.get_opt_seq_cost(s_cp), s_cp

    # 1C. Conflict-Pressure FRB2 seed + Read-Heavy Write-Spine seed
    ord_pressure = sorted(range(n), key=lambda t: (-(out_p[t] + in_p[t]), -eng.tlen_m1[t], t))
    _, s_p_frb = lag_insert_construct(eng, ord_pressure, frb2=True, frb2_plateau=False)
    if _record(s_p_frb):
        return workload.get_opt_seq_cost(s_p_frb), s_p_frb

    if eng.write_frac < 0.35:
        ord_w = sorted(
            range(n), key=lambda t: (-eng.txn_w_cnt[t], -(out_p[t] + in_p[t]), -eng.tlen_m1[t], t)
        )
        _, s_w = lag_insert_construct(eng, ord_w, frb2=False)
        if _record(s_w):
            return workload.get_opt_seq_cost(s_w), s_w

    # 1D. Backward own_plus_delta Stateful Beam (full bw=16 on dense chains, fast bw=6 on sparse/large)
    beam_bw = 16 if (n <= 115 and eng.avg_ops >= 10.0) else (8 if n <= 115 else 6)
    _, s_bwd = chrono_stateful_beam_bwd(eng, bw=beam_bw)
    if _record(s_bwd):
        return workload.get_opt_seq_cost(s_bwd), s_bwd

    # 1E. Shifting-Bottleneck FRB2 seed re-weighted from current best conflict-insertion basin
    basins.sort(key=lambda x: x[0])
    sb_ref_seq = s_p_frb if eng.eval_fb(s_p_frb)[0] <= basins[0][0][0] + 6 else basins[0][1]
    ms0, st0, q0 = eng.eval_fb(sb_ref_seq)
    paths0 = st0 + q0
    sb_prio = np.zeros(n, dtype=np.float64)
    for i, tid in enumerate(sb_ref_seq):
        slack = ms0 - int(paths0[i])
        sb_prio[tid] = (
            (1000.0 if slack == 0 else (300.0 if slack <= 2 else 0.0)) + out_p[tid] + in_p[tid]
        )
    ord_sb = sorted(range(n), key=lambda t: (-sb_prio[t], -eng.tlen_m1[t], t))
    _, s_sb = lag_insert_construct(eng, ord_sb, frb2=True, frb2_plateau=False)
    if _record(s_sb):
        return workload.get_opt_seq_cost(s_sb), s_sb

    basins.sort(key=lambda x: x[0])
    best_ms = basins[0][0][0]
    best_seq = list(basins[0][1])

    # --- Stage 2: Fast Critical-Path VND Polish on Leader ---
    wu = n * max(2.0, eng.avg_ops)
    dense = wu > 900.0
    best_ms, best_seq = critical_path_vnd(
        best_seq,
        eng,
        max_passes=10,
        allow_blocks=True,
        max_block=3,
        allow_swaps=True,
        plateau_budget=2,
        node_cap=48 if dense else None,
    )
    if best_ms <= exact_lb or n < 5:
        return workload.get_opt_seq_cost(best_seq), best_seq

    # --- Stage 3A: Accelerated Conflict-Graph Subgraph Repair ---
    if wu <= 450.0:
        it_cg = 56
    elif wu <= 900.0:
        it_cg = 30
    elif n <= 115:
        it_cg = 22
    else:
        it_cg = 18

    cg_ms, cg_seq = conflict_graph_subgraph_repair(best_seq, eng, best_ms, iterations=it_cg)
    if cg_ms < best_ms:
        best_ms, best_seq = cg_ms, cg_seq
        if best_ms <= exact_lb:
            return workload.get_opt_seq_cost(best_seq), best_seq

    # --- Stage 3B: Pure Two-Phase Tabu-Guided Surrogate Descent + Tight RRT-1 ---
    scale = ((n / 100.0) ** 1.55) * (1.0 + eng.avg_op_cost / 28.0)
    if wu <= 450.0:
        it_tabu = 42
    elif wu <= 900.0:
        it_tabu = 48
    elif n <= 115:
        it_tabu = max(44, min(58, int(98 / max(0.95, scale))))
    else:
        it_tabu = max(24, min(32, int(85 / max(1.0, scale))))
    it_p1 = int(it_tabu * 0.70)
    it_p2 = it_tabu - it_p1

    t1, s1 = run_tabu_surrogate_search(eng, best_seq, it_p1, allow_rrt1=False, rng=rng)
    if t1[0] < best_ms:
        best_ms, best_seq = t1[0], s1
        if best_ms <= exact_lb:
            return workload.get_opt_seq_cost(best_seq), best_seq

    t2, s2 = run_tabu_surrogate_search(eng, s1, it_p2, allow_rrt1=True, rng=rng)
    if t2[0] < best_ms:
        best_ms, best_seq = t2[0], s2
        if best_ms <= exact_lb:
            return workload.get_opt_seq_cost(best_seq), best_seq

    # --- Stage 4: Final Full Critical-Path VND (1-shift + plateau + Block-2/3/4 + arc swaps) ---
    best_ms, best_seq = critical_path_vnd(
        best_seq,
        eng,
        max_passes=14,
        allow_blocks=True,
        max_block=4,
        allow_swaps=True,
        plateau_budget=2,
        node_cap=None,
    )

    true_cost = workload.get_opt_seq_cost(best_seq)
    return true_cost, best_seq
