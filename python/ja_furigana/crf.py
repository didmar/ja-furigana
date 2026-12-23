"""Exact float64 DAG CRF Viterbi & forward-backward decoding (pure Python/NumPy, no PyTorch)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ja_furigana.lattice import NUM_NODE_TYPES, Lattice, LatticeNode

_NEG_INF = -1e300


@dataclass(frozen=True)
class DecodedPath:
    """Highest-scoring path through a lattice DAG with exact CRF posterior confidence."""

    nodes: tuple[LatticeNode, ...]
    reading: str
    score: float
    log_z: float
    confidence: float


def py_logsumexp(values: list[float]) -> float:
    max_val = max(values)
    if max_val <= _NEG_INF * 0.5:
        return _NEG_INF
    return max_val + math.log(sum(math.exp(v - max_val) for v in values if v > _NEG_INF * 0.5))


def normalize_transitions(
    transitions: Sequence[Sequence[float]] | None,
) -> list[list[float]] | None:
    if transitions is None:
        return None
    rows = [[float(x) for x in row] for row in transitions]
    if len(rows) != NUM_NODE_TYPES + 2 or len(rows[0]) != NUM_NODE_TYPES:
        raise ValueError(
            f"Expected transitions shape ({NUM_NODE_TYPES + 2}, {NUM_NODE_TYPES}), "
            f"got ({len(rows)}, {len(rows[0]) if rows else 0})"
        )
    return rows


def unconstrained_alpha_beta(
    score_list: Sequence[float],
    lattice: Lattice,
) -> tuple[float, list[float], list[float]]:
    """Zero-order (log Z, alpha[0..N], beta[0..N]) in float64."""
    n = lattice.length
    alpha = [0.0] * (n + 1)
    for pos in range(1, n + 1):
        incoming = lattice.by_end[pos]
        if not incoming:
            raise ValueError(f"Disconnected lattice: no node ends at position {pos}")
        alpha[pos] = py_logsumexp([alpha[nd.start] + score_list[nd.id] for nd in incoming])

    beta = [0.0] * (n + 1)
    for pos in range(n - 1, -1, -1):
        outgoing = lattice.by_start[pos]
        if not outgoing:
            raise ValueError(f"Disconnected lattice: no node starts at position {pos}")
        beta[pos] = py_logsumexp([score_list[nd.id] + beta[nd.end] for nd in outgoing])

    return alpha[n], alpha, beta


def unconstrained_alpha_beta_fo(
    score_list: Sequence[float],
    lattice: Lattice,
    trans_rows: list[list[float]],
) -> tuple[float, list[list[float]], list[list[float]]]:
    """First-order class-transition (log Z, alpha[pos][c], beta[pos][c]) in float64."""
    k = NUM_NODE_TYPES
    n = lattice.length
    t_bos = trans_rows[k]
    t_eos = trans_rows[k + 1]

    alpha: list[list[float]] = [[_NEG_INF] * k for _ in range(n + 1)]
    for pos in range(1, n + 1):
        incoming = lattice.by_end[pos]
        if not incoming:
            raise ValueError(f"Disconnected lattice: no node ends at position {pos}")
        buckets: list[list[float]] = [[] for _ in range(k)]
        for node in incoming:
            c = node.node_type
            ns = score_list[node.id]
            if node.start == 0:
                buckets[c].append(t_bos[c] + ns)
            else:
                a_prev = alpha[node.start]
                terms = [
                    a_prev[p] + trans_rows[p][c] + ns
                    for p in range(k)
                    if a_prev[p] > _NEG_INF * 0.5
                ]
                if terms:
                    buckets[c].append(py_logsumexp(terms))
        row = alpha[pos]
        for c in range(k):
            if buckets[c]:
                row[c] = py_logsumexp(buckets[c])

    end_terms = [alpha[n][c] + t_eos[c] for c in range(k) if alpha[n][c] > _NEG_INF * 0.5]
    if not end_terms:
        raise ValueError("Disconnected lattice: no path reached end position")
    log_z = py_logsumexp(end_terms)

    beta: list[list[float]] = [[_NEG_INF] * k for _ in range(n + 1)]
    beta[n] = list(t_eos)
    for pos in range(n - 1, 0, -1):
        outgoing = lattice.by_start[pos]
        if not outgoing:
            raise ValueError(f"Disconnected lattice: no node starts at position {pos}")
        out_info = [
            (node.node_type, score_list[node.id] + beta[node.end][node.node_type])
            for node in outgoing
            if beta[node.end][node.node_type] > _NEG_INF * 0.5
        ]
        if out_info:
            row_b = beta[pos]
            for prev_c in range(k):
                t_row = trans_rows[prev_c]
                row_b[prev_c] = py_logsumexp([t_row[nc] + val for nc, val in out_info])

    return log_z, alpha, beta


def viterbi_decode(
    scores: Sequence[float],
    lattice: Lattice,
    *,
    transitions: Sequence[Sequence[float]] | None = None,
) -> DecodedPath:
    """Decode the highest-scoring path in *lattice* with exact CRF posterior confidence."""
    score_list = [float(x) for x in scores]
    n = lattice.length
    t_rows = normalize_transitions(transitions)

    if t_rows is None:
        neg_inf = -1e30
        best_score = [neg_inf] * (n + 1)
        best_node: list[LatticeNode | None] = [None] * (n + 1)
        best_score[0] = 0.0

        for pos in range(1, n + 1):
            for node in lattice.by_end[pos]:
                cand = best_score[node.start] + score_list[node.id]
                if cand > best_score[pos]:
                    best_score[pos] = cand
                    best_node[pos] = node

        path_nodes: list[LatticeNode] = []
        pos = n
        while pos > 0:
            chosen = best_node[pos]
            if chosen is None:
                raise ValueError(f"Disconnected lattice during Viterbi backtrack at position {pos}")
            path_nodes.append(chosen)
            pos = chosen.start
        path_nodes.reverse()

        log_z, _, _ = unconstrained_alpha_beta(score_list, lattice)
        total_score = best_score[n]
    else:
        k = NUM_NODE_TYPES
        t_bos = t_rows[k]
        t_eos = t_rows[k + 1]
        best_sc: list[list[float]] = [[_NEG_INF] * k for _ in range(n + 1)]
        best_nd: list[list[LatticeNode | None]] = [[None] * k for _ in range(n + 1)]
        best_pc: list[list[int]] = [[-1] * k for _ in range(n + 1)]

        for pos in range(1, n + 1):
            for node in lattice.by_end[pos]:
                c = node.node_type
                ns = score_list[node.id]
                if node.start == 0:
                    cand = t_bos[c] + ns
                    if cand > best_sc[pos][c]:
                        best_sc[pos][c] = cand
                        best_nd[pos][c] = node
                        best_pc[pos][c] = -1
                else:
                    prev_row = best_sc[node.start]
                    for prev_c in range(k):
                        ps = prev_row[prev_c]
                        if ps <= _NEG_INF * 0.5:
                            continue
                        cand = ps + t_rows[prev_c][c] + ns
                        if cand > best_sc[pos][c]:
                            best_sc[pos][c] = cand
                            best_nd[pos][c] = node
                            best_pc[pos][c] = prev_c

        total_score = _NEG_INF
        end_c = -1
        for c in range(k):
            if best_sc[n][c] > _NEG_INF * 0.5:
                cand = best_sc[n][c] + t_eos[c]
                if cand > total_score:
                    total_score = cand
                    end_c = c
        if end_c < 0:
            raise ValueError("Disconnected lattice during first-order Viterbi backtrack")

        path_nodes = []
        pos = n
        cur_c = end_c
        while pos > 0:
            chosen = best_nd[pos][cur_c]
            if chosen is None:
                raise ValueError(f"Disconnected lattice during Viterbi backtrack at position {pos}")
            prev_c = best_pc[pos][cur_c]
            path_nodes.append(chosen)
            pos = chosen.start
            cur_c = prev_c
        path_nodes.reverse()

        log_z, _, _ = unconstrained_alpha_beta_fo(score_list, lattice, t_rows)

    confidence = min(1.0, max(0.0, math.exp(min(0.0, total_score - log_z))))
    reading = "".join(node.reading for node in path_nodes)
    return DecodedPath(
        nodes=tuple(path_nodes),
        reading=reading,
        score=total_score,
        log_z=log_z,
        confidence=confidence,
    )
