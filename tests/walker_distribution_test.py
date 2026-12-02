import random

import networkx as nx
import numpy as np
import pytest

import ge.walker as walker_module
from ge.walker import RandomWalker


GRAPH_EDGES = [
    (0, 1), (1, 2), (1, 3), (1, 4), (1, 5),
    (2, 3), (4, 6), (5, 6), (3, 7), (0, 2),
]
WEIGHTED_EDGES = [
    (0, 1, 2.0), (1, 2, 1.0), (1, 3, 3.0), (1, 4, 2.0),
    (1, 5, 4.0), (2, 3, 1.5), (0, 2, 2.5),
]
PQ_CASES = [(0.25, 4), (4, 0.25), (4, 1), (1, 4), (0.5, 2), (4, 4)]
SAMPLES = 50_000


def _graph_without_edge_weights():
    graph = nx.Graph()
    graph.add_edges_from(GRAPH_EDGES)
    for _, _, attributes in graph.edges(data=True):
        attributes.pop("weight", None)
    return graph


def _weighted_graph():
    graph = nx.Graph()
    graph.add_weighted_edges_from(WEIGHTED_EDGES)
    return graph


def _expected_distribution(graph, p, q, prev=0, cur=1):
    candidates = list(graph.neighbors(cur))
    weights = []
    prev_neighbors = set(graph.neighbors(prev))
    for candidate in candidates:
        edge_weight = graph[cur][candidate].get("weight", 1.0)
        if candidate == prev:
            weights.append(edge_weight / p)
        elif candidate in prev_neighbors:
            weights.append(edge_weight)
        else:
            weights.append(edge_weight / q)
    probabilities = np.asarray(weights, dtype=float)
    probabilities /= probabilities.sum()
    return candidates, probabilities


def _old_buggy_rejection_walk(walker, walk_length, start_node):
    """Exact pre-fix rejection implementation, retained as a sensitivity control."""
    def rejection_sample(inv_p, inv_q, nbrs_num):
        upper_bound = max(1.0, max(inv_p, inv_q))
        lower_bound = min(1.0, min(inv_p, inv_q))
        shatter = 0
        second_upper_bound = max(1.0, inv_q)
        if inv_p > second_upper_bound:
            shatter = second_upper_bound / nbrs_num
            upper_bound = second_upper_bound + shatter
        return upper_bound, lower_bound, shatter

    alias_nodes = walker.alias_nodes
    inv_p, inv_q = 1.0 / walker.p, 1.0 / walker.q
    walk = [start_node]
    while len(walk) < walk_length:
        cur = walk[-1]
        cur_nbrs = walker.neighbors[cur]
        if not cur_nbrs:
            break
        if len(walk) == 1:
            walk.append(cur_nbrs[walker_module.alias_sample(*alias_nodes[cur])])
            continue
        prev = walk[-2]
        upper, lower, shatter = rejection_sample(inv_p, inv_q, len(cur_nbrs))
        prev_nbrs = set(walker.neighbors[prev])
        while True:
            prob = random.random() * upper
            if prob + shatter >= upper:
                next_node = prev
                break
            next_node = cur_nbrs[walker_module.alias_sample(*alias_nodes[cur])]
            if prob < lower:
                break
            if prob < inv_p and next_node == prev:
                break
            adjusted = 1.0 if next_node in prev_nbrs else inv_q
            if prob < adjusted:
                break
        walk.append(next_node)
    return walk


def _measure_distribution(monkeypatch, walker, walk_fn):
    original_alias_sample = walker_module.alias_sample
    force_predecessor = [True]

    def fixed_initial_predecessor(accept, alias):
        if force_predecessor[0]:
            force_predecessor[0] = False
            return 0
        return original_alias_sample(accept, alias)

    monkeypatch.setattr(walker_module, "alias_sample", fixed_initial_predecessor)
    random.seed(8301)
    np.random.seed(8301)
    observed = {node: 0 for node in walker.neighbors[1]}
    for _ in range(SAMPLES):
        force_predecessor[0] = True
        walk = walk_fn(walker, walk_length=3, start_node=0) if walk_fn is _old_buggy_rejection_walk else walk_fn(
            walk_length=3, start_node=0)
        assert walk[:2] == [0, 1]
        observed[walk[2]] += 1
    return observed


@pytest.mark.parametrize("sampler", ["alias", "rejection"])
@pytest.mark.parametrize("p,q", PQ_CASES)
def test_node2vec_next_node_distribution_matches_closed_form(monkeypatch, sampler, p, q):
    graph = _graph_without_edge_weights()
    walker = RandomWalker(graph, p=p, q=q,
                          use_rejection_sampling=(sampler == "rejection"))
    walker.preprocess_transition_probs()

    # Start each walk at prev=0, and force its first move to cur=1. The second
    # move is then the transition whose closed-form node2vec probabilities are
    # being measured.
    walk_fn = (walker.node2vec_walk if sampler == "alias"
               else walker.node2vec_walk2)
    observed = _measure_distribution(monkeypatch, walker, walk_fn)

    candidates, expected = _expected_distribution(graph, p, q)
    actual = np.asarray([observed[node] / SAMPLES for node in candidates])
    total_variation = 0.5 * np.abs(actual - expected).sum()
    assert total_variation < 0.01, (
        f"{sampler=} {p=} {q=} TV={total_variation:.5f}; "
        f"observed={actual}; expected={expected}"
    )


@pytest.mark.parametrize("p,q", [(4, 1), (0.25, 4), (4, 0.25)])
def test_old_buggy_rejection_sampler_fails_distribution_check(monkeypatch, p, q):
    graph = _graph_without_edge_weights()
    walker = RandomWalker(graph, p=p, q=q, use_rejection_sampling=True)
    walker.preprocess_transition_probs()
    observed = _measure_distribution(monkeypatch, walker, _old_buggy_rejection_walk)
    candidates, expected = _expected_distribution(graph, p, q)
    actual = np.asarray([observed[node] / SAMPLES for node in candidates])
    total_variation = 0.5 * np.abs(actual - expected).sum()
    assert total_variation > 0.05, (
        f"The retained old sampler unexpectedly passed sensitivity check: "
        f"p={p}, q={q}, TV={total_variation:.5f}"
    )


@pytest.mark.parametrize("sampler", ["alias", "rejection"])
def test_node2vec_samplers_match_weighted_graph_distribution(monkeypatch, sampler):
    graph = _weighted_graph()
    walker = RandomWalker(graph, p=4, q=1,
                          use_rejection_sampling=(sampler == "rejection"))
    walker.preprocess_transition_probs()
    walk_fn = walker.node2vec_walk if sampler == "alias" else walker.node2vec_walk2
    observed = _measure_distribution(monkeypatch, walker, walk_fn)
    candidates, expected = _expected_distribution(graph, 4, 1)
    actual = np.asarray([observed[node] / SAMPLES for node in candidates])
    total_variation = 0.5 * np.abs(actual - expected).sum()
    assert total_variation < 0.01, (
        f"{sampler=} weighted graph TV={total_variation:.5f}; "
        f"observed={actual}; expected={expected}"
    )
