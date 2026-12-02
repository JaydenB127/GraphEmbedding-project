import networkx as nx
import numpy as np

from ge.evaluate import link_prediction, node_classification


def test_link_prediction_trains_without_held_out_edges(monkeypatch):
    import ge.evaluate as evaluate

    graph = nx.cycle_graph(20)
    graph.add_edges_from((i, (i + 5) % 20) for i in range(20))
    seen = {}
    original_split = evaluate._split_link_edges

    def capture_split(graph, test_frac, seed):
        reduced, held_out = original_split(graph, test_frac, seed)
        seen["held_out"] = held_out
        return reduced, held_out

    monkeypatch.setattr(evaluate, "_split_link_edges", capture_split)

    def embed(reduced):
        seen["graph"] = reduced.copy()
        return {node: np.array([float(node), float(node % 3)]) for node in reduced}

    scores = evaluate.link_prediction(graph, embed, test_frac=0.2, seed=9)
    assert seen["graph"].number_of_edges() < graph.number_of_edges()
    assert all(not seen["graph"].has_edge(u, v) for u, v in seen["held_out"])
    assert set(scores) == {"auc", "ap"}
    assert 0 <= scores["auc"] <= 1


def test_node_classification_is_deterministic_for_fixed_seed():
    labels = {i: i % 2 for i in range(40)}
    embeddings = {i: np.array([float(i % 2), float(i // 2 % 2)]) for i in labels}
    args = (embeddings, labels, [0.5], 4)
    first = node_classification(*args, seed=123)
    second = node_classification(*args, seed=123)
    assert first == second


def test_multilabel_classification_returns_micro_and_macro_metrics():
    labels = {i: [i % 2, (i // 2) % 2] for i in range(40)}
    embeddings = {i: np.array([float(i % 2), float((i // 2) % 2)]) for i in labels}
    result = node_classification(embeddings, labels, [0.5], n_runs=2)
    assert set(result[0.5]) == {
        "micro_f1_mean", "micro_f1_std", "macro_f1_mean", "macro_f1_std"
    }
