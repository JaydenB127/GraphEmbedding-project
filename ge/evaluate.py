"""Evaluation helpers for node, edge, and community tasks."""
from __future__ import annotations

import numpy as np
import networkx as nx
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             f1_score, normalized_mutual_info_score,
                             roc_auc_score)
from sklearn.dummy import DummyClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer


def _label_matrix(labels, nodes):
    vals = [labels[n] for n in nodes]
    multilabel = any(isinstance(v, (list, tuple, set, np.ndarray)) for v in vals)
    if multilabel:
        collections = [v if isinstance(v, (list, tuple, set, np.ndarray)) else [v] for v in vals]
        encoder = MultiLabelBinarizer()
        return encoder.fit_transform(collections), True
    return np.asarray(vals), False


def _embedding_matrix(embeddings, nodes):
    return np.asarray([embeddings[n] for n in nodes], dtype=float)


def node_classification(embeddings, labels, train_ratios, n_runs=10, seed=0):
    """Evaluate embeddings with logistic regression and return mean/std F1.

    For multi-label data this uses one-vs-rest logistic regression. Each ratio's
    reported mean and population standard deviation are computed over ``n_runs``
    deterministic shuffled splits based on ``seed``.
    """
    nodes = [n for n in embeddings if n in labels]
    if len(nodes) < 3:
        raise ValueError("At least three nodes with embeddings and labels are required.")
    x = _embedding_matrix(embeddings, nodes)
    y, multilabel = _label_matrix(labels, nodes)
    results = {}
    for ratio in train_ratios:
        if not 0 < float(ratio) < 1:
            raise ValueError("train_ratios must be strictly between 0 and 1")
        scores = {"micro_f1": [], "macro_f1": []}
        for run in range(n_runs):
            rng = np.random.RandomState(seed + run)
            order = rng.permutation(len(nodes))
            split = min(max(int(float(ratio) * len(nodes)), 1), len(nodes) - 1)
            train, test = order[:split], order[split:]
            if multilabel:
                classifier = OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=seed + run))
            else:
                classifier = LogisticRegression(max_iter=1000, random_state=seed + run)
            classifier.fit(x[train], y[train])
            prediction = classifier.predict(x[test])
            scores["micro_f1"].append(f1_score(y[test], prediction, average="micro", zero_division=0))
            scores["macro_f1"].append(f1_score(y[test], prediction, average="macro", zero_division=0))
        results[float(ratio)] = {
            metric + "_mean": float(np.mean(values))
            for metric, values in scores.items()
        }
        results[float(ratio)].update({
            metric + "_std": float(np.std(values, ddof=0))
            for metric, values in scores.items()
        })
    return results


def _classification_from_matrix(x, labels, nodes, train_ratios, n_runs, seed, majority=False):
    y, multilabel = _label_matrix(labels, nodes)
    results = {}
    for ratio in train_ratios:
        scores = {"micro_f1": [], "macro_f1": []}
        for run in range(n_runs):
            order = np.random.RandomState(seed + run).permutation(len(nodes))
            split = min(max(int(float(ratio) * len(nodes)), 1), len(nodes) - 1)
            train, test = order[:split], order[split:]
            if majority:
                if multilabel:
                    prevalence = np.asarray(y[train].mean(axis=0)).ravel()
                    prediction = np.tile((prevalence >= 0.5).astype(int), (len(test), 1))
                else:
                    classifier = DummyClassifier(strategy="most_frequent")
                    classifier.fit(np.zeros((len(train), 1)), y[train])
                    prediction = classifier.predict(np.zeros((len(test), 1)))
            else:
                classifier = (OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=seed + run))
                              if multilabel else LogisticRegression(max_iter=1000, random_state=seed + run))
                classifier.fit(x[train], y[train])
                prediction = classifier.predict(x[test])
            scores["micro_f1"].append(f1_score(y[test], prediction, average="micro", zero_division=0))
            scores["macro_f1"].append(f1_score(y[test], prediction, average="macro", zero_division=0))
        results[float(ratio)] = {}
        for metric, values in scores.items():
            results[float(ratio)][metric + "_mean"] = float(np.mean(values))
            results[float(ratio)][metric + "_std"] = float(np.std(values, ddof=0))
    return results


def node_classification_features(features, labels, nodes, train_ratios, n_runs=10, seed=0):
    """Logistic regression on raw node features (this baseline uses features)."""
    return _classification_from_matrix(features, labels, nodes, train_ratios, n_runs, seed)


def majority_classification(labels, nodes, train_ratios, n_runs=10, seed=0):
    """Train-split majority baseline, including label-wise majority for multilabel data."""
    return _classification_from_matrix(None, labels, nodes, train_ratios, n_runs, seed, majority=True)


def _split_link_edges(graph, test_frac=0.1, seed=0):
    """Split undirected edges and return the reduced graph plus held-out pairs."""
    if graph.is_directed():
        raise ValueError("Link prediction expects an undirected graph")
    edges = list(graph.edges())
    if len(edges) < 2:
        raise ValueError("At least two edges are required for link prediction")
    rng = np.random.RandomState(seed)
    rng.shuffle(edges)
    n_test = max(1, int(round(test_frac * len(edges))))
    if n_test >= len(edges):
        raise ValueError("test_frac leaves no training edges")
    test_edges = edges[:n_test]
    train_graph = graph.copy()
    train_graph.remove_edges_from(test_edges)
    return train_graph, test_edges


def _sample_non_edges(graph, count, rng, exclude=()):
    """Sample non-edges without materializing the graph's quadratic complement."""
    nodes = list(graph.nodes())
    if len(nodes) < 2 or count <= 0:
        return []
    if count > len(nodes) * (len(nodes) - 1) // 2 - graph.number_of_edges():
        raise ValueError("Graph does not have enough non-edges for balanced evaluation")
    positions = {node: i for i, node in enumerate(nodes)}
    existing = {tuple(sorted((positions[u], positions[v]))) for u, v in graph.edges() if u != v}
    existing.update(tuple(sorted((positions[u], positions[v]))) for u, v in exclude)
    sampled = set()
    limit = max(10000, count * 1000)
    attempts = 0
    while len(sampled) < count and attempts < limit:
        i, j = rng.randint(0, len(nodes), size=2)
        attempts += 1
        if i == j:
            continue
        pair = (min(i, j), max(i, j))
        if pair not in existing:
            sampled.add(pair)
    if len(sampled) < count:
        raise ValueError("Could not sample enough distinct non-edges")
    return [(nodes[i], nodes[j]) for i, j in sampled]


def link_prediction(graph, train_embed_fn, test_frac=0.1, seed=0):
    """Score held-out edges using embeddings trained only on the reduced graph.

    Uses Hadamard edge features and an equal number of sampled non-edges.
    """
    if not 0 < float(test_frac) < 1:
        raise ValueError("test_frac must be strictly between 0 and 1")
    train_graph, test_edges = _split_link_edges(graph, test_frac, seed)
    embeddings = train_embed_fn(train_graph)
    rng = np.random.RandomState(seed + 1)
    train_edges = list(train_graph.edges())
    train_negatives = _sample_non_edges(graph, len(train_edges), rng)
    test_negatives = _sample_non_edges(graph, len(test_edges), rng, exclude=train_negatives)

    def edge_features(pairs):
        return np.asarray([np.asarray(embeddings[u]) * np.asarray(embeddings[v]) for u, v in pairs])

    train_pairs = train_edges + train_negatives
    train_y = np.r_[np.ones(len(train_edges), dtype=int), np.zeros(len(train_negatives), dtype=int)]
    test_pairs = test_edges + test_negatives
    test_y = np.r_[np.ones(len(test_edges), dtype=int), np.zeros(len(test_negatives), dtype=int)]
    classifier = LogisticRegression(max_iter=1000, random_state=seed)
    classifier.fit(edge_features(train_pairs), train_y)
    probability = classifier.predict_proba(edge_features(test_pairs))[:, 1]
    return {"auc": float(roc_auc_score(test_y, probability)),
            "ap": float(average_precision_score(test_y, probability))}


def community_detection(embeddings, labels, seed=0):
    """Cluster embeddings into the number of known classes; return NMI and ARI."""
    nodes = [node for node in embeddings if node in labels]
    x = _embedding_matrix(embeddings, nodes)
    y, multilabel = _label_matrix(labels, nodes)
    if multilabel:
        k = y.shape[1]
    else:
        _, truth = np.unique(y, return_inverse=True)
        k = len(np.unique(truth))
    if k < 2 or len(nodes) < k:
        raise ValueError("Community detection needs at least two classes and at least k nodes")
    predicted = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(x)
    if multilabel:
        nmi = np.mean([normalized_mutual_info_score(y[:, i], predicted) for i in range(k)])
        ari = np.mean([adjusted_rand_score(y[:, i], predicted) for i in range(k)])
    else:
        nmi = normalized_mutual_info_score(truth, predicted)
        ari = adjusted_rand_score(truth, predicted)
    return {"nmi": float(nmi), "ari": float(ari)}
