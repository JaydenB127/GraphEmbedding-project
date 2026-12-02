"""Social network datasets used by the experiments.

PyG is an optional dependency. Dataset downloads happen only when ``load_dataset``
is called. Graphs are converted to simple undirected graphs and self-loops are
removed; disconnected nodes/components are retained.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import json

import networkx as nx
import numpy as np
import csv


_DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "pyg"
_PYG_NAMES = {
    "pyg_blogcatalog": ("AttributedGraphDataset", "BlogCatalog"),
    "pyg_flickr": ("AttributedGraphDataset", "Flickr"),
    "pyg_lastfm_asia": ("LastFMAsia", None),
    "facebook_page_page": ("FacebookPagePage", None),
}
_MUSAE_PATHS = {
    "lastfm_asia": (Path("lastfm_asia") / "lasftm_asia",
                    "lastfm_asia_edges.csv", "lastfm_asia_target.csv", "target", "node_1", "node_2"),
    "facebook": (Path("facebook") / "facebook_large",
                 "musae_facebook_edges.csv", "musae_facebook_target.csv", "page_type", "id_1", "id_2"),
}


def _labels_by_node(y) -> Dict[int, object]:
    values = y.detach().cpu().numpy() if hasattr(y, "detach") else np.asarray(y)
    result = {}
    for i, row in enumerate(values):
        if np.ndim(row) == 0:
            result[i] = int(row)
        else:
            # PyG's attributed social graph labels are multi-hot matrices.
            active = np.flatnonzero(np.asarray(row) > 0).tolist()
            result[i] = active
    return result


def _get_pyg_data(key, download=True):
    if key not in _PYG_NAMES:
        raise ValueError("Unknown PyG dataset %r" % key)
    class_name, dataset_name = _PYG_NAMES[key]
    dataset_root = _DATA_ROOT / key
    if not download and not any(dataset_root.rglob("*.pt")):
        raise FileNotFoundError("Cached PyG data for %s is missing; download=False prevents network access." % key)
    try:
        from torch_geometric import datasets as pyg_datasets
    except ImportError as exc:
        raise ImportError("Loading social datasets requires the optional 'gnn' dependencies (torch, torch_geometric).") from exc
    dataset_class = getattr(pyg_datasets, class_name, None)
    if dataset_class is None:
        raise ImportError("This PyTorch Geometric version does not provide %s." % class_name)
    dataset = (dataset_class(root=str(dataset_root)) if dataset_name is None
               else dataset_class(root=str(dataset_root), name=dataset_name))
    return dataset[0]


def load_dataset(name: str, download=True) -> Tuple[nx.Graph, list, Dict]:
    """Load a supported social graph as ``(graph, nodes, labels)``.

    Supported names: ``blogcatalog`` (local original files only),
    ``pyg_blogcatalog``, ``pyg_flickr``, ``lastfm_asia``, and
    ``facebook_page_page``. PyG node IDs follow its node ordering.
    Importing this module does not require PyTorch Geometric.
    """
    key = name.strip().lower().replace("-", "_")
    if key == "blogcatalog":
        return _load_original_blogcatalog()
    if key in _MUSAE_PATHS:
        return _load_musae_dataset(key)
    if key not in _PYG_NAMES:
        raise ValueError("Unknown dataset %r. Choose one of: %s" % (name, ", ".join(_PYG_NAMES)))
    data = _get_pyg_data(key, download=download)
    edge_index = data.edge_index.detach().cpu().numpy()
    graph = nx.Graph()
    graph.add_nodes_from(range(int(data.num_nodes)))
    graph.add_edges_from((int(u), int(v)) for u, v in edge_index.T)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    labels = _labels_by_node(data.y)
    nodes = list(graph.nodes())
    return graph, nodes, labels


def load_node_features(name: str, download=True):
    """Return ``(X, nodes)`` for a supported dataset, preserving sparse features."""
    key = name.strip().lower().replace("-", "_")
    import scipy.sparse as sp

    if key in _MUSAE_PATHS:
        relative, _, _, _, _, _ = _MUSAE_PATHS[key]
        root = Path(__file__).resolve().parents[1] / "data" / "musae" / relative
        feature_name = ("lastfm_asia_features.json" if key == "lastfm_asia"
                        else "musae_facebook_features.json")
        feature_path = root / feature_name
        if not feature_path.is_file():
            raise FileNotFoundError("Local Musae features for %s are missing: %s (no download attempted)." %
                                    (key, feature_path))
        _, nodes, _ = load_dataset(key, download=False)
        with feature_path.open("r", encoding="utf-8") as handle:
            features_by_node = json.load(handle)
        missing = [node for node in nodes if str(node) not in features_by_node]
        if missing:
            raise ValueError("Musae %s features are missing for %d nodes." % (key, len(missing)))
        rows = [features_by_node[str(node)] for node in nodes]
        indptr = np.zeros(len(rows) + 1, dtype=np.int64)
        for index, row in enumerate(rows):
            indptr[index + 1] = indptr[index] + len(row)
        indices = np.fromiter((feature for row in rows for feature in row),
                              dtype=np.int64, count=int(indptr[-1]))
        if indices.size == 0:
            matrix = sp.csr_matrix((len(nodes), 0), dtype=np.float32)
        else:
            n_features = int(indices.max()) + 1
            matrix = sp.csr_matrix((np.ones(indices.size, dtype=np.float32),
                                    indices, indptr),
                                   shape=(len(nodes), n_features))
        return matrix, nodes
    if key not in _PYG_NAMES:
        raise ValueError("Raw PyG node features are unavailable for %r" % name)

    data = _get_pyg_data(key, download=download)
    x = data.x
    shape = tuple(x.shape)
    if getattr(x, "layout", None) == __import__("torch").sparse_csr:
        matrix = sp.csr_matrix((x.values().cpu().numpy(),
                                x.col_indices().cpu().numpy(),
                                x.crow_indices().cpu().numpy()), shape=shape)
    elif getattr(x, "is_sparse", False):
        coo = x.to_sparse_coo().coalesce()
        idx = coo.indices().cpu().numpy()
        matrix = sp.coo_matrix((coo.values().cpu().numpy(), (idx[0], idx[1])), shape=shape).tocsr()
    else:
        matrix = sp.csr_matrix(x.detach().cpu().numpy())
    return matrix, list(range(int(data.num_nodes)))


def _load_musae_dataset(name):
    """Load local Musae edges/targets; encode source target values as integers."""
    relative, edge_name, target_name, label_column, source_column, target_column = _MUSAE_PATHS[name]
    root = Path(__file__).resolve().parents[1] / "data" / "musae" / relative
    edge_path, target_path = root / edge_name, root / target_name
    missing = [str(path) for path in (edge_path, target_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Local Musae data for %s is incomplete; missing %s (no download attempted)." %
            (name, ", ".join(missing)))

    raw_labels = {}
    with target_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_labels[int(row["id"])] = row[label_column].strip()
    if not raw_labels:
        raise ValueError("Musae target file has no labeled nodes: %s" % target_path)
    class_values = sorted(set(raw_labels.values()),
                          key=lambda value: (0, int(value)) if value.isdigit() else (1, value))
    class_to_id = {value: index for index, value in enumerate(class_values)}
    labels = {node: class_to_id[value] for node, value in raw_labels.items()}

    graph = nx.Graph()
    graph.add_nodes_from(sorted(raw_labels))
    with edge_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            graph.add_edge(int(row[source_column]), int(row[target_column]))
    graph.remove_edges_from(nx.selfloop_edges(graph))
    missing_labels = [node for node in graph if node not in labels]
    if missing_labels:
        raise ValueError("Musae %s has %d graph nodes without target labels." %
                         (name, len(missing_labels)))
    graph.graph["class_to_id"] = class_to_id
    graph.graph["id_to_class"] = {index: value for value, index in class_to_id.items()}
    return graph, list(graph.nodes()), labels


def _load_original_blogcatalog():
    """Read original BlogCatalog edges and memberships already under data/."""
    root = Path(__file__).resolve().parents[1] / "data" / "blogcatalog"
    if not root.is_dir():
        raise FileNotFoundError("Original BlogCatalog files are missing: expected %s (no download is attempted)." % root)

    def find_file(names):
        by_name = {p.name.lower(): p for p in root.rglob("*") if p.is_file()}
        for filename in names:
            if filename.lower() in by_name:
                return by_name[filename.lower()]
        return None

    edge_path = find_file(("edges.csv", "edges.txt", "edgelist.txt", "edges"))
    label_path = find_file(("group-edges.csv", "group_edges.csv", "groups.csv", "labels.txt", "group-edges.txt"))
    if edge_path is None or label_path is None:
        raise FileNotFoundError("Original BlogCatalog needs an edge file (edges.csv) and a membership file (group-edges.csv) under %s." % root)

    def rows(path):
        with path.open("r", encoding="utf-8", newline="") as handle:
            for raw in handle:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = next(csv.reader([line])) if "," in line else line.split()
                parts = [part.strip() for part in parts if part.strip()]
                if len(parts) >= 2 and parts[0].lower() not in {"source", "node", "user", "from"}:
                    yield parts[0], parts[1]

    graph = nx.Graph()
    graph.add_edges_from(rows(edge_path))
    graph.remove_edges_from(nx.selfloop_edges(graph))
    memberships = {}
    for node, label in rows(label_path):
        memberships.setdefault(node, []).append(label)
    graph.add_nodes_from(memberships)
    labels = {node: memberships.get(node, []) for node in graph}
    return graph, list(graph.nodes()), labels


def dataset_stats(graph: nx.Graph, labels: Dict) -> dict:
    """Return observed post-cleaning counts for a loaded dataset."""
    if labels and all(isinstance(v, (list, tuple, set, np.ndarray)) for v in labels.values()):
        classes = {label for values in labels.values() for label in values}
    else:
        classes = set(labels.values())
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "classes": len(classes),
        "connected_components": nx.number_connected_components(graph) if graph else 0,
        "self_loops": nx.number_of_selfloops(graph),
    }
