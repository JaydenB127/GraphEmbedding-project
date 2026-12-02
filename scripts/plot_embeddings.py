"""Create t-SNE plots from saved graph embeddings (no model training)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

# Keep Matplotlib's writable cache inside the repository as well.
_repo_root = Path(__file__).resolve().parents[1]
_mpl_config = _repo_root / "results" / ".mplconfig"
_mpl_config.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_mpl_config)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

from ge.datasets import load_dataset


def embedding_path(repo: Path, dataset: str, model: str) -> Path:
    if dataset == "lastfm_asia":
        if model == "deepwalk":
            name = ("lastfm_asia_deepwalk_reference_samplerstandard_pna_qna_"
                    "hs1_negative5_num_walks20_epochs5_seed0.npz")
        else:
            raise FileNotFoundError(
                "Old Node2Vec embeddings are quarantined; run_groups23.py must create a "
                "sampler=rejection_v2 embedding before plotting Node2Vec.")
        return repo / "results" / "embeddings" / name
    if dataset == "pyg_blogcatalog":
        if model == "deepwalk":
            name = ("pyg_blogcatalog_deepwalk_reference_samplerstandard_pna_qna_"
                    "hs1_negative5_num_walks20_epochs5_seed0.npz")
        else:
            raise FileNotFoundError(
                "Old Node2Vec embeddings are quarantined; run_groups23.py must create a "
                "sampler=rejection_v2 embedding before plotting Node2Vec.")
        return repo / "results" / "embeddings" / name
    raise ValueError("Unsupported dataset: {}".format(dataset))


def plot_one(repo: Path, output_dir: Path, dataset: str, model: str) -> Path:
    graph, nodes, labels = load_dataset(dataset, download=False)
    path = embedding_path(repo, dataset, model)
    if not path.is_file():
        raise FileNotFoundError("Saved embedding was not found: {}".format(path))
    with np.load(path, allow_pickle=False) as saved:
        saved_nodes = saved["node_ids"].tolist()
        vectors = saved["embeddings"].astype(np.float32, copy=True)
        if "num_walks" in saved and int(saved["num_walks"].item()) != 20:
            raise ValueError("Expected num_walks=20 in {}".format(path))
        if "epochs" in saved and int(saved["epochs"].item()) != 5:
            raise ValueError("Expected epochs=5 in {}".format(path))
    if len(saved_nodes) != len(vectors) or len(set(saved_nodes)) != len(saved_nodes):
        raise ValueError("Embedding node IDs are missing or duplicated: {}".format(path))
    missing = [node for node in saved_nodes if node not in labels]
    if missing:
        raise ValueError("{} embedded nodes have no labels; first missing IDs: {}".format(len(missing), missing[:5]))
    if set(saved_nodes) != set(nodes):
        raise ValueError("Embedding node IDs do not match the {} graph".format(dataset))
    class_ids = np.asarray([int(labels[node]) for node in saved_nodes], dtype=np.int64)

    reducer = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
                   max_iter=1000, random_state=0, method="barnes_hut")
    coordinates = reducer.fit_transform(vectors)
    classes = np.unique(class_ids)
    cmap = plt.get_cmap("tab20" if len(classes) > 10 else "tab10", len(classes))
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    scatter = ax.scatter(coordinates[:, 0], coordinates[:, 1], c=class_ids,
                         cmap=cmap, vmin=classes.min() - 0.5,
                         vmax=classes.max() + 0.5, s=8, alpha=0.82,
                         linewidths=0, rasterized=True)
    colorbar = fig.colorbar(scatter, ax=ax, ticks=classes, fraction=0.046, pad=0.04)
    colorbar.set_label("Ground-truth class ID")
    ax.set_title("{} — {} (seed 0; num_walks=20, epochs=5)".format(dataset, model))
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    ax.grid(False)
    ax.text(0.01, 0.01, "{} nodes · {} classes".format(len(saved_nodes), len(classes)),
            transform=ax.transAxes, fontsize=9, color="#444444")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "tsne_{}_{}_num_walks20_epochs5_seed0.png".format(dataset, model)
    if output.exists():
        raise FileExistsError("Refusing to overwrite plot: {}".format(output))
    fig.savefig(output, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("SAVED {} nodes={} edges={} classes={} kl_divergence={:.6f}".format(
        output, len(saved_nodes), graph.number_of_edges(), len(classes), reducer.kl_divergence_))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lastfm-model", choices=("deepwalk", "node2vec"), default="deepwalk")
    parser.add_argument("--blogcatalog-model", choices=("deepwalk", "node2vec"), default="deepwalk")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output_dir = repo / "results" / "plots"
    plot_one(repo, output_dir, "lastfm_asia", args.lastfm_model)
    plot_one(repo, output_dir, "pyg_blogcatalog", args.blogcatalog_model)


if __name__ == "__main__":
    main()
