"""Run Musae graph benchmarks and a PyG GraphSAGE baseline, cache only."""
from __future__ import annotations

import argparse
import csv
import gc
import logging
import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from gensim.models import Word2Vec
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from ge.datasets import dataset_stats, load_dataset, load_node_features
from ge.evaluate import community_detection, link_prediction, node_classification
from ge.walker import RandomWalker


DATASETS = ("lastfm_asia", "facebook")
GRID = (1.0, 4.0)
RATIOS = [index / 10.0 for index in range(1, 10)]
TUNING = {"num_walks": 10, "epochs": 1, "walk_length": 40,
          "window": 10, "dim": 128}
MAIN = {"num_walks": 20, "epochs": 5, "walk_length": 40,
        "window": 10, "dim": 128}
WALK_WORKERS = 2
W2V_WORKERS = min(8, max(2, (os.cpu_count() or 1) // 2))
SEEDS = (0, 1, 2)


class StageMeasure:
    def __init__(self, logger, records, dataset, model, sampler,
                 stage, num_walks, epochs):
        self.logger, self.records = logger, records
        self.dataset, self.model, self.sampler = dataset, model, sampler
        self.stage, self.num_walks, self.epochs = stage, num_walks, epochs
        self.proc = psutil.Process(os.getpid())
        self.peak = 0
        self.stop = threading.Event()

    def sample(self):
        rss = 0
        try:
            rss = self.proc.memory_info().rss
            for child in self.proc.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        self.peak = max(self.peak, rss)

    def __enter__(self):
        self.started = time.perf_counter()
        self.sample()

        def loop():
            while not self.stop.wait(0.2):
                self.sample()

        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        self.sample()
        seconds = time.perf_counter() - self.started
        row = {"dataset": self.dataset, "model": self.model,
               "sampler": self.sampler, "num_walks": self.num_walks,
               "epochs": self.epochs, "stage": self.stage,
               "wall_seconds": seconds,
               "peak_rss_gb": self.peak / (1024 ** 3)}
        self.records.append(row)
        self.logger.info("MEASURED dataset=%s model=%s sampler=%s num_walks=%d epochs=%d stage=%s wall_seconds=%.3f peak_process_tree_gb=%.3f",
                         self.dataset, self.model, self.sampler,
                         self.num_walks, self.epochs, self.stage,
                         seconds, self.peak / (1024 ** 3))


def configure_logger(log_path):
    root = logging.getLogger()
    root.handlers[:] = []
    root.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, mode="x", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(console)
    root.addHandler(file_handler)
    logging.getLogger("gensim").setLevel(logging.INFO)
    return logging.getLogger("musae_graphsage_run")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as handle:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fit_walk_embedding(graph, dataset, model_name, seed, config,
                       logger, timing_rows, p=None, q=None, prefix=None):
    nw, epochs = config["num_walks"], config["epochs"]
    sampler = "rejection_sampling" if model_name == "node2vec" else "standard"
    prefix = prefix or "{} seed={}".format(model_name, seed)
    if model_name == "node2vec":
        walker = RandomWalker(graph, p=p, q=q, use_rejection_sampling=True)
        with StageMeasure(logger, timing_rows, dataset, model_name, sampler,
                          prefix + " alias_node_preprocessing", nw, epochs):
            walker.preprocess_transition_probs()
    else:
        walker = RandomWalker(graph, p=1.0, q=1.0)

    with StageMeasure(logger, timing_rows, dataset, model_name, sampler,
                      prefix + " walk_generation", nw, epochs):
        walks = walker.simulate_walks(num_walks=nw,
                                      walk_length=config["walk_length"],
                                      workers=WALK_WORKERS, verbose=0,
                                      seed=seed)
    with StageMeasure(logger, timing_rows, dataset, model_name, sampler,
                      prefix + " word2vec_training", nw, epochs):
        model = Word2Vec(sentences=walks, min_count=0,
                         vector_size=config["dim"], sg=1,
                         hs=0 if model_name == "node2vec" else 1,
                         workers=W2V_WORKERS, seed=seed,
                         window=config["window"], epochs=epochs)
    vectors = {node: model.wv[node] for node in graph.nodes()}
    del model, walks, walker
    gc.collect()
    return vectors


def save_embedding(path, dataset, model, sampler, nodes, vectors, seed,
                   config, p=None, q=None):
    if path.exists():
        raise FileExistsError("Refusing to overwrite embedding: {}".format(path))
    matrix = np.stack([vectors[node] for node in nodes]).astype(np.float32)
    with tempfile.NamedTemporaryFile(prefix=path.stem + "_", suffix=".tmp.npz",
                                     dir=str(path.parent), delete=False) as temp:
        temp_path = Path(temp.name)
        np.savez_compressed(temp, node_ids=np.asarray(nodes), embeddings=matrix,
                            dataset=np.asarray(dataset), model=np.asarray(model),
                            sampler=np.asarray(sampler), seed=np.asarray(seed),
                            p=np.asarray(np.nan if p is None else p),
                            q=np.asarray(np.nan if q is None else q),
                            num_walks=np.asarray(config["num_walks"]),
                            epochs=np.asarray(config["epochs"]),
                            walk_length=np.asarray(config["walk_length"]),
                            window=np.asarray(config["window"]),
                            dim=np.asarray(config["dim"]))
    if path.exists():
        temp_path.unlink(missing_ok=True)
        raise FileExistsError("Refusing to overwrite embedding: {}".format(path))
    os.replace(str(temp_path), str(path))


def aggregate_node_scores(dataset, model, raw_rows):
    rows = []
    for ratio in RATIOS:
        selected = [row for row in raw_rows if row["dataset"] == dataset
                    and row["model"] == model and row["train_ratio"] == ratio]
        rows.append({"dataset": dataset, "model": model,
                     "sampler": "rejection_sampling" if model == "node2vec" else "standard",
                     "num_walks": 20, "epochs": 5,
                     "embedding_seeds": len(selected), "train_ratio": ratio,
                     "micro_f1_mean": float(np.mean([row["micro_f1_mean"] for row in selected])),
                     "micro_f1_std_between_seeds": float(np.std([row["micro_f1_mean"] for row in selected], ddof=0)),
                     "micro_f1_mean_split_std": float(np.mean([row["micro_f1_std"] for row in selected])),
                     "macro_f1_mean": float(np.mean([row["macro_f1_mean"] for row in selected])),
                     "macro_f1_std_between_seeds": float(np.std([row["macro_f1_mean"] for row in selected], ddof=0)),
                     "macro_f1_mean_split_std": float(np.mean([row["macro_f1_std"] for row in selected]))})
    return rows


def run_graphsage(blog_graph, blog_nodes, blog_labels, feature_matrix,
                  logger, timing_rows):
    import torch
    from torch_geometric.nn import SAGEConv

    torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))
    values = [blog_labels[node] for node in blog_nodes]
    multilabel = any(isinstance(value, (list, tuple, set, np.ndarray))
                     for value in values)
    if multilabel:
        collections = [value if isinstance(value, (list, tuple, set, np.ndarray)) else [value]
                       for value in values]
        encoder = MultiLabelBinarizer()
        target = encoder.fit_transform(collections).astype(np.float32)
    else:
        classes = sorted(set(values))
        class_to_index = {value: index for index, value in enumerate(classes)}
        target = np.asarray([class_to_index[value] for value in values], dtype=np.int64)
    edge_pairs = list(blog_graph.edges())
    edge_index = np.asarray(edge_pairs + [(v, u) for u, v in edge_pairs], dtype=np.int64).T

    with StageMeasure(logger, timing_rows, "pyg_blogcatalog", "graphsage",
                      "raw_node_features", "node_features", 0, 5):
        x = torch.from_numpy(feature_matrix.toarray().astype(np.float32, copy=False))
        edges = torch.as_tensor(edge_index, dtype=torch.long)
        y = torch.as_tensor(target)

    class Sage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            out_dim = target.shape[1] if multilabel else len(set(target.tolist()))
            self.conv1 = SAGEConv(x.shape[1], 32)
            self.conv2 = SAGEConv(32, out_dim)

        def forward(self, features, edge_ids):
            hidden = torch.relu(self.conv1(features, edge_ids))
            hidden = torch.nn.functional.dropout(hidden, p=0.5, training=self.training)
            return self.conv2(hidden, edge_ids)

    sage_rows = []
    for ratio in (0.5, 0.9):
        for seed in SEEDS:
            order = np.random.RandomState(seed).permutation(len(blog_nodes))
            n_train = min(max(int(ratio * len(blog_nodes)), 1), len(blog_nodes) - 1)
            train_ids = torch.as_tensor(order[:n_train], dtype=torch.long)
            test_ids = torch.as_tensor(order[n_train:], dtype=torch.long)
            torch.manual_seed(seed)
            model = Sage()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
            model.train()
            with StageMeasure(logger, timing_rows, "pyg_blogcatalog", "graphsage",
                              "n/a",
                              "full_batch_training_seed{}_ratio{}".format(seed, ratio),
                              0, 5):
                for _ in range(5):
                    optimizer.zero_grad()
                    logits = model(x, edges)
                    if multilabel:
                        loss = torch.nn.functional.binary_cross_entropy_with_logits(
                            logits[train_ids], y[train_ids].float())
                    else:
                        loss = torch.nn.functional.cross_entropy(logits[train_ids], y[train_ids])
                    loss.backward()
                    optimizer.step()
            model.eval()
            with torch.no_grad(), StageMeasure(logger, timing_rows, "pyg_blogcatalog", "graphsage",
                                               "n/a",
                                               "evaluation_seed{}_ratio{}".format(seed, ratio), 0, 5):
                logits = model(x, edges)[test_ids]
                if multilabel:
                    truth = y[test_ids].cpu().numpy().astype(int)
                    prediction = (torch.sigmoid(logits) >= 0.5).cpu().numpy().astype(int)
                else:
                    truth = y[test_ids].cpu().numpy()
                    prediction = logits.argmax(dim=1).cpu().numpy()
                micro = f1_score(truth, prediction, average="micro", zero_division=0)
                macro = f1_score(truth, prediction, average="macro", zero_division=0)
            sage_rows.append({"dataset": "pyg_blogcatalog", "model": "graphsage_semi_supervised",
                              "sampler": "n/a", "num_walks": "n/a", "epochs": 5,
                              "seed": seed, "train_ratio": ratio,
                              "micro_f1": float(micro), "macro_f1": float(macro)})
            logger.info("GRAPHSAGE RESULT dataset=pyg_blogcatalog model=graphsage_semi_supervised num_walks=n/a epochs=5 seed=%d ratio=%.1f micro_f1=%.6f macro_f1=%.6f",
                        seed, ratio, micro, macro)
            del model, optimizer
            gc.collect()
    del x, edges, y
    return sage_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    results = repo / "results"
    logs = results / "logs"
    embeddings_dir = results / "embeddings"
    out = results / ("musae_rejection_sampling_graphsage_" + args.run_id)
    logs.mkdir(parents=True, exist_ok=True)
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=False)
    log_path = logs / ("musae_rejection_sampling_graphsage_num_walks20_epochs5_" + args.run_id + ".log")
    logger = configure_logger(log_path)
    logger.info("START datasets=%s; tuning p,q=%s num_walks=10 epochs=1; main num_walks=20 epochs=5; sampler=rejection_sampling; walk_workers=%d; word2vec_workers=%d; seeds=%s",
                DATASETS, list(GRID), WALK_WORKERS, W2V_WORKERS, list(SEEDS))
    timing_rows, tuning_rows, node_raw, link_raw, community_raw = [], [], [], [], []
    dataset_summaries, graphs_for_sage = {}, None

    for dataset in DATASETS:
        with StageMeasure(logger, timing_rows, dataset, "dataset_loader", "n/a",
                          "cache_only_graph_load", 0, 0):
            graph, nodes, labels = load_dataset(dataset, download=False)
        stats = dataset_stats(graph, labels)
        if graph.is_directed() or stats["self_loops"] != 0:
            raise ValueError("Dataset cleaning invariant failed for {}".format(dataset))
        if not all(isinstance(value, int) for value in labels.values()):
            raise ValueError("Expected integer single-label targets for {}".format(dataset))
        logger.info("OBSERVED dataset=%s nodes=%d edges=%d classes=%d self_loops=%d directed=%s",
                    dataset, stats["nodes"], stats["edges"], stats["classes"],
                    stats["self_loops"], graph.is_directed())

        val_rows = []
        for p in GRID:
            for q in GRID:
                prefix = "node2vec tuning p={} q={} embedding_seed=0".format(p, q)
                vectors = fit_walk_embedding(graph, dataset, "node2vec", 0,
                                             TUNING, logger, timing_rows,
                                             p=p, q=q, prefix=prefix)
                with StageMeasure(logger, timing_rows, dataset, "node2vec",
                                  "rejection_sampling",
                                  prefix + " validation_split_seed71_ratio0.8",
                                  TUNING["num_walks"], TUNING["epochs"]):
                    score = node_classification(vectors, labels, [0.8],
                                                n_runs=1, seed=71)[0.8]
                row = {"dataset": dataset, "model": "node2vec",
                       "sampler": "rejection_sampling", "num_walks": 10,
                       "epochs": 1, "p": p, "q": q,
                       "validation_seed": 71, "validation_train_ratio": 0.8,
                       "micro_f1": score["micro_f1_mean"],
                       "macro_f1": score["macro_f1_mean"]}
                val_rows.append(row)
                tuning_rows.append(row)
                logger.info("VALIDATION dataset=%s p=%s q=%s num_walks=10 epochs=1 micro_f1=%.6f macro_f1=%.6f test_data=unused",
                            dataset, p, q, row["micro_f1"], row["macro_f1"])
                del vectors
                gc.collect()
        best = max(val_rows, key=lambda row: (row["micro_f1"], row["macro_f1"]))
        best_p, best_q = best["p"], best["q"]
        logger.info("SELECTED dataset=%s p=%s q=%s on validation only", dataset, best_p, best_q)

        full_embeddings = {"deepwalk": {}, "node2vec": {}}
        for model_name in ("deepwalk", "node2vec"):
            for seed in SEEDS:
                prefix = "{} full_graph seed={}".format(model_name, seed)
                vectors = fit_walk_embedding(graph, dataset, model_name, seed,
                                             MAIN, logger, timing_rows,
                                             p=best_p if model_name == "node2vec" else None,
                                             q=best_q if model_name == "node2vec" else None,
                                             prefix=prefix)
                sampler = "rejection_sampling" if model_name == "node2vec" else "standard"
                n2v_marker = "_rejection_sampling" if model_name == "node2vec" else ""
                emb_path = embeddings_dir / (
                    "{}_{}{}_num_walks20_epochs5_seed{}_{}.npz".format(
                        dataset, model_name, n2v_marker, seed, args.run_id))
                save_embedding(emb_path, dataset, model_name, sampler,
                               nodes, vectors, seed, MAIN,
                               p=best_p if model_name == "node2vec" else None,
                               q=best_q if model_name == "node2vec" else None)
                full_embeddings[model_name][seed] = vectors
                with StageMeasure(logger, timing_rows, dataset, model_name, sampler,
                                  "node_classification_all_ratios_seed{}".format(seed),
                                  MAIN["num_walks"], MAIN["epochs"]):
                    scores = node_classification(vectors, labels, RATIOS,
                                                 n_runs=10, seed=0)
                for ratio in RATIOS:
                    node_raw.append({"dataset": dataset, "model": model_name,
                                     "sampler": sampler, "num_walks": 20,
                                     "epochs": 5, "embedding_seed": seed,
                                     "train_ratio": ratio, **scores[ratio]})
                del vectors
                gc.collect()

        for model_name in ("deepwalk", "node2vec"):
            for seed in SEEDS:
                prefix = "{} link_prediction masked_graph seed={}".format(model_name, seed)

                def train_masked(masked_graph, name=model_name, current_seed=seed,
                                 current_prefix=prefix):
                    logger.info("LP TRAIN GRAPH dataset=%s model=%s seed=%d edges_after_holdout=%d heldout_edges=%d",
                                dataset, name, current_seed, masked_graph.number_of_edges(),
                                graph.number_of_edges() - masked_graph.number_of_edges())
                    return fit_walk_embedding(
                        masked_graph, dataset, name, current_seed, MAIN,
                        logger, timing_rows,
                        p=best_p if name == "node2vec" else None,
                        q=best_q if name == "node2vec" else None,
                        prefix=current_prefix)

                with StageMeasure(logger, timing_rows, dataset, model_name,
                                  "rejection_sampling" if model_name == "node2vec" else "standard",
                                  "link_prediction_10pct_test_holdout_and_logistic_regression_seed{}".format(seed),
                                  20, 5):
                    metrics = link_prediction(graph, train_masked,
                                              test_frac=0.1, seed=seed)
                link_raw.append({"dataset": dataset, "model": model_name,
                                 "sampler": "rejection_sampling" if model_name == "node2vec" else "standard",
                                 "num_walks": 20, "epochs": 5, "seed": seed,
                                 "test_frac": 0.1,
                                 "p": best_p if model_name == "node2vec" else "",
                                 "q": best_q if model_name == "node2vec" else "",
                                 **metrics})
                logger.info("LINK RESULT dataset=%s model=%s seed=%d AUC=%.6f AP=%.6f",
                            dataset, model_name, seed, metrics["auc"], metrics["ap"])

        for model_name in ("deepwalk", "node2vec"):
            for seed in SEEDS:
                sampler = "rejection_sampling" if model_name == "node2vec" else "standard"
                with StageMeasure(logger, timing_rows, dataset, model_name, sampler,
                                  "community_kmeans_k{}_seed{}".format(stats["classes"], seed), 20, 5):
                    metrics = community_detection(full_embeddings[model_name][seed],
                                                  labels, seed=seed)
                community_raw.append({"dataset": dataset, "model": model_name,
                                      "sampler": sampler, "num_walks": 20,
                                      "epochs": 5, "seed": seed,
                                      "k": stats["classes"],
                                      "p": best_p if model_name == "node2vec" else "",
                                      "q": best_q if model_name == "node2vec" else "",
                                      **metrics})
                logger.info("COMMUNITY RESULT dataset=%s model=%s seed=%d k=%d NMI=%.6f ARI=%.6f",
                            dataset, model_name, seed, stats["classes"],
                            metrics["nmi"], metrics["ari"])

        dataset_summaries[dataset] = {
            "stats": stats, "best_p": best_p, "best_q": best_q,
            "node_summary": {name: aggregate_node_scores(dataset, name, node_raw)
                             for name in ("deepwalk", "node2vec")},
            "embedding_paths": True,
        }
        if dataset == "lastfm_asia":
            del graph, nodes, labels, full_embeddings
            gc.collect()
        else:
            # Use the BlogCatalog graph later for the GraphSAGE baseline.
            del full_embeddings
            gc.collect()

    # Link-prediction and community summaries for the two Musae datasets.
    link_summary, community_summary = [], []
    for dataset in DATASETS:
        for model_name in ("deepwalk", "node2vec"):
            selected = [row for row in link_raw if row["dataset"] == dataset and row["model"] == model_name]
            link_summary.append({"dataset": dataset, "model": model_name,
                                 "sampler": "rejection_sampling" if model_name == "node2vec" else "standard",
                                 "num_walks": 20, "epochs": 5,
                                 "auc_mean": float(np.mean([row["auc"] for row in selected])),
                                 "auc_std": float(np.std([row["auc"] for row in selected], ddof=0)),
                                 "ap_mean": float(np.mean([row["ap"] for row in selected])),
                                 "ap_std": float(np.std([row["ap"] for row in selected], ddof=0))})
            selected = [row for row in community_raw if row["dataset"] == dataset and row["model"] == model_name]
            community_summary.append({"dataset": dataset, "model": model_name,
                                      "sampler": "rejection_sampling" if model_name == "node2vec" else "standard",
                                      "num_walks": 20, "epochs": 5,
                                      "k": dataset_summaries[dataset]["stats"]["classes"],
                                      "nmi_mean": float(np.mean([row["nmi"] for row in selected])),
                                      "nmi_std": float(np.std([row["nmi"] for row in selected], ddof=0)),
                                      "ari_mean": float(np.mean([row["ari"] for row in selected])),
                                      "ari_std": float(np.std([row["ari"] for row in selected], ddof=0))})

    # GraphSAGE reference: use cached pyg_blogcatalog features and labels only.
    with StageMeasure(logger, timing_rows, "pyg_blogcatalog", "dataset_loader", "n/a",
                      "cache_only_graph_and_label_load", 0, 0):
        blog_graph, blog_nodes, blog_labels = load_dataset("pyg_blogcatalog", download=False)
    with StageMeasure(logger, timing_rows, "pyg_blogcatalog", "graphsage", "node_features",
                      "cache_only_feature_load", 0, 5):
        blog_features, feature_nodes = load_node_features("pyg_blogcatalog", download=False)
    if feature_nodes != blog_nodes:
        raise ValueError("pyg_blogcatalog node feature ordering mismatch")
    sage_rows = run_graphsage(blog_graph, blog_nodes, blog_labels,
                              blog_features, logger, timing_rows)

    # Reuse saved main-config embeddings for a matching 50%/90% comparison.
    blog_node_raw = []
    for model_name in ("deepwalk", "node2vec"):
        for seed in SEEDS:
            if model_name == "deepwalk":
                emb_path = embeddings_dir / (
                    "pyg_blogcatalog_deepwalk_reference_samplerstandard_pna_qna_"
                    "hs1_negative5_num_walks20_epochs5_seed{}.npz".format(seed))
            else:
                candidates = sorted(embeddings_dir.glob(
                    "pyg_blogcatalog_node2vec_final_samplerrejection_v2_p*_q*_"
                    "hs0_negative5_num_walks20_epochs5_seed{}_taskfinal_class_cfg*.npz".format(seed)))
                if not candidates:
                    candidates = sorted(embeddings_dir.glob(
                        "pyg_blogcatalog_deepwalk_unified_samplerstandardwalk_v1_p1_q1_"
                        "hs0_negative5_num_walks20_epochs5_seed{}_taskfull_cfg*.npz".format(seed)))
                if len(candidates) != 1:
                    raise FileNotFoundError(
                        "Expected exactly one fixed-sampler Node2Vec embedding for seed %d; "
                        "legacy embeddings are quarantined (found %d)." % (seed, len(candidates)))
                emb_path = candidates[0]
            with np.load(emb_path, allow_pickle=False) as saved:
                saved_nodes = saved["node_ids"].tolist()
                if saved_nodes != blog_nodes:
                    raise ValueError("pyg_blogcatalog saved embedding node order mismatch: {}".format(emb_path))
                if int(saved["epochs"].item()) != 5 or int(saved["num_walks"].item()) != 20:
                    raise ValueError("pyg_blogcatalog saved embedding config mismatch: {}".format(emb_path))
                matrix = saved["embeddings"].copy()
            vectors = {node: matrix[index] for index, node in enumerate(saved_nodes)}
            with StageMeasure(logger, timing_rows, "pyg_blogcatalog", model_name,
                              "rejection_sampling" if model_name == "node2vec" else "standard",
                              "graphsage_comparison_node_classification_seed{}".format(seed), 20, 5):
                scores = node_classification(vectors, blog_labels, [0.5, 0.9],
                                             n_runs=10, seed=0)
            for ratio in (0.5, 0.9):
                blog_node_raw.append({"dataset": "pyg_blogcatalog", "model": model_name,
                                      "sampler": "rejection_sampling" if model_name == "node2vec" else "standard",
                                      "num_walks": 20, "epochs": 5,
                                      "embedding_seed": seed, "train_ratio": ratio,
                                      **scores[ratio]})
            del vectors, matrix

    blog_summary = []
    for model_name in ("deepwalk", "node2vec"):
        blog_summary.extend(aggregate_node_scores("pyg_blogcatalog", model_name, blog_node_raw))
    sage_summary = []
    for ratio in (0.5, 0.9):
        chosen = [row for row in sage_rows if row["train_ratio"] == ratio]
        sage_summary.append({"dataset": "pyg_blogcatalog", "model": "graphsage_semi_supervised",
                             "sampler": "n/a", "num_walks": "n/a", "epochs": 5,
                             "train_ratio": ratio,
                             "micro_f1_mean": float(np.mean([row["micro_f1"] for row in chosen])),
                             "micro_f1_std_between_seeds": float(np.std([row["micro_f1"] for row in chosen], ddof=0)),
                             "macro_f1_mean": float(np.mean([row["macro_f1"] for row in chosen])),
                             "macro_f1_std_between_seeds": float(np.std([row["macro_f1"] for row in chosen], ddof=0))})

    # Report files use compact labels while retaining explicit config columns.
    write_csv(out / "musae_node2vec_rejection_sampling_tuning10w1e_pq_grid.csv", tuning_rows)
    write_csv(out / "musae_deepwalk_node2vec_node_classification_num_walks20_epochs5_per_seed.csv", node_raw)
    write_csv(out / "musae_deepwalk_node2vec_node_classification_num_walks20_epochs5_summary.csv",
              [row for dataset in DATASETS for name in ("deepwalk", "node2vec")
               for row in dataset_summaries[dataset]["node_summary"][name]])
    write_csv(out / "musae_deepwalk_node2vec_link_prediction_num_walks20_epochs5_per_seed.csv", link_raw)
    write_csv(out / "musae_deepwalk_node2vec_link_prediction_num_walks20_epochs5_summary.csv", link_summary)
    write_csv(out / "musae_deepwalk_node2vec_community_detection_num_walks20_epochs5_per_seed.csv", community_raw)
    write_csv(out / "musae_deepwalk_node2vec_community_detection_num_walks20_epochs5_summary.csv", community_summary)
    write_csv(out / "graphsage_deepwalk_node2vec_pyg_blogcatalog_node_classification_num_walks_na_vs20.csv",
              blog_node_raw + sage_rows)
    write_csv(out / "graphsage_deepwalk_node2vec_pyg_blogcatalog_num_walks_na_vs20_summary.csv",
              blog_summary + sage_summary)
    write_csv(out / "musae_graphsage_stage_times_peak_rss.csv", timing_rows)

    table_path = out / "musae_graphsage_rejection_sampling_num_walks20_epochs5_summary.txt"
    with table_path.open("x", encoding="utf-8") as handle:
        handle.write("Observed local Musae graph statistics; no downloads; integer single-label targets\n")
        handle.write("Dataset | Nodes | Undirected edges after duplicate/self-loop cleanup | Classes\n---|---:|---:|---:\n")
        for dataset in DATASETS:
            stats = dataset_summaries[dataset]["stats"]
            handle.write("{} | {} | {} | {}\n".format(dataset, stats["nodes"], stats["edges"], stats["classes"]))
        handle.write("\nNode classification; DeepWalk/Node2Vec use num_walks=20, epochs=5; 3 embedding seeds; 10 splits per embedding seed. Means/stds are across embedding seeds; split std is separate. Node2Vec rejection sampling.\n")
        handle.write("Dataset | Model | Ratio | Micro mean ± seed std (split std) | Macro mean ± seed std (split std)\n---|---|---:|---:|---:\n")
        node_summary_rows = [row for dataset in DATASETS for name in ("deepwalk", "node2vec")
                             for row in dataset_summaries[dataset]["node_summary"][name]]
        for row in node_summary_rows:
            handle.write("{} | {} | {:.0f}% | {:.6f} ± {:.6f} ({:.6f}) | {:.6f} ± {:.6f} ({:.6f})\n".format(
                row["dataset"], row["model"], 100 * row["train_ratio"],
                row["micro_f1_mean"], row["micro_f1_std_between_seeds"], row["micro_f1_mean_split_std"],
                row["macro_f1_mean"], row["macro_f1_std_between_seeds"], row["macro_f1_mean_split_std"]))
        handle.write("\nNode2Vec tuning; num_walks=10, epochs=1; validation split seed=71, train ratio=80%; test not used\n")
        handle.write("Dataset | p | q | Micro-F1 | Macro-F1\n---|---:|---:|---:|---:\n")
        for row in tuning_rows:
            handle.write("{} | {} | {} | {:.6f} | {:.6f}\n".format(row["dataset"], row["p"], row["q"], row["micro_f1"], row["macro_f1"]))
        handle.write("\nLink prediction; num_walks=20, epochs=5; 10% edges held out and embeddings retrained on each reduced graph; equal non-edges; 3 seeds\n")
        handle.write("Dataset | Model | AUC mean ± std | AP mean ± std\n---|---|---:|---:\n")
        for row in link_summary:
            handle.write("{} | {} | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(row["dataset"], row["model"], row["auc_mean"], row["auc_std"], row["ap_mean"], row["ap_std"]))
        handle.write("\nCommunity detection; num_walks=20, epochs=5; K-Means k=class count; 3 seeds\n")
        handle.write("Dataset | Model | k | NMI mean ± std | ARI mean ± std\n---|---|---:|---:|---:\n")
        for row in community_summary:
            handle.write("{} | {} | {} | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(row["dataset"], row["model"], row["k"], row["nmi_mean"], row["nmi_std"], row["ari_mean"], row["ari_std"]))
        handle.write("\nGraphSAGE; pyg_blogcatalog; semi-supervised full-batch GraphSAGE; 5 epochs; num_walks=n/a; 3 seeds; compare ratios 50% and 90% with cached DeepWalk/Node2Vec 20-walk, 5-epoch embeddings\n")
        handle.write("Model | Ratio | Micro-F1 mean ± std | Macro-F1 mean ± std\n---|---:|---:|---:\n")
        for row in blog_summary + sage_summary:
            handle.write("{} | {:.0f}% | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(
                row["model"], 100 * row["train_ratio"], row["micro_f1_mean"],
                row.get("micro_f1_std_between_seeds", 0), row["macro_f1_mean"],
                row.get("macro_f1_std_between_seeds", 0)))
    logger.info("COMPLETE outputs=%s summary=%s", out, table_path)
    with table_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            logger.info("TABLE %s", line.rstrip("\n"))


if __name__ == "__main__":
    main()
