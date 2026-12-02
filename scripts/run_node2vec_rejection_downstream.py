"""Lightweight Node2Vec tuning and BlogCatalog downstream evaluation."""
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

from ge.datasets import load_dataset
from ge.evaluate import community_detection, link_prediction, node_classification
from ge.walker import RandomWalker


DATASET = "pyg_blogcatalog"
GRID = (0.25, 1.0, 4.0)
REJECTION_SAMPLING = True
MAIN = {"num_walks": 20, "epochs": 5, "walk_length": 40,
        "window": 10, "dim": 128}
TUNING = {"num_walks": 10, "epochs": 1, "walk_length": 40,
          "window": 10, "dim": 128}
WALK_WORKERS = 2
W2V_WORKERS = min(8, max(2, (os.cpu_count() or 1) // 2))
SEEDS = (0, 1, 2)


class StageMeasure:
    def __init__(self, logger, records, model, stage, num_walks, epochs):
        self.logger, self.records = logger, records
        self.model, self.stage = model, stage
        self.num_walks, self.epochs = num_walks, epochs
        self.proc = psutil.Process(os.getpid())
        self.peak = 0
        self.stop = threading.Event()

    def sample(self):
        rss = 0
        try:
            rss += self.proc.memory_info().rss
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

        def monitor():
            while not self.stop.wait(0.2):
                self.sample()

        self.thread = threading.Thread(target=monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        self.sample()
        seconds = time.perf_counter() - self.started
        self.records.append({"dataset": DATASET, "model": self.model,
                             "sampler": "rejection_sampling" if self.model == "node2vec" else "standard",
                             "num_walks": self.num_walks, "epochs": self.epochs,
                             "stage": self.stage, "wall_seconds": seconds,
                             "peak_rss_gb": self.peak / (1024 ** 3)})
        self.logger.info("MEASURED stage=%s model=%s num_walks=%d epochs=%d wall_seconds=%.3f peak_process_tree_gb=%.3f",
                         self.stage, self.model, self.num_walks, self.epochs,
                         seconds, self.peak / (1024 ** 3))


def configure_logger(path):
    root = logging.getLogger()
    root.handlers[:] = []
    root.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(path, mode="x", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(console)
    root.addHandler(file_handler)
    logging.getLogger("gensim").setLevel(logging.INFO)
    return logging.getLogger("node2vec_downstream")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def atomic_checkpoint(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.csv")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temp), str(path))


def fit_embedding(graph, model_name, seed, config, logger, timing_rows,
                  p=None, q=None, prefix=None):
    prefix = prefix or "{} seed={}".format(model_name, seed)
    nw, epochs = config["num_walks"], config["epochs"]
    if model_name == "node2vec":
        walker = RandomWalker(graph, p=p, q=q,
                              use_rejection_sampling=REJECTION_SAMPLING)
        with StageMeasure(logger, timing_rows, model_name,
                          prefix + " alias_preprocessing p={} q={}".format(p, q), nw, epochs):
            walker.preprocess_transition_probs()
    else:
        walker = RandomWalker(graph, p=1, q=1)

    with StageMeasure(logger, timing_rows, model_name,
                      prefix + " walk_generation", nw, epochs):
        walks = walker.simulate_walks(num_walks=nw,
                                      walk_length=config["walk_length"],
                                      workers=WALK_WORKERS, verbose=0, seed=seed)
    with StageMeasure(logger, timing_rows, model_name,
                      prefix + " word2vec_training", nw, epochs):
        model = Word2Vec(sentences=walks, min_count=0,
                         vector_size=config["dim"], sg=1,
                         hs=0 if model_name == "node2vec" else 1,
                         workers=W2V_WORKERS, seed=seed,
                         window=config["window"], epochs=epochs)
    embeddings = {node: model.wv[node] for node in graph.nodes()}
    del model, walks, walker
    gc.collect()
    return embeddings


def save_node2vec(path, nodes, embeddings, seed, p, q):
    if path.exists():
        raise FileExistsError("Refusing to overwrite existing embedding: {}".format(path))
    matrix = np.stack([embeddings[node] for node in nodes]).astype(np.float32)
    with tempfile.NamedTemporaryFile(prefix=path.stem + "_", suffix=".tmp.npz",
                                     dir=str(path.parent), delete=False) as temp:
        temp_path = Path(temp.name)
        np.savez_compressed(temp, node_ids=np.asarray(nodes), embeddings=matrix,
                            dataset=np.asarray(DATASET), model=np.asarray("node2vec"),
                            sampler=np.asarray("rejection_sampling"),
                            seed=np.asarray(seed), p=np.asarray(p), q=np.asarray(q),
                            num_walks=np.asarray(MAIN["num_walks"]),
                            epochs=np.asarray(MAIN["epochs"]),
                            walk_length=np.asarray(MAIN["walk_length"]),
                            window=np.asarray(MAIN["window"]), dim=np.asarray(MAIN["dim"]),
                            run_label=np.asarray("node2vec; rejection_sampling; num_walks=20; epochs=5; dataset=" + DATASET))
    if path.exists():
        temp_path.unlink(missing_ok=True)
        raise FileExistsError("Refusing to overwrite existing embedding: {}".format(path))
    os.replace(str(temp_path), str(path))


def load_deepwalk(path, nodes, seed):
    with np.load(path, allow_pickle=False) as saved:
        saved_nodes = saved["node_ids"].tolist()
        if saved_nodes != nodes:
            raise ValueError("DeepWalk node order mismatch: {}".format(path))
        if str(saved["dataset"].item()) != DATASET or str(saved["model"].item()) != "deepwalk":
            raise ValueError("DeepWalk metadata mismatch: {}".format(path))
        if int(saved["seed"].item()) != seed or int(saved["epochs"].item()) != MAIN["epochs"]:
            raise ValueError("DeepWalk seed/epoch mismatch: {}".format(path))
        if int(saved["num_walks"].item()) != MAIN["num_walks"]:
            raise ValueError("DeepWalk num_walks mismatch: {}".format(path))
        vectors = saved["embeddings"].copy()
    return {node: vectors[i] for i, node in enumerate(nodes)}


def main():
    raise SystemExit("Superseded legacy embedding-name runner; use scripts/run_groups23.py. No legacy embeddings are read or written.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "results"
    out = root / ("n2v_rejection_sampling_10w1e_20w5e_blogcatalog_" + args.run_id)
    logs = root / "logs"
    embeddings_dir = root / "embeddings"
    out.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=True)
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs / ("node2vec_rejection_sampling_10w1e_20w5e_pyg_blogcatalog_" + args.run_id + ".log")
    logger = configure_logger(log_path)
    logger.info("START model=node2vec sampler=rejection_sampling dataset=%s tuning=%s final=%s grid=%s seeds=%s walk_workers=%d word2vec_workers=%d",
                DATASET, TUNING, MAIN, list(GRID), list(SEEDS), WALK_WORKERS, W2V_WORKERS)
    timing_rows = []
    with StageMeasure(logger, timing_rows, "dataset", "cache_only_graph_load", 0, 0):
        graph, nodes, labels = load_dataset(DATASET, download=False)

    classes = set()
    for value in labels.values():
        classes.update(value if isinstance(value, (list, tuple, set, np.ndarray)) else [value])
    if len(classes) != 6:
        raise ValueError("Expected six BlogCatalog classes for K-Means k=6; found {}".format(len(classes)))

    # Lightweight 3x3 tuning on one validation split only; no test set is used.
    validation_rows = []
    progress_path = out / "n2v_rejection_sampling_tune10w1e_blogcatalog_progress.csv"
    for p in GRID:
        for q in GRID:
            candidate = "node2vec validation embedding_seed=0 p={} q={}".format(p, q)
            vector_map = fit_embedding(graph, "node2vec", 0, TUNING,
                                       logger, timing_rows, p=p, q=q,
                                       prefix=candidate)
            with StageMeasure(logger, timing_rows, "node2vec",
                              candidate + " validation_split_evaluation_seed=71_ratio=0.8",
                              TUNING["num_walks"], TUNING["epochs"]):
                score = node_classification(vector_map, labels, [0.8],
                                            n_runs=1, seed=71)[0.8]
            validation_rows.append({"dataset": DATASET, "model": "node2vec", "sampler": "rejection_sampling",
                                    "num_walks": TUNING["num_walks"],
                                    "epochs": TUNING["epochs"], "p": p, "q": q,
                                    "embedding_seed": 0, "validation_seed": 71,
                                    "validation_train_ratio": 0.8,
                                    "micro_f1": score["micro_f1_mean"],
                                    "macro_f1": score["macro_f1_mean"]})
            logger.info("VALIDATION p=%s q=%s num_walks=10 epochs=1 micro_f1=%.6f macro_f1=%.6f; test data unused",
                        p, q, score["micro_f1_mean"], score["macro_f1_mean"])
            atomic_checkpoint(progress_path, validation_rows)
            del vector_map
            gc.collect()

    best = max(validation_rows, key=lambda row: (row["micro_f1"], row["macro_f1"]))
    best_p, best_q = best["p"], best["q"]
    logger.info("SELECTED validation-only p=%s q=%s micro_f1=%.6f macro_f1=%.6f",
                best_p, best_q, best["micro_f1"], best["macro_f1"])

    # Final full-graph Node2Vec seed 0, with the main config.
    final_embedding = fit_embedding(graph, "node2vec", 0, MAIN,
                                    logger, timing_rows, p=best_p, q=best_q,
                                    prefix="node2vec FINAL full_graph seed=0 p={} q={}".format(best_p, best_q))
    final_path = embeddings_dir / (
        "pyg_blogcatalog_node2vec_rejection_sampling_p{}_q{}_20w5e_seed0.npz".format(best_p, best_q))
    save_node2vec(final_path, nodes, final_embedding, 0, best_p, best_q)
    logger.info("FINAL EMBEDDING saved=%s num_walks=20 epochs=5", final_path)

    # Link prediction: callback is invoked by link_prediction after removal of
    # each seed's held-out 10% positive edges. It refits embeddings from scratch.
    link_raw = []
    for model_name in ("deepwalk", "node2vec"):
        for seed in SEEDS:
            def train_on_masked_graph(train_graph, name=model_name, current_seed=seed):
                logger.info("LP TRAIN GRAPH model=%s seed=%d edges_after_test_removal=%d",
                            name, current_seed, train_graph.number_of_edges())
                return fit_embedding(train_graph, name, current_seed, MAIN,
                                     logger, timing_rows,
                                     p=best_p if name == "node2vec" else None,
                                     q=best_q if name == "node2vec" else None,
                                     prefix="{} link_prediction masked_graph seed={}".format(name, current_seed))

            with StageMeasure(logger, timing_rows, model_name,
                              "link_prediction split_and_logistic_regression seed={} test_edges_removed=10pct".format(seed),
                              MAIN["num_walks"], MAIN["epochs"]):
                score = link_prediction(graph, train_on_masked_graph,
                                         test_frac=0.1, seed=seed)
            link_raw.append({"dataset": DATASET, "model": model_name,
                             "sampler": "rejection_sampling" if model_name == "node2vec" else "standard",
                             "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                             "seed": seed, "test_frac": 0.1,
                             "p": best_p if model_name == "node2vec" else "",
                             "q": best_q if model_name == "node2vec" else "",
                             **score})
            logger.info("LINK RESULT model=%s seed=%d AUC=%.6f AP=%.6f",
                        model_name, seed, score["auc"], score["ap"])

    # Community detection uses K-Means with k=6 and three independent seeds.
    community_raw = []
    for seed in SEEDS:
        deep_path = embeddings_dir / "pyg_blogcatalog_deepwalk_seed{}.npz".format(seed)
        with StageMeasure(logger, timing_rows, "deepwalk",
                          "community_embedding_load seed={}".format(seed),
                          MAIN["num_walks"], MAIN["epochs"]):
            deep_vectors = load_deepwalk(deep_path, nodes, seed)
        with StageMeasure(logger, timing_rows, "deepwalk",
                          "community_kmeans_k6 seed={}".format(seed),
                          MAIN["num_walks"], MAIN["epochs"]):
            score = community_detection(deep_vectors, labels, seed=seed)
        community_raw.append({"dataset": DATASET, "model": "deepwalk", "sampler": "standard",
                              "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                              "seed": seed, "k": 6, **score})
        logger.info("COMMUNITY RESULT model=deepwalk seed=%d k=6 NMI=%.6f ARI=%.6f",
                    seed, score["nmi"], score["ari"])
        del deep_vectors

        if seed == 0:
            n2v_vectors = final_embedding
        else:
            n2v_vectors = fit_embedding(graph, "node2vec", seed, MAIN,
                                        logger, timing_rows, p=best_p, q=best_q,
                                        prefix="node2vec community full_graph seed={} p={} q={}".format(seed, best_p, best_q))
            seed_path = embeddings_dir / (
                "pyg_blogcatalog_node2vec_rejection_sampling_p{}_q{}_20w5e_seed{}.npz".format(best_p, best_q, seed))
            save_node2vec(seed_path, nodes, n2v_vectors, seed, best_p, best_q)
        with StageMeasure(logger, timing_rows, "node2vec",
                          "community_kmeans_k6 seed={}".format(seed),
                          MAIN["num_walks"], MAIN["epochs"]):
            score = community_detection(n2v_vectors, labels, seed=seed)
        community_raw.append({"dataset": DATASET, "model": "node2vec", "sampler": "rejection_sampling",
                              "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                              "seed": seed, "k": 6, "p": best_p, "q": best_q, **score})
        logger.info("COMMUNITY RESULT model=node2vec seed=%d k=6 NMI=%.6f ARI=%.6f",
                    seed, score["nmi"], score["ari"])
        if seed > 0:
            del n2v_vectors
        gc.collect()

    link_summary = []
    community_summary = []
    for model_name in ("deepwalk", "node2vec"):
        rows = [row for row in link_raw if row["model"] == model_name]
        link_summary.append({"dataset": DATASET, "model": model_name,
                             "sampler": "rejection_sampling" if model_name == "node2vec" else "standard",
                             "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                             "AUC_mean": float(np.mean([row["auc"] for row in rows])),
                             "AUC_std": float(np.std([row["auc"] for row in rows], ddof=0)),
                             "AP_mean": float(np.mean([row["ap"] for row in rows])),
                             "AP_std": float(np.std([row["ap"] for row in rows], ddof=0))})
        rows = [row for row in community_raw if row["model"] == model_name]
        community_summary.append({"dataset": DATASET, "model": model_name,
                                  "sampler": "rejection_sampling" if model_name == "node2vec" else "standard",
                                  "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"], "k": 6,
                                  "NMI_mean": float(np.mean([row["nmi"] for row in rows])),
                                  "NMI_std": float(np.std([row["nmi"] for row in rows], ddof=0)),
                                  "ARI_mean": float(np.mean([row["ari"] for row in rows])),
                                  "ARI_std": float(np.std([row["ari"] for row in rows], ddof=0))})

    write_csv(out / "node2vec_rejection_sampling_10w1e_pyg_blogcatalog.csv", validation_rows)
    write_csv(out / "deepwalk_node2vec_rejection_sampling_20w5e_pyg_blogcatalog_link_per_seed.csv", link_raw)
    write_csv(out / "deepwalk_node2vec_rejection_sampling_20w5e_pyg_blogcatalog_link_summary.csv", link_summary)
    write_csv(out / "deepwalk_node2vec_rejection_sampling_20w5e_pyg_blogcatalog_community_per_seed.csv", community_raw)
    write_csv(out / "deepwalk_node2vec_rejection_sampling_20w5e_pyg_blogcatalog_community_summary.csv", community_summary)
    write_csv(out / "node2vec_deepwalk_rejection_sampling_10w1e_20w5e_blogcatalog_stage_times.csv", timing_rows)
    table_path = out / "node2vec_rejection_sampling_10w1e_20w5e_pyg_blogcatalog_results.txt"
    with table_path.open("x", encoding="utf-8") as handle:
        handle.write("Node2Vec validation tuning; sampler=rejection_sampling; dataset=pyg_blogcatalog; num_walks=10; epochs=1; 80/20 validation split seed=71; test data unused\n")
        handle.write("p | q | Validation Micro-F1 | Validation Macro-F1\n---:|---:|---:|---:\n")
        for row in validation_rows:
            handle.write("{} | {} | {:.6f} | {:.6f}\n".format(row["p"], row["q"], row["micro_f1"], row["macro_f1"]))
        handle.write("Selected p={}, q={} (validation Micro-F1; Macro-F1 tie-break).\n\n".format(best_p, best_q))
        handle.write("Link prediction; Node2Vec sampler=rejection_sampling, DeepWalk standard walks; dataset=pyg_blogcatalog; num_walks=20; epochs=5; 10% test edges removed before every embedding fit; equal sampled non-edges; Hadamard edge features + Logistic Regression; 3 seeds\n")
        handle.write("Model | AUC mean ± std | AP mean ± std\n---|---:|---:\n")
        for row in link_summary:
            handle.write("{} | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(row["model"], row["AUC_mean"], row["AUC_std"], row["AP_mean"], row["AP_std"]))
        handle.write("\nCommunity detection; Node2Vec sampler=rejection_sampling, DeepWalk standard walks; dataset=pyg_blogcatalog; num_walks=20; epochs=5; K-Means k=6; 3 seeds\n")
        handle.write("Model | NMI mean ± std | ARI mean ± std\n---|---:|---:\n")
        for row in community_summary:
            handle.write("{} | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(row["model"], row["NMI_mean"], row["NMI_std"], row["ARI_mean"], row["ARI_std"]))
    logger.info("RESULTS saved to %s", out)
    with table_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            logger.info("TABLE %s", line.rstrip("\n"))
    logger.info("COMPLETE selected_p=%s selected_q=%s final_embedding=%s", best_p, best_q, final_path)


if __name__ == "__main__":
    main()
