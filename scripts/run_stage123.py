"""Reference baselines and five-seed full DeepWalk runs for cached PyG graphs."""
from __future__ import annotations

import csv
import argparse
import gc
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from ge.datasets import dataset_stats, load_dataset, load_node_features
from ge.evaluate import (majority_classification, node_classification,
                         node_classification_features)
from ge.models.deepwalk import DeepWalk


DATASETS = ("pyg_blogcatalog", "pyg_flickr")
RATIOS = [i / 10.0 for i in range(1, 10)]
SPLIT_SEEDS = 10
EMBEDDING_SEEDS = range(5)
EPOCHS = 5
DIM = 128
WALK_LENGTH = 40
NUM_WALKS = 20
WINDOW = 10
WALK_WORKERS = 2
WORD2VEC_WORKERS = min(8, max(2, (os.cpu_count() or 1) // 2))


class StageMeasure:
    def __init__(self, logger, label, interval=0.2):
        self.logger, self.label, self.interval = logger, label, interval
        self.process = psutil.Process()
        self.peak_bytes = 0
        self.stop_event = threading.Event()
        self.started = None

    def _sample(self):
        total = 0
        try:
            total += self.process.memory_info().rss
            for child in self.process.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        self.peak_bytes = max(self.peak_bytes, total)

    def _sample_loop(self):
        while not self.stop_event.wait(self.interval):
            self._sample()

    def __enter__(self):
        self.started = time.perf_counter()
        self.thread = threading.Thread(target=self._sample_loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop_event.set()
        self.thread.join()
        self._sample()
        elapsed = time.perf_counter() - self.started
        self.logger.info("STAGE metric | %s | wall_time_s=%.3f | peak_process_tree_mb=%.1f",
                         self.label, elapsed, self.peak_bytes / (1024 ** 2))


def _logger(dataset):
    root = Path("results")
    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    name = "deepwalk_{}_epochs5_num_walks20.log".format(dataset)
    logger = logging.getLogger("stage123." + dataset)
    logger.setLevel(logging.INFO)
    logger.handlers[:] = []
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handler = logging.FileHandler(log_dir / name, mode="w", encoding="utf-8")
    handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root_logger = logging.getLogger()
    for old_handler in root_logger.handlers[:]:
        root_logger.removeHandler(old_handler)
        old_handler.close()
    root_logger.handlers[:] = [handler, console]
    root_logger.setLevel(logging.INFO)
    logger.propagate = True
    logging.getLogger("gensim").setLevel(logging.INFO)
    return logger


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _metric_row(dataset, model, ratio, values, epochs=EPOCHS, uses_node_features=False):
    return {
        "dataset": dataset,
        "model": model,
        "epochs": epochs,
        "num_walks": NUM_WALKS,
        "uses_node_features": uses_node_features,
        "train_ratio": ratio,
        "micro_f1_mean": values["micro_f1_mean"],
        "micro_f1_std": values["micro_f1_std"],
        "macro_f1_mean": values["macro_f1_mean"],
        "macro_f1_std": values["macro_f1_std"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--references-only", action="store_true",
                        help="run the step 2 baselines and stop before DeepWalk training")
    args = parser.parse_args()
    out = Path("results") / "num_walks20_epochs5"
    emb_dir = Path("results") / "embeddings"
    out.mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)
    reference_rows, seed_rows, aggregate_rows = [], [], []

    for dataset in DATASETS:
        logger = _logger(dataset)
        logger.info("RUN dataset=%s; epochs=5; num_walks=20; DeepWalk walk_length=%d window=%d dim=%d walk_workers=%d word2vec_workers=%d; embedding_seeds=0..4; split_seeds=0..9",
                    dataset, WALK_LENGTH, WINDOW, DIM, WALK_WORKERS, WORD2VEC_WORKERS)
        logger.info("Reproducibility: Python walk RNG and Gensim seed are fixed per embedding seed; multi-worker Word2Vec can still vary with thread scheduling.")
        with StageMeasure(logger, dataset + " graph_load"):
            graph, nodes, labels = load_dataset(dataset, download=False)
        logger.info("Observed graph stats after undirecting and loop removal: %s", dataset_stats(graph, labels))
        with StageMeasure(logger, dataset + " raw_feature_load"):
            features, feature_nodes = load_node_features(dataset, download=False)
        if feature_nodes != nodes:
            raise ValueError("Feature row ordering differs from graph node ordering for %s" % dataset)

        with StageMeasure(logger, dataset + " reference_evaluation"):
            majority = majority_classification(labels, nodes, RATIOS, n_runs=SPLIT_SEEDS, seed=0)
            feature_lr = node_classification_features(features, labels, nodes, RATIOS,
                                                      n_runs=SPLIT_SEEDS, seed=0)
        for ratio in RATIOS:
            reference_rows.append(_metric_row(dataset, "majority_class", ratio, majority[ratio], uses_node_features=False))
            reference_rows.append(_metric_row(dataset, "logistic_regression_raw_features", ratio,
                                              feature_lr[ratio], uses_node_features=True))

        if args.references_only:
            logger.info("Step 2 reference baselines complete for %s", dataset)
            for handler in logging.getLogger().handlers:
                handler.flush()
            continue

        per_ratio = {ratio: {"micro": [], "macro": [], "micro_split_std": [], "macro_split_std": []}
                     for ratio in RATIOS}
        for embedding_seed in EMBEDDING_SEEDS:
            logger.info("Embedding seed %d/%d start", embedding_seed + 1, len(EMBEDDING_SEEDS))
            artifact = emb_dir / (
                "{}_deepwalk_reference_samplerstandard_pna_qna_hs1_negative5_"
                "num_walks20_epochs5_seed{}.npz".format(dataset, embedding_seed))
            if not artifact.is_file():
                raise FileNotFoundError(
                    "This evaluation path will not retrain BlogCatalog/Flickr; missing reference: %s" % artifact)
            with StageMeasure(logger, "%s seed=%d load saved embedding" % (dataset, embedding_seed)):
                with np.load(artifact, allow_pickle=False) as saved:
                    if (saved["node_ids"].tolist() != nodes or
                            int(saved["num_walks"].item()) != NUM_WALKS or
                            int(saved["epochs"].item()) != EPOCHS):
                        raise ValueError("Saved DeepWalk reference config mismatch: %s" % artifact)
                    matrix = saved["embeddings"].copy()
                embeddings = {node: matrix[index] for index, node in enumerate(nodes)}
            with StageMeasure(logger, "%s seed=%d evaluation" % (dataset, embedding_seed)):
                scores = node_classification(embeddings, labels, RATIOS,
                                             n_runs=SPLIT_SEEDS, seed=0)
                for ratio in RATIOS:
                    values = scores[ratio]
                    seed_rows.append({
                        "dataset": dataset, "model": "deepwalk", "epochs": EPOCHS,
                        "num_walks": NUM_WALKS,
                        "embedding_seed": embedding_seed, "train_ratio": ratio,
                        **values,
                    })
                    per_ratio[ratio]["micro"].append(values["micro_f1_mean"])
                    per_ratio[ratio]["macro"].append(values["macro_f1_mean"])
                    per_ratio[ratio]["micro_split_std"].append(values["micro_f1_std"])
                    per_ratio[ratio]["macro_split_std"].append(values["macro_f1_std"])
                logger.info("Saved embeddings %s", artifact)
            del embeddings, matrix
            gc.collect()

        for ratio in RATIOS:
            value = per_ratio[ratio]
            aggregate_rows.append({
                "dataset": dataset, "model": "deepwalk", "epochs": EPOCHS,
                "num_walks": NUM_WALKS,
                "train_ratio": ratio,
                "micro_f1_mean_across_embedding_seeds": float(np.mean(value["micro"])),
                "micro_f1_std_between_embedding_seeds": float(np.std(value["micro"], ddof=0)),
                "micro_f1_mean_split_std": float(np.mean(value["micro_split_std"])),
                "macro_f1_mean_across_embedding_seeds": float(np.mean(value["macro"])),
                "macro_f1_std_between_embedding_seeds": float(np.std(value["macro"], ddof=0)),
                "macro_f1_mean_split_std": float(np.mean(value["macro_split_std"])),
            })
        logger.info("Dataset %s complete", dataset)
        for handler in logger.handlers:
            handler.flush()

    _write_csv(out / "references_pyg_blogcatalog_pyg_flickr_epochs5_num_walks20.csv", reference_rows)
    if not args.references_only:
        _write_csv(out / "deepwalk_per_seed_pyg_blogcatalog_pyg_flickr_epochs5_num_walks20.csv", seed_rows)
        _write_csv(out / "deepwalk_seed_summary_pyg_blogcatalog_pyg_flickr_epochs5_num_walks20.csv", aggregate_rows)
    if not args.references_only:
        with (out / "deepwalk_seed_summary_pyg_blogcatalog_pyg_flickr_epochs5_num_walks20.txt").open("w", encoding="utf-8") as handle:
            handle.write("DeepWalk; epochs=5; num_walks=20; mean and std across five embedding seeds; split variance shown separately as mean split std.\n")
            handle.write("Dataset | Train ratio | Micro mean ± seed std | Micro split std | Macro mean ± seed std | Macro split std\n")
            handle.write("---|---:|---:|---:|---:|---:\n")
            for row in aggregate_rows:
                handle.write("{} | {:.0f}% | {:.4f} ± {:.4f} | {:.4f} | {:.4f} ± {:.4f} | {:.4f}\n".format(
                    row["dataset"], row["train_ratio"] * 100,
                    row["micro_f1_mean_across_embedding_seeds"], row["micro_f1_std_between_embedding_seeds"],
                    row["micro_f1_mean_split_std"], row["macro_f1_mean_across_embedding_seeds"],
                    row["macro_f1_std_between_embedding_seeds"], row["macro_f1_mean_split_std"]))
    else:
        with (out / "deepwalk_seed_summary_pyg_blogcatalog_pyg_flickr_epochs5_num_walks20.txt").open("w", encoding="utf-8") as handle:
            handle.write("No complete DeepWalk epochs=5, num_walks=20 embeddings have been produced; this invocation ran Step 2 reference baselines only.\n")
    with (out / "references_pyg_blogcatalog_pyg_flickr_epochs5_num_walks20.txt").open("w", encoding="utf-8") as handle:
        handle.write("Reference baselines; epochs=5 context; num_walks=20 table label; dataset variants explicit.\n")
        handle.write("Dataset | Baseline | Uses node features | Train ratio | Micro-F1 mean ± std | Macro-F1 mean ± std\n")
        handle.write("---|---|:---:|---:|---:|---:\n")
        for row in reference_rows:
            handle.write("{} | {} | {} | {:.0f}% | {:.4f} ± {:.4f} | {:.4f} ± {:.4f}\n".format(
                row["dataset"], row["model"], "yes" if row["uses_node_features"] else "no",
                row["train_ratio"] * 100, row["micro_f1_mean"], row["micro_f1_std"],
                row["macro_f1_mean"], row["macro_f1_std"]))
    if not args.references_only:
        reference_index = {(r["dataset"], r["train_ratio"], r["model"]): r for r in reference_rows}
        deepwalk_index = {(r["dataset"], r["train_ratio"]): r for r in aggregate_rows}
        with (out / "deepwalk_vs_references_pyg_blogcatalog_pyg_flickr_epochs5_num_walks20.txt").open("w", encoding="utf-8") as handle:
            handle.write("epochs=5; num_walks=20. DeepWalk mean ± std is across embedding seeds; split std is shown separately. References report mean ± std across the same 10 split seeds.\n")
            handle.write("Dataset | Ratio | Majority Micro / Macro | Raw-feature LR Micro / Macro (uses node features) | DeepWalk Micro mean ± seed std (split std) | DeepWalk Macro mean ± seed std (split std)\n")
            handle.write("---|---:|---:|---:|---:|---:\n")
            for dataset in DATASETS:
                for ratio in RATIOS:
                    majority = reference_index[(dataset, ratio, "majority_class")]
                    raw = reference_index[(dataset, ratio, "logistic_regression_raw_features")]
                    deep = deepwalk_index[(dataset, ratio)]
                    handle.write("{} | {:.0f}% | {:.4f} ± {:.4f} / {:.4f} ± {:.4f} | {:.4f} ± {:.4f} / {:.4f} ± {:.4f} | {:.4f} ± {:.4f} ({:.4f}) | {:.4f} ± {:.4f} ({:.4f})\n".format(
                        dataset, ratio * 100,
                        majority["micro_f1_mean"], majority["micro_f1_std"], majority["macro_f1_mean"], majority["macro_f1_std"],
                        raw["micro_f1_mean"], raw["micro_f1_std"], raw["macro_f1_mean"], raw["macro_f1_std"],
                        deep["micro_f1_mean_across_embedding_seeds"], deep["micro_f1_std_between_embedding_seeds"], deep["micro_f1_mean_split_std"],
                        deep["macro_f1_mean_across_embedding_seeds"], deep["macro_f1_std_between_embedding_seeds"], deep["macro_f1_mean_split_std"]))


if __name__ == "__main__":
    main()
