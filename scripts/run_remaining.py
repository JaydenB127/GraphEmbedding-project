"""Evaluation-only report refresh from saved, labeled DeepWalk references."""
from __future__ import annotations

import argparse
import csv
import gc
import logging
import os
import statistics
import time
from pathlib import Path

import numpy as np

from ge.datasets import dataset_stats, load_dataset, load_node_features
from ge.evaluate import (majority_classification, node_classification,
                         node_classification_features)


DATASETS = ("pyg_blogcatalog", "pyg_flickr")
RATIOS = [i / 10.0 for i in range(1, 10)]
EMBEDDING_SEEDS = range(5)
SPLIT_SEEDS = 10
EPOCHS = 5
NUM_WALKS = 20
WALK_LENGTH = 40
WINDOW = 10
DIM = 128
WALK_WORKERS = 2
WORD2VEC_WORKERS = min(8, max(2, (os.cpu_count() or 1) // 2))
# This script now evaluates the already saved DeepWalk references only. It
# intentionally never trains BlogCatalog/Flickr embeddings.
# Previously measured completed BlogCatalog seeds. Seed 0 is recorded as an
# anomaly and kept separate from the median in the final report.
HISTORICAL_TRAIN_TIMES = {
    ("pyg_blogcatalog", 0): 1567.210,
    ("pyg_blogcatalog", 1): 155.012,
}


def configure_logger(run_id, log_path):
    logger = logging.getLogger()
    logger.handlers[:] = []
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, mode="x", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    logging.getLogger("run_remaining").setLevel(logging.INFO)
    logging.getLogger("gensim").setLevel(logging.INFO)
    return logging.getLogger("run_remaining")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_embeddings(path, graph_nodes, dataset, seed):
    with np.load(path, allow_pickle=False) as saved:
        saved_nodes = saved["node_ids"].tolist()
        if saved_nodes != graph_nodes:
            raise ValueError("Cached node IDs/order do not match %s seed %d" % (dataset, seed))
        metadata = {
            "dataset": str(saved["dataset"].item()),
            "model": str(saved["model"].item()),
            "seed": int(saved["seed"].item()),
            "epochs": int(saved["epochs"].item()),
            "num_walks": int(saved["num_walks"].item()) if "num_walks" in saved else None,
            "training_time_s": float(saved["training_time_s"].item()) if "training_time_s" in saved else None,
        }
        if (metadata["dataset"], metadata["model"], metadata["seed"], metadata["epochs"]) != (dataset, "deepwalk", seed, EPOCHS):
            raise ValueError("Cached embedding metadata mismatch: %s" % path)
        if metadata["num_walks"] not in (None, NUM_WALKS):
            raise ValueError("Cached embedding num_walks mismatch: %s" % path)
        vectors = saved["embeddings"].copy()
    return {node: vectors[i] for i, node in enumerate(saved_nodes)}, metadata


def metric_row(dataset, model, ratio, metrics):
    return {
        "dataset": dataset,
        "model": model,
        "epochs": EPOCHS,
        "num_walks": NUM_WALKS,
        "train_ratio": ratio,
        "micro_f1_mean": metrics["micro_f1_mean"],
        "micro_f1_std": metrics["micro_f1_std"],
        "macro_f1_mean": metrics["macro_f1_mean"],
        "macro_f1_std": metrics["macro_f1_std"],
    }


def aggregate_seed_scores(dataset, all_seed_rows):
    rows = []
    for ratio in RATIOS:
        matching = [row for row in all_seed_rows if row["train_ratio"] == ratio]
        values = {
            "micro_seed_means": [row["micro_f1_mean"] for row in matching],
            "macro_seed_means": [row["macro_f1_mean"] for row in matching],
            "micro_split_stds": [row["micro_f1_std"] for row in matching],
            "macro_split_stds": [row["macro_f1_std"] for row in matching],
        }
        rows.append({
            "dataset": dataset,
            "model": "deepwalk",
            "epochs": EPOCHS,
            "num_walks": NUM_WALKS,
            "embedding_seeds_n": len(matching),
            "train_ratio": ratio,
            "micro_f1_mean_across_embedding_seeds": float(np.mean(values["micro_seed_means"])),
            "micro_f1_std_between_embedding_seeds": float(np.std(values["micro_seed_means"], ddof=0)),
            "micro_f1_mean_split_std": float(np.mean(values["micro_split_stds"])),
            "macro_f1_mean_across_embedding_seeds": float(np.mean(values["macro_seed_means"])),
            "macro_f1_std_between_embedding_seeds": float(np.std(values["macro_seed_means"], ddof=0)),
            "macro_f1_mean_split_std": float(np.mean(values["macro_split_stds"])),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--log-file", required=True)
    args = parser.parse_args()
    root = Path("results")
    emb_dir = root / "embeddings"
    out = root / ("run_remaining_num_walks20_epochs5_" + args.run_id)
    emb_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=False)
    logger = configure_logger(args.run_id, args.log_file)
    logger.info("Run log file=%s", args.log_file)
    logger.info("Run id=%s; num_walks=20, epochs=5; walk_length=%d window=%d dim=%d; walk_workers=%d word2vec_workers=%d",
                args.run_id, WALK_LENGTH, WINDOW, DIM, WALK_WORKERS, WORD2VEC_WORKERS)
    logger.info("Seed note: fixed walk/Gensim seeds are used; multi-worker Word2Vec is not bitwise reproducible because thread scheduling can vary.")

    all_reference_rows, all_seed_rows, all_summary_rows = [], [], []
    all_training_times = {dataset: {} for dataset in DATASETS}

    for dataset in DATASETS:
        logger.info("DATASET START %s", dataset)
        stage = time.perf_counter()
        graph, nodes, labels = load_dataset(dataset, download=False)
        logger.info("STAGE graph_load dataset=%s wall_time_s=%.3f stats=%s",
                    dataset, time.perf_counter() - stage, dataset_stats(graph, labels))

        stage = time.perf_counter()
        features, feature_nodes = load_node_features(dataset, download=False)
        if feature_nodes != nodes:
            raise ValueError("Feature row ordering differs from graph node ordering for %s" % dataset)
        logger.info("STAGE raw_feature_load dataset=%s wall_time_s=%.3f shape=%s",
                    dataset, time.perf_counter() - stage, features.shape)

        stage = time.perf_counter()
        majority = majority_classification(labels, nodes, RATIOS, n_runs=SPLIT_SEEDS, seed=0)
        feature_lr = node_classification_features(features, labels, nodes, RATIOS,
                                                  n_runs=SPLIT_SEEDS, seed=0)
        logger.info("STAGE reference_evaluation dataset=%s wall_time_s=%.3f",
                    dataset, time.perf_counter() - stage)
        reference_rows = []
        for ratio in RATIOS:
            reference_rows.append(metric_row(dataset, "majority_class", ratio, majority[ratio]))
            reference_rows.append(metric_row(dataset, "logistic_regression_raw_features (uses node features)",
                                             ratio, feature_lr[ratio]))
        all_reference_rows.extend(reference_rows)

        seed_rows = []
        for seed in EMBEDDING_SEEDS:
            artifact = emb_dir / (
                "{}_deepwalk_reference_samplerstandard_pna_qna_hs1_negative5_"
                "num_walks20_epochs5_seed{}.npz".format(dataset, seed))
            metadata = None
            if artifact.exists():
                logger.info("SKIP TRAINING dataset=%s seed=%d; reusing saved embedding and evaluating it. path=%s",
                            dataset, seed, artifact)
                embeddings, metadata = load_embeddings(artifact, nodes, dataset, seed)
                training_time = metadata["training_time_s"]
                if training_time is None:
                    training_time = HISTORICAL_TRAIN_TIMES.get((dataset, seed))
                if training_time is not None:
                    all_training_times[dataset][seed] = training_time
                    logger.info("W2V TIME dataset=%s seed=%d seconds=%.3f source=reused_metadata_or_record",
                                dataset, seed, training_time)
                    if training_time > 600:
                        logger.warning("W2V WARNING dataset=%s seed=%d exceeded 600 seconds (recorded timing); continuing.", dataset, seed)
                else:
                    logger.info("W2V TIME dataset=%s seed=%d seconds=unknown (reused embedding)", dataset, seed)
            else:
                raise FileNotFoundError(
                    "Evaluation-only run_remaining will not retrain BlogCatalog/Flickr. "
                    "Missing labeled DeepWalk reference: %s" % artifact)

            stage = time.perf_counter()
            scores = node_classification(embeddings, labels, RATIOS,
                                         n_runs=SPLIT_SEEDS, seed=0)
            logger.info("STAGE evaluation dataset=%s seed=%d wall_time_s=%.3f",
                        dataset, seed, time.perf_counter() - stage)
            for ratio in RATIOS:
                seed_rows.append({
                    "dataset": dataset, "model": "deepwalk", "epochs": EPOCHS,
                    "num_walks": NUM_WALKS, "embedding_seed": seed,
                    **{"train_ratio": ratio}, **scores[ratio],
                })
            del embeddings
            gc.collect()
        summary_rows = aggregate_seed_scores(dataset, seed_rows)
        all_seed_rows.extend(seed_rows)
        all_summary_rows.extend(summary_rows)

        known = all_training_times[dataset]
        median_times = [value for seed, value in known.items()
                        if not (dataset == "pyg_blogcatalog" and seed == 0)]
        if median_times:
            logger.info("TIMING SUMMARY dataset=%s median_training_s=%.3f seeds_with_timing=%d",
                        dataset, statistics.median(median_times), len(median_times))
        logger.info("DATASET COMPLETE %s", dataset)

    timing_report = ["Stage timing report; num_walks=20, epochs=5."]
    for dataset in DATASETS:
        known = all_training_times[dataset]
        median_times = [value for seed, value in known.items()
                        if not (dataset == "pyg_blogcatalog" and seed == 0)]
        timing_report.append("{} median Word2Vec seconds/seed: {} ({} timed seeds{}).".format(
            dataset, "{:.3f}".format(statistics.median(median_times)) if median_times else "unavailable",
            len(median_times), "; pyg_blogcatalog seed 0 excluded as anomaly" if dataset == "pyg_blogcatalog" else ""))
    timing_report.append("pyg_blogcatalog seed 0: 1567.210 s, listed separately as the observed anomaly; seed 1: 155.012 s.")
    timing_report.append("Multi-worker Word2Vec with {} workers is not bitwise reproducible even with a fixed seed.".format(WORD2VEC_WORKERS))

    ref_index = {(r["dataset"], r["train_ratio"], r["model"]): r for r in all_reference_rows}
    deep_index = {(r["dataset"], r["train_ratio"]): r for r in all_summary_rows}
    combined_path = out / "deepwalk_vs_references_pyg_blogcatalog_pyg_flickr_num_walks20_epochs5.txt"
    with combined_path.open("x", encoding="utf-8") as handle:
        handle.write("num_walks=20, epochs=5. DeepWalk mean ± std is across embedding seeds; split variance is the separate mean within-seed split std. Reference mean ± std is across the same 10 splits.\n")
        handle.write("Dataset | Ratio | Majority Micro / Macro | Raw-feature LR Micro / Macro (uses node features) | DeepWalk Micro mean ± seed std (split std) | DeepWalk Macro mean ± seed std (split std)\n")
        handle.write("---|---:|---:|---:|---:|---:\n")
        for dataset in DATASETS:
            for ratio in RATIOS:
                majority = ref_index[(dataset, ratio, "majority_class")]
                raw = ref_index[(dataset, ratio, "logistic_regression_raw_features (uses node features)")]
                deep = deep_index[(dataset, ratio)]
                handle.write("{} | {:.0f}% | {:.4f} ± {:.4f} / {:.4f} ± {:.4f} | {:.4f} ± {:.4f} / {:.4f} ± {:.4f} | {:.4f} ± {:.4f} ({:.4f}) | {:.4f} ± {:.4f} ({:.4f})\n".format(
                    dataset, ratio * 100,
                    majority["micro_f1_mean"], majority["micro_f1_std"], majority["macro_f1_mean"], majority["macro_f1_std"],
                    raw["micro_f1_mean"], raw["micro_f1_std"], raw["macro_f1_mean"], raw["macro_f1_std"],
                    deep["micro_f1_mean_across_embedding_seeds"], deep["micro_f1_std_between_embedding_seeds"], deep["micro_f1_mean_split_std"],
                    deep["macro_f1_mean_across_embedding_seeds"], deep["macro_f1_std_between_embedding_seeds"], deep["macro_f1_mean_split_std"]))
    logger.info("FINAL TABLE num_walks=20, epochs=5 file=%s", combined_path)
    with combined_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            logger.info("TABLE %s", line.rstrip("\n"))
    write_csv(out / "deepwalk_per_seed_pyg_blogcatalog_pyg_flickr_num_walks20_epochs5.csv", all_seed_rows)
    write_csv(out / "deepwalk_seed_summary_pyg_blogcatalog_pyg_flickr_num_walks20_epochs5.csv", all_summary_rows)
    write_csv(out / "references_pyg_blogcatalog_pyg_flickr_num_walks20_epochs5.csv", all_reference_rows)
    with (out / "stage_timing_pyg_blogcatalog_pyg_flickr_num_walks20_epochs5.txt").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(timing_report) + "\n")
    logger.info("RUN COMPLETE output_dir=%s", out)


if __name__ == "__main__":
    main()
