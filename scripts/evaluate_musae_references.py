"""Evaluate saved Musae embeddings and local majority/raw-feature references."""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
import time

import numpy as np

from ge.datasets import dataset_stats, load_dataset, load_node_features
from ge.evaluate import (majority_classification, node_classification,
                         node_classification_features)


DATASETS = ("lastfm_asia", "facebook")
RATIOS = [i / 10.0 for i in range(1, 10)]
SEEDS = range(3)
CONFIG = {"num_walks": 20, "epochs": 5, "walk_length": 40,
          "window": 10, "dim": 128}
RUN_ID_DEFAULT = "20261129_references"


def logger_for(path: Path):
    logger = logging.getLogger("musae_references")
    logger.handlers[:] = []
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(path, mode="x", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger


def save_csv(path: Path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def embedding_file(root: Path, dataset: str, model: str, seed: int) -> Path:
    if model != "deepwalk":
        raise ValueError("Legacy Node2Vec embeddings are quarantined and are never evaluated here.")
    name = ("{}_deepwalk_reference_samplerstandard_pna_qna_hs1_negative5_"
            "num_walks20_epochs5_seed{}.npz".format(dataset, seed))
    return root / "results" / "embeddings" / name


def evaluate_embedding_seeds(root, dataset, nodes, labels, logger, raw_rows):
    # The old Node2Vec outputs used a faulty sampler and are archived. Only
    # the explicitly labeled DeepWalk reference is eligible for reuse.
    for model in ("deepwalk",):
        for seed in SEEDS:
            path = embedding_file(root, dataset, model, seed)
            if not path.is_file():
                raise FileNotFoundError("Required saved embedding missing: {}".format(path))
            with np.load(path, allow_pickle=False) as saved:
                saved_nodes = saved["node_ids"].tolist()
                if saved_nodes != nodes:
                    raise ValueError("Saved node ordering mismatch: {}".format(path))
                if (int(saved["num_walks"].item()) != CONFIG["num_walks"] or
                        int(saved["epochs"].item()) != CONFIG["epochs"]):
                    raise ValueError("Saved model config mismatch: {}".format(path))
                matrix = saved["embeddings"].copy()
            embeddings = {node: matrix[index] for index, node in enumerate(nodes)}
            started = time.perf_counter()
            scores = node_classification(embeddings, labels, RATIOS, n_runs=10, seed=0)
            elapsed = time.perf_counter() - started
            for ratio in RATIOS:
            raw_rows.append({"dataset": dataset, "model": model,
                                 "sampler": "standardwalk_v1", "hs": 1, "negative": 5,
                                 "num_walks": 20, "epochs": 5, "embedding_seed": seed,
                                 "train_ratio": ratio, **scores[ratio]})
            logger.info("MEASURED dataset=%s model=%s num_walks=20 epochs=5 stage=node_classification_seed%d wall_seconds=%.3f source=saved_embedding no_retraining=true",
                        dataset, model, seed, elapsed)
            del embeddings, matrix


def aggregate_embedding(raw_rows, dataset, model):
    result = []
    for ratio in RATIOS:
        selected = [row for row in raw_rows if row["dataset"] == dataset
                    and row["model"] == model and row["train_ratio"] == ratio]
        result.append({"dataset": dataset, "model": model,
                       "sampler": "standardwalk_v1", "hs": 1, "negative": 5,
                       "num_walks": 20, "epochs": 5, "embedding_seeds": len(selected),
                       "train_ratio": ratio,
                       "micro_f1_mean": float(np.mean([r["micro_f1_mean"] for r in selected])),
                       "micro_f1_std_between_seeds": float(np.std([r["micro_f1_mean"] for r in selected], ddof=0)),
                       "micro_f1_mean_split_std": float(np.mean([r["micro_f1_std"] for r in selected])),
                       "macro_f1_mean": float(np.mean([r["macro_f1_mean"] for r in selected])),
                       "macro_f1_std_between_seeds": float(np.std([r["macro_f1_mean"] for r in selected], ddof=0)),
                       "macro_f1_mean_split_std": float(np.mean([r["macro_f1_std"] for r in selected]))})
    return result


def baseline_rows(dataset, kind, scores):
    model = "majority_class" if kind == "majority" else "raw_feature_logistic_regression_uses_node_features"
    return [{"dataset": dataset, "model": model,
             "sampler": "n/a", "num_walks": "n/a", "epochs": "n/a",
             "train_ratio": ratio,
             "micro_f1_mean": scores[ratio]["micro_f1_mean"],
             "micro_f1_std_over_splits": scores[ratio]["micro_f1_std"],
             "macro_f1_mean": scores[ratio]["macro_f1_mean"],
             "macro_f1_std_over_splits": scores[ratio]["macro_f1_std"]}
            for ratio in RATIOS]


def append_markdown(path: Path, stats_rows, embedding_summary, baseline_summary, log_path, output_dir):
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n\n## Reused-seed Musae node-classification references\n\n")
        handle.write("This supplemental evaluation reuses the saved full-config embeddings from the completed run (`num_walks=20`, `epochs=5`, `walk_length=40`, `window=10`, `dim=128`, seeds 0–2). No embeddings were retrained. Each embedding seed was reevaluated on 10 fixed splits at every train ratio. Embedding entries show mean ± std across embedding seeds; parentheses show mean within-seed split std. Baseline entries use 10 splits, so their std is split-to-split variability. Raw-feature LR **uses node features**.\n\n")
        handle.write("| Dataset | Model / reference | Train ratio | Micro-F1 | Macro-F1 |\n|---|---|---:|---:|---:|\n")
        for row in embedding_summary:
            handle.write("| `{}` | {} (`num_walks=20`, `epochs=5`) | {:.0f}% | {:.4f} ± {:.4f} (split std {:.4f}) | {:.4f} ± {:.4f} (split std {:.4f}) |\n".format(
                row["dataset"], row["model"], 100*row["train_ratio"], row["micro_f1_mean"],
                row["micro_f1_std_between_seeds"], row["micro_f1_mean_split_std"],
                row["macro_f1_mean"], row["macro_f1_std_between_seeds"], row["macro_f1_mean_split_std"]))
        for row in baseline_summary:
            handle.write("| `{}` | {} | {:.0f}% | {:.4f} ± {:.4f} | {:.4f} ± {:.4f} |\n".format(
                row["dataset"], row["model"], 100*row["train_ratio"], row["micro_f1_mean"],
                row["micro_f1_std_over_splits"], row["macro_f1_mean"], row["macro_f1_std_over_splits"]))
        handle.write("\nObserved loader counts were reconfirmed by this run:\n\n| Dataset | Nodes | Undirected edges | Classes |\n|---|---:|---:|---:|\n")
        for row in stats_rows:
            handle.write("| `{}` | {} | {} | {} |\n".format(row["dataset"], row["nodes"], row["edges"], row["classes"]))
        handle.write("\nThe full supplemental per-seed and summary CSVs are under `{}/`. The evaluation log is `{}`. Facebook Node2Vec tuning remains the prior measured validation-only grid: the one-config pilot was 69.8s for alias preprocessing + walks + Word2Vec; the four-point grid over p and q values 1 and 4 was projected at 279.8s (4.66 min), below 45 minutes.\n".format(
            output_dir.as_posix().replace("\\", "/"), log_path.as_posix().replace("\\", "/")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = root / "results" / ("musae_reference_classifiers_num_walks20_epochs5_" + args.run_id)
    logs = root / "results" / "logs"
    out.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / ("musae_reference_classifiers_num_walks20_epochs5_" + args.run_id + ".log")
    logger = logger_for(log_path)
    logger.info("START datasets=%s config=%s embedding_seeds=0,1,2 splits=10 ratios=%s downloads=disabled",
                DATASETS, CONFIG, RATIOS)
    embedding_raw, baseline_raw, stats_rows = [], [], []

    for dataset in DATASETS:
        started = time.perf_counter()
        graph, nodes, labels = load_dataset(dataset, download=False)
        stats = dataset_stats(graph, labels)
        if graph.is_directed() or stats["self_loops"]:
            raise ValueError("Musae loader invariant failed: {}".format(dataset))
        if not all(isinstance(value, int) for value in labels.values()):
            raise ValueError("Expected one integer class per node: {}".format(dataset))
        stats_row = {"dataset": dataset, **stats}
        stats_rows.append(stats_row)
        logger.info("OBSERVED dataset=%s nodes=%d edges=%d classes=%d directed=%s self_loops=%d",
                    dataset, stats["nodes"], stats["edges"], stats["classes"],
                    graph.is_directed(), stats["self_loops"])
        logger.info("MEASURED dataset=%s model=loader stage=cache_only_graph_load wall_seconds=%.3f",
                    dataset, time.perf_counter() - started)

        evaluate_embedding_seeds(root, dataset, nodes, labels, logger, embedding_raw)

        started = time.perf_counter()
        majority = majority_classification(labels, nodes, RATIOS, n_runs=10, seed=0)
        majority_raw = baseline_rows(dataset, "majority", majority)
        logger.info("MEASURED dataset=%s model=majority_class stage=10_split_evaluation wall_seconds=%.3f",
                    dataset, time.perf_counter() - started)
        baseline_raw.extend(majority_raw)

        started = time.perf_counter()
        features, feature_nodes = load_node_features(dataset, download=False)
        if feature_nodes != nodes:
            raise ValueError("Raw feature node ordering mismatch: {}".format(dataset))
        feature_scores = node_classification_features(features, labels, nodes, RATIOS,
                                                      n_runs=10, seed=0)
        feature_rows = baseline_rows(dataset, "raw_features", feature_scores)
        for row in feature_rows:
            row["feature_count"] = int(features.shape[1])
            row["uses_node_features"] = True
        baseline_raw.extend(feature_rows)
        logger.info("MEASURED dataset=%s model=raw_feature_logistic_regression stage=feature_load_and_10_split_evaluation wall_seconds=%.3f feature_count=%d nnz=%d",
                    dataset, time.perf_counter() - started, features.shape[1], features.nnz)
        del features, graph

    embedding_summary = [row for dataset in DATASETS for model in ("deepwalk",)
                         for row in aggregate_embedding(embedding_raw, dataset, model)]
    summary_rows = embedding_summary + baseline_raw
    save_csv(out / "musae_node_classification_references_num_walks20_epochs5_summary.csv", summary_rows)
    save_csv(out / "musae_node_classification_embeddings_num_walks20_epochs5_per_seed.csv", embedding_raw)
    save_csv(out / "musae_node_classification_baselines_num_walks_na.csv", baseline_raw)
    save_csv(out / "musae_observed_dataset_stats.csv", stats_rows)
    append_markdown(root / "RESULTS.md", stats_rows, embedding_summary, baseline_raw, log_path, out)

    for row in stats_rows:
        print("OBSERVED dataset={} nodes={} undirected_edges={} classes={}".format(
            row["dataset"], row["nodes"], row["edges"], row["classes"]))
    print("SUMMARY_CSV={}".format(out / "musae_node_classification_references_num_walks20_epochs5_summary.csv"))
    print("APPENDED_RESULTS={}".format(root / "RESULTS.md"))
    with (out / "musae_node_classification_references_num_walks20_epochs5_summary.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if float(row["train_ratio"]) in (0.1, 0.5, 0.9):
                print("SUMMARY_ROW dataset={dataset} model={model} ratio={train_ratio} micro={micro_f1_mean} macro={macro_f1_mean}".format(**row))
    logger.info("COMPLETE output=%s markdown_appended=%s", out, root / "RESULTS.md")


if __name__ == "__main__":
    main()
