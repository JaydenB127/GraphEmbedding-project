"""10-walk, 1-epoch objective ablation on the three groups23 datasets."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ge.datasets import load_dataset
from ge.evaluate import _label_matrix, link_prediction
from scripts import run_groups23 as benchmark


RUN = ROOT / "results" / "groups23_groups23_full_20261129" / "config_c94eea9a08afbdf2"
LOG = ROOT / "results" / "logs" / "objective_ablation_10w1e_groups23_full_20261129.log"
PER_SEED = RUN / "objective_ablation_10w1e_per_seed.csv"
SUMMARY = RUN / "objective_ablation_10w1e_summary.csv"
TIMINGS = RUN / "objective_ablation_10w1e_timings.csv"
DATASETS = ("lastfm_asia", "facebook", "pyg_blogcatalog")
SEEDS = (0, 1, 2)
RATIOS = (0.1, 0.5, 0.9)
CONFIG = {"num_walks": 10, "epochs": 1, "walk_length": 40,
          "window": 10, "dim": 128}
OBJECTIVES = (
    {"tag": "deepwalk_original", "model": "deepwalk_original",
     "sampler": "standardwalk_v1", "p": None, "q": None, "hs": 1, "negative": 0},
    {"tag": "deepwalk_unified", "model": "deepwalk_unified",
     "sampler": "standardwalk_v1", "p": 1.0, "q": 1.0, "hs": 0, "negative": 5},
)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def node_classification_same_splits(embeddings, labels, seed):
    nodes = [node for node in embeddings if node in labels]
    x = np.asarray([embeddings[node] for node in nodes], dtype=float)
    y, multilabel = _label_matrix(labels, nodes)
    result = {}
    for ratio in RATIOS:
        micros, macros = [], []
        for run in range(3):
            split_seed = seed + run
            rng = np.random.RandomState(split_seed)
            order = rng.permutation(len(nodes))
            split = min(max(int(ratio * len(nodes)), 1), len(nodes) - 1)
            train, test = order[:split], order[split:]
            classifier = (OneVsRestClassifier(LogisticRegression(max_iter=1000,
                           random_state=split_seed)) if multilabel else
                          LogisticRegression(max_iter=1000, random_state=split_seed))
            classifier.fit(x[train], y[train])
            predicted = classifier.predict(x[test])
            micros.append(float(f1_score(y[test], predicted, average="micro", zero_division=0)))
            macros.append(float(f1_score(y[test], predicted, average="macro", zero_division=0)))
        result[ratio] = {
            "micro_f1_mean_over_splits": float(np.mean(micros)),
            "micro_f1_std_over_splits_ddof1": float(np.std(micros, ddof=1)),
            "macro_f1_mean_over_splits": float(np.mean(macros)),
            "macro_f1_std_over_splits_ddof1": float(np.std(macros, ddof=1)),
        }
    return result


def aggregate(rows: list[dict]) -> list[dict]:
    grouped = {}
    for row in rows:
        if row["stage"] == "node_classification":
            key = (row["dataset"], row["model"], row["ratio"])
            grouped.setdefault(key, []).append(row)
    for row in rows:
        if row["stage"] == "link_prediction":
            key = (row["dataset"], row["model"], "link")
            grouped.setdefault(key, []).append(row)
    output = []
    for (dataset, model, task), group in sorted(grouped.items(), key=str):
        base = {"dataset": dataset, "model": model, "seeds": len(group),
                "num_walks": 10, "epochs": 1, "walk_length": 40,
                "window": 10, "dim": 128,
                "hs": group[0]["hs"], "negative": group[0]["negative"],
                "sampler": group[0]["sampler"], "std_ddof": 1}
        if task == "link":
            base.update(task=task,
                        auc_mean=float(np.mean([float(r["auc"]) for r in group])),
                        auc_std=float(np.std([float(r["auc"]) for r in group], ddof=1)),
                        ap_mean=float(np.mean([float(r["ap"]) for r in group])),
                        ap_std=float(np.std([float(r["ap"]) for r in group], ddof=1)))
        else:
            base.update(task="node_classification", ratio=task,
                        micro_f1_mean=float(np.mean([float(r["micro_f1_mean_over_splits"]) for r in group])),
                        micro_f1_std_across_seeds=float(np.std([float(r["micro_f1_mean_over_splits"]) for r in group], ddof=1)),
                        micro_f1_mean_split_std=float(np.mean([float(r["micro_f1_std_over_splits_ddof1"]) for r in group])),
                        macro_f1_mean=float(np.mean([float(r["macro_f1_mean_over_splits"]) for r in group])),
                        macro_f1_std_across_seeds=float(np.std([float(r["macro_f1_mean_over_splits"]) for r in group], ddof=1)),
                        macro_f1_mean_split_std=float(np.mean([float(r["macro_f1_std_over_splits_ddof1"]) for r in group])))
        output.append(base)
    return output


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    logger = benchmark._logger(LOG)
    # Keep the file log detailed while preventing gensim progress from flooding
    # the invoking shell. The same INFO records remain in the UTF-8 log file.
    for handler in logger.handlers:
        if isinstance(handler, __import__("logging").StreamHandler) and not isinstance(
                handler, __import__("logging").FileHandler):
            handler.setLevel(__import__("logging").WARNING)
    logger.info("START datasets=%s config=%s seeds=%s ratios=%s objectives=%s",
                DATASETS, CONFIG, SEEDS, RATIOS, OBJECTIVES)
    rows: list[dict] = read_csv(PER_SEED)
    timing_rows: list[dict] = read_csv(TIMINGS)
    started = time.perf_counter()

    for dataset in DATASETS:
        graph, _, labels = load_dataset(dataset, download=False)
        logger.info("DATASET_READY dataset=%s nodes=%d edges=%d classes=%d source=local_cache_only",
                    dataset, graph.number_of_nodes(), graph.number_of_edges(),
                    len({tuple(v) if isinstance(v, list) else v for v in labels.values()}))
        for objective in OBJECTIVES:
            for seed in SEEDS:
                already_done = any(
                    row.get("dataset") == dataset and row.get("model") == objective["model"]
                    and row.get("seed") == str(seed) and row.get("stage") == "link_prediction"
                    for row in rows
                ) and sum(
                    row.get("dataset") == dataset and row.get("model") == objective["model"]
                    and row.get("seed") == str(seed) and row.get("stage") == "node_classification"
                    for row in rows
                ) == len(RATIOS)
                if already_done:
                    logger.info("RESUME_SKIP dataset=%s objective=%s seed=%d",
                                dataset, objective["tag"], seed)
                    continue
                full_started = time.perf_counter()
                embeddings = benchmark._fit(
                    graph, dataset, objective["model"], objective["sampler"],
                    objective["p"], objective["q"], objective["hs"],
                    objective["negative"], CONFIG, seed, "full", logger,
                    timing_rows, ROOT / "results" / "embeddings")
                scores = node_classification_same_splits(embeddings, labels, seed)
                for ratio, score in scores.items():
                    rows.append({"dataset": dataset, "objective": objective["tag"],
                                 "model": objective["model"], "sampler": objective["sampler"],
                                 "p": objective["p"], "q": objective["q"],
                                 "hs": objective["hs"], "negative": objective["negative"],
                                 "num_walks": 10, "epochs": 1, "seed": seed,
                                 "stage": "node_classification", "ratio": ratio,
                                 "split_seeds": f"{seed},{seed+1},{seed+2}", **score})
                held_hash = benchmark._held_out_edge_hash(graph, seed)

                def fit_lp(train_graph):
                    return benchmark._fit(
                        train_graph, dataset, objective["model"], objective["sampler"],
                        objective["p"], objective["q"], objective["hs"],
                        objective["negative"], CONFIG, seed,
                        "objective_link_split%d" % seed, logger, timing_rows,
                        ROOT / "results" / "embeddings", held_hash)

                link = link_prediction(graph, fit_lp, test_frac=0.1, seed=seed)
                rows.append({"dataset": dataset, "objective": objective["tag"],
                             "model": objective["model"], "sampler": objective["sampler"],
                             "p": objective["p"], "q": objective["q"],
                             "hs": objective["hs"], "negative": objective["negative"],
                             "num_walks": 10, "epochs": 1, "seed": seed,
                             "stage": "link_prediction", "split_seed": seed,
                             "held_out_edge_sha256": held_hash, **link})
                write_csv(PER_SEED, rows)
                write_csv(SUMMARY, aggregate(rows))
                write_csv(TIMINGS, timing_rows)
                logger.info("DONE dataset=%s objective=%s seed=%d wall_seconds=%.2f",
                            dataset, objective["tag"], seed,
                            time.perf_counter() - full_started)

    logger.info("COMPLETE wall_seconds=%.2f per_seed=%s summary=%s timings=%s",
                time.perf_counter() - started, PER_SEED, SUMMARY, TIMINGS)


if __name__ == "__main__":
    main()
