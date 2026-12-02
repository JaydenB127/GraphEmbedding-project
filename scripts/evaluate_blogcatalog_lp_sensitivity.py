"""Evaluate DeepWalk-unified link prediction across a small config grid.

This reuses the groups23 embedding-cache/config code and the same held-out edge
split seeds (0, 1, 2) for each setting. It does not edit the benchmark runner.
"""
from __future__ import annotations

import csv
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ge.datasets import load_dataset
from ge.evaluate import link_prediction
from scripts import run_groups23 as benchmark


RUN = ROOT / "results" / "groups23_groups23_full_20261129" / "config_c94eea9a08afbdf2"
LOG = ROOT / "results" / "logs" / "blogcatalog_unified_lp_sensitivity.log"
RESULT = RUN / "pyg_blogcatalog_link_sensitivity_unified.csv"
TIMINGS = RUN / "pyg_blogcatalog_link_sensitivity_unified_timings.csv"
CONFIGS = ((10, 1), (20, 1), (10, 5), (20, 5))
SEEDS = (0, 1, 2)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    logger = benchmark._logger(LOG)
    logger.info("START dataset=pyg_blogcatalog model=deepwalk_unified split_seeds=%s configs=%s",
                SEEDS, CONFIGS)
    graph, _, _ = load_dataset("pyg_blogcatalog", download=False)
    result_rows: list[dict] = []
    timing_rows: list[dict] = []
    started = time.perf_counter()

    for num_walks, epochs in CONFIGS:
        config = {"num_walks": num_walks, "epochs": epochs,
                  "walk_length": 40, "window": 10, "dim": 128}
        for seed in SEEDS:
            held_hash = benchmark._held_out_edge_hash(graph, seed)

            def fit_on_train_graph(train_graph):
                return benchmark._fit(
                    train_graph, "pyg_blogcatalog", "deepwalk_unified",
                    "standardwalk_v1", 1.0, 1.0, 0, 5, config, seed,
                    "objective_link_split%d" % seed, logger, timing_rows,
                    ROOT / "results" / "embeddings", held_hash)

            fit_started = time.perf_counter()
            score = link_prediction(graph, fit_on_train_graph,
                                    test_frac=0.1, seed=seed)
            elapsed = time.perf_counter() - fit_started
            row = {"dataset": "pyg_blogcatalog", "model": "deepwalk_unified",
                   "sampler": "standardwalk_v1", "p": 1.0, "q": 1.0,
                   "hs": 0, "negative": 5, "num_walks": num_walks,
                   "epochs": epochs, "walk_length": 40, "window": 10,
                   "dim": 128, "seed": seed,
                   "link_split_seed": seed, "held_out_edge_sha256": held_hash,
                   "auc": score["auc"], "ap": score["ap"],
                   "fit_plus_evaluation_seconds": elapsed}
            result_rows.append(row)
            write_csv(RESULT, result_rows)
            logger.info("RESULT config=(%d,%d) seed=%d split_seed=%d AUC=%.6f AP=%.6f seconds=%.2f",
                        num_walks, epochs, seed, seed, score["auc"], score["ap"], elapsed)

    write_csv(TIMINGS, timing_rows)
    logger.info("COMPLETE elapsed_seconds=%.2f results=%s stage_timings=%s",
                time.perf_counter() - started, RESULT, TIMINGS)


if __name__ == "__main__":
    main()
