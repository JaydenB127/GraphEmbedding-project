"""Tune node2vec on a validation split, then evaluate LP and communities."""
from __future__ import annotations

import csv
import logging
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from ge.datasets import load_dataset
from ge.evaluate import community_detection, link_prediction, node_classification
from ge.registry import MODELS, DEFAULTS


DATASET = "pyg_blogcatalog"
GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
VALIDATION_SEED = 71
VALIDATION_TRAIN_RATIO = 0.8


class StageMeasure:
    def __init__(self, logger, label):
        self.logger, self.label = logger, label
        self.proc = psutil.Process()
        self.peak = 0
        self.stop = threading.Event()

    def _sample(self):
        total = 0
        try:
            total += self.proc.memory_info().rss
            for child in self.proc.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        self.peak = max(self.peak, total)

    def __enter__(self):
        self.start = time.perf_counter()
        def sample_loop():
            while not self.stop.wait(0.2):
                self._sample()
        self.thread = threading.Thread(target=sample_loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self._sample()
        self.logger.info("STAGE metric | %s | wall_time_s=%.3f | peak_process_tree_mb=%.1f",
                         self.label, time.perf_counter() - self.start, self.peak / (1024 ** 2))


def _write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _save_embeddings(path, dataset, model_name, seed, embeddings, nodes, p=None, q=None):
    np.savez_compressed(path,
                        node_ids=np.asarray(nodes),
                        embeddings=np.stack([embeddings[node] for node in nodes]).astype(np.float32),
                        dataset=np.asarray(dataset), model=np.asarray(model_name),
                        seed=np.asarray(seed), epochs=np.asarray(DEFAULTS["epochs"]),
                        p=np.asarray(np.nan if p is None else p),
                        q=np.asarray(np.nan if q is None else q),
                        run_label=np.asarray("epochs=5; dataset=" + dataset))


def main():
    raise SystemExit("Superseded legacy embedding-name runner; use scripts/run_groups23.py. No legacy embeddings are read or written.")
    root = Path("results")
    out = root / "epochs5"
    logs = root / "logs"
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("step4")
    logger.setLevel(logging.INFO)
    logger.handlers[:] = []
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(logs / "step4_pyg_blogcatalog_epochs5.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console)
    logger.info("dataset=%s epochs=5; p,q validation grid=%s; validation seed=%d; workers word2vec=%d walk=%d",
                DATASET, list(GRID), VALIDATION_SEED, DEFAULTS["word2vec_workers"], DEFAULTS["walk_workers"])

    graph, nodes, labels = load_dataset(DATASET, download=False)
    deepwalk_path = root / "embeddings" / "pyg_blogcatalog_deepwalk_seed0.npz"
    if not deepwalk_path.exists():
        raise FileNotFoundError("Missing full epochs=5 DeepWalk seed 0 embedding: %s" % deepwalk_path)
    (root / "embeddings").mkdir(parents=True, exist_ok=True)
    validation_rows = []
    candidates = []
    for p in GRID:
        for q in GRID:
            label = "node2vec p={} q={} validation".format(p, q)
            with StageMeasure(logger, label):
                model = MODELS["node2vec"](seed=0, p=p, q=q).fit(graph)
                validation = node_classification(
                    model.get_embeddings(), labels, [VALIDATION_TRAIN_RATIO],
                    n_runs=1, seed=VALIDATION_SEED)[VALIDATION_TRAIN_RATIO]
            row = {"dataset": DATASET, "model": "node2vec", "epochs": 5,
                   "p": p, "q": q, "validation_seed": VALIDATION_SEED,
                   "validation_train_ratio": VALIDATION_TRAIN_RATIO,
                   "validation_micro_f1": validation["micro_f1_mean"],
                   "validation_macro_f1": validation["macro_f1_mean"]}
            validation_rows.append(row)
            candidates.append((validation["micro_f1_mean"], validation["macro_f1_mean"], p, q))
            del model
    _write_csv(out / "node2vec_validation_pq_pyg_blogcatalog_epochs5.csv", validation_rows)
    _, _, best_p, best_q = max(candidates)
    logger.info("Selected p=%s q=%s by validation micro-F1 (macro-F1 tie-break); no test data used.", best_p, best_q)

    with StageMeasure(logger, "node2vec selected-parameter full-graph fit for community detection"):
        selected = MODELS["node2vec"](seed=0, p=best_p, q=best_q).fit(graph)
        selected_embeddings = selected.get_embeddings()
    _save_embeddings(root / "embeddings" / "pyg_blogcatalog_node2vec_seed0.npz",
                     DATASET, "node2vec", 0, selected_embeddings, nodes, best_p, best_q)

    with np.load(deepwalk_path, allow_pickle=False) as saved:
        dw_nodes = saved["node_ids"].tolist()
        dw_matrix = saved["embeddings"]
    dw_embeddings = {node: dw_matrix[i] for i, node in enumerate(dw_nodes)}

    community_rows = []
    for name, embeddings in (("deepwalk", dw_embeddings), ("node2vec", selected_embeddings)):
        with StageMeasure(logger, name + " community_detection"):
            scores = community_detection(embeddings, labels, seed=0)
        community_rows.append({"dataset": DATASET, "model": name, "epochs": 5,
                               "p": best_p if name == "node2vec" else "",
                               "q": best_q if name == "node2vec" else "",
                               **scores})

    link_rows = []
    configs = {
        "deepwalk": {"seed": 0},
        "node2vec": {"seed": 0, "p": best_p, "q": best_q},
    }
    for name, config in configs.items():
        def embed_fn(reduced_graph, model_name=name, model_config=config):
            return MODELS[model_name](**model_config).fit(reduced_graph).get_embeddings()
        with StageMeasure(logger, name + " link_prediction_with_test_edges_removed"):
            scores = link_prediction(graph, embed_fn, test_frac=0.1, seed=0)
        link_rows.append({"dataset": DATASET, "model": name, "epochs": 5,
                          "test_frac": 0.1, "seed": 0,
                          "p": best_p if name == "node2vec" else "",
                          "q": best_q if name == "node2vec" else "",
                          **scores})

    _write_csv(out / "link_prediction_pyg_blogcatalog_epochs5.csv", link_rows)
    _write_csv(out / "community_detection_pyg_blogcatalog_epochs5.csv", community_rows)
    with (out / "step4_pyg_blogcatalog_epochs5.txt").open("w", encoding="utf-8") as handle:
        handle.write("node2vec p,q selected on validation split only: p={}, q={} (validation seed {}).\n".format(best_p, best_q, VALIDATION_SEED))
        handle.write("Link prediction retrains embeddings after removing 10% test edges.\n")
        handle.write("Link prediction: {}\nCommunity detection: {}\n".format(link_rows, community_rows))


if __name__ == "__main__":
    main()
