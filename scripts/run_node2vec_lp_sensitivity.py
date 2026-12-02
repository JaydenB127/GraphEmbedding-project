"""Run BlogCatalog Node2Vec tuning, LP/community, and walk-count sensitivity."""
from __future__ import annotations

import argparse
import csv
import gc
import logging
import os
import statistics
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
GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
RATIOS = [index / 10 for index in range(1, 10)]
EPOCHS, NUM_WALKS, WALK_LENGTH, WINDOW, DIM = 5, 20, 40, 10, 128
WALK_WORKERS = 2
W2V_WORKERS = min(8, max(2, (os.cpu_count() or 1) // 2))
EVAL_SEEDS = (0, 1, 2)
SPLIT_SEEDS = 10


class StageMeasure:
    def __init__(self, logger, label, records):
        self.logger, self.label, self.records = logger, label, records
        self.process = psutil.Process(os.getpid())
        self.peak = 0
        self.stop = threading.Event()

    def _sample(self):
        rss = 0
        try:
            rss += self.process.memory_info().rss
            for child in self.process.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        self.peak = max(self.peak, rss)

    def __enter__(self):
        self.start = time.perf_counter()
        self._sample()

        def monitor():
            while not self.stop.wait(0.2):
                self._sample()

        self.thread = threading.Thread(target=monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        self._sample()
        seconds = time.perf_counter() - self.start
        row = {"dataset": DATASET, "model": self.label.split()[0],
               "num_walks": NUM_WALKS, "epochs": EPOCHS,
               "stage": self.label, "wall_seconds": seconds,
               "peak_rss_gb": self.peak / (1024 ** 3)}
        self.records.append(row)
        self.logger.info("MEASURED stage=%s wall_seconds=%.3f peak_process_tree_gb=%.3f",
                         self.label, seconds, self.peak / (1024 ** 3))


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
    return logging.getLogger("experiment")


def append_validation_csv(path, row, first):
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if first:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_embedding(graph, model_name, seed, logger, timing_rows, p=None, q=None,
                  num_walks=NUM_WALKS, stage_prefix=None):
    prefix = stage_prefix or "{} seed={} num_walks={}".format(model_name, seed, num_walks)
    if model_name == "node2vec":
        walker = RandomWalker(graph, p=p, q=q)
        with StageMeasure(logger, "{} alias_preprocessing p={} q={}".format(prefix, p, q), timing_rows):
            walker.preprocess_transition_probs()
    else:
        walker = RandomWalker(graph, p=1, q=1)

    def generate_walks():
        # Preserve RandomWalker partitioning/seeding semantics for reproducibility.
        return walker.simulate_walks(num_walks=num_walks, walk_length=WALK_LENGTH,
                                     workers=WALK_WORKERS, verbose=0, seed=seed)

    with StageMeasure(logger, "{} walk_generation".format(prefix), timing_rows):
        walks = generate_walks()
    with StageMeasure(logger, "{} word2vec_training".format(prefix), timing_rows):
        model = Word2Vec(sentences=walks, min_count=0, vector_size=DIM,
                         sg=1, hs=0 if model_name == "node2vec" else 1,
                         workers=W2V_WORKERS, seed=seed, window=WINDOW,
                         epochs=EPOCHS)
    embeddings = {node: model.wv[node] for node in graph.nodes()}
    del model, walks, walker
    gc.collect()
    return embeddings


def save_embedding(path, graph_nodes, embeddings, seed, p=None, q=None,
                   num_walks=NUM_WALKS):
    if path.exists():
        raise FileExistsError("Refusing to overwrite existing embedding: {}".format(path))
    matrix = np.stack([embeddings[node] for node in graph_nodes]).astype(np.float32)
    with tempfile.NamedTemporaryFile(prefix=path.stem + "_", suffix=".tmp.npz",
                                     dir=str(path.parent), delete=False) as temp:
        temp_path = Path(temp.name)
        np.savez_compressed(temp, node_ids=np.asarray(graph_nodes), embeddings=matrix,
                            dataset=np.asarray(DATASET), model=np.asarray("node2vec"),
                            seed=np.asarray(seed), p=np.asarray(p), q=np.asarray(q),
                            num_walks=np.asarray(num_walks), epochs=np.asarray(EPOCHS),
                            walk_length=np.asarray(WALK_LENGTH), window=np.asarray(WINDOW),
                            dim=np.asarray(DIM),
                            run_label=np.asarray("node2vec; num_walks={}; epochs={}; dataset={}".format(
                                num_walks, EPOCHS, DATASET)))
    if path.exists():
        temp_path.unlink(missing_ok=True)
        raise FileExistsError("Refusing to overwrite existing embedding: {}".format(path))
    os.replace(str(temp_path), str(path))


def load_embedding(path, expected_nodes, expected_model, expected_seed):
    with np.load(path, allow_pickle=False) as saved:
        nodes = saved["node_ids"].tolist()
        if nodes != expected_nodes:
            raise ValueError("Embedding node ordering mismatch: {}".format(path))
        model_name = str(saved["model"].item())
        if model_name != expected_model or int(saved["seed"].item()) != expected_seed:
            raise ValueError("Embedding model/seed metadata mismatch: {}".format(path))
        if int(saved["epochs"].item()) != EPOCHS or int(saved["num_walks"].item()) != NUM_WALKS:
            raise ValueError("Embedding config mismatch: {}".format(path))
        matrix = saved["embeddings"].copy()
    return {node: matrix[index] for index, node in enumerate(nodes)}


def atomic_tune_checkpoint(path, rows):
    temp_path = path.with_name(path.stem + ".tmp.csv")
    with temp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temp_path), str(path))


def main():
    raise SystemExit("Superseded legacy embedding-name runner; use scripts/run_groups23.py. No legacy embeddings are read or written.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    results = Path("results")
    embedding_dir = results / "embeddings"
    output_dir = results / ("node2vec_deepwalk_num_walks20_epochs5_pyg_blogcatalog_" + args.run_id)
    logs_dir = results / "logs"
    embedding_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=False)
    log_path = logs_dir / ("node2vec_deepwalk_num_walks20_epochs5_pyg_blogcatalog_" + args.run_id + ".log")
    logger = configure_logger(log_path)
    logger.info("START dataset=%s models=node2vec,deepwalk num_walks=20 epochs=5 walk_length=40 window=10 dim=128 walk_workers=%d word2vec_workers=%d tuning_grid=%s",
                DATASET, WALK_WORKERS, W2V_WORKERS, list(GRID))
    timing_rows = []
    graph_path = "pyg_blogcatalog graph_load"
    with StageMeasure(logger, graph_path, timing_rows):
        graph, nodes, labels = load_dataset(DATASET, download=False)
    classes = set()
    for class_value in labels.values():
        if isinstance(class_value, (list, tuple, set, np.ndarray)):
            classes.update(class_value)
        else:
            classes.add(class_value)
    if len(classes) != 6:
        raise ValueError("Expected six BlogCatalog classes for the requested k=6 community evaluation")

    tuning_rows = []
    checkpoint_path = output_dir / "node2vec_validation_grid_progress_pyg_blogcatalog_num_walks20_epochs5.csv"
    for p in GRID:
        for q in GRID:
            candidate_name = "node2vec p={} q={} embedding_seed=0".format(p, q)
            embeddings = fit_embedding(graph, "node2vec", 0, logger, timing_rows,
                                       p=p, q=q, stage_prefix=candidate_name)
            with StageMeasure(logger, "{} validation_evaluation".format(candidate_name), timing_rows):
                metrics = node_classification(embeddings, labels, [0.8], n_runs=1, seed=71)[0.8]
            row = {"dataset": DATASET, "model": "node2vec", "num_walks": NUM_WALKS,
                   "epochs": EPOCHS, "p": p, "q": q, "validation_seed": 71,
                   "validation_train_ratio": 0.8,
                   "validation_micro_f1": metrics["micro_f1_mean"],
                   "validation_macro_f1": metrics["macro_f1_mean"]}
            tuning_rows.append(row)
            atomic_tune_checkpoint(checkpoint_path, tuning_rows)
            logger.info("VALIDATION candidate=%s micro_f1=%.6f macro_f1=%.6f; test data unused",
                        candidate_name, row["validation_micro_f1"], row["validation_macro_f1"])
            del embeddings
            gc.collect()

    best = max(tuning_rows, key=lambda row: (row["validation_micro_f1"], row["validation_macro_f1"]))
    best_p, best_q = best["p"], best["q"]
    logger.info("SELECTED validation-only p=%s q=%s micro_f1=%.6f macro_f1=%.6f",
                best_p, best_q, best["validation_micro_f1"], best["validation_macro_f1"])
    final_node2vec = fit_embedding(graph, "node2vec", 0, logger, timing_rows,
                                  p=best_p, q=best_q,
                                  stage_prefix="node2vec_final_full_graph_seed=0 p={} q={}".format(best_p, best_q))
    n2v_files = {}
    final_embedding_path = embedding_dir / (
        "pyg_blogcatalog_node2vec_num_walks20_epochs5_p{}_q{}_seed0.npz".format(best_p, best_q))
    save_embedding(final_embedding_path, nodes, final_node2vec, 0, best_p, best_q)
    n2v_files[0] = final_embedding_path

    # Link prediction: every seed gets its own 10% edge holdout; fit_embedding
    # is invoked by link_prediction only after that seed's test edges are removed.
    link_rows = []
    for model_name in ("deepwalk", "node2vec"):
        for seed in EVAL_SEEDS:
            def fit_training_subgraph(training_graph, current_model=model_name,
                                      current_seed=seed):
                return fit_embedding(training_graph, current_model, current_seed,
                                     logger, timing_rows, p=best_p, q=best_q,
                                     stage_prefix="{} link_prediction seed={} train_graph".format(current_model, current_seed))

            with StageMeasure(logger, "{} link_prediction holdout_and_logistic_regression seed={} test_frac=0.1".format(model_name, seed), timing_rows):
                scores = link_prediction(graph, fit_training_subgraph, test_frac=0.1, seed=seed)
            link_rows.append({"dataset": DATASET, "model": model_name,
                              "num_walks": NUM_WALKS, "epochs": EPOCHS,
                              "seed": seed, "test_frac": 0.1,
                              "p": best_p if model_name == "node2vec" else "",
                              "q": best_q if model_name == "node2vec" else "",
                              **scores})
            logger.info("LINK RESULT model=%s seed=%d AUC=%.6f AP=%.6f; test edges removed before embedding fit",
                        model_name, seed, scores["auc"], scores["ap"])

    community_rows = []
    deepwalk_files = {}
    for seed in EVAL_SEEDS:
        deep_path = embedding_dir / "pyg_blogcatalog_deepwalk_seed{}.npz".format(seed)
        with StageMeasure(logger, "deepwalk cached_embedding_load seed={}".format(seed), timing_rows):
            deep_emb = load_embedding(deep_path, nodes, "deepwalk", seed)
        deepwalk_files[seed] = deep_path
        with StageMeasure(logger, "deepwalk community_detection k=6 seed={}".format(seed), timing_rows):
            scores = community_detection(deep_emb, labels, seed=seed)
        community_rows.append({"dataset": DATASET, "model": "deepwalk", "num_walks": NUM_WALKS,
                               "epochs": EPOCHS, "seed": seed, "k": 6, **scores})
        logger.info("COMMUNITY RESULT model=deepwalk seed=%d k=6 NMI=%.6f ARI=%.6f",
                    seed, scores["nmi"], scores["ari"])
        del deep_emb
        gc.collect()

        if seed == 0:
            n2v_emb = final_node2vec
        else:
            n2v_emb = fit_embedding(graph, "node2vec", seed, logger, timing_rows,
                                    p=best_p, q=best_q,
                                    stage_prefix="node2vec community_seed={} p={} q={}".format(seed, best_p, best_q))
            n2v_path = embedding_dir / (
                "pyg_blogcatalog_node2vec_num_walks20_epochs5_p{}_q{}_seed{}.npz".format(best_p, best_q, seed))
            save_embedding(n2v_path, nodes, n2v_emb, seed, best_p, best_q)
            n2v_files[seed] = n2v_path
        with StageMeasure(logger, "node2vec community_detection k=6 seed={}".format(seed), timing_rows):
            scores = community_detection(n2v_emb, labels, seed=seed)
        community_rows.append({"dataset": DATASET, "model": "node2vec", "num_walks": NUM_WALKS,
                               "epochs": EPOCHS, "seed": seed, "k": 6,
                               "p": best_p, "q": best_q, **scores})
        logger.info("COMMUNITY RESULT model=node2vec seed=%d k=6 NMI=%.6f ARI=%.6f",
                    seed, scores["nmi"], scores["ari"])
        if seed > 0:
            del n2v_emb
            gc.collect()

    # Sensitivity: reuse saved 20-walk embeddings for seeds 0-1; train 80-walk
    # embeddings from scratch for the matching seeds.
    sensitivity_raw = []
    for walk_count in (20, 80):
        for seed in (0, 1):
            if walk_count == 20:
                emb = load_embedding(embedding_dir / "pyg_blogcatalog_deepwalk_seed{}.npz".format(seed),
                                     nodes, "deepwalk", seed)
            else:
                emb = fit_embedding(graph, "deepwalk", seed, logger, timing_rows,
                                    num_walks=walk_count,
                                    stage_prefix="deepwalk sensitivity num_walks=80 seed={}".format(seed))
            with StageMeasure(logger, "deepwalk sensitivity evaluation num_walks={} seed={}".format(walk_count, seed), timing_rows):
                metrics = node_classification(emb, labels, RATIOS,
                                              n_runs=SPLIT_SEEDS, seed=0)
            for ratio in RATIOS:
                sensitivity_raw.append({"dataset": DATASET, "model": "deepwalk",
                                        "num_walks": walk_count, "epochs": EPOCHS,
                                        "embedding_seed": seed, "train_ratio": ratio,
                                        **metrics[ratio]})
            del emb
            gc.collect()

    # Summaries keep between-embedding variation separate from split variation.
    lp_summary, community_summary, sensitivity_summary = [], [], []
    for model_name in ("deepwalk", "node2vec"):
        model_rows = [row for row in link_rows if row["model"] == model_name]
        lp_summary.append({"dataset": DATASET, "model": model_name,
                           "num_walks": NUM_WALKS, "epochs": EPOCHS,
                           "auc_mean": float(np.mean([row["auc"] for row in model_rows])),
                           "auc_std": float(np.std([row["auc"] for row in model_rows], ddof=0)),
                           "ap_mean": float(np.mean([row["ap"] for row in model_rows])),
                           "ap_std": float(np.std([row["ap"] for row in model_rows], ddof=0))})
        model_rows = [row for row in community_rows if row["model"] == model_name]
        community_summary.append({"dataset": DATASET, "model": model_name,
                                  "num_walks": NUM_WALKS, "epochs": EPOCHS, "k": 6,
                                  "nmi_mean": float(np.mean([row["nmi"] for row in model_rows])),
                                  "nmi_std": float(np.std([row["nmi"] for row in model_rows], ddof=0)),
                                  "ari_mean": float(np.mean([row["ari"] for row in model_rows])),
                                  "ari_std": float(np.std([row["ari"] for row in model_rows], ddof=0))})

    for walk_count in (20, 80):
        for ratio in RATIOS:
            rows = [row for row in sensitivity_raw
                    if row["num_walks"] == walk_count and row["train_ratio"] == ratio]
            sensitivity_summary.append({
                "dataset": DATASET, "model": "deepwalk", "num_walks": walk_count,
                "epochs": EPOCHS, "train_ratio": ratio, "embedding_seeds_n": len(rows),
                "micro_f1_mean_across_embedding_seeds": float(np.mean([row["micro_f1_mean"] for row in rows])),
                "micro_f1_std_between_embedding_seeds": float(np.std([row["micro_f1_mean"] for row in rows], ddof=0)),
                "micro_f1_mean_split_std": float(np.mean([row["micro_f1_std"] for row in rows])),
                "macro_f1_mean_across_embedding_seeds": float(np.mean([row["macro_f1_mean"] for row in rows])),
                "macro_f1_std_between_embedding_seeds": float(np.std([row["macro_f1_mean"] for row in rows], ddof=0)),
                "macro_f1_mean_split_std": float(np.mean([row["macro_f1_std"] for row in rows])),
            })

    # Final tables carry the full run config in both labels and filenames.
    write_csv(output_dir / "node2vec_validation_grid_pyg_blogcatalog_num_walks20_epochs5.csv", tuning_rows)
    write_csv(output_dir / "node2vec_link_prediction_pyg_blogcatalog_num_walks20_epochs5.csv", link_rows)
    write_csv(output_dir / "node2vec_link_prediction_summary_pyg_blogcatalog_num_walks20_epochs5.csv", lp_summary)
    write_csv(output_dir / "deepwalk_node2vec_community_detection_pyg_blogcatalog_num_walks20_epochs5.csv", community_rows)
    write_csv(output_dir / "community_detection_summary_pyg_blogcatalog_num_walks20_epochs5.csv", community_summary)
    write_csv(output_dir / "deepwalk_sensitivity_pyg_blogcatalog_num_walks20_vs80_epochs5.csv", sensitivity_raw)
    write_csv(output_dir / "deepwalk_sensitivity_summary_pyg_blogcatalog_num_walks20_vs80_epochs5.csv", sensitivity_summary)
    write_csv(output_dir / "measured_stage_times_pyg_blogcatalog_num_walks20_epochs5.csv", timing_rows)

    with (output_dir / "results_tables_node2vec_deepwalk_pyg_blogcatalog_num_walks20_epochs5.txt").open("x", encoding="utf-8") as handle:
        handle.write("Node2Vec tuning; dataset=pyg_blogcatalog; num_walks=20; epochs=5; validation-only p,q selection (single 80/20 split, seed 71); test data unused\n")
        handle.write("p | q | validation micro F1 | validation macro F1\n---:|---:|---:|---:\n")
        for row in tuning_rows:
            handle.write("{} | {} | {:.6f} | {:.6f}\n".format(row["p"], row["q"], row["validation_micro_f1"], row["validation_macro_f1"]))
        handle.write("Selected p={}, q={} by validation micro F1 (macro F1 tie-break).\n\n".format(best_p, best_q))
        handle.write("Link prediction; dataset=pyg_blogcatalog; num_walks=20; epochs=5; 10% test edges removed before per-seed embedding training; equal non-edges; Hadamard features + Logistic Regression\n")
        handle.write("model | AUC mean ± std | AP mean ± std\n---|---:|---:\n")
        for row in lp_summary:
            handle.write("{} | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(row["model"], row["auc_mean"], row["auc_std"], row["ap_mean"], row["ap_std"]))
        handle.write("\nCommunity detection; dataset=pyg_blogcatalog; num_walks=20; epochs=5; K-Means k=6; 3 seeds\n")
        handle.write("model | NMI mean ± std | ARI mean ± std\n---|---:|---:\n")
        for row in community_summary:
            handle.write("{} | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(row["model"], row["nmi_mean"], row["nmi_std"], row["ari_mean"], row["ari_std"]))
        handle.write("\nDeepWalk sensitivity; dataset=pyg_blogcatalog; epochs=5; 2 embedding seeds; 10 splits per seed; between-seed std and split std are separate\n")
        handle.write("ratio | Micro 20 walks mean ± seed std (split std) | Micro 80 walks mean ± seed std (split std) | Macro 20 walks mean ± seed std (split std) | Macro 80 walks mean ± seed std (split std)\n---:|---:|---:|---:|---:\n")
        for ratio in RATIOS:
            row20 = next(row for row in sensitivity_summary if row["num_walks"] == 20 and row["train_ratio"] == ratio)
            row80 = next(row for row in sensitivity_summary if row["num_walks"] == 80 and row["train_ratio"] == ratio)
            handle.write("{:.0f}% | {:.6f} ± {:.6f} ({:.6f}) | {:.6f} ± {:.6f} ({:.6f}) | {:.6f} ± {:.6f} ({:.6f}) | {:.6f} ± {:.6f} ({:.6f})\n".format(
                ratio * 100,
                row20["micro_f1_mean_across_embedding_seeds"], row20["micro_f1_std_between_embedding_seeds"], row20["micro_f1_mean_split_std"],
                row80["micro_f1_mean_across_embedding_seeds"], row80["micro_f1_std_between_embedding_seeds"], row80["micro_f1_mean_split_std"],
                row20["macro_f1_mean_across_embedding_seeds"], row20["macro_f1_std_between_embedding_seeds"], row20["macro_f1_mean_split_std"],
                row80["macro_f1_mean_across_embedding_seeds"], row80["macro_f1_std_between_embedding_seeds"], row80["macro_f1_mean_split_std"]))
    logger.info("RESULT TABLES written to %s", output_dir)
    for filename in ("results_tables_node2vec_deepwalk_pyg_blogcatalog_num_walks20_epochs5.txt",):
        with (output_dir / filename).open("r", encoding="utf-8") as handle:
            for line in handle:
                logger.info("RESULT %s", line.rstrip("\n"))
    logger.info("COMPLETE run_id=%s output_dir=%s", args.run_id, output_dir)


if __name__ == "__main__":
    main()
