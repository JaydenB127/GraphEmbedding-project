"""Time one Facebook Node2Vec rejection-sampling tuning config."""
from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from pathlib import Path

import psutil
from gensim.models import Word2Vec

from ge.datasets import dataset_stats, load_dataset
from ge.walker import RandomWalker


def measure(logger, process, stage, callback):
    peak = [0]
    stop = threading.Event()

    def sample():
        try:
            rss = process.memory_info().rss
            for child in process.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            peak[0] = max(peak[0], rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    def monitor():
        while not stop.wait(0.2):
            sample()

    sample()
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    started = time.perf_counter()
    try:
        result = callback()
    finally:
        seconds = time.perf_counter() - started
        sample()
        stop.set()
        thread.join()
    logger.info("MEASURED stage=%s wall_seconds=%.3f peak_process_tree_gb=%.3f",
                stage, seconds, peak[0] / (1024 ** 3))
    return result, seconds, peak[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    logs = results / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / ("node2vec_rejection_sampling_facebook_grid_pilot_num_walks10_epochs1_" + args.run_id + ".log")
    result_path = results / ("node2vec_rejection_sampling_facebook_grid_pilot_num_walks10_epochs1_" + args.run_id + ".txt")

    logging.basicConfig(level=logging.INFO, handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_path, mode="x", encoding="utf-8")],
        format="%(asctime)s %(levelname)s %(message)s", force=True)
    logger = logging.getLogger("facebook_node2vec_grid_pilot")
    workers = min(8, max(2, (os.cpu_count() or 1) // 2))
    logger.info("START model=node2vec sampler=rejection_sampling dataset=facebook p=1 q=4 num_walks=10 epochs=1 walk_length=40 window=10 dim=128 walk_workers=2 word2vec_workers=%d",
                workers)

    stats_rows = []
    for dataset in ("lastfm_asia", "facebook"):
        graph, nodes, labels = load_dataset(dataset, download=False)
        stats = dataset_stats(graph, labels)
        stats.update({"dataset": dataset, "label_values_are_integers": all(
            isinstance(value, int) for value in labels.values()),
            "is_directed": graph.is_directed()})
        stats_rows.append(stats)
        logger.info("OBSERVED DATASET STATS dataset=%s nodes=%d edges=%d classes=%d self_loops=%d directed=%s integer_labels=%s",
                    dataset, stats["nodes"], stats["edges"], stats["classes"],
                    stats["self_loops"], stats["is_directed"],
                    stats["label_values_are_integers"])
        del graph, nodes, labels

    process = psutil.Process(os.getpid())
    (graph, nodes, labels), load_s, load_peak = measure(
        logger, process, "facebook_graph_load_cache_only",
        lambda: load_dataset("facebook", download=False))
    walker = RandomWalker(graph, p=1.0, q=4.0, use_rejection_sampling=True)
    _, alias_s, alias_peak = measure(
        logger, process, "alias_node_preprocessing_no_per_edge_tables",
        walker.preprocess_transition_probs)
    walks, walk_s, walk_peak = measure(
        logger, process, "walk_generation",
        lambda: walker.simulate_walks(num_walks=10, walk_length=40,
                                      workers=2, verbose=0, seed=0))
    model, train_s, train_peak = measure(
        logger, process, "word2vec_training",
        lambda: Word2Vec(sentences=walks, min_count=0, vector_size=128,
                         sg=1, hs=0, workers=workers, seed=0,
                         window=10, epochs=1))
    config_seconds = alias_s + walk_s + train_s
    projected_grid = load_s + 4 * config_seconds
    with result_path.open("x", encoding="utf-8") as handle:
        handle.write("Dataset loader observations (all local Musae files; no downloads)\n")
        handle.write("dataset | nodes | edges after undirecting/deduplication and removing self-loops | classes | self-loops | directed | integer labels\n")
        for row in stats_rows:
            handle.write("{} | {} | {} | {} | {} | {} | {}\n".format(
                row["dataset"], row["nodes"], row["edges"], row["classes"],
                row["self_loops"], row["is_directed"], row["label_values_are_integers"]))
        handle.write("\nPilot config: model=node2vec; sampler=rejection_sampling; dataset=facebook; p=1; q=4; num_walks=10; walk_length=40; window=10; dim=128; epochs=1\n")
        handle.write("MEASURED graph load: {:.3f}s; peak RSS {:.3f} GB\n".format(load_s, load_peak / (1024 ** 3)))
        handle.write("MEASURED alias-node preprocessing: {:.3f}s; peak RSS {:.3f} GB\n".format(alias_s, alias_peak / (1024 ** 3)))
        handle.write("MEASURED walks: {:.3f}s; peak RSS {:.3f} GB\n".format(walk_s, walk_peak / (1024 ** 3)))
        handle.write("MEASURED Word2Vec: {:.3f}s; peak RSS {:.3f} GB\n".format(train_s, train_peak / (1024 ** 3)))
        handle.write("PROJECTED four-point grid {{1,4}}x{{1,4}}: {:.3f}s (one graph load + four times measured alias/walk/Word2Vec stages)\n".format(projected_grid))
    logger.info("PROJECTED four-point Facebook grid wall_seconds=%.3f", projected_grid)
    logger.info("TIMING REPORT saved=%s", result_path)
    del model, walks, walker, graph, nodes, labels


if __name__ == "__main__":
    main()
