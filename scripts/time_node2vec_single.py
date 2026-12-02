"""Measure one complete full-config Node2Vec run, including alias tables."""
from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from pathlib import Path

import psutil
from gensim.models import Word2Vec

from ge.datasets import load_dataset
from ge.walker import RandomWalker


def measured_stage(logger, process, name, callback):
    peak = [process.memory_info().rss]
    stop = threading.Event()

    def sample_memory():
        while not stop.wait(0.2):
            try:
                peak[0] = max(peak[0], process.memory_info().rss)
            except psutil.Error:
                return

    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()
    start = time.perf_counter()
    try:
        result = callback()
    finally:
        elapsed = time.perf_counter() - start
        try:
            peak[0] = max(peak[0], process.memory_info().rss)
        except psutil.Error:
            pass
        stop.set()
        monitor.join()
    logger.info("MEASURED stage=%s wall_seconds=%.3f peak_rss_gb=%.3f",
                name, elapsed, peak[0] / (1024 ** 3))
    return result, elapsed, peak[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--log-file", required=True)
    parser.add_argument("--result-file", required=True)
    args = parser.parse_args()

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(args.log_file, mode="x", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.handlers[:] = [console, file_handler]
    logging.getLogger("gensim").setLevel(logging.INFO)
    logger.info("Run id=%s model=node2vec dataset=pyg_blogcatalog p=1 q=1 num_walks=20 walk_length=40 window=10 dim=128 epochs=5 workers=%d",
                args.run_id, min(8, max(2, (os.cpu_count() or 1) // 2)))

    process = psutil.Process(os.getpid())
    (graph, nodes, labels), load_seconds, load_peak = measured_stage(
        logger, process, "graph_load",
        lambda: load_dataset("pyg_blogcatalog", download=False))
    walker = RandomWalker(graph, p=1.0, q=1.0)
    _, alias_seconds, alias_peak = measured_stage(
        logger, process, "alias_preprocessing", walker.preprocess_transition_probs)
    workers = min(8, max(2, (os.cpu_count() or 1) // 2))
    walks, walk_seconds, walk_peak = measured_stage(
        logger, process, "walk_generation",
        lambda: walker.simulate_walks(num_walks=20, walk_length=40,
                                      workers=2, verbose=0, seed=0))
    model, training_seconds, training_peak = measured_stage(
        logger, process, "word2vec_training",
        lambda: Word2Vec(sentences=walks, min_count=0, vector_size=128,
                         sg=1, hs=0, workers=workers, seed=0,
                         window=10, epochs=5))
    total_seconds = load_seconds + alias_seconds + walk_seconds + training_seconds
    grid_projection = load_seconds + 25 * (alias_seconds + walk_seconds + training_seconds)
    result_path = Path(args.result_file)
    with result_path.open("x", encoding="utf-8") as handle:
        handle.write("model=node2vec; dataset=pyg_blogcatalog; p=1; q=1; num_walks=20; walk_length=40; window=10; dim=128; epochs=5\n")
        handle.write("MEASURED one-config total wall seconds (graph load + alias + walks + Word2Vec): {:.3f}\n".format(total_seconds))
        handle.write("MEASURED alias preprocessing seconds: {:.3f}\n".format(alias_seconds))
        handle.write("MEASURED walk generation seconds: {:.3f}\n".format(walk_seconds))
        handle.write("MEASURED Word2Vec training seconds: {:.3f}\n".format(training_seconds))
        handle.write("MEASURED peak RSS GB: graph_load={:.3f}; alias_preprocessing={:.3f}; walks={:.3f}; Word2Vec={:.3f}\n".format(
            load_peak / (1024 ** 3), alias_peak / (1024 ** 3),
            walk_peak / (1024 ** 3), training_peak / (1024 ** 3)))
        handle.write("PROJECTED full 25-point grid seconds (one graph load + 25 x measured alias/walk/Word2Vec stages): {:.3f}\n".format(grid_projection))
    logger.info("PROJECTED full 25-point grid wall_seconds=%.3f (one graph load + 25 x measured alias/walk/Word2Vec stages)",
                grid_projection)
    logger.info("Timing result saved to %s", result_path)
    del model, walks, walker, graph, nodes, labels


if __name__ == "__main__":
    main()
