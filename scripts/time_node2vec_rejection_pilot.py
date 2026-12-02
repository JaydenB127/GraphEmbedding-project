"""Measure one lightweight Node2Vec config using rejection sampling."""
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


def measured_stage(logger, process, stage, callback):
    peak = [process.memory_info().rss]
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.2):
            try:
                rss = process.memory_info().rss
                for child in process.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                peak[0] = max(peak[0], rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                return

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    start = time.perf_counter()
    try:
        result = callback()
    finally:
        seconds = time.perf_counter() - start
        try:
            rss = process.memory_info().rss + sum(
                child.memory_info().rss for child in process.children(recursive=True)
                if child.is_running())
            peak[0] = max(peak[0], rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        stop.set()
        monitor_thread.join()
    logger.info("MEASURED stage=%s wall_seconds=%.3f peak_process_tree_gb=%.3f",
                stage, seconds, peak[0] / (1024 ** 3))
    return result, seconds, peak[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--log-file", required=True)
    parser.add_argument("--result-file", required=True)
    args = parser.parse_args()

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(args.log_file, mode="x", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.handlers[:] = [console, file_handler]
    logging.getLogger("gensim").setLevel(logging.INFO)
    logger = logging.getLogger("node2vec_rejection_pilot")
    workers = min(8, max(2, (os.cpu_count() or 1) // 2))
    logger.info("START model=node2vec dataset=pyg_blogcatalog p=0.25 q=0.25 num_walks=10 epochs=1 walk_length=40 window=10 dim=128 rejection_sampling=True walk_workers=2 word2vec_workers=%d",
                workers)
    process = psutil.Process(os.getpid())
    (graph, nodes, labels), load_seconds, load_peak = measured_stage(
        logger, process, "graph_load_cache_only",
        lambda: load_dataset("pyg_blogcatalog", download=False))
    walker = RandomWalker(graph, p=0.25, q=0.25, use_rejection_sampling=True)
    _, alias_seconds, alias_peak = measured_stage(
        logger, process, "rejection_alias_node_preprocessing",
        walker.preprocess_transition_probs)
    walks, walk_seconds, walk_peak = measured_stage(
        logger, process, "rejection_walk_generation",
        lambda: walker.simulate_walks(num_walks=10, walk_length=40,
                                      workers=2, verbose=0, seed=0))
    model, training_seconds, training_peak = measured_stage(
        logger, process, "word2vec_training",
        lambda: Word2Vec(sentences=walks, min_count=0, vector_size=128,
                         sg=1, hs=0, workers=workers, seed=0,
                         window=10, epochs=1))

    config_total = alias_seconds + walk_seconds + training_seconds
    grid_projection = load_seconds + 9 * config_total
    with Path(args.result_file).open("x", encoding="utf-8") as handle:
        handle.write("model=node2vec; sampler=rejection_sampling; dataset=pyg_blogcatalog; p=0.25; q=0.25; num_walks=10; walk_length=40; window=10; dim=128; epochs=1\n")
        handle.write("MEASURED graph-load wall seconds: {:.3f}\n".format(load_seconds))
        handle.write("MEASURED alias-node preprocessing wall seconds: {:.3f}\n".format(alias_seconds))
        handle.write("MEASURED walk-generation wall seconds: {:.3f}\n".format(walk_seconds))
        handle.write("MEASURED Word2Vec wall seconds: {:.3f}\n".format(training_seconds))
        handle.write("MEASURED peak process-tree RSS GB: graph_load={:.3f}; alias_preprocessing={:.3f}; walks={:.3f}; training={:.3f}\n".format(
            load_peak / (1024 ** 3), alias_peak / (1024 ** 3),
            walk_peak / (1024 ** 3), training_peak / (1024 ** 3)))
        handle.write("MEASURED one-config wall seconds (excluding shared graph load): {:.3f}\n".format(config_total))
        handle.write("PROJECTED nine-config grid wall seconds (one shared graph load + 9 x measured config stages): {:.3f}\n".format(grid_projection))
    logger.info("PROJECTED 9-point grid wall_seconds=%.3f (one graph load + 9 x measured alias/walk/Word2Vec stages)", grid_projection)
    logger.info("TIMING RESULT saved=%s", args.result_file)
    del model, walks, walker, graph, nodes, labels


if __name__ == "__main__":
    main()
