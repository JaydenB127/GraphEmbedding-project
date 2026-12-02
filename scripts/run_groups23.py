"""Resumable objective-ablation and node2vec tuning runner.

The normal mode runs the complete requested experiment. Use a unique --run-id
to start; reuse it after an interruption to resume completed stages. The smoke
mode is intentionally isolated from real result/embedding outputs.
"""
from __future__ import annotations

import argparse
import atexit
import csv
import gc
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from ge.datasets import load_dataset
from ge.evaluate import community_detection, link_prediction, node_classification
from ge.walker import RandomWalker


DATASET_ORDER = ("lastfm_asia", "facebook", "pyg_blogcatalog")
SEEDS = (0, 1, 2)
GRID = (0.25, 1.0, 4.0)
MAIN = {"num_walks": 20, "epochs": 5, "walk_length": 40,
        "window": 10, "dim": 128}
TUNING = {"num_walks": 10, "epochs": 1, "walk_length": 40,
          "window": 10, "dim": 128}
RATIOS = (0.1, 0.5, 0.9)
WALK_WORKERS = 2
WORD2VEC_WORKERS = 4
TUNING_SPLITS = (101, 202, 303)
# Approximate full-config fit seconds from prior run logs / user-provided timing
# anchors. They drive projections only; measured timings are collected below.
FULL_FIT_SECONDS = {"lastfm_asia": 40.0, "facebook": 315.0,
                    "pyg_blogcatalog": 155.0}
TUNE_TO_FULL_FACTOR = 0.10
LOCK_PATH = None
LOCK_OWNER = None
LOCK_HEARTBEAT_STOP = None
LOCK_HEARTBEAT_THREAD = None
LOCK_STALE_SECONDS = 20


class StageTimer:
    def __init__(self, logger, dataset, model, stage, config, rows):
        self.logger, self.dataset, self.model = logger, dataset, model
        self.stage, self.config, self.rows = stage, config, rows
        self.process = psutil.Process(os.getpid())
        self.peak = 0
        self.stop = threading.Event()

    def _sample(self):
        total = 0
        try:
            total = self.process.memory_info().rss + sum(
                child.memory_info().rss for child in self.process.children(recursive=True)
                if child.is_running())
        except (psutil.Error, OSError):
            try:
                total = self.process.memory_info().rss
            except psutil.Error:
                pass
        self.peak = max(self.peak, total)

    def __enter__(self):
        self.started = time.perf_counter()
        self._sample()

        def watch():
            while not self.stop.wait(0.2):
                self._sample()

        self.thread = threading.Thread(target=watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        self._sample()
        elapsed = time.perf_counter() - self.started
        row = {"dataset": self.dataset, "model": self.model,
               "stage": self.stage, "wall_seconds": elapsed,
               "peak_rss_gb": self.peak / (1024 ** 3)}
        row.update(self.config)
        self.rows.append(row)
        self.logger.info(
            "MEASURED dataset=%s model=%s stage=%s wall_seconds=%.3f peak_rss_gb=%.3f config=%s",
            self.dataset, self.model, self.stage, elapsed,
            self.peak / (1024 ** 3), self.config)


def _logger(path):
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(console)
    root.addHandler(file_handler)
    logging.getLogger("gensim").setLevel(logging.INFO)
    return logging.getLogger("groups23")


def _pid_is_alive(pid):
    if pid == os.getpid():
        return True
    try:
        return psutil.pid_exists(pid)
    except psutil.Error:
        return False


def _acquire_lock(path, run_id):
    global LOCK_PATH, LOCK_OWNER, LOCK_HEARTBEAT_STOP, LOCK_HEARTBEAT_THREAD
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"pid": os.getpid(), "run_id": run_id,
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "heartbeat_epoch": time.time()}
    for _ in range(2):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle)
                handle.flush()
                os.fsync(handle.fileno())
            LOCK_PATH, LOCK_OWNER = path, record
            LOCK_HEARTBEAT_STOP = threading.Event()

            def heartbeat():
                while not LOCK_HEARTBEAT_STOP.wait(2.0):
                    try:
                        current = json.loads(path.read_text(encoding="utf-8"))
                        if (current.get("pid"), current.get("run_id")) != (record["pid"], run_id):
                            return
                        current["heartbeat_epoch"] = time.time()
                        _atomic_json(path, current)
                    except (OSError, ValueError):
                        return

            LOCK_HEARTBEAT_THREAD = threading.Thread(target=heartbeat, daemon=True)
            LOCK_HEARTBEAT_THREAD.start()
            atexit.register(_release_lock)
            return
        except FileExistsError:
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                existing = {"pid": -1, "run_id": "unknown"}
            age = time.time() - float(existing.get("heartbeat_epoch", 0.0))
            if _pid_is_alive(int(existing.get("pid", -1))) or age < LOCK_STALE_SECONDS:
                raise RuntimeError("Another groups23 runner is active: pid=%s run_id=%s lock=%s" %
                                   (existing.get("pid"), existing.get("run_id"), path))
            path.unlink(missing_ok=True)
    raise RuntimeError("Could not acquire groups23 lock: %s" % path)


def _release_lock():
    if LOCK_HEARTBEAT_STOP is not None:
        LOCK_HEARTBEAT_STOP.set()
    if LOCK_HEARTBEAT_THREAD is not None and LOCK_HEARTBEAT_THREAD.is_alive():
        LOCK_HEARTBEAT_THREAD.join(timeout=3.0)
    if LOCK_PATH is None:
        return
    try:
        current = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        if (current.get("pid"), current.get("run_id")) == (
                LOCK_OWNER.get("pid"), LOCK_OWNER.get("run_id")):
            LOCK_PATH.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent),
                                     delete=False, suffix=".tmp") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
        temp = Path(handle.name)
    os.replace(str(temp), str(path))


def _write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="",
                                     dir=str(path.parent), delete=False,
                                     suffix=".tmp") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
        temp = Path(handle.name)
    os.replace(str(temp), str(path))


def _safe_token(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "", str(value))


def _validate_task_suffix(task):
    fixed = {"full", "tune_class", "tune_link_split700", "final_class"}
    if task not in fixed and not re.fullmatch(r"(?:objective|final)_link_split\d+", task):
        raise ValueError("Unsupported _task<T> value: %s" % task)


def _float_token(value):
    return str(value).replace(".", "p")


def _walker_sha256():
    source = Path(__file__).resolve().parents[1] / "ge" / "walker.py"
    return hashlib.sha256(source.read_bytes()).hexdigest()


def _full_config(graph, dataset, model, sampler, p, q, hs, negative,
                 config, seed, task, held_out_edge_hash=None):
    return {
        "dataset": dataset, "model": model, "sampler_version": sampler,
        "walk_length": int(config["walk_length"]), "window": int(config["window"]),
        "dim": int(config["dim"]), "num_walks": int(config["num_walks"]),
        "epochs": int(config["epochs"]), "hs": int(hs), "negative": int(negative),
        "p": None if p is None else float(p), "q": None if q is None else float(q),
        "walk_workers": int(WALK_WORKERS),
        "word2vec_workers": int(WORD2VEC_WORKERS),
        "seed": int(seed), "node_count": int(graph.number_of_nodes()),
        "edge_count": int(graph.number_of_edges()),
        "walker_sha256": _walker_sha256(), "task": task,
        "held_out_edge_list_sha256": held_out_edge_hash,
        "graph_sha256": _graph_signature(graph),
    }


def _config_fingerprint(full_config):
    payload = json.dumps(full_config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _filename_config(dataset, model, sampler, p, q, hs, negative,
                     config, seed, task):
    _validate_task_suffix(task)
    return {"dataset": dataset, "model": model, "sampler_version": sampler,
            "walk_length": int(config["walk_length"]), "window": int(config["window"]),
            "dim": int(config["dim"]), "num_walks": int(config["num_walks"]),
            "epochs": int(config["epochs"]), "hs": int(hs), "negative": int(negative),
            "p": None if p is None else float(p), "q": None if q is None else float(q),
            "walk_workers": int(WALK_WORKERS),
            "word2vec_workers": int(WORD2VEC_WORKERS),
            "seed": int(seed), "walker_sha256": _walker_sha256(), "task": task}


def _embedding_path(embeddings_dir, dataset, model, sampler, p, q, hs,
                    negative, config, seed, task="full", graph=None,
                    held_out_edge_hash=None):
    fingerprint = _config_fingerprint(_filename_config(
        dataset, model, sampler, p, q, hs, negative, config, seed, task))
    filename = (
        "{dataset}_{model}_sampler{sampler}_p{p}_q{q}_hs{hs}_negative{negative}_"
        "num_walks{walks}_epochs{epochs}_seed{seed}_task{task}_cfg{cfg}.npz"
    ).format(dataset=dataset, model=model, sampler=sampler,
             p="na" if p is None else _float_token(p),
             q="na" if q is None else _float_token(q), hs=hs,
             negative=negative, walks=config["num_walks"],
             epochs=config["epochs"], seed=seed, task=_safe_token(task),
             cfg=fingerprint)
    return embeddings_dir / filename


def _graph_signature(graph):
    # Preserve the stable NetworkX iteration order to avoid sorting millions of
    # edges for each independent config, while still detecting graph changes.
    stamp = graph.graph.get("_groups23_graph_signature")
    if stamp and stamp[:2] == (graph.number_of_nodes(), graph.number_of_edges()):
        return stamp[2]
    edges = list(graph.edges())
    payload = json.dumps({"nodes": list(graph.nodes()), "edges": edges},
                         separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    graph.graph["_groups23_graph_signature"] = (
        graph.number_of_nodes(), graph.number_of_edges(), digest)
    return digest


def _held_out_edges(graph, seed, test_frac=0.1):
    edges = list(graph.edges())
    rng = np.random.RandomState(seed)
    rng.shuffle(edges)
    count = max(1, int(round(test_frac * len(edges))))
    return edges[:count]


def _held_out_edge_hash(graph, seed, test_frac=0.1):
    cache = graph.graph.setdefault("_groups23_heldout_hashes", {})
    cache_key = (int(seed), float(test_frac), graph.number_of_nodes(), graph.number_of_edges())
    if cache_key in cache:
        return cache[cache_key]
    held_out = _held_out_edges(graph, seed, test_frac)
    canonical = sorted((str(u), str(v)) if str(u) <= str(v) else (str(v), str(u))
                       for u, v in held_out)
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    cache[cache_key] = digest
    return digest


def _save_embedding(path, graph, embeddings, dataset, model, sampler, p, q,
                    hs, negative, config, seed, task, held_out_edge_hash=None):
    if path.exists():
        return
    nodes = list(graph.nodes())
    vectors = np.stack([embeddings[node] for node in nodes]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = _full_config(graph, dataset, model, sampler, p, q, hs,
                            negative, config, seed, task, held_out_edge_hash)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False,
                                     prefix=".emb_", suffix=".tmp.npz") as temp:
        temp_path = Path(temp.name)
        np.savez_compressed(
            temp, node_ids=np.asarray(nodes), embeddings=vectors,
            dataset=np.asarray(dataset), model=np.asarray(model),
            sampler=np.asarray(sampler), sampler_version=np.asarray(sampler),
            p=np.asarray(np.nan if p is None else p),
            q=np.asarray(np.nan if q is None else q), hs=np.asarray(hs),
            negative=np.asarray(negative), num_walks=np.asarray(config["num_walks"]),
            epochs=np.asarray(config["epochs"]), walk_length=np.asarray(config["walk_length"]),
            window=np.asarray(config["window"]), dim=np.asarray(config["dim"]),
            seed=np.asarray(seed), task=np.asarray(task),
            node_count=np.asarray(graph.number_of_nodes()),
            edge_count=np.asarray(graph.number_of_edges()),
            walker_sha256=np.asarray(metadata["walker_sha256"]),
            held_out_edge_list_sha256=np.asarray(held_out_edge_hash or ""),
            graph_sha256=np.asarray(metadata["graph_sha256"]),
            full_config_json=np.asarray(json.dumps(metadata, sort_keys=True)))
    os.replace(str(temp_path), str(path))


def _load_embedding(path, graph, dataset, model, sampler, p, q, hs,
                    negative, config, seed, task, held_out_edge_hash=None):
    if not path.is_file():
        return None
    expected = _full_config(graph, dataset, model, sampler, p, q, hs,
                            negative, config, seed, task, held_out_edge_hash)
    with np.load(path, allow_pickle=False) as saved:
        try:
            stored = json.loads(str(saved["full_config_json"].item()))
        except (KeyError, ValueError, json.JSONDecodeError):
            return None
        if stored != expected:
            return None
        nodes = saved["node_ids"].tolist()
        if nodes != list(graph.nodes()):
            raise ValueError("Resume embedding node order mismatch: %s" % path)
        matrix = saved["embeddings"].copy()
    return {node: matrix[index] for index, node in enumerate(nodes)}


def _fit(graph, dataset, model_label, sampler, p, q, hs, negative,
         config, seed, task, logger, timing_rows, embeddings_dir,
         held_out_edge_hash=None):
    path = _embedding_path(embeddings_dir, dataset, model_label, sampler,
                           p, q, hs, negative, config, seed, task,
                           graph, held_out_edge_hash)
    cached = _load_embedding(path, graph, dataset, model_label, sampler,
                              p, q, hs, negative, config, seed, task,
                              held_out_edge_hash)
    if cached is not None:
        logger.info("RESUME embedding_cache_hit path=%s", path)
        return cached
    if path.exists():
        stale = path.with_name(path.stem + ".config_mismatch_" + str(int(time.time())) + path.suffix)
        os.replace(str(path), str(stale))
        logger.warning("CACHE_CONFIG_MISMATCH moved_old=%s and retraining for current full config", stale)
    else:
        logger.info("EMBEDDING_CACHE_MISS dataset=%s model=%s task=%s config=%s",
                    dataset, model_label, task, _config_fingerprint(
                        _full_config(graph, dataset, model_label, sampler, p, q, hs,
                                     negative, config, seed, task, held_out_edge_hash)))
    if sampler == "rejection_v2":
        walker = RandomWalker(graph, p=p, q=q, use_rejection_sampling=True)
        with StageTimer(logger, dataset, model_label, "alias_preprocessing",
                        {"p": p, "q": q, "hs": hs, "negative": negative,
                         "num_walks": config["num_walks"], "epochs": config["epochs"]}, timing_rows):
            walker.preprocess_transition_probs()
    else:
        walker = RandomWalker(graph, p=1, q=1)
    with StageTimer(logger, dataset, model_label, "walks",
                    {"p": p, "q": q, "hs": hs, "negative": negative,
                     "num_walks": config["num_walks"], "epochs": config["epochs"]}, timing_rows):
        walks = walker.simulate_walks(config["num_walks"], config["walk_length"],
                                      workers=WALK_WORKERS, seed=seed)
    with StageTimer(logger, dataset, model_label, "word2vec",
                    {"p": p, "q": q, "hs": hs, "negative": negative,
                     "num_walks": config["num_walks"], "epochs": config["epochs"],
                     "word2vec_workers": WORD2VEC_WORKERS}, timing_rows):
        model = Word2Vec(sentences=walks, min_count=0, vector_size=config["dim"],
                         sg=1, hs=hs, negative=negative, workers=WORD2VEC_WORKERS,
                         seed=seed, window=config["window"], epochs=config["epochs"])
    embeddings = {node: model.wv[node] for node in graph.nodes()}
    _save_embedding(path, graph, embeddings, dataset, model_label, sampler,
                    p, q, hs, negative, config, seed, task, held_out_edge_hash)
    del model, walks, walker
    gc.collect()
    return embeddings


def _node_validation(embeddings, labels, train_ratio, split_seed):
    nodes = [node for node in embeddings if node in labels]
    x = np.asarray([embeddings[node] for node in nodes], dtype=float)
    y = np.asarray([labels[node] for node in nodes])
    rng = np.random.RandomState(split_seed)
    order = rng.permutation(len(nodes))
    count = min(max(int(train_ratio * len(nodes)), 1), len(nodes) - 1)
    train, test = order[:count], order[count:]
    classifier = LogisticRegression(max_iter=1000, random_state=split_seed)
    classifier.fit(x[train], y[train])
    predicted = classifier.predict(x[test])
    return {"micro_f1": float(f1_score(y[test], predicted, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(y[test], predicted, average="macro", zero_division=0))}


def _atomic_state(path, state):
    _atomic_json(path, state)


def _estimate(dataset, allow_lp_tuning=True):
    full = FULL_FIT_SECONDS[dataset]
    main_fits = 18 * full  # objective runs + final model/LP retrains
    tuning_fits = 27 * full * TUNE_TO_FULL_FACTOR
    lp_tuning_fits = 27 * full * TUNE_TO_FULL_FACTOR
    lp_tuning = allow_lp_tuning and lp_tuning_fits < 3600
    total = main_fits + tuning_fits + (lp_tuning_fits if lp_tuning else 0)
    return {"full_fit_s": full, "main_projected_s": main_fits,
            "classification_tuning_projected_s": tuning_fits,
            "link_tuning_projected_s": lp_tuning_fits,
            "link_tuning_included": lp_tuning,
            "total_projected_s": total}


def _format_duration(seconds):
    return "%.1f min" % (seconds / 60.0)


def _aggregate_tuning(rows, metrics):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["p"], row["q"]), []).append(row)
    summary = []
    for (p, q), group in sorted(grouped.items()):
        item = {"p": p, "q": q, "dataset": group[0]["dataset"],
                "task": group[0]["task"], "seeds": len(group),
                "num_walks": group[0]["num_walks"], "epochs": group[0]["epochs"],
                "hs": group[0]["hs"], "negative": group[0]["negative"],
                "sampler": group[0]["sampler"]}
        if "validation_splits" in group[0]:
            item["validation_splits_per_embedding_seed"] = group[0]["validation_splits"]
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            item[metric + "_mean_across_seeds"] = float(np.mean(values))
            item[metric + "_std_across_seeds"] = float(np.std(values))
        summary.append(item)
    return summary


def _metadata_matches(path, full_config):
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as saved:
            stored = json.loads(str(saved["full_config_json"].item()))
        return stored == full_config
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _metadata_matches_core(path, core_config):
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as saved:
            stored = json.loads(str(saved["full_config_json"].item()))
        return all(stored.get(key) == value for key, value in core_config.items())
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _plan_line(dataset, stage, graph, model, sampler, p, q, hs, negative,
               config, seed, task, embeddings_dir, held_out_edge_hash=None,
               conditional=False):
    core_config = _filename_config(dataset, model, sampler, p, q, hs,
                                   negative, config, seed, task)
    path = _embedding_path(embeddings_dir, dataset, model, sampler, p, q,
                           hs, negative, config, seed, task, graph,
                           held_out_edge_hash)
    return {
        "dataset": dataset, "stage": stage, "model_label": model,
        "sampler": sampler, "p": "na" if p is None else p,
        "q": "na" if q is None else q, "hs": hs, "negative": negative,
        "num_walks": config["num_walks"], "epochs": config["epochs"],
        "seed": seed, "word2vec_workers": WORD2VEC_WORKERS,
        "output_filename": str(path),
        "already_exists": path.is_file(),
        "metadata_matches_current_config": _metadata_matches_core(path, core_config),
        "conditional": conditional,
    }


def _plan_all(args, repo):
    output = repo / "results" / "logs" / ("groups23_plan_" + args.run_id + ".txt")
    if output.exists():
        raise FileExistsError("Refusing to overwrite plan output: %s" % output)
    embeddings_dir = repo / "results" / "embeddings"
    rows = []
    for dataset in args.datasets:
        estimate = _estimate(dataset)
        objectives = [
            ("deepwalk_original", "standardwalk_v1", None, None, 1, 0),
            ("deepwalk_unified", "standardwalk_v1", 1.0, 1.0, 0, 5),
        ]
        for model, sampler, p, q, hs, negative in objectives:
            for seed in SEEDS:
                rows.append(_plan_line(dataset, "objective_full_and_nc", None,
                                       model, sampler, p, q, hs, negative,
                                       MAIN, seed, "full", embeddings_dir))
                rows.append(_plan_line(dataset, "objective_link_prediction_retrain",
                                       None, model, sampler, p, q, hs,
                                       negative, MAIN, seed,
                                       "objective_link_split%d" % seed,
                                       embeddings_dir,
                                       "heldout-hash-resolved-at-run"))
        for p in GRID:
            for q in GRID:
                unified = p == 1.0 and q == 1.0
                model = "deepwalk_unified" if unified else "node2vec_tuning"
                sampler = "standardwalk_v1" if unified else "rejection_v2"
                for seed in SEEDS:
                    rows.append(_plan_line(dataset, "node2vec_classification_tuning",
                                           None, model, sampler, p, q, 0, 5,
                                           TUNING, seed, "tune_class",
                                           embeddings_dir))
                    if estimate["link_tuning_included"]:
                        rows.append(_plan_line(
                            dataset, "node2vec_link_tuning_validation",
                            None, "deepwalk_unified" if unified else "node2vec_link_tuning",
                            "standardwalk_v1" if unified else "rejection_v2",
                            p, q, 0, 5, TUNING, seed, "tune_link_split700",
                            embeddings_dir, "heldout-hash-resolved-at-run"))
                for seed in SEEDS:
                    final_model = "deepwalk_unified" if unified else "node2vec_final"
                    final_sampler = "standardwalk_v1" if unified else "rejection_v2"
                    class_task = "full" if unified else "final_class"
                    rows.append(_plan_line(dataset, "final_classification_and_community_if_selected",
                                           None, final_model, final_sampler,
                                           p, q, 0, 5, MAIN, seed, class_task,
                                           embeddings_dir, conditional=True))
                    rows.append(_plan_line(dataset, "final_link_prediction_if_selected",
                                           None,
                                           "deepwalk_unified" if unified else "node2vec_final_lp",
                                           "standardwalk_v1" if unified else "rejection_v2",
                                           p, q, 0, 5, MAIN, seed,
                                           "final_link_split%d" % seed,
                                           embeddings_dir,
                                           "heldout-hash-resolved-at-run",
                                           conditional=True))
    headings = ("dataset", "stage", "model_label", "sampler", "p", "q", "hs",
                "negative", "num_walks", "epochs", "seed", "word2vec_workers",
                "output_filename", "already_exists",
                "metadata_matches_current_config", "conditional")
    lines = ["\t".join(headings)]
    lines.extend("\t".join(str(row[key]) for key in headings) for row in rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(lines) + "\n")
    for line in lines:
        print(line)
    print("PLAN_SAVED=%s" % output)
    print("PLAN_JOBS=%d" % len(rows))
    return 0


def _run_smoke(root, logger, seconds):
    if seconds < 0:
        raise ValueError("Smoke maximum duration must not be negative")
    dataset = "lastfm_asia"
    started = time.perf_counter()
    logger.info("SMOKE_START dataset=%s mode=tiny_walk_training requested_seconds=%d no_embedding_saved=true",
                dataset, seconds)
    graph, _, _ = load_dataset(dataset, download=False)
    logger.info("SMOKE_DATASET dataset=%s nodes=%d edges=%d source=local_cache_only",
                dataset, graph.number_of_nodes(), graph.number_of_edges())
    walker = RandomWalker(graph, p=1.0, q=1.0, use_rejection_sampling=True)
    walker.preprocess_transition_probs()
    walks = walker.simulate_walks(1, 5, workers=1, seed=12345)
    Word2Vec(sentences=walks, min_count=0, vector_size=8, sg=1,
             hs=0, negative=1, workers=1, seed=12345, window=2, epochs=1)
    logger.info("SMOKE_TINY_FIT_COMPLETED dataset=%s sampler=rejection_v2 num_walks=1 epochs=1 hs=0 negative=1",
                dataset)
    elapsed = time.perf_counter() - started
    if seconds and elapsed > seconds:
        raise TimeoutError("Smoke exceeded its maximum duration of %d seconds" % seconds)
    logger.info("SMOKE_COMPLETED elapsed_seconds=%.3f maximum_seconds=%d exited_after_work=true no_real_block_started=true",
                elapsed, seconds)


def _main_legacy_incomplete():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASET_ORDER,
                        default=list(DATASET_ORDER))
    parser.add_argument("--smoke-seconds", type=int, default=0,
                        help="Optional maximum duration for the tiny LastFM Asia smoke; it exits as soon as work completes.")
    parser.add_argument("--tiny", action="store_true",
                        help="Run every pipeline block on LastFM Asia with a compact end-to-end config.")
    parser.add_argument("--tiny-dim", type=int, default=8,
                        help="Tiny-run embedding dimension; change it to validate config-sensitive retraining.")
    parser.add_argument("--plan", action="store_true",
                        help="Print the full job and embedding cache plan; no Word2Vec training or output writes.")
    parser.add_argument("--test-lock-hold-seconds", type=int, default=0,
                        help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true",
                        help="Print per-dataset time projections without loading graphs.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id):
        parser.error("--run-id may contain only letters, digits, dot, underscore, and hyphen")

    repo = Path(__file__).resolve().parents[1]
    results = repo / "results"
    embeddings_dir = results / "embeddings"
    logs_dir = results / "logs"
    output_dir = results / ("groups23_" + args.run_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / ("groups23_" + args.run_id + ".log")
    logger = _logger(log_path)
    logger.info("START run_id=%s datasets=%s seeds=%s main=%s tuning=%s grid=%s walk_workers=%d word2vec_workers=%d sampler=rejection_v2 objectives=[(hs=1,negative=0),(hs=0,negative=5)]",
                args.run_id, args.datasets, SEEDS, MAIN, TUNING, GRID,
                WALK_WORKERS, WORD2VEC_WORKERS)

    if args.smoke_seconds:
        _run_smoke(repo, logger, args.smoke_seconds)
        return 0

    if args.dry_run:
        for dataset in args.datasets:
            estimate = _estimate(dataset)
            logger.info("PROJECTED dataset=%s block_seconds=%.1f block=%s",
                        dataset, estimate["total_projected_s"], estimate)
        return 0

    for dataset in args.datasets:
        estimate = _estimate(dataset)
        logger.info("PROJECTED dataset=%s block_minutes=%.1f full_fit_anchor_seconds=%.1f link_tuning_included=%s details=%s",
                    dataset, estimate["total_projected_s"] / 60.0,
                    estimate["full_fit_s"], estimate["link_tuning_included"], estimate)
        state_path = output_dir / (dataset + "_progress.json")
        csv_path = output_dir / (dataset + "_block.csv")
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"completed": [], "rows": []}
        completed = set(state["completed"])
        rows = list(state["rows"])
        timing_rows = list(state.get("timings", []))

        def run_step(key, operation):
            if key in completed:
                logger.info("RESUME skip_completed dataset=%s step=%s", dataset, key)
                return
            logger.info("STAGE_START dataset=%s step=%s", dataset, key)
            new_rows = operation()
            if new_rows:
                rows.extend(new_rows if isinstance(new_rows, list) else [new_rows])
            completed.add(key)
            state["completed"] = sorted(completed)
            state["rows"] = rows
            state["timings"] = timing_rows
            _atomic_state(state_path, state)
            _write_csv(csv_path, rows)
            logger.info("STAGE_CHECKPOINT dataset=%s step=%s csv=%s", dataset, key, csv_path)

        with StageTimer(logger, dataset, "dataset", "cache_only_graph_load", {}, timing_rows):
            graph, nodes, labels = load_dataset(dataset, download=False)
        logger.info("DATASET_READY dataset=%s nodes=%d edges=%d classes=%d source=local_cache_only",
                    dataset, graph.number_of_nodes(), graph.number_of_edges(),
                    len(set(labels.values())))

        objectives = [
            {"tag": "deepwalk_hs1_neg0", "model": "deepwalk",
             "sampler": "standardwalk", "p": None, "q": None, "hs": 1, "negative": 0},
            {"tag": "unified_deepwalk_node2vec11_hs0_neg5", "model": "deepwalk_node2vec_p1q1",
             "sampler": "standardwalk_pq1", "p": 1.0, "q": 1.0, "hs": 0, "negative": 5},
        ]

        for objective in objectives:
            tag = objective["tag"]
            for seed in SEEDS:
                key = "objective_%s_seed%d" % (tag, seed)

                def objective_stage(obj=objective, current_seed=seed):
                    model_label = obj["model"]
                    config = dict(MAIN)
                    vectors = _fit(graph, dataset, model_label, obj["sampler"],
                                   obj["p"], obj["q"], obj["hs"], obj["negative"],
                                   config, current_seed, "full", logger,
                                   timing_rows, embeddings_dir)
                    nc = node_classification(vectors, labels, RATIOS,
                                             n_runs=3, seed=current_seed)
                    rowset = []
                    for ratio in RATIOS:
                        rowset.append({"dataset": dataset, "stage": "objective_node_classification",
                                       "objective": obj["tag"], "model": model_label,
                                       "sampler": obj["sampler"], "p": obj["p"], "q": obj["q"],
                                       "hs": obj["hs"], "negative": obj["negative"],
                                       "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                                       "seed": current_seed, "ratio": ratio,
                                       **nc[ratio]})
                    def fit_masked(train_graph):
                        return _fit(train_graph, dataset, model_label + "_lp",
                                    obj["sampler"], obj["p"], obj["q"], obj["hs"],
                                    obj["negative"], config, current_seed,
                                    "linkprediction10_split%d" % current_seed,
                                    logger, timing_rows, embeddings_dir)
                    lp = link_prediction(graph, fit_masked, test_frac=0.1, seed=current_seed)
                    rowset.append({"dataset": dataset, "stage": "objective_link_prediction",
                                   "objective": obj["tag"], "model": model_label,
                                   "sampler": obj["sampler"], "p": obj["p"], "q": obj["q"],
                                   "hs": obj["hs"], "negative": obj["negative"],
                                   "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                                   "seed": current_seed, **lp})
                    return rowset

                run_step(key, objective_stage)

        tuning_rows = []
        classification_scores = {}
        for p in GRID:
            for q in GRID:
                config_key = (p, q)
                for seed in SEEDS:
                    key = "n2v_tune_class_p%s_q%s_seed%d" % (_float_token(p), _float_token(q), seed)

                    def tune_class(obj_p=p, obj_q=q, current_seed=seed):
                        vectors = _fit(graph, dataset, "node2vec_tuning", "rejection_v2",
                                       obj_p, obj_q, 0, 5, TUNING, current_seed,
                                       "validation_classification", logger,
                                       timing_rows, embeddings_dir)
                        vals = []
                        for split_seed in TUNING_SPLITS:
                            score = _node_validation(vectors, labels, 0.5, split_seed)
                            vals.append(score)
                        micro = float(np.mean([value["micro_f1"] for value in vals]))
                        macro = float(np.mean([value["macro_f1"] for value in vals]))
                        tuning_rows.append({"dataset": dataset, "task": "node_classification",
                                            "p": obj_p, "q": obj_q, "seed": current_seed,
                                            "validation_splits": len(TUNING_SPLITS),
                                            "num_walks": TUNING["num_walks"],
                                            "epochs": TUNING["epochs"], "hs": 0,
                                            "negative": 5, "sampler": "rejection_v2",
                                            "micro_f1_mean_over_splits": micro,
                                            "micro_f1_std_over_splits": float(np.std([value["micro_f1"] for value in vals])),
                                            "macro_f1_mean_over_splits": macro})
                        return []

                    run_step(key, tune_class)
                    saved_tune = [row for row in state["rows"] if row.get("stage") == "n2v_tuning_validation"]
                    # Rows are checkpointed below from tuning_rows; this lookup
                    # supports resuming after a partial tuning grid.
                    del saved_tune
                classification_scores[config_key] = []

        # Recreate all tuning results from each seed's cached embedding. The
        # embeddings are exact-config named caches; the metric CSV is rewritten
        # from this deterministic validation pass on a resume.
        tuning_rows = []
        for p in GRID:
            for q in GRID:
                for seed in SEEDS:
                    vectors_path = _embedding_path(embeddings_dir, dataset,
                                                   "node2vec_tuning", "rejection_v2",
                                                   p, q, 0, 5, TUNING, seed,
                                                   "validation_classification")
                    vectors = _load_embedding(vectors_path, graph, dataset,
                                              "node2vec_tuning", "rejection_v2",
                                              p, q, 0, 5, TUNING, seed,
                                              "validation_classification")
                    split_scores = [_node_validation(vectors, labels, 0.5, split_seed)
                                    for split_seed in TUNING_SPLITS]
                    row = {"dataset": dataset, "task": "node_classification",
                           "p": p, "q": q, "seed": seed,
                           "validation_splits": len(TUNING_SPLITS),
                           "num_walks": TUNING["num_walks"], "epochs": TUNING["epochs"],
                           "hs": 0, "negative": 5, "sampler": "rejection_v2",
                           "micro_f1_mean_over_splits": float(np.mean([x["micro_f1"] for x in split_scores])),
                           "micro_f1_std_over_splits": float(np.std([x["micro_f1"] for x in split_scores])),
                           "macro_f1_mean_over_splits": float(np.mean([x["macro_f1"] for x in split_scores]))}
                    tuning_rows.append(row)
                    classification_scores[(p, q)].append(row["micro_f1_mean_over_splits"])
        _write_csv(output_dir / (dataset + "_node2vec_classification_tuning.csv"), tuning_rows)
        _write_csv(output_dir / (dataset + "_node2vec_classification_tuning_summary.csv"),
                   _aggregate_tuning(tuning_rows, ("micro_f1_mean_over_splits", "macro_f1_mean_over_splits")))
        class_means = {pq: float(np.mean(values)) for pq, values in classification_scores.items()}
        best_class_pq = max(class_means, key=class_means.get)
        logger.info("TUNING_SELECTED dataset=%s task=node_classification p=%s q=%s mean_micro_f1=%.6f grid_means=%s",
                    dataset, best_class_pq[0], best_class_pq[1],
                    class_means[best_class_pq], class_means)

        lp_tuning_rows = []
        link_scores = {(p, q): [] for p in GRID for q in GRID}
        run_lp_tuning = estimate["link_tuning_included"]
        if run_lp_tuning:
            for p in GRID:
                for q in GRID:
                    for seed in SEEDS:
                        key = "n2v_tune_link_p%s_q%s_seed%d" % (_float_token(p), _float_token(q), seed)

                        def tune_link(obj_p=p, obj_q=q, current_seed=seed):
                            model_label = "node2vec_link_tuning"

                            def fit_validation(train_graph):
                                return _fit(train_graph, dataset, model_label, "rejection_v2",
                                            obj_p, obj_q, 0, 5, TUNING, current_seed,
                                            "validation_link_split700", logger,
                                            timing_rows, embeddings_dir)
                            scores = link_prediction(graph, fit_validation,
                                                     test_frac=0.1, seed=700)
                            lp_tuning_rows.append({"dataset": dataset, "task": "link_prediction",
                                                   "p": obj_p, "q": obj_q, "seed": current_seed,
                                                   "validation_edge_split_seed": 700,
                                                   "num_walks": TUNING["num_walks"],
                                                   "epochs": TUNING["epochs"], "hs": 0,
                                                   "negative": 5, "sampler": "rejection_v2", **scores})
                            return []

                        run_step(key, tune_link)
            # Cached validation results are recomputed from named embeddings to
            # ensure the table is complete after interruption.
            lp_tuning_rows = []
            for p in GRID:
                for q in GRID:
                    for seed in SEEDS:
                        model_label = "node2vec_link_tuning"

                        def fit_validation(train_graph, obj_p=p, obj_q=q, current_seed=seed):
                            return _fit(train_graph, dataset, model_label, "rejection_v2",
                                        obj_p, obj_q, 0, 5, TUNING, current_seed,
                                        "validation_link_split700", logger,
                                        timing_rows, embeddings_dir)
                        scores = link_prediction(graph, fit_validation,
                                                 test_frac=0.1, seed=700)
                        lp_tuning_rows.append({"dataset": dataset, "task": "link_prediction",
                                               "p": p, "q": q, "seed": seed,
                                               "validation_edge_split_seed": 700,
                                               "num_walks": TUNING["num_walks"], "epochs": TUNING["epochs"],
                                               "hs": 0, "negative": 5, "sampler": "rejection_v2", **scores})
                        link_scores[(p, q)].append(scores["auc"])
            _write_csv(output_dir / (dataset + "_node2vec_link_tuning.csv"), lp_tuning_rows)
            _write_csv(output_dir / (dataset + "_node2vec_link_tuning_summary.csv"),
                       _aggregate_tuning(lp_tuning_rows, ("auc", "ap")))
            best_link_pq = max(link_scores, key=lambda pq: float(np.mean(link_scores[pq])))
            lp_selection_source = "link_validation"
        else:
            best_link_pq = best_class_pq
            lp_selection_source = "classification_selected_due_to_projected_link_tuning_over_60m"
            logger.info("LIMITATION dataset=%s link-prediction p,q reuse classification selection; separate validation-edge tuning projected %.1f minutes (>60)",
                        dataset, estimate["link_tuning_projected_s"] / 60.0)
        logger.info("TUNING_SELECTED dataset=%s task=link_prediction p=%s q=%s selection_source=%s",
                    dataset, best_link_pq[0], best_link_pq[1], lp_selection_source)

        final_selections = [("classification", best_class_pq), ("link_prediction", best_link_pq)]
        for selection_name, (p, q) in final_selections:
            for seed in SEEDS:
                key = "final_%s_p%s_q%s_seed%d" % (selection_name, _float_token(p), _float_token(q), seed)

                def final_stage(obj_p=p, obj_q=q, current_seed=seed, task=selection_name):
                    rowset = []
                    if task == "classification":
                        vectors = _fit(graph, dataset, "node2vec_final", "rejection_v2",
                                       obj_p, obj_q, 0, 5, MAIN, current_seed,
                                       "final_classification", logger, timing_rows, embeddings_dir)
                        nc = node_classification(vectors, labels, RATIOS,
                                                 n_runs=3, seed=current_seed)
                        for ratio in RATIOS:
                            rowset.append({"dataset": dataset, "stage": "final_node_classification",
                                           "selection": task, "p": obj_p, "q": obj_q,
                                           "sampler": "rejection_v2", "hs": 0, "negative": 5,
                                           "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                                           "seed": current_seed, "ratio": ratio, **nc[ratio]})
                        community = community_detection(vectors, labels, seed=current_seed)
                        rowset.append({"dataset": dataset, "stage": "final_community_detection",
                                       "selection": task, "p": obj_p, "q": obj_q,
                                       "sampler": "rejection_v2", "hs": 0, "negative": 5,
                                       "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                                       "seed": current_seed, **community})
                    else:
                        def fit_test_graph(train_graph):
                            return _fit(train_graph, dataset, "node2vec_final_lp", "rejection_v2",
                                        obj_p, obj_q, 0, 5, MAIN, current_seed,
                                        "final_linkprediction10_split%d" % current_seed,
                                        logger, timing_rows, embeddings_dir)
                        scores = link_prediction(graph, fit_test_graph,
                                                 test_frac=0.1, seed=current_seed)
                        rowset.append({"dataset": dataset, "stage": "final_link_prediction",
                                       "selection": task, "p": obj_p, "q": obj_q,
                                       "sampler": "rejection_v2", "hs": 0, "negative": 5,
                                       "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                                       "seed": current_seed, **scores})
                    return rowset

                run_step(key, final_stage)

        state["timings"] = timing_rows
        _atomic_state(state_path, state)
        _write_csv(csv_path, rows)
        _write_csv(output_dir / (dataset + "_stage_timings.csv"), timing_rows)
        measured = sum(float(row["wall_seconds"]) for row in timing_rows)
        logger.info("DATASET_BLOCK_COMPLETE dataset=%s measured_seconds=%.1f projected_seconds=%.1f measured=%s projected=%s csv=%s",
                    dataset, measured, estimate["total_projected_s"],
                    _format_duration(measured), _format_duration(estimate["total_projected_s"]), csv_path)

    logger.info("RUN_COMPLETE run_id=%s datasets=%s", args.run_id, args.datasets)
    return 0


def main():
    global MAIN, TUNING, GRID, SEEDS, RATIOS, TUNING_SPLITS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASET_ORDER,
                        default=list(DATASET_ORDER))
    parser.add_argument("--smoke-seconds", type=int, default=0,
                        help="Maximum smoke duration; smoke exits immediately after its tiny work completes.")
    parser.add_argument("--tiny", action="store_true",
                        help="Run all blocks end to end on LastFM Asia with compact parameters.")
    parser.add_argument("--tiny-dim", type=int, default=8)
    parser.add_argument("--plan", action="store_true",
                        help="Print all full-run jobs and cache paths without training.")
    parser.add_argument("--test-lock-hold-seconds", type=int, default=0,
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id):
        parser.error("--run-id may contain only letters, digits, dot, underscore, and hyphen")
    if args.tiny and args.smoke_seconds:
        parser.error("Use either --tiny or --smoke-seconds, not both")

    repo = Path(__file__).resolve().parents[1]
    results = repo / "results"
    logs_dir = results / "logs"
    embeddings_dir = results / "embeddings"
    if args.tiny:
        args.datasets = ["lastfm_asia"]
        MAIN = {"num_walks": 2, "epochs": 1, "walk_length": 10,
                "window": 5, "dim": args.tiny_dim}
        TUNING = dict(MAIN)
        GRID = (0.25, 1.0)
        SEEDS = (0,)
        RATIOS = (0.1, 0.5, 0.9)
        TUNING_SPLITS = (101,)

    profile = {"datasets": list(args.datasets), "tiny": bool(args.tiny),
               "main": MAIN, "tuning": TUNING, "grid": GRID,
               "seeds": SEEDS, "ratios": RATIOS,
               "tuning_splits": TUNING_SPLITS,
               "word2vec_workers": WORD2VEC_WORKERS,
               "walk_workers": WALK_WORKERS}
    profile_hash = _config_fingerprint(profile)
    output_base = results / ("groups23_" + args.run_id)
    output_dir = output_base / ("config_" + profile_hash)
    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / ("groups23_" + args.run_id + "_cfg" + profile_hash + ".log")

    try:
        _acquire_lock(results / ".groups23.lock", args.run_id)
    except RuntimeError as exc:
        print("LOCK_REFUSED %s" % exc, file=sys.stderr, flush=True)
        return 2

    if args.plan:
        try:
            return _plan_all(args, repo)
        finally:
            _release_lock()

    logger = _logger(log_path)
    logger.info("START run_id=%s profile=%s sampler=rejection_v2",
                args.run_id, profile)
    if args.smoke_seconds:
        try:
            _run_smoke(repo, logger, args.smoke_seconds)
        finally:
            _release_lock()
        return 0

    manifest_path = output_base / "configs.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    previous = next((item for item in manifest if item.get("fingerprint") == profile_hash), None)
    if previous is None:
        if manifest:
            logger.info("CONFIG_CHANGED new_fingerprint=%s previous_fingerprints=%s; separate output/cache namespace and retraining required",
                        profile_hash, [item["fingerprint"] for item in manifest])
        manifest.append({"fingerprint": profile_hash, "profile": profile})
        _atomic_json(manifest_path, manifest)

    logger.info("START run_id=%s datasets=%s seeds=%s main=%s tuning=%s grid=%s walk_workers=%d word2vec_workers=%d objectives=deepwalk_original(hs=1,negative=0),deepwalk_unified(hs=0,negative=5); node2vec(p=1,q=1) aliases deepwalk_unified",
                args.run_id, args.datasets, SEEDS, MAIN, TUNING, GRID,
                WALK_WORKERS, WORD2VEC_WORKERS)
    for dataset in args.datasets:
        estimate = _estimate(dataset)
        if args.tiny:
            estimate = {"total_projected_s": 0.0, "link_tuning_included": True,
                        "link_tuning_projected_s": 0.0, "full_fit_s": 0.0}
        logger.info("PROJECTED dataset=%s seconds=%.1f source=historical_anchor_or_tiny details=%s",
                    dataset, estimate["total_projected_s"], estimate)
        state_path = output_dir / (dataset + "_progress.json")
        csv_path = output_dir / (dataset + "_block.csv")
        timing_path = output_dir / (dataset + "_stage_timings.csv")
        state = (json.loads(state_path.read_text(encoding="utf-8"))
                 if state_path.exists() else {"completed": [], "rows": [], "timings": []})
        if state.get("profile_fingerprint", profile_hash) != profile_hash:
            logger.warning("STATE_CONFIG_MISMATCH dataset=%s; discarding completion flags so jobs retrain", dataset)
            state = {"completed": [], "rows": [], "timings": []}
        state["profile_fingerprint"] = profile_hash
        completed = set(state["completed"])
        rows = list(state["rows"])
        timing_rows = list(state.get("timings", []))

        def save_state():
            state["completed"] = sorted(completed)
            state["rows"] = rows
            state["timings"] = timing_rows
            state["profile_fingerprint"] = profile_hash
            _atomic_state(state_path, state)
            _write_csv(csv_path, rows)
            _write_csv(timing_path, timing_rows)

        def run_step(key, operation):
            if key in completed:
                logger.info("RESUME skip_completed dataset=%s step=%s", dataset, key)
                return
            logger.info("STAGE_START dataset=%s step=%s", dataset, key)
            produced = operation()
            rows.extend(produced if isinstance(produced, list) else [produced])
            completed.add(key)
            save_state()
            logger.info("STAGE_CHECKPOINT dataset=%s step=%s csv=%s", dataset, key, csv_path)

        with StageTimer(logger, dataset, "dataset", "cache_only_graph_load", {}, timing_rows):
            graph, nodes, labels = load_dataset(dataset, download=False)
        logger.info("DATASET_READY dataset=%s nodes=%d edges=%d classes=%d source=local_cache_only",
                    dataset, graph.number_of_nodes(), graph.number_of_edges(),
                    len(set(labels.values())))

        objectives = [
            {"tag": "deepwalk_original", "model": "deepwalk_original",
             "sampler": "standardwalk_v1", "p": None, "q": None, "hs": 1, "negative": 0},
            {"tag": "deepwalk_unified", "model": "deepwalk_unified",
             "sampler": "standardwalk_v1", "p": 1.0, "q": 1.0, "hs": 0, "negative": 5},
        ]
        split_count = len(TUNING_SPLITS)
        for objective in objectives:
            for seed in SEEDS:
                key = "objective_%s_seed%d" % (objective["tag"], seed)

                def objective_stage(obj=objective, current_seed=seed):
                    vectors = _fit(graph, dataset, obj["model"], obj["sampler"],
                                   obj["p"], obj["q"], obj["hs"], obj["negative"],
                                   MAIN, current_seed, "full", logger, timing_rows,
                                   embeddings_dir)
                    nc = node_classification(vectors, labels, RATIOS,
                                             n_runs=split_count, seed=current_seed)
                    output_rows = [{"dataset": dataset, "stage": "objective_node_classification",
                                    "objective": obj["tag"], "model": obj["model"],
                                    "sampler": obj["sampler"], "p": obj["p"], "q": obj["q"],
                                    "hs": obj["hs"], "negative": obj["negative"],
                                    "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                                    "seed": current_seed, "ratio": ratio, **nc[ratio]}
                                   for ratio in RATIOS]
                    held_hash = _held_out_edge_hash(graph, current_seed)

                    def fit_lp(train_graph):
                        return _fit(train_graph, dataset, obj["model"], obj["sampler"],
                                    obj["p"], obj["q"], obj["hs"], obj["negative"],
                                    MAIN, current_seed,
                                    "objective_link_split%d" % current_seed,
                                    logger, timing_rows, embeddings_dir, held_hash)
                    lp = link_prediction(graph, fit_lp, test_frac=0.1, seed=current_seed)
                    output_rows.append({"dataset": dataset, "stage": "objective_link_prediction",
                                        "objective": obj["tag"], "model": obj["model"],
                                        "sampler": obj["sampler"], "p": obj["p"], "q": obj["q"],
                                        "hs": obj["hs"], "negative": obj["negative"],
                                        "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                                        "seed": current_seed, **lp})
                    return output_rows

                run_step(key, objective_stage)

        # Classification hyperparameter grid; the p=q=1 point is the shared
        # deepwalk_unified model, not a separately saved node2vec model.
        for p in GRID:
            for q in GRID:
                unified = p == 1.0 and q == 1.0
                model = "deepwalk_unified" if unified else "node2vec_tuning"
                sampler = "standardwalk_v1" if unified else "rejection_v2"
                for seed in SEEDS:
                    key = "tune_class_p%s_q%s_seed%d" % (_float_token(p), _float_token(q), seed)

                    def tune_class(obj_p=p, obj_q=q, obj_model=model,
                                   obj_sampler=sampler, current_seed=seed):
                        vectors = _fit(graph, dataset, obj_model, obj_sampler,
                                       obj_p, obj_q, 0, 5, TUNING, current_seed,
                                       "tune_class", logger, timing_rows,
                                       embeddings_dir)
                        split_scores = [_node_validation(vectors, labels, 0.5, split_seed)
                                        for split_seed in TUNING_SPLITS]
                        return [{"dataset": dataset, "stage": "n2v_tuning_validation",
                                 "task": "node_classification", "model": obj_model,
                                 "p": obj_p, "q": obj_q, "seed": current_seed,
                                 "validation_splits": len(TUNING_SPLITS),
                                 "micro_f1_mean_over_splits": float(np.mean([x["micro_f1"] for x in split_scores])),
                                 "micro_f1_std_over_splits": float(np.std([x["micro_f1"] for x in split_scores])),
                                 "macro_f1_mean_over_splits": float(np.mean([x["macro_f1"] for x in split_scores])),
                                 "macro_f1_std_over_splits": float(np.std([x["macro_f1"] for x in split_scores])),
                                 "sampler": obj_sampler, "hs": 0, "negative": 5,
                                 "num_walks": TUNING["num_walks"], "epochs": TUNING["epochs"]}]
                    run_step(key, tune_class)

        class_rows = [row for row in rows
                      if row.get("stage") == "n2v_tuning_validation"
                      and row.get("task") == "node_classification"]
        class_summary = _aggregate_tuning(class_rows,
                                          ("micro_f1_mean_over_splits", "macro_f1_mean_over_splits"))
        _write_csv(output_dir / (dataset + "_classification_tuning.csv"), class_rows)
        _write_csv(output_dir / (dataset + "_classification_tuning_summary.csv"), class_summary)
        class_means = {}
        for p in GRID:
            for q in GRID:
                selected = [row["micro_f1_mean_over_splits"] for row in class_rows
                            if row["p"] == p and row["q"] == q]
                class_means[(p, q)] = float(np.mean(selected))
        best_class_pq = max(class_means, key=class_means.get)
        logger.info("TUNING_SELECTED dataset=%s task=node_classification p=%s q=%s mean_micro_f1=%.6f",
                    dataset, best_class_pq[0], best_class_pq[1], class_means[best_class_pq])

        run_link_tuning = args.tiny or estimate["link_tuning_projected_s"] < 3600
        link_rows = []
        link_scores = {}
        if run_link_tuning:
            for p in GRID:
                for q in GRID:
                    unified = p == 1.0 and q == 1.0
                    model = "deepwalk_unified" if unified else "node2vec_link_tuning"
                    sampler = "standardwalk_v1" if unified else "rejection_v2"
                    per_config = []
                    for seed in SEEDS:
                        key = "tune_link_p%s_q%s_seed%d" % (_float_token(p), _float_token(q), seed)

                        def tune_link(obj_p=p, obj_q=q, obj_model=model,
                                      obj_sampler=sampler, current_seed=seed):
                            held_hash = _held_out_edge_hash(graph, 700)

                            def fit_validation(train_graph):
                                return _fit(train_graph, dataset, obj_model, obj_sampler,
                                            obj_p, obj_q, 0, 5, TUNING, current_seed,
                                            "tune_link_split700", logger,
                                            timing_rows, embeddings_dir, held_hash)
                            score = link_prediction(graph, fit_validation,
                                                    test_frac=0.1, seed=700)
                            return [{"dataset": dataset, "stage": "n2v_tuning_validation",
                                     "task": "link_prediction", "model": obj_model,
                                     "p": obj_p, "q": obj_q, "seed": current_seed,
                                     "validation_edge_split_seed": 700,
                                     "sampler": obj_sampler, "hs": 0, "negative": 5,
                                     "num_walks": TUNING["num_walks"],
                                     "epochs": TUNING["epochs"], **score}]
                        run_step(key, tune_link)
                        row = next(row for row in rows if row.get("stage") == "n2v_tuning_validation"
                                   and row.get("task") == "link_prediction"
                                   and row.get("p") == p and row.get("q") == q
                                   and row.get("seed") == seed)
                        per_config.append(row)
                    link_scores[(p, q)] = float(np.mean([row["auc"] for row in per_config]))
            link_rows = [row for row in rows if row.get("stage") == "n2v_tuning_validation"
                         and row.get("task") == "link_prediction"]
            _write_csv(output_dir / (dataset + "_link_tuning.csv"), link_rows)
            _write_csv(output_dir / (dataset + "_link_tuning_summary.csv"),
                       _aggregate_tuning(link_rows, ("auc", "ap")))
            best_link_pq = max(link_scores, key=link_scores.get)
            link_selection = "validation_edge_split"
        else:
            best_link_pq = best_class_pq
            link_selection = "classification_selected_link_tuning_projected_over_60_minutes"
            logger.info("LIMITATION dataset=%s link tuning not run because projected %.1f minutes exceeds 60",
                        dataset, estimate["link_tuning_projected_s"] / 60.0)
        logger.info("TUNING_SELECTED dataset=%s task=link_prediction p=%s q=%s source=%s",
                    dataset, best_link_pq[0], best_link_pq[1], link_selection)

        for task_name, selected_pq in (("classification", best_class_pq),
                                       ("link_prediction", best_link_pq)):
            p, q = selected_pq
            unified = p == 1.0 and q == 1.0
            model = "deepwalk_unified" if unified else "node2vec_final"
            sampler = "standardwalk_v1" if unified else "rejection_v2"
            for seed in SEEDS:
                key = "final_%s_p%s_q%s_seed%d" % (task_name, _float_token(p), _float_token(q), seed)

                def final_stage(which=task_name, obj_p=p, obj_q=q,
                                obj_model=model, obj_sampler=sampler,
                                is_unified=unified, current_seed=seed):
                    if which == "classification":
                        # For p=q=1, use the same main-config DeepWalk unified
                        # embedding generated in the objective block.
                        task = "full" if is_unified else "final_class"
                        vectors = _fit(graph, dataset, obj_model, obj_sampler,
                                       obj_p, obj_q, 0, 5, MAIN, current_seed,
                                       task, logger, timing_rows, embeddings_dir)
                        nc = node_classification(vectors, labels, RATIOS,
                                                 n_runs=split_count, seed=current_seed)
                        output_rows = [{"dataset": dataset, "stage": "final_node_classification",
                                        "selection": which, "model": obj_model,
                                        "p": obj_p, "q": obj_q, "sampler": obj_sampler,
                                        "hs": 0, "negative": 5,
                                        "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                                        "seed": current_seed, "ratio": ratio, **nc[ratio]}
                                       for ratio in RATIOS]
                        community = community_detection(vectors, labels, seed=current_seed)
                        output_rows.append({"dataset": dataset, "stage": "final_community_detection",
                                            "selection": which, "model": obj_model,
                                            "p": obj_p, "q": obj_q, "sampler": obj_sampler,
                                            "hs": 0, "negative": 5,
                                            "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                                            "seed": current_seed, **community})
                        return output_rows
                    held_hash = _held_out_edge_hash(graph, current_seed)

                    def fit_final_lp(train_graph):
                        return _fit(train_graph, dataset, obj_model, obj_sampler,
                                    obj_p, obj_q, 0, 5, MAIN, current_seed,
                                    "final_link_split%d" % current_seed,
                                    logger, timing_rows, embeddings_dir, held_hash)
                    score = link_prediction(graph, fit_final_lp,
                                            test_frac=0.1, seed=current_seed)
                    return [{"dataset": dataset, "stage": "final_link_prediction",
                             "selection": which, "model": obj_model,
                             "p": obj_p, "q": obj_q, "sampler": obj_sampler,
                             "hs": 0, "negative": 5,
                             "num_walks": MAIN["num_walks"], "epochs": MAIN["epochs"],
                             "seed": current_seed, **score}]
                run_step(key, final_stage)

        save_state()
        measured = sum(float(row["wall_seconds"]) for row in timing_rows)
        logger.info("MEASURED_VS_PROJECTED dataset=%s measured_seconds=%.3f projected_seconds=%.3f output=%s",
                    dataset, measured, estimate["total_projected_s"], csv_path)
        logger.info("DATASET_BLOCK_COMPLETE dataset=%s csv=%s tuning_class=%s tuning_link=%s timings=%s",
                    dataset, csv_path, output_dir / (dataset + "_classification_tuning_summary.csv"),
                    output_dir / (dataset + "_link_tuning_summary.csv"), timing_path)

    if args.test_lock_hold_seconds:
        logger.info("LOCK_TEST_HOLD seconds=%d pid=%d run_id=%s",
                    args.test_lock_hold_seconds, os.getpid(), args.run_id)
        time.sleep(args.test_lock_hold_seconds)
    logger.info("RUN_COMPLETE run_id=%s output=%s", args.run_id, output_dir)
    _release_lock()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
