"""Build final reports from completed rejection-sampling run logs/checkpoints."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np


DATASET = "pyg_blogcatalog"
SAMPLER = "rejection_sampling"
RUN_PATTERN = "node2vec_rejection_sampling_10w1e_20w5e_pyg_blogcatalog_{}.log"
OUTPUT_PATTERN = "n2v_rejection_sampling_10w1e_20w5e_blogcatalog_{}"


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_std(rows, key):
    values = [float(row[key]) for row in rows]
    return float(np.mean(values)), float(np.std(values, ddof=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pilot-id", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    out = results / OUTPUT_PATTERN.format(args.run_id)
    log_path = results / "logs" / RUN_PATTERN.format(args.run_id)
    progress_path = out / "n2v_rejection_sampling_tune10w1e_blogcatalog_progress.csv"
    validations = read_csv(progress_path)
    if len(validations) != 9:
        raise ValueError("Expected 9 completed validation candidates, found {}".format(len(validations)))
    for row in validations:
        for name in ("num_walks", "epochs", "p", "q", "validation_seed", "validation_train_ratio", "micro_f1", "macro_f1"):
            row[name] = float(row[name])
        row["num_walks"] = int(row["num_walks"])
        row["epochs"] = int(row["epochs"])
        row["validation_seed"] = int(row["validation_seed"])
        row["sampler"] = SAMPLER
    best = max(validations, key=lambda row: (row["micro_f1"], row["macro_f1"]))
    p, q = best["p"], best["q"]
    embedding_dir = results / "embeddings"
    candidates = sorted(embedding_dir.glob(
        "pyg_blogcatalog_node2vec_final_samplerrejection_v2_p*_q*_"
        "hs0_negative5_num_walks20_epochs5_seed0_taskfinal_class_cfg*.npz"))
    if not candidates:
        raise FileNotFoundError(
            "No current rejection_v2 embedding exists; old Node2Vec embeddings in "
            "old_buggy_sampler are intentionally not loaded.")
    emb_path = candidates[0]
    if not emb_path.exists():
        raise FileNotFoundError("Expected final Node2Vec embedding is missing: {}".format(emb_path))

    log_text = log_path.read_text(encoding="utf-8")
    link_pattern = re.compile(r"LINK RESULT model=(deepwalk|node2vec) seed=(\d+) AUC=([0-9.]+) AP=([0-9.]+)")
    community_pattern = re.compile(r"COMMUNITY RESULT model=(deepwalk|node2vec) seed=(\d+) k=6 NMI=([0-9.]+) ARI=([0-9.]+)")
    stage_pattern = re.compile(r"MEASURED stage=(.*?) model=(\S+) num_walks=(\d+) epochs=(\d+) wall_seconds=([0-9.]+) peak_process_tree_gb=([0-9.]+)")
    link_rows = [{"dataset": DATASET, "model": match.group(1),
                  "sampler": SAMPLER if match.group(1) == "node2vec" else "standard",
                  "num_walks": 20, "epochs": 5, "seed": int(match.group(2)),
                  "test_frac": 0.1, "p": p if match.group(1) == "node2vec" else "",
                  "q": q if match.group(1) == "node2vec" else "",
                  "auc": float(match.group(3)), "ap": float(match.group(4))}
                 for match in link_pattern.finditer(log_text)]
    community_rows = [{"dataset": DATASET, "model": match.group(1),
                       "sampler": SAMPLER if match.group(1) == "node2vec" else "standard",
                       "num_walks": 20, "epochs": 5, "seed": int(match.group(2)),
                       "k": 6, "p": p if match.group(1) == "node2vec" else "",
                       "q": q if match.group(1) == "node2vec" else "",
                       "nmi": float(match.group(3)), "ari": float(match.group(4))}
                      for match in community_pattern.finditer(log_text)]
    if len(link_rows) != 6 or len(community_rows) != 6:
        raise ValueError("Expected 6 link and 6 community rows; found {} and {}".format(len(link_rows), len(community_rows)))

    link_summary, community_summary = [], []
    for model_name in ("deepwalk", "node2vec"):
        rows = [row for row in link_rows if row["model"] == model_name]
        auc_mean, auc_std = mean_std(rows, "auc")
        ap_mean, ap_std = mean_std(rows, "ap")
        link_summary.append({"dataset": DATASET, "model": model_name,
                             "sampler": SAMPLER if model_name == "node2vec" else "standard",
                             "num_walks": 20, "epochs": 5, "auc_mean": auc_mean,
                             "auc_std": auc_std, "ap_mean": ap_mean, "ap_std": ap_std})
        rows = [row for row in community_rows if row["model"] == model_name]
        nmi_mean, nmi_std = mean_std(rows, "nmi")
        ari_mean, ari_std = mean_std(rows, "ari")
        community_summary.append({"dataset": DATASET, "model": model_name,
                                  "sampler": SAMPLER if model_name == "node2vec" else "standard",
                                  "num_walks": 20, "epochs": 5, "k": 6,
                                  "nmi_mean": nmi_mean, "nmi_std": nmi_std,
                                  "ari_mean": ari_mean, "ari_std": ari_std})

    timing_rows = []
    for match in stage_pattern.finditer(log_text):
        timing_rows.append({"dataset": DATASET, "model": match.group(2),
                            "sampler": SAMPLER if match.group(2) == "node2vec" else "standard",
                            "num_walks": int(match.group(3)), "epochs": int(match.group(4)),
                            "stage": match.group(1), "wall_seconds": float(match.group(5)),
                            "peak_rss_gb": float(match.group(6))})
    if not timing_rows:
        raise ValueError("No measured stage records found in {}".format(log_path))

    pilot_id = args.pilot_id
    pilot_path = results / ("node2vec_rejection_pilot_pyg_blogcatalog_num_walks10_epochs1_{}.txt".format(pilot_id))
    pilot = {}
    for line in pilot_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MEASURED alias-node preprocessing wall seconds:"):
            pilot["alias"] = float(line.rsplit(" ", 1)[1])
        elif line.startswith("MEASURED walk-generation wall seconds:"):
            pilot["walks"] = float(line.rsplit(" ", 1)[1])
        elif line.startswith("MEASURED Word2Vec wall seconds:"):
            pilot["training"] = float(line.rsplit(" ", 1)[1])
        elif line.startswith("MEASURED graph-load wall seconds:"):
            pilot["graph_load"] = float(line.rsplit(" ", 1)[1])

    timing_summary = []
    # Grid actuals are sums across the nine measured tuning configs; compare
    # directly with the pre-grid pilot projection for the same stages.
    for stage_key, pilot_key, label in (("alias_preprocessing", "alias", "alias preprocessing"),
                                        ("walk_generation", "walks", "walk generation"),
                                        ("word2vec_training", "training", "Word2Vec training")):
        actual = [row for row in timing_rows if row["num_walks"] == 10 and row["epochs"] == 1
                  and row["model"] == "node2vec" and stage_key in row["stage"]
                  and "validation" in row["stage"]]
        # Alias and walk stage names include the validation prefix. Each has
        # nine entries; training timings are also included by this matching.
        measured = sum(row["wall_seconds"] for row in actual)
        peak = max((row["peak_rss_gb"] for row in actual), default=0.0)
        timing_summary.append({"dataset": DATASET, "model": "node2vec", "sampler": SAMPLER,
                               "scope": "3x3 validation grid", "stage": label,
                               "num_walks": 10, "epochs": 1,
                               "measured_seconds": measured,
                               "projected_seconds": pilot[pilot_key] * 9,
                               "peak_rss_gb": peak})
    timing_summary.append({"dataset": DATASET, "model": "node2vec", "sampler": SAMPLER,
                           "scope": "3x3 validation grid", "stage": "graph load once",
                           "num_walks": 10, "epochs": 1,
                           "measured_seconds": sum(row["wall_seconds"] for row in timing_rows
                                                   if row["stage"] == "cache_only_graph_load"),
                           "projected_seconds": pilot["graph_load"],
                           "peak_rss_gb": max(row["peak_rss_gb"] for row in timing_rows
                                               if row["stage"] == "cache_only_graph_load")})

    # Append actual-only measured rows for main-config training and downstream
    # evaluations; those stages had no separate pre-run projections.
    for row in timing_rows:
        if row["num_walks"] == 20 and row["epochs"] == 5:
            timing_summary.append({"dataset": DATASET, "model": row["model"],
                                   "sampler": row["sampler"], "scope": "completed downstream",
                                   "stage": row["stage"], "num_walks": 20, "epochs": 5,
                                   "measured_seconds": row["wall_seconds"],
                                   "projected_seconds": "not projected",
                                   "peak_rss_gb": row["peak_rss_gb"]})

    # Reproduce the pre-run projected total using the measured pilot stages.
    projected_grid = pilot["graph_load"] + 9 * (pilot["alias"] + pilot["walks"] + pilot["training"])
    actual_grid = sum(row["measured_seconds"] for row in timing_summary
                      if row["scope"] == "3x3 validation grid")
    table_path = out / "node2vec_rejection_sampling_10w1e_20w5e_pyg_blogcatalog_results.txt"
    if table_path.exists():
        raise FileExistsError("Refusing to overwrite report: {}".format(table_path))
    with table_path.open("x", encoding="utf-8") as handle:
        handle.write("Tuning: Node2Vec rejection_sampling; pyg_blogcatalog; num_walks=10; epochs=1; validation 80/20 split seed=71; test data unused\n")
        handle.write("p | q | Micro-F1 | Macro-F1\n---:|---:|---:|---:\n")
        for row in validations:
            handle.write("{} | {} | {:.6f} | {:.6f}\n".format(row["p"], row["q"], row["micro_f1"], row["macro_f1"]))
        handle.write("Selected p={}, q={} on validation only.\n\n".format(p, q))
        handle.write("Link prediction: pyg_blogcatalog; num_walks=20; epochs=5; Node2Vec sampler=rejection_sampling; per-seed embeddings retrained after removing that seed's 10% test edges; equal non-edges; Hadamard + Logistic Regression.\n")
        handle.write("Model | AUC mean ± std | AP mean ± std\n---|---:|---:\n")
        for row in link_summary:
            handle.write("{} | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(row["model"], row["auc_mean"], row["auc_std"], row["ap_mean"], row["ap_std"]))
        handle.write("\nCommunity detection: pyg_blogcatalog; num_walks=20; epochs=5; Node2Vec sampler=rejection_sampling; K-Means k=6; 3 seeds.\n")
        handle.write("Model | NMI mean ± std | ARI mean ± std\n---|---:|---:\n")
        for row in community_summary:
            handle.write("{} | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(row["model"], row["nmi_mean"], row["nmi_std"], row["ari_mean"], row["ari_std"]))
        handle.write("\nStage times: MEASURED vs PROJECTED\n")
        for row in timing_summary:
            handle.write("{} | {} | measured={} s | projected={} s | peak RSS={} GB\n".format(
                row["scope"], row["stage"], row["measured_seconds"],
                row["projected_seconds"], row["peak_rss_gb"]))
        handle.write("Pilot projected 9-config grid: {:.3f}s; actual measured tuning stage total: {:.3f}s.\n".format(projected_grid, actual_grid))

    write_csv(out / "node2vec_rejection_sampling_10w1e_pyg_blogcatalog.csv", validations)
    write_csv(out / "deepwalk_node2vec_rejection_sampling_20w5e_pyg_blogcatalog_link_per_seed.csv", link_rows)
    write_csv(out / "deepwalk_node2vec_rejection_sampling_20w5e_pyg_blogcatalog_link_summary.csv", link_summary)
    write_csv(out / "deepwalk_node2vec_rejection_sampling_20w5e_pyg_blogcatalog_community_per_seed.csv", community_rows)
    write_csv(out / "deepwalk_node2vec_rejection_sampling_20w5e_pyg_blogcatalog_community_summary.csv", community_summary)
    write_csv(out / "node2vec_deepwalk_rejection_sampling_10w1e_20w5e_blogcatalog_stage_times.csv", timing_rows)
    write_csv(out / "node2vec_deepwalk_rejection_sampling_10w1e_20w5e_blogcatalog_stage_summary.csv", timing_summary)
    print("Report written: {}".format(table_path))
    print("Selected p={}, q={}; final embedding={}".format(p, q, emb_path))


if __name__ == "__main__":
    main()
