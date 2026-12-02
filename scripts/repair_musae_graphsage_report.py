"""Complete the report after CSV schema repair; reuses finished run artifacts."""
import csv
import re
from pathlib import Path

import numpy as np
from ge.datasets import load_dataset
from ge.evaluate import node_classification


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261128_2315"
OUT = ROOT / "results" / ("musae_rejection_sampling_graphsage_" + RUN_ID)
LOG = ROOT / "results" / "logs" / ("musae_rejection_sampling_graphsage_num_walks20_epochs5_" + RUN_ID + ".log")


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    log_text = LOG.read_text(encoding="utf-8")
    sage_rows = []
    for line in log_text.splitlines():
        match = re.search(r"GRAPHSAGE RESULT dataset=(\S+) model=(\S+) num_walks=(\S+) epochs=(\d+) seed=(\d+) ratio=([0-9.]+) micro_f1=([0-9.]+) macro_f1=([0-9.]+)", line)
        if match:
            dataset, model, walks, epochs, seed, ratio, micro, macro = match.groups()
            sage_rows.append({"dataset": dataset, "model": model, "sampler": "n/a",
                              "num_walks": walks, "epochs": int(epochs),
                              "seed": int(seed), "train_ratio": float(ratio),
                              "micro_f1": float(micro), "macro_f1": float(macro)})

    blog_graph, blog_nodes, blog_labels = load_dataset("pyg_blogcatalog", download=False)
    blog_rows = []
    blog_embedding_rows = []
    for model in ("deepwalk", "node2vec"):
        for seed in range(3):
            if model == "deepwalk":
                embedding_path = ROOT / "results" / "embeddings" / (
                    "pyg_blogcatalog_deepwalk_reference_samplerstandard_pna_qna_"
                    "hs1_negative5_num_walks20_epochs5_seed{}.npz".format(seed))
            else:
                embedding_dir = ROOT / "results" / "embeddings"
                candidates = sorted(embedding_dir.glob(
                    "pyg_blogcatalog_node2vec_final_samplerrejection_v2_p*_q*_"
                    "hs0_negative5_num_walks20_epochs5_seed{}_taskfinal_class_cfg*.npz".format(seed)))
                if not candidates:
                    candidates = sorted(embedding_dir.glob(
                        "pyg_blogcatalog_deepwalk_unified_samplerstandardwalk_v1_p1_q1_"
                        "hs0_negative5_num_walks20_epochs5_seed{}_taskfull_cfg*.npz".format(seed)))
                if len(candidates) != 1:
                    raise FileNotFoundError(
                        "No unique fixed-sampler Node2Vec or unified p=q=1 embedding for seed %d; "
                        "archived old Node2Vec files are not reused." % seed)
                embedding_path = candidates[0]
            with np.load(embedding_path, allow_pickle=False) as saved:
                node_ids = saved["node_ids"].tolist()
                if node_ids != blog_nodes or int(saved["num_walks"].item()) != 20 or int(saved["epochs"].item()) != 5:
                    raise ValueError("Cached pyg_blogcatalog embedding mismatch: {}".format(embedding_path))
                matrix = saved["embeddings"].copy()
            vectors = {node: matrix[index] for index, node in enumerate(node_ids)}
            scores = node_classification(vectors, blog_labels, [0.5, 0.9], n_runs=10, seed=0)
            for ratio in (0.5, 0.9):
                score = scores[ratio]
                blog_rows.append({"dataset": "pyg_blogcatalog", "model": model,
                                  "sampler": "rejection_sampling" if model == "node2vec" else "standard",
                                  "num_walks": 20, "epochs": 5, "embedding_seed": seed,
                                  "train_ratio": ratio, **score})
                blog_embedding_rows.append({"dataset": "pyg_blogcatalog", "model": model,
                                            "sampler": "rejection_sampling" if model == "node2vec" else "standard",
                                            "num_walks": 20, "epochs": 5, "embedding_seed": seed,
                                            "train_ratio": ratio, **score})
    write_csv(OUT / "graphsage_deepwalk_node2vec_pyg_blogcatalog_node_classification_num_walks_na_vs20.csv",
              blog_rows + sage_rows)

    blog_summary = []
    for model in ("deepwalk", "node2vec"):
        selected_model = [row for row in blog_rows if row["model"] == model]
        for ratio in (0.5, 0.9):
            chosen = [row for row in selected_model if row["train_ratio"] == ratio]
            blog_summary.append({"dataset": "pyg_blogcatalog", "model": model,
                                 "sampler": "rejection_sampling" if model == "node2vec" else "standard",
                                 "num_walks": 20, "epochs": 5, "train_ratio": ratio,
                                 "micro_f1_mean": float(np.mean([row["micro_f1_mean"] for row in chosen])),
                                 "micro_f1_std_between_seeds": float(np.std([row["micro_f1_mean"] for row in chosen], ddof=0)),
                                 "micro_f1_mean_split_std": float(np.mean([row["micro_f1_std"] for row in chosen])),
                                 "macro_f1_mean": float(np.mean([row["macro_f1_mean"] for row in chosen])),
                                 "macro_f1_std_between_seeds": float(np.std([row["macro_f1_mean"] for row in chosen], ddof=0)),
                                 "macro_f1_mean_split_std": float(np.mean([row["macro_f1_std"] for row in chosen]))})
    sage_summary = []
    for ratio in (0.5, 0.9):
        selected = [row for row in sage_rows if row["train_ratio"] == ratio]
        sage_summary.append({"dataset": "pyg_blogcatalog", "model": "graphsage_semi_supervised",
                             "sampler": "n/a", "num_walks": "n/a", "epochs": 5,
                             "train_ratio": ratio,
                             "micro_f1_mean": float(np.mean([row["micro_f1"] for row in selected])),
                             "micro_f1_std_between_seeds": float(np.std([row["micro_f1"] for row in selected], ddof=0)),
                             "macro_f1_mean": float(np.mean([row["macro_f1"] for row in selected])),
                             "macro_f1_std_between_seeds": float(np.std([row["macro_f1"] for row in selected], ddof=0))})
    write_csv(OUT / "graphsage_deepwalk_node2vec_pyg_blogcatalog_num_walks_na_vs20_summary.csv",
              blog_summary + sage_summary)

    timings = []
    for line in log_text.splitlines():
        match = re.search(r"MEASURED dataset=(\S+) model=(\S+) sampler=(\S+) num_walks=(\S+) epochs=(\S+) stage=(.*?) wall_seconds=([0-9.]+) peak_process_tree_gb=([0-9.]+)", line)
        if match:
            dataset, model, sampler, walks, epochs, stage, seconds, peak = match.groups()
            timings.append({"dataset": dataset, "model": model, "sampler": sampler,
                            "num_walks": walks, "epochs": epochs, "stage": stage,
                            "wall_seconds": float(seconds), "peak_rss_gb": float(peak)})
    write_csv(OUT / "musae_graphsage_stage_times_peak_rss.csv", timings)

    stats = {}
    for line in log_text.splitlines():
        match = re.search(r"OBSERVED dataset=(\S+) nodes=(\d+) edges=(\d+) classes=(\d+) self_loops=(\d+) directed=(\S+)", line)
        if match:
            name, nodes, edges, classes, loops, directed = match.groups()
            stats[name] = (int(nodes), int(edges), int(classes))

    tuning = read_csv(OUT / "musae_node2vec_rejection_sampling_tuning10w1e_pq_grid.csv")
    nc = read_csv(OUT / "musae_deepwalk_node2vec_node_classification_num_walks20_epochs5_summary.csv")
    lp = read_csv(OUT / "musae_deepwalk_node2vec_link_prediction_num_walks20_epochs5_summary.csv")
    cd = read_csv(OUT / "musae_deepwalk_node2vec_community_detection_num_walks20_epochs5_summary.csv")
    path = OUT / "musae_graphsage_rejection_sampling_num_walks20_epochs5_summary.txt"
    with path.open("w", encoding="utf-8") as handle:
        handle.write("Observed local Musae graph statistics; cache-only; undirected, self-loops removed; integer single-label targets\n")
        handle.write("Dataset | Nodes | Undirected edges | Classes\n---|---:|---:|---:\n")
        for name in ("lastfm_asia", "facebook"):
            handle.write("{} | {} | {} | {}\n".format(name, *stats[name]))
        handle.write("\nNode classification: DeepWalk and Node2Vec, num_walks=20, epochs=5, 3 embedding seeds, 10 splits per seed. Mean ± std are across embedding seeds; mean split std is separate. Node2Vec uses rejection sampling.\n")
        handle.write("Dataset | Model | Ratio | Micro-F1 mean ± seed std (mean split std) | Macro-F1 mean ± seed std (mean split std)\n---|---|---:|---:|---:\n")
        for row in nc:
            handle.write("{} | {} | {:.0f}% | {:.6f} ± {:.6f} ({:.6f}) | {:.6f} ± {:.6f} ({:.6f})\n".format(
                row["dataset"], row["model"], 100 * float(row["train_ratio"]),
                float(row["micro_f1_mean"]), float(row["micro_f1_std_between_seeds"]), float(row["micro_f1_mean_split_std"]),
                float(row["macro_f1_mean"]), float(row["macro_f1_std_between_seeds"]), float(row["macro_f1_mean_split_std"])))
        handle.write("\nNode2Vec tuning: num_walks=10, epochs=1, validation train ratio=80%, validation seed=71; test data unused. Grid p,q ∈ {1,4}.\n")
        handle.write("Dataset | p | q | Micro-F1 | Macro-F1\n---|---:|---:|---:|---:\n")
        for row in tuning:
            handle.write("{} | {} | {} | {:.6f} | {:.6f}\n".format(row["dataset"], row["p"], row["q"], float(row["micro_f1"]), float(row["macro_f1"])))
        handle.write("\nLink prediction: num_walks=20, epochs=5; test edges removed before retraining; 10% edges held out, equal non-edges; mean ± std over 3 seeds.\n")
        handle.write("Dataset | Model | AUC | AP\n---|---|---:|---:\n")
        for row in lp:
            handle.write("{} | {} | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(row["dataset"], row["model"], float(row["auc_mean"]), float(row["auc_std"]), float(row["ap_mean"]), float(row["ap_std"])))
        handle.write("\nCommunity detection: num_walks=20, epochs=5; K-Means k=class count; mean ± std over 3 seeds.\n")
        handle.write("Dataset | Model | k | NMI | ARI\n---|---|---:|---:|---:\n")
        for row in cd:
            handle.write("{} | {} | {} | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(row["dataset"], row["model"], row["k"], float(row["nmi_mean"]), float(row["nmi_std"]), float(row["ari_mean"]), float(row["ari_std"])))
        handle.write("\nGraphSAGE baseline on pyg_blogcatalog: semi-supervised full-batch, epochs=5, num_walks=n/a, 3 seeds. DeepWalk/Node2Vec references use num_walks=20, epochs=5, 3 saved embedding seeds; 10 node-classification splits per embedding seed.\n")
        handle.write("Model | Train ratio | Micro-F1 mean ± seed std | Macro-F1 mean ± seed std\n---|---:|---:|---:\n")
        for row in blog_summary + sage_summary:
            handle.write("{} | {:.0f}% | {:.6f} ± {:.6f} | {:.6f} ± {:.6f}\n".format(row["model"], 100 * float(row["train_ratio"]), float(row["micro_f1_mean"]), float(row.get("micro_f1_std_between_seeds", 0)), float(row["macro_f1_mean"]), float(row.get("macro_f1_std_between_seeds", 0))))
        handle.write("\nStage timings and peak process-tree RSS are recorded in musae_graphsage_stage_times_peak_rss.csv; these are measured values, not projections.\n")

    with LOG.open("a", encoding="utf-8") as handle:
        handle.write("\nREPAIRED REPORT output={} summary={} sage_runs={} timings={}\n".format(OUT, path, len(sage_rows), len(timings)))
    import sys
    sys.stdout.buffer.write(("SUMMARY=" + str(path) + "\n").encode("utf-8"))
    sys.stdout.buffer.write(path.read_text(encoding="utf-8").encode("utf-8"))


if __name__ == "__main__":
    main()
