"""Run the requested DeepWalk BlogCatalog classification sweep."""
from __future__ import annotations

import csv
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from ge.datasets import dataset_stats, load_dataset
from ge.evaluate import node_classification
from ge.models.deepwalk import DeepWalk


def main():
    output = Path("results")
    logs = output / "logs"
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / "deepwalk_pyg_blogcatalog_epochs1_pipeline_check.log"
    table_path = output / "deepwalk_pyg_blogcatalog_epochs1_pipeline_check_f1.txt"
    csv_path = output / "deepwalk_pyg_blogcatalog_epochs1_pipeline_check_f1.csv"
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            print("Dataset=pyg_blogcatalog; embedding_seed=fixed (model trained once); evaluation seeds=0..9", flush=True)
            graph, nodes, labels = load_dataset("pyg_blogcatalog")
            print("Observed dataset stats:", dataset_stats(graph, labels), flush=True)
            print("Training config: walk_length=40, window=10, num_walks=80, dim=128, workers=2, epochs=1 (pipeline check)", flush=True)
            model = DeepWalk(graph, walk_length=40, num_walks=80, workers=2)
            # Keep the requested walks and dimensions; a single pass makes the
            # full BlogCatalog run practical on the constrained local machine.
            model.train(embed_size=128, window_size=10, workers=2, iter=1)
            embeddings = model.get_embeddings()
            ratios = [i / 10.0 for i in range(1, 10)]
            scores = node_classification(embeddings, labels, ratios, n_runs=10, seed=0)
            lines = ["DeepWalk on PyG BlogCatalog — epochs=1 (pipeline check): Micro-F1 and Macro-F1 (mean ± population std)",
                     "Train ratio | Micro-F1 | Macro-F1",
                     "---:|---:|---:"]
            rows = []
            for ratio in ratios:
                values = scores[ratio]
                micro = "{:.4f} ± {:.4f}".format(values["micro_f1_mean"], values["micro_f1_std"])
                macro = "{:.4f} ± {:.4f}".format(values["macro_f1_mean"], values["macro_f1_std"])
                lines.append("{:.0f}% | {} | {}".format(ratio * 100, micro, macro))
                rows.append({"dataset": "pyg_blogcatalog", "model": "deepwalk",
                             "train_ratio": ratio,
                             "micro_f1_mean": values["micro_f1_mean"],
                             "micro_f1_std": values["micro_f1_std"],
                             "macro_f1_mean": values["macro_f1_mean"],
                             "macro_f1_std": values["macro_f1_std"]})
            with table_path.open("w", encoding="utf-8", newline="") as handle:
                handle.write("\n".join(lines) + "\n")
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print("Saved table:", table_path, flush=True)
            print("Saved CSV:", csv_path, flush=True)
        with table_path.open("r", encoding="utf-8") as handle:
            sys.stdout.write(handle.read())
    except Exception:
        with log_path.open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        raise


if __name__ == "__main__":
    main()
