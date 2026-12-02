"""Analyze saved embeddings and experiment CSVs; this script never trains embeddings."""
from __future__ import annotations

import csv
import json
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "groups23_groups23_full_20261129" / "config_c94eea9a08afbdf2"
EMBEDDINGS = ROOT / "results" / "embeddings"
FIGURES = ROOT / "results" / "figures"
OUT = ROOT / "results" / "analysis"
DATASETS = ("lastfm_asia", "facebook", "pyg_blogcatalog")
MODELS = ("deepwalk_original", "deepwalk_unified", "node2vec_final")
MODEL_FILE = {
    "deepwalk_original": "deepwalk_original",
    "deepwalk_unified": "deepwalk_unified",
    "node2vec_final": "node2vec_final",
}
SEED = 0
SEEDS = (0, 1, 2)
TSNE_SEED = 42
TSNE_PERPLEXITY = 30
TSNE_ITER = 1000


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def embedding_path(dataset: str, model: str, seed: int) -> Path:
    # Require saved main-config full-graph embeddings, never a link-split fit.
    pats = [f"{dataset}_{MODEL_FILE[model]}_*_num_walks20_epochs5_seed{seed}_taskfull_*.npz"]
    if model == "node2vec_final":
        pats = [f"{dataset}_node2vec_final_*_num_walks20_epochs5_seed{seed}_taskfinal_class_*.npz"]
    matches = sorted(p for pat in pats for p in EMBEDDINGS.glob(pat))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one saved seed-0 embedding for {dataset}/{model}; found {len(matches)}")
    return matches[0]


def load_embedding(path: Path) -> tuple[dict[int, np.ndarray], dict]:
    with np.load(path, allow_pickle=False) as z:
        nodes = z["node_ids"].tolist()
        vectors = z["embeddings"]
        config = json.loads(str(z["full_config_json"].item()))
    return {int(n): vectors[i] for i, n in enumerate(nodes)}, config


def label_matrix(labels: dict, nodes: list[int]) -> tuple[np.ndarray, bool, list]:
    vals = [labels[n] for n in nodes]
    multi = bool(vals and isinstance(vals[0], (list, tuple, set, np.ndarray)))
    if multi:
        mlb = MultiLabelBinarizer()
        y = mlb.fit_transform([list(v) for v in vals])
        return y, True, list(mlb.classes_)
    classes, y = np.unique(np.asarray(vals), return_inverse=True)
    return y, False, list(classes)


def f1_and_degree(graph: nx.Graph, labels: dict, embeddings: dict[int, np.ndarray], dataset: str,
                  model: str, seed: int) -> tuple[list[dict], dict, list[dict]]:
    nodes = sorted(int(n) for n in embeddings if n in labels)
    x = np.asarray([embeddings[n] for n in nodes])
    y, multilabel, classes = label_matrix(labels, nodes)
    order = np.random.RandomState(seed).permutation(len(nodes))
    cut = min(max(int(.5 * len(nodes)), 1), len(nodes) - 1)
    train, test = order[:cut], order[cut:]
    clf = (OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=seed))
           if multilabel else LogisticRegression(max_iter=1000, random_state=seed))
    clf.fit(x[train], y[train])
    pred = clf.predict(x[test])
    supports = y.sum(axis=0) if multilabel else np.bincount(y, minlength=len(classes))
    per_f1 = f1_score(y[test], pred, average=None, zero_division=0)
    class_rows = [{"dataset": dataset, "model": model, "seed": seed,
                   "class": str(classes[i]), "class_size": int(supports[i]),
                   "f1": float(per_f1[i])} for i in range(len(classes))]
    f1_summary = {"dataset": dataset, "model": model, "seed": seed,
                  "test_micro_f1": float(f1_score(y[test], pred, average="micro", zero_division=0)),
                  "test_macro_f1": float(f1_score(y[test], pred, average="macro", zero_division=0))}
    # Five equal-count bins by degree rank, with node ID as deterministic tie-break.
    deg = np.asarray([graph.degree(nodes[i]) for i in test])
    test_nodes = np.asarray(nodes, dtype=object)[test]
    ranked = np.lexsort((test_nodes.astype(str), deg))
    bins = np.empty(len(test), dtype=int)
    for b, group in enumerate(np.array_split(ranked, 5), 1):
        bins[group] = b
    accuracy = (np.all(np.asarray(pred) == np.asarray(y[test]), axis=1).astype(float)
                if multilabel else (np.asarray(pred) == np.asarray(y[test])).astype(float))
    degree_rows = []
    for b in range(1, 6):
        mask = bins == b
        degree_rows.append({"dataset": dataset, "model": model, "seed": seed,
                            "degree_quantile": b, "nodes": int(mask.sum()),
                            "min_degree": int(deg[mask].min()), "max_degree": int(deg[mask].max()),
                            "accuracy": float(np.mean(accuracy[mask]))})
    return class_rows, f1_summary, degree_rows


def plot_tsne(dataset: str, model: str, graph: nx.Graph, labels: dict,
              embeddings: dict[int, np.ndarray]) -> None:
    nodes = [int(n) for n in embeddings if n in labels]
    x = np.asarray([embeddings[n] for n in nodes], dtype=np.float32)
    y, multilabel, classes = label_matrix(labels, nodes)
    if multilabel:
        # Multi-label points are colored by their first active class; empty labels use "none".
        plot_labels = np.asarray(["+".join(str(v) for v in labels[n]) or "none" for n in nodes], dtype=object)
    else:
        plot_labels = np.asarray([str(labels[n]) for n in nodes], dtype=object)
    if dataset == "lastfm_asia":
        counts = Counter(plot_labels.tolist())
        largest = {c for c, _ in counts.most_common(6)}
        plot_labels = np.asarray([c if c in largest else "other" for c in plot_labels], dtype=object)
    model2d = TSNE(n_components=2, random_state=TSNE_SEED, perplexity=TSNE_PERPLEXITY,
                   init="pca", learning_rate="auto", max_iter=TSNE_ITER,
                   method="barnes_hut", angle=0.5, verbose=1)
    coords = model2d.fit_transform(x)
    names, inv = np.unique(plot_labels, return_inverse=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=inv, cmap="tab20", s=5, alpha=.75,
                         linewidths=0, rasterized=True)
    handles, _ = scatter.legend_elements(num=len(names))
    ax.legend(handles, names.tolist(), title="Class", loc="best", fontsize=7,
              markerscale=1.5, frameon=True)
    ax.set_title(f"t-SNE — {dataset} — {model} — seed=0, perplexity={TSNE_PERPLEXITY}, seed={TSNE_SEED}")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    fig.tight_layout()
    fig.savefig(FIGURES / f"tsne_{dataset}_{model}_seed0.png", dpi=300)
    plt.close(fig)


def edge_homophily(graph: nx.Graph, labels: dict) -> tuple[float, int, int]:
    same = total = 0
    for u, v in graph.edges():
        if u not in labels or v not in labels:
            continue
        a, b = labels[u], labels[v]
        same += int(bool(set(a) & set(b)) if isinstance(a, (list, tuple, set)) else a == b)
        total += 1
    return same / total if total else float("nan"), same, total


def aggregate_grid(dataset: str, task: str, rows: list[dict]) -> list[dict]:
    metric = "micro_f1_mean_over_splits" if task == "classification" else "auc"
    grouped: dict[tuple[float, float], list[float]] = {}
    for row in rows:
        if row["dataset"] != dataset or row.get("task") != ("node_classification" if task == "classification" else "link_prediction"):
            continue
        key = (float(row["p"]), float(row["q"]))
        grouped.setdefault(key, []).append(float(row[metric]))
    return [{"dataset": dataset, "task": task, "p": p, "q": q,
             "mean": float(np.mean(vals)), "std_ddof1": float(np.std(vals, ddof=1)), "n": len(vals)}
            for (p, q), vals in sorted(grouped.items())]


def heatmap(dataset: str, task: str, rows: list[dict]) -> None:
    values = {(r["p"], r["q"]): r for r in rows}
    params = [0.25, 1.0, 4.0]
    matrix = np.full((3, 3), np.nan)
    fig, ax = plt.subplots(figsize=(6.3, 5.4))
    for i, p in enumerate(params):
        for j, q in enumerate(params):
            if (p, q) in values:
                row = values[(p, q)]
                matrix[i, j] = row["mean"]
                ax.text(j, i, f"{row['mean']:.3f}\n±{row['std_ddof1']:.3f}",
                        ha="center", va="center", fontsize=9)
    im = ax.imshow(matrix, cmap="viridis", aspect="auto")
    ax.set_xticks(range(3), [str(x) for x in params]); ax.set_yticks(range(3), [str(x) for x in params])
    ax.set_xlabel("q"); ax.set_ylabel("p")
    ax.set_title(f"{dataset}: node-classification Micro-F1" if task == "classification"
                 else f"{dataset}: link-prediction AUC")
    fig.colorbar(im, ax=ax, label="Mean")
    fig.tight_layout()
    fig.savefig(FIGURES / f"pq_grid_{dataset}_{task}_num_walks10_epochs1_seedstd.png", dpi=300)
    plt.close(fig)


def sensitivity_plot(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[int, int], list[float]] = {}
    for row in rows:
        key = (int(row["num_walks"]), int(row["epochs"]))
        grouped.setdefault(key, []).append(float(row["auc"]))
    out = [{"dataset": "pyg_blogcatalog", "model": "deepwalk_unified", "num_walks": w,
            "epochs": e, "auc_mean": float(np.mean(v)), "auc_std_ddof1": float(np.std(v, ddof=1)), "n": len(v)}
           for (w, e), v in sorted(grouped.items())]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for epoch in sorted({r["epochs"] for r in out}):
        subset = [r for r in out if r["epochs"] == epoch]
        subset.sort(key=lambda r: r["num_walks"])
        ax.errorbar([r["num_walks"] for r in subset], [r["auc_mean"] for r in subset],
                    yerr=[r["auc_std_ddof1"] for r in subset], marker="o", capsize=4,
                    label=f"epochs={epoch}")
    ax.set_xlabel("num_walks"); ax.set_ylabel("Link AUC")
    ax.set_title("pyg_blogcatalog DeepWalk unified: AUC by walk/training configuration")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(FIGURES / "sensitivity_pyg_blogcatalog_deepwalk_unified_link_auc.png", dpi=300)
    plt.close(fig)
    return out


def objective_effect_differences() -> list[dict]:
    """Paired original-minus-unified effects from recorded 20/5 and 10/1 CSVs."""
    differences: list[dict] = []
    ablation = read_csv(RUN / "objective_ablation_10w1e_per_seed.csv")
    for dataset in DATASETS:
        main_rows = read_csv(RUN / f"{dataset}_block.csv")
        for budget, source_rows, model_field, seed_field in (
                ("20/5", main_rows, "model", "seed"),
                ("10/1", [r for r in ablation if r["dataset"] == dataset], "model", "seed")):
            values: dict[tuple[str, str, str], dict[str, float]] = {}
            if budget == "20/5":
                selected = [r for r in source_rows
                            if r.get("num_walks") == "20" and r.get("epochs") == "5"
                            and r.get("stage") in ("objective_node_classification", "objective_link_prediction")]
                for row in selected:
                    model = row[model_field]
                    seed = row[seed_field]
                    if model not in ("deepwalk_original", "deepwalk_unified"):
                        continue
                    if row["stage"] == "objective_node_classification":
                        key = (seed, f"micro_f1@{int(float(row['ratio']) * 100)}", model)
                        metric_value = float(row["micro_f1_mean"])
                    else:
                        key = (seed, "link_auc", model)
                        metric_value = float(row["auc"])
                        values.setdefault((seed, "link_ap", model), {})["value"] = float(row["ap"])
                    values.setdefault(key, {})["value"] = metric_value
            else:
                selected = [r for r in source_rows if int(r["num_walks"]) == 10 and int(r["epochs"]) == 1]
                for row in selected:
                    model = row[model_field]
                    seed = row[seed_field]
                    if model not in ("deepwalk_original", "deepwalk_unified"):
                        continue
                    if row["stage"] == "node_classification":
                        key = (seed, f"micro_f1@{int(float(row['ratio']) * 100)}", model)
                        metric_value = float(row["micro_f1_mean_over_splits"])
                    elif row["stage"] == "link_prediction":
                        key = (seed, "link_auc", model)
                        metric_value = float(row["auc"])
                        values.setdefault((seed, "link_ap", model), {})["value"] = float(row["ap"])
                    else:
                        continue
                    values.setdefault(key, {})["value"] = metric_value
            metrics = [f"micro_f1@{ratio}" for ratio in (10, 50, 90)] + ["link_auc", "link_ap"]
            for metric in metrics:
                per_seed = []
                for seed in ("0", "1", "2"):
                    original = values.get((seed, metric, "deepwalk_original"), {}).get("value")
                    unified = values.get((seed, metric, "deepwalk_unified"), {}).get("value")
                    if original is None or unified is None:
                        raise ValueError(f"Missing paired objective values: {dataset} {budget} {seed} {metric}")
                    per_seed.append(original - unified)
                    differences.append({"dataset": dataset, "budget_num_walks_epochs": budget,
                                        "metric": metric, "seed": int(seed),
                                        "original_minus_unified": original - unified})
                summary = {"dataset": dataset, "budget_num_walks_epochs": budget, "metric": metric,
                           "seeds": len(per_seed), "mean_difference": float(np.mean(per_seed)),
                           "std_difference_ddof1": float(np.std(per_seed, ddof=1))}
                differences.append({**summary, "seed": "mean±sd", "original_minus_unified": ""})
    # Keep seed-level effects and summary rows separately for easy audit.
    write_csv(OUT / "objective_effect_differences_per_seed.csv",
              [r for r in differences if r.get("seed") != "mean±sd"])
    summary_rows = [r for r in differences if r.get("seed") == "mean±sd"]
    write_csv(OUT / "objective_effect_differences_summary.csv", summary_rows)
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-tsne", action="store_true",
                        help="Regenerate existing t-SNE figures; otherwise reuse figures with the fixed seed/settings.")
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    from ge.datasets import load_dataset
    per_class_seed: list[dict] = []; degree_seed: list[dict] = []; homophily: list[dict] = []
    config_evidence: list[dict] = []
    for dataset in DATASETS:
        graph, _, labels = load_dataset(dataset, download=False)
        h, same, total = edge_homophily(graph, labels)
        homophily.append({"dataset": dataset, "same_label_edges": same,
                          "labeled_edges": total, "edge_homophily": h,
                          "multilabel_rule": "shares_at_least_one_label" if dataset == "pyg_blogcatalog" else "same_class"})
        for model in MODELS:
            for seed in SEEDS:
                path = embedding_path(dataset, model, seed)
                embeddings, config = load_embedding(path)
                if int(config.get("seed", -1)) != seed:
                    raise ValueError(f"Expected seed={seed} embedding: {path}")
                if seed == 0:
                    config_evidence.append({"dataset": dataset, "model": model, "embedding_file": path.name,
                                            "num_walks": config.get("num_walks"), "epochs": config.get("epochs"),
                                            "hs": config.get("hs"), "negative": config.get("negative"),
                                            "sampler": config.get("sampler"), "p": config.get("p"), "q": config.get("q")})
                    tsne_path = FIGURES / f"tsne_{dataset}_{model}_seed0.png"
                    if args.force_tsne or not tsne_path.is_file():
                        plot_tsne(dataset, model, graph, labels, embeddings)
                    else:
                        print(f"TSNE_REUSED {tsne_path.relative_to(ROOT).as_posix()}")
                class_rows, f1_summary, degree_rows = f1_and_degree(graph, labels, embeddings, dataset, model, seed)
                per_class_seed.extend(class_rows)
                degree_seed.extend(degree_rows)

    per_class: list[dict] = []
    for dataset in DATASETS:
        for model in MODELS:
            groups: dict[str, list[dict]] = {}
            for row in per_class_seed:
                if row["dataset"] == dataset and row["model"] == model:
                    groups.setdefault(row["class"], []).append(row)
            per_class.extend({"dataset": dataset, "model": model, "class": label,
                              "class_size": vals[0]["class_size"], "seeds": len(vals),
                              "f1_mean": float(np.mean([v["f1"] for v in vals])),
                              "f1_std_ddof1": float(np.std([v["f1"] for v in vals], ddof=1))}
                             for label, vals in sorted(groups.items(), key=lambda item: item[0]))
    class_summary = []
    for dataset in DATASETS:
        for model in MODELS:
            vals = [r for r in per_class if r["dataset"] == dataset and r["model"] == model]
            sizes = np.asarray([r["class_size"] for r in vals])
            means = np.asarray([r["f1_mean"] for r in vals])
            if len(vals) >= 8:
                rho, pvalue = spearmanr(sizes, means)
                rho, pvalue = float(rho), float(pvalue)
            else:
                rho = pvalue = None
            seed_macro = [float(np.mean([r["f1"] for r in per_class_seed
                                         if r["dataset"] == dataset and r["model"] == model and r["seed"] == seed]))
                          for seed in SEEDS]
            class_summary.append({"dataset": dataset, "model": model, "seeds": len(SEEDS),
                                  "class_count": len(vals), "mean_per_class_f1": float(np.mean(means)),
                                  "mean_per_class_f1_std_ddof1": float(np.std(seed_macro, ddof=1)),
                                  "min_per_class_f1": float(np.min(means)), "max_per_class_f1": float(np.max(means)),
                                  "spearman_class_size_f1": rho, "spearman_pvalue": pvalue,
                                  "spearman_note": "descriptive" if rho is not None else "omitted: fewer than 8 classes"})
    degree: list[dict] = []
    for dataset in DATASETS:
        for model in MODELS:
            for q in range(1, 6):
                vals = [r for r in degree_seed if r["dataset"] == dataset and r["model"] == model and r["degree_quantile"] == q]
                degree.append({"dataset": dataset, "model": model, "degree_quantile": q,
                               "seeds": len(vals), "mean_nodes": float(np.mean([r["nodes"] for r in vals])),
                               "min_degree": min(r["min_degree"] for r in vals),
                               "max_degree": max(r["max_degree"] for r in vals),
                               "accuracy_mean": float(np.mean([r["accuracy"] for r in vals])),
                               "accuracy_std_ddof1": float(np.std([r["accuracy"] for r in vals], ddof=1))})
    write_csv(OUT / "per_class_f1_by_class_3seeds.csv", per_class)
    write_csv(OUT / "per_class_f1_summary_3seeds.csv", class_summary)
    write_csv(OUT / "degree_accuracy_3seeds.csv", degree)
    write_csv(OUT / "edge_homophily.csv", homophily)
    write_csv(OUT / "embedding_config_evidence_seed0.csv", config_evidence)

    grids: list[dict] = []
    for dataset in DATASETS:
        for task, suffix in (("classification", "classification_tuning.csv"), ("link", "link_tuning.csv")):
            rows = read_csv(RUN / f"{dataset}_{suffix}")
            values = aggregate_grid(dataset, task, rows)
            grids.extend(values); heatmap(dataset, task, values)
    write_csv(OUT / "pq_grid_means_std_ddof1.csv", grids)
    sensitivity = sensitivity_plot(read_csv(RUN / "pyg_blogcatalog_link_sensitivity_unified.csv"))
    write_csv(OUT / "sensitivity_blogcatalog_link_auc_ddof1.csv", sensitivity)
    objective_effects = objective_effect_differences()
    make_results_section(class_summary, degree, homophily, grids, sensitivity, objective_effects)
    print("ANALYSIS_COMPLETE")
    print("OUTPUT_FIGURES")
    for p in sorted(FIGURES.glob("*.png")):
        print(p.relative_to(ROOT).as_posix())
    print("CSV_OUTPUTS")
    for p in sorted(OUT.glob("*.csv")):
        print(p.relative_to(ROOT).as_posix())
    print("RESULTS_ANALYSIS_UPDATED")


def make_results_section(class_summary: list[dict], degree: list[dict], homophily: list[dict],
                         grids: list[dict], sensitivity: list[dict], objective_effects: list[dict]) -> None:
    lines = ["## Analysis", "", "**Headline:** the objective effect depends on dataset, task and training budget; no mechanism is established.", "",
             "Computed by `scripts/analysis.py` from saved embeddings and recorded experiment CSVs. "
             "Reported standard deviations use ddof=1. Node classification uses one fixed 50% split per seed, shared across models; tables aggregate seeds 0–2. Degree bins are five equal-count test-node bins. BlogCatalog multi-label edge homophily means endpoints share at least one label.", "",
             "### Per-class F1 and class-size association", "",
             "Per-class F1 values (each class mean ± sample SD over three seeds) are in the linked CSV. The summary column reports the mean across classes ± sample SD of the seed-level macro F1. Spearman correlation is retained only for LastFM Asia (18 classes), with its p-value; this association is descriptive.", "",
             "| Dataset | Model | Mean per-class F1 ± seed SD | Range of class means | Spearman ρ (p-value) |", "|---|---|---:|---:|---:|"]
    for r in class_summary:
        corr = f"{r['spearman_class_size_f1']:.4f} (p={r['spearman_pvalue']:.4g}; descriptive)" if r["spearman_class_size_f1"] is not None else "—"
        lines.append(f"| {r['dataset']} | {r['model']} | {r['mean_per_class_f1']:.4f} ± {r['mean_per_class_f1_std_ddof1']:.4f} | {r['min_per_class_f1']:.4f}–{r['max_per_class_f1']:.4f} | {corr} |")
    lines += ["", "Per-class values are in `results/analysis/per_class_f1_by_class_3seeds.csv`.", "", "### Accuracy by node-degree quantile", "", "Accuracy is mean ± sample SD over three seeds.", "", "| Dataset | Model | Q1 | Q2 | Q3 | Q4 | Q5 |", "|---|---|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for model in MODELS:
            vals = [r for r in degree if r["dataset"] == ds and r["model"] == model]
            lines.append(f"| {ds} | {model} | " + " | ".join(f"{v['accuracy_mean']:.4f} ± {v['accuracy_std_ddof1']:.4f}" for v in vals) + " |")
    lines += ["", "### Objective effect depends on training budget", "", "Paired differences are original minus unified. Each entry is mean ± sample SD (`ddof=1`) of the three per-seed differences. The 20/5 rows come from each dataset's existing objective-stage block CSV; 10/1 rows come from `objective_ablation_10w1e_per_seed.csv`.", "",
              "| Budget (num_walks/epochs) | Dataset | Δ Micro-F1 @10% | @50% | @90% | Δ Link AUC | Δ Link AP |", "|---|---|---:|---:|---:|---:|---:|"]
    for budget in ("20/5", "10/1"):
        for ds in DATASETS:
            vals = {r["metric"]: r for r in objective_effects if r["dataset"] == ds and r["budget_num_walks_epochs"] == budget}
            cell = lambda name: f"{vals[name]['mean_difference']:+.4f} ± {vals[name]['std_difference_ddof1']:.4f}"
            lines.append(f"| {budget} | {ds} | {cell('micro_f1@10')} | {cell('micro_f1@50')} | {cell('micro_f1@90')} | {cell('link_auc')} | {cell('link_ap')} |")
    lines += ["", "### Edge homophily", "", "| Dataset | Same-label edges / labeled edges | Homophily |", "|---|---:|---:|"]
    for r in homophily:
        lines.append(f"| {r['dataset']} | {r['same_label_edges']}/{r['labeled_edges']} | {r['edge_homophily']:.4f} |")
    lines += ["", "### Validation p,q grids", "", "Mean ± sample std (ddof=1) across embedding seeds; see the heatmaps in `results/figures/`.", ""]
    for ds in DATASETS:
        for task in ("classification", "link"):
            lines += [f"**{ds} — {task}**", "", "| p\\q | 0.25 | 1 | 4 |", "|---:|---:|---:|---:|"]
            for p in (0.25, 1.0, 4.0):
                cells = []
                for q in (0.25, 1.0, 4.0):
                    r = next((x for x in grids if x["dataset"] == ds and x["task"] == task and x["p"] == p and x["q"] == q), None)
                    cells.append("—" if r is None else f"{r['mean']:.4f} ± {r['std_ddof1']:.4f}")
                lines.append(f"| {p:g} | " + " | ".join(cells) + " |")
            lines.append("")
    lines += ["### BlogCatalog link sensitivity", "", "| num_walks | epochs | AUC mean ± std |", "|---:|---:|---:|"]
    for r in sensitivity:
        lines.append(f"| {r['num_walks']} | {r['epochs']} | {r['auc_mean']:.4f} ± {r['auc_std_ddof1']:.4f} |")
    lines += ["", "These are descriptive results. One hypothesis is that greater edge-label homophily is consistent with structure-only embeddings separating labels more effectively; this analysis does not establish that mechanism.", ""]
    path = ROOT / "RESULTS.md"
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    marker = "## Analysis\n"
    if marker in old:
        old = old[:old.index(marker)].rstrip() + "\n\n"
    path.write_text(old + "\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
