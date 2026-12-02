"""Refresh the groups23 results section from its saved CSV artifacts."""
from __future__ import annotations

import csv
from pathlib import Path
import re
import statistics


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "groups23_groups23_full_20261129" / "config_c94eea9a08afbdf2"
DOC = ROOT / "RESULTS.md"
DATASETS = ("lastfm_asia", "facebook", "pyg_blogcatalog")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def value(row: dict[str, str], key: str) -> float | None:
    raw = row.get(key, "")
    return float(raw) if raw not in (None, "") else None


def fmt(values: list[float | None], digits: int = 4) -> str:
    vals = [float(v) for v in values if v is not None]
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f}"
    if not vals:
        return "n/a"
    return f"{statistics.mean(vals):.{digits}f} ± {statistics.stdev(vals):.{digits}f}"


def fmt_split(rows: list[dict[str, str]], key: str, digits: int = 4) -> str:
    vals = [value(row, key) for row in rows]
    vals = [x for x in vals if x is not None]
    return f"{statistics.mean(vals):.{digits}f}" if vals else "n/a"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def legacy_section() -> str:
    old = ROOT / "results" / "musae_rejection_sampling_graphsage_20261128_2315"
    cls = read_csv(old / "musae_deepwalk_node2vec_node_classification_num_walks20_epochs5_summary.csv")
    lp = read_csv(old / "musae_deepwalk_node2vec_link_prediction_num_walks20_epochs5_summary.csv")
    comm = read_csv(old / "musae_deepwalk_node2vec_community_detection_num_walks20_epochs5_summary.csv")
    blog = ROOT / "results" / "n2v_rejection_sampling_10w1e_20w5e_blogcatalog_20261128_222119"
    blog_cls = read_csv(old / "graphsage_deepwalk_node2vec_pyg_blogcatalog_node_classification_num_walks_na_vs20.csv")
    blog_lp = read_csv(blog / "deepwalk_node2vec_rejection_sampling_20w5e_pyg_blogcatalog_link_summary.csv")
    blog_comm = read_csv(blog / "deepwalk_node2vec_rejection_sampling_20w5e_pyg_blogcatalog_community_summary.csv")
    rows = []
    for dataset in DATASETS:
        class_rows = (cls if dataset != "pyg_blogcatalog" else blog_cls)
        c = [r for r in class_rows if r["dataset"] == dataset and r["model"] == "node2vec" and float(r["train_ratio"]) == .5]
        c90 = [r for r in class_rows if r["dataset"] == dataset and r["model"] == "node2vec" and float(r["train_ratio"]) == .9]
        l = next((r for r in (lp if dataset != "pyg_blogcatalog" else blog_lp) if r["dataset"] == dataset and r["model"] == "node2vec"), None)
        cm = next((r for r in (comm if dataset != "pyg_blogcatalog" else blog_comm) if r["dataset"] == dataset and r["model"] == "node2vec"), None)
        if dataset == "lastfm_asia": pq = "(4,1)"
        elif dataset == "facebook": pq = "(1,1)"
        else: pq = "(4,4)"
        nc = "n/a"
        if c and c90:
            if dataset == "pyg_blogcatalog":
                def old_class_stats(group, metric):
                    vals = [float(r[metric]) for r in group]
                    return f"{statistics.mean(vals):.4f}±{statistics.stdev(vals):.4f}"
                nc = (f"50% {old_class_stats(c, 'micro_f1_mean')}/{old_class_stats(c, 'macro_f1_mean')}; "
                      f"90% {old_class_stats(c90, 'micro_f1_mean')}/{old_class_stats(c90, 'macro_f1_mean')}")
            else:
                c, c90 = c[0], c90[0]
                nc = (f"50% {float(c['micro_f1_mean']):.4f}±{float(c['micro_f1_std_between_seeds']):.4f}/"
                      f"{float(c['macro_f1_mean']):.4f}±{float(c['macro_f1_std_between_seeds']):.4f}; "
                      f"90% {float(c90['micro_f1_mean']):.4f}±{float(c90['micro_f1_std_between_seeds']):.4f}/"
                      f"{float(c90['macro_f1_mean']):.4f}±{float(c90['macro_f1_std_between_seeds']):.4f}")
        link = "n/a" if not l else f"{float(l['auc_mean']):.4f}±{float(l['auc_std']):.4f} / {float(l['ap_mean']):.4f}±{float(l['ap_std']):.4f}"
        community = "n/a" if not cm else f"{float(cm['nmi_mean']):.4f}±{float(cm['nmi_std']):.4f} / {float(cm['ari_mean']):.4f}±{float(cm['ari_std']):.4f}"
        rows.append([dataset, pq, nc, link, community])
    return "\n".join([
        "## Superseded — historical Node2Vec results",
        "",
        "These pre-validation results are retained only for traceability. All rows were `num_walks=20, epochs=5`, three seeds, and the old Node2Vec Word2Vec objective (`hs=0, negative=5`) with the old rejection sampler. The LastFM Asia run used `(p,q)=(4,1)`, a transition configuration shown to be biased by that sampler; Facebook used `(1,1)`, which followed the DeepWalk walk path and also differed in Word2Vec objective from the historical DeepWalk baseline. BlogCatalog's earlier `(4,4)` row predates the fixed-sampler/objective-controlled run and is not the current headline. Do not interpret these rows as a valid model comparison.",
        "",
        "Old node classification is shown as `Micro/Macro` at 50% and 90%; link columns are `AUC/AP`; community columns are `NMI/ARI`. Values and standard deviations were read from archived CSVs under `results/musae_rejection_sampling_graphsage_20261128_2315/` and `results/n2v_rejection_sampling_10w1e_20w5e_blogcatalog_20261128_222119/`.",
        "",
        md_table(["Dataset", "Old p,q", "Old node classification", "Old link prediction", "Old community detection"], rows),
        "",
    ])


def current_section() -> str:
    blocks = {d: read_csv(RUN / f"{d}_block.csv") for d in DATASETS}
    tuning_class = {d: read_csv(RUN / f"{d}_classification_tuning.csv") for d in DATASETS}
    tuning_link = {d: read_csv(RUN / f"{d}_link_tuning.csv") for d in DATASETS}
    timings = {d: read_csv(RUN / f"{d}_stage_timings.csv") for d in DATASETS}
    communities = read_csv(RUN / "objective_community_recomputed.csv")
    sensitivity = read_csv(RUN / "pyg_blogcatalog_link_sensitivity_unified.csv")

    # Objective ablation node classification.
    ablation = []
    for dataset, rows in blocks.items():
        for ratio in (.1, .5, .9):
            cells = []
            for objective in ("deepwalk_original", "deepwalk_unified"):
                group = [r for r in rows if r["stage"] == "objective_node_classification"
                         and r["objective"] == objective and value(r, "ratio") == ratio]
                cells.extend([fmt([value(r, "micro_f1_mean") for r in group]),
                              fmt([value(r, "macro_f1_mean") for r in group])])
            ablation.append([dataset, f"{ratio:.0%}", *cells])

    ablation_lp = []
    for dataset, rows in blocks.items():
        for objective in ("deepwalk_original", "deepwalk_unified"):
            group = [r for r in rows if r["stage"] == "objective_link_prediction" and r["objective"] == objective]
            ablation_lp.append([dataset, objective, fmt([value(r, "auc") for r in group]),
                                fmt([value(r, "ap") for r in group])])

    # Final same-objective node classification/link prediction comparison.
    selected_nc = []
    selected_lp = []
    selections = {}
    for dataset, rows in blocks.items():
        final_nc = [r for r in rows if r["stage"] == "final_node_classification" and r.get("selection") == "classification"]
        final_lp = [r for r in rows if r["stage"] == "final_link_prediction" and r.get("selection") == "link_prediction"]
        selections[dataset] = {
            "nc": (final_nc[0]["p"], final_nc[0]["q"]),
            "lp": (final_lp[0]["p"], final_lp[0]["q"]),
        }
        for ratio in (.1, .5, .9):
            unified = [r for r in rows if r["stage"] == "objective_node_classification"
                       and r["objective"] == "deepwalk_unified" and value(r, "ratio") == ratio]
            tuned = [r for r in final_nc if value(r, "ratio") == ratio]
            selected_nc.append([dataset, f"{ratio:.0%}", fmt([value(r, "micro_f1_mean") for r in unified]),
                                fmt([value(r, "macro_f1_mean") for r in unified]),
                                f"({selections[dataset]['nc'][0]},{selections[dataset]['nc'][1]})",
                                fmt([value(r, "micro_f1_mean") for r in tuned]),
                                fmt([value(r, "macro_f1_mean") for r in tuned])])
        unified_lp = [r for r in rows if r["stage"] == "objective_link_prediction" and r["objective"] == "deepwalk_unified"]
        selected_lp.append([dataset, "deepwalk_unified (1,1)", fmt([value(r, "auc") for r in unified_lp]), fmt([value(r, "ap") for r in unified_lp])])
        lp_p, lp_q = selections[dataset]["lp"]
        selected_lp.append([dataset, f"node2vec_final ({lp_p},{lp_q})", fmt([value(r, "auc") for r in final_lp]), fmt([value(r, "ap") for r in final_lp])])

    # Full 3x3 grid; each reported mean/std is recomputed across the three
    # embedding seeds from raw per-seed rows, using sample standard deviation.
    grids = []
    for dataset in DATASETS:
        cr, lr = tuning_class[dataset], tuning_link[dataset]
        for p in (.25, 1.0, 4.0):
            for q in (.25, 1.0, 4.0):
                c = [r for r in cr if value(r, "p") == p and value(r, "q") == q]
                l = [r for r in lr if value(r, "p") == p and value(r, "q") == q]
                grids.append([dataset, f"{p:g}", f"{q:g}",
                              fmt([value(r, "micro_f1_mean_over_splits") for r in c]),
                              fmt([value(r, "macro_f1_mean_over_splits") for r in c]),
                              fmt([value(r, "auc") for r in l]), fmt([value(r, "ap") for r in l])])

    community_rows = []
    for dataset in DATASETS:
        for model in ("deepwalk_original", "deepwalk_unified"):
            rows = [r for r in communities if r["dataset"] == dataset and r["model"] == model]
            community_rows.append([dataset, model, rows[0]["k"], fmt([value(r, "nmi") for r in rows]), fmt([value(r, "ari") for r in rows])])

    sensitivity_rows = []
    for nw, ep in ((10, 1), (20, 1), (10, 5), (20, 5)):
        rows = [r for r in sensitivity if int(r["num_walks"]) == nw and int(r["epochs"]) == ep]
        sensitivity_rows.append([f"{nw}/{ep}", fmt([value(r, "auc") for r in rows]), fmt([value(r, "ap") for r in rows])])

    timing_rows = []
    for dataset in DATASETS:
        for model in ("deepwalk_original", "deepwalk_unified", "node2vec_final"):
            rows = [r for r in timings[dataset] if r["model"] == model and r["stage"] == "word2vec"
                    and r.get("num_walks") == "20" and r.get("epochs") == "5"]
            if rows:
                timing_rows.append([dataset, model, str(len(rows)), fmt([value(r, "wall_seconds") for r in rows], 2),
                                    f"{min(value(r, 'wall_seconds') for r in rows):.2f}–{max(value(r, 'wall_seconds') for r in rows):.2f}"])

    return "\n".join([
        "## groups23_full_20261129 — objective ablation and fixed-sampler results",
        "",
        f"Source of current-run metrics: CSV files in `{RUN.relative_to(ROOT).as_posix()}/` only, including the additional saved objective-community and unified link-sensitivity CSVs. All tables use `num_walks=20, epochs=5` unless their note says otherwise. The two DeepWalk objective labels are `deepwalk_original (hs=1, negative=0)` and `deepwalk_unified (hs=0, negative=5)`. All walks use `standardwalk_v1`; tuned Node2Vec rows use `rejection_v2`.",
        "",
        "For seed-level summaries, `±` is the sample standard deviation (`ddof=1`) across three embedding seeds. Node-classification per-seed scores average three fixed splits; the split-std column is the average of each seed's population split standard deviation (`ddof=0`). Tuning grid rows average the three validation splits within each embedding seed before the seed summary. Link tuning uses the validation edge split seed 700. These results have only three embedding seeds, so small differences are descriptive and not strong significance evidence.",
        "",
        "### Objective ablation — node classification",
        "",
        "Entries are `Micro-F1 mean ± seed SD / Macro-F1 mean ± seed SD` at the three requested train ratios. Validation/test splits are three per seed.",
        "",
        md_table(["Dataset", "Train", "Original Micro", "Original Macro", "Unified Micro", "Unified Macro"],
                 [[r[0], r[1], r[2], r[3], r[4], r[5]] for r in ablation]),
        "",
        "### Objective ablation — link prediction",
        "",
        "Ten percent of graph edges are held out and embeddings are retrained on the remaining graph; equal-count non-edges are sampled. `±` is across the three link split seeds.",
        "",
        md_table(["Dataset", "Objective", "AUC", "AP"], ablation_lp),
        "",
        "### Same objective — unified DeepWalk vs selected Node2Vec",
        "",
        "Both use `hs=0, negative=5`. Classification uses the classification-selected `(p,q)`; link prediction uses the independently link-selected `(p,q)`. With these selected settings, differences in the headline Micro/Macro-F1, AUC and AP are below 0.01 for these datasets. The objective effect itself varies by dataset and task.",
        "",
        md_table(["Dataset", "Train", "Unified Micro", "Unified Macro", "Node2Vec p,q", "Node2Vec Micro", "Node2Vec Macro"], selected_nc),
        "",
        md_table(["Dataset", "Model / link-selected p,q", "AUC", "AP"], selected_lp),
        "",
        "### Node2Vec full 3×3 validation grids",
        "",
        "Classification tuning: `num_walks=10, epochs=1`, validation train ratio 50%, split seeds 101/202/303; per embedding seed values are averaged over those splits. Link tuning uses `num_walks=10, epochs=1` and validation edge split seed 700. Means and sample SDs below are across three embedding seeds. Examples: on BlogCatalog, class-tuning `(p,q)=(1,1)` vs `(4,4)` differs by 0.0060 Micro-F1 and 0.0061 Macro-F1, within the combined seed SDs (about 0.0078 and 0.0079). BlogCatalog validation AUC for `(0.25,0.25)` vs `(1,1)` differs by 0.0009, within the combined SD (0.0032); `(0.25,4)` vs `(4,4)` differs by 0.0234, well beyond the combined SD (0.0030). Thus nearby points can be within seed noise while some grid extremes are not. With three seeds this remains descriptive rather than a formal significance test.",
        "",
        md_table(["Dataset", "p", "q", "Validation Micro-F1", "Validation Macro-F1", "Validation AUC", "Validation AP"], grids),
        "",
        "### Objective-stage community detection",
        "",
        "K-Means uses the same settings as `final_community_detection`: `k` equals the number of classes, `random_state=seed`, `n_init=10`. These scores reuse the already saved objective-stage embeddings; no embedding training was performed for this table.",
        "",
        md_table(["Dataset", "Model", "k", "NMI", "ARI"], community_rows),
        "",
        "### BlogCatalog DeepWalk unified link sensitivity",
        "",
        "All four configurations use `p=q=1`, `hs=0, negative=5`, identical split seeds 0/1/2, and embeddings retrained on each seed's graph with held-out edges removed. The 20/5 rows match the objective-stage AUC/AP because the saved config-matched embeddings were reused.",
        "",
        md_table(["num_walks / epochs", "AUC", "AP"], sensitivity_rows),
        "",
        "The 10/1 AUC is much higher than 20/5 on the same test split seeds (roughly 0.846 vs 0.765). This indicates the epoch/config change has a large effect; the validation-to-final difference is not explained by split choice alone. The original tuning grid also used a separate validation edge split (seed 700), while final evaluation used seeds 0–2 and selected `(p,q)` independently. Thus both protocol/split difficulty and the one-epoch versus five-epoch training setting contribute; these measurements do not isolate a single causal mechanism such as overfitting.",
        "",
        "### Measured Word2Vec time — full configuration",
        "",
        "`num_walks=20, epochs=5`; timings are from the run's recorded `word2vec` stage. Each mean and sample SD covers six fits: three full-graph objective/classification embeddings and three link-prediction embeddings retrained after edge removal. Units are seconds.",
        "",
        md_table(["Dataset", "Model", "Fits", "Word2Vec seconds, mean ± SD", "Observed range"], timing_rows),
        "",
        "For the selected same-objective comparison, DeepWalk unified and final Node2Vec have similar Word2Vec times. The much slower `deepwalk_original` values use `hs=1, negative=0`, so those timings are not evidence that DeepWalk walks are intrinsically slower.",
        "",
        "### Split/config evidence",
        "",
        "The saved `.npz` configs for one `deepwalk_original` and one `deepwalk_unified` embedding per dataset record respectively `hs=1, negative=0` and `hs=0, negative=5`, with `window=10`, `vector_size=128`, and `workers=4` (all three datasets use `walk_length=40, num_walks=20, epochs=5`). For BlogCatalog seeds 0–2, objective-stage and final-stage held-out edge-list SHA-256 values match exactly. Node-classification tuning uses validation split seeds 101/202/303, but does not reserve those nodes away from final test splits; validation and final test node sets overlap. For the 15 validation/final split pairs, validation-held-out nodes overlapped final test nodes by 2,320–2,357 nodes at 10% train, 1,266–1,330 at 50%, and 240–271 at 90%. Validation-train nodes also overlapped those final test sets. This is not a fully disjoint node-level validation protocol.",
        "",
        "Artifacts: `objective_community_recomputed.csv`, `pyg_blogcatalog_link_sensitivity_unified.csv`, `pyg_blogcatalog_link_sensitivity_unified_timings.csv`, and the original block/tuning/timing CSVs in this run folder.",
        "",
    ])


def main() -> None:
    text = DOC.read_text(encoding="utf-8")
    current = current_section()
    superseded = legacy_section()
    start = text.find("## Key findings")
    end = text.find("## Observed dataset statistics", start)
    if start < 0 or end < 0:
        raise RuntimeError("Could not locate results overview insertion point")
    intro = "\n".join([
        "## Key findings",
        "",
        "- The completed `groups23_full_20261129` CSVs separate the original and unified Word2Vec objectives. Under the unified objective, selected Node2Vec and DeepWalk differences are below 0.01 in the reported headline metrics; objective effects vary by dataset and task.",
        "- Raw-feature GraphSAGE remains much stronger than embedding-only node classification on pyg_blogcatalog; it uses node features and is not a walk-only comparison.",
        "- Earlier Node2Vec figures from before the validated sampler/objective-controlled run are explicitly retained below under **Superseded** and should not be used as current evidence.",
        "- The current Word2Vec timings are reported by model/objective below. Comparing different `hs`/`negative` objectives does not isolate walk-generation speed.",
        "",
        current,
        "",
        superseded,
        "",
    ])
    text = text[:start] + intro + text[end:]
    text = text.replace("## Node2Vec validation tuning", "## Historical Node2Vec validation tuning (superseded)")
    text = text.replace("## Link prediction", "## Historical link prediction (Node2Vec rows superseded)")
    text = text.replace("## Community detection", "## Historical community detection (Node2Vec rows superseded)")
    text = text.replace("## Node classification — Musae", "## Historical node classification — Musae (Node2Vec rows superseded)")
    text = text.replace("- DeepWalk preserves this repository’s existing Word2Vec setting `hs=1` while Gensim’s default `negative=5` remains enabled. Gensim warns that both objectives are active; this report preserves that existing behavior rather than changing the model semantics.",
                        "- Historical runs combined DeepWalk `hs=1` with `negative=5`. The current objective ablation records the original setting as `hs=1, negative=0` and the shared objective as `hs=0, negative=5`.")
    text = text.replace("- **Node2Vec led link prediction on both Musae graphs.** On Facebook it reached AUC 0.9676 and AP 0.9712; on LastFM Asia it reached AUC 0.9019 and AP 0.9185. These are means over three seeds.",
                        "- Prior Node2Vec link-prediction numbers are now marked superseded because the old sampler/objective setup was not a valid controlled comparison; see the explicit historical table above.")
    DOC.write_text(text, encoding="utf-8")
    print("UPDATED", DOC)
    print("SOURCE_RUN", RUN)
    print("CURRENT_SECTION_CHARS", len(current))
    print("SUPERSEDED_SECTION_CHARS", len(superseded))


if __name__ == "__main__":
    main()
