# Graph Embeddings for Social Network Analysis — Results

Benchmark results from the cache-only Musae and PyG runs. All embeddings use 128 dimensions, walk length 40, and window 10. DeepWalk and final Node2Vec use `num_walks=20`, `epochs=5`, and three embedding seeds unless noted. Node2Vec uses rejection sampling. The added BlogCatalog link-sensitivity check trained the nine non-cached `(num_walks, epochs)` configurations; the `20/5` embeddings were reused from the completed run.

## Key findings

- The objective effect depends on dataset, task and training budget; no mechanism is established. Comparisons are paired by seed and use the recorded CSVs.
- On pyg_blogcatalog at 50% train, raw-feature LR reached Micro/Macro-F1 0.9141/0.9127 and GraphSAGE reached 0.9133/0.9111; at 90%, LR reached 0.9310/0.9300 and GraphSAGE 0.9038/0.9042. Both use node features, while DeepWalk/Node2Vec use embeddings.
- Earlier Node2Vec figures from before the validated sampler/objective-controlled run are explicitly retained below under **Superseded** and should not be used as current evidence.
- The current Word2Vec timings are reported by model/objective below. Comparing different `hs`/`negative` objectives does not isolate walk-generation speed.

## groups23_full_20261129 — objective ablation and fixed-sampler results

Source of current-run metrics: CSV files in `results/groups23_groups23_full_20261129/config_c94eea9a08afbdf2/` only, including the additional saved objective-community and unified link-sensitivity CSVs. All tables use `num_walks=20, epochs=5` unless their note says otherwise. The two DeepWalk objective labels are `deepwalk_original (hs=1, negative=0)` and `deepwalk_unified (hs=0, negative=5)`. All walks use `standardwalk_v1`; tuned Node2Vec rows use `rejection_v2`.

For seed-level summaries, `±` is the sample standard deviation (`ddof=1`) across three embedding seeds. Node-classification per-seed scores average three fixed splits; the split-std column is the average of each seed's population split standard deviation (`ddof=0`). Tuning grid rows average the three validation splits within each embedding seed before the seed summary. Link tuning uses the validation edge split seed 700. These results have only three embedding seeds, so small differences are descriptive and not strong significance evidence.

### Objective ablation — node classification

Entries are `Micro-F1 mean ± seed SD / Macro-F1 mean ± seed SD` at the three requested train ratios. Validation/test splits are three per seed.

| Dataset | Train | Original Micro | Original Macro | Unified Micro | Unified Macro |
|---|---|---|---|---|---|
| lastfm_asia | 10% | 0.8337 ± 0.0023 | 0.7487 ± 0.0030 | 0.8305 ± 0.0030 | 0.7398 ± 0.0051 |
| lastfm_asia | 50% | 0.8620 ± 0.0023 | 0.7856 ± 0.0024 | 0.8559 ± 0.0024 | 0.7817 ± 0.0007 |
| lastfm_asia | 90% | 0.8724 ± 0.0046 | 0.8043 ± 0.0091 | 0.8627 ± 0.0024 | 0.7973 ± 0.0155 |
| facebook | 10% | 0.8817 ± 0.0022 | 0.8714 ± 0.0026 | 0.8701 ± 0.0023 | 0.8588 ± 0.0025 |
| facebook | 50% | 0.8998 ± 0.0019 | 0.8913 ± 0.0022 | 0.8884 ± 0.0038 | 0.8785 ± 0.0047 |
| facebook | 90% | 0.9012 ± 0.0032 | 0.8916 ± 0.0039 | 0.8894 ± 0.0017 | 0.8792 ± 0.0022 |
| pyg_blogcatalog | 10% | 0.6120 ± 0.0025 | 0.6067 ± 0.0033 | 0.5832 ± 0.0033 | 0.5790 ± 0.0038 |
| pyg_blogcatalog | 50% | 0.6716 ± 0.0015 | 0.6661 ± 0.0018 | 0.6587 ± 0.0009 | 0.6543 ± 0.0007 |
| pyg_blogcatalog | 90% | 0.7047 ± 0.0088 | 0.7005 ± 0.0082 | 0.6908 ± 0.0138 | 0.6871 ± 0.0133 |

### Objective ablation — link prediction

Ten percent of graph edges are held out and embeddings are retrained on the remaining graph; equal-count non-edges are sampled. `±` is across the three link split seeds.

| Dataset | Objective | AUC | AP |
|---|---|---|---|
| lastfm_asia | deepwalk_original | 0.8968 ± 0.0074 | 0.9054 ± 0.0066 |
| lastfm_asia | deepwalk_unified | 0.9106 ± 0.0188 | 0.9219 ± 0.0121 |
| facebook | deepwalk_original | 0.9387 ± 0.0010 | 0.9396 ± 0.0007 |
| facebook | deepwalk_unified | 0.9673 ± 0.0038 | 0.9711 ± 0.0031 |
| pyg_blogcatalog | deepwalk_original | 0.7938 ± 0.0011 | 0.7909 ± 0.0016 |
| pyg_blogcatalog | deepwalk_unified | 0.7646 ± 0.0025 | 0.7664 ± 0.0028 |

### Same objective — unified DeepWalk vs selected Node2Vec

Both use `hs=0, negative=5`. Classification uses the classification-selected `(p,q)`; link prediction uses the independently link-selected `(p,q)`. With these selected settings, differences in the headline Micro/Macro-F1, AUC and AP are below 0.01 for these datasets. The objective effect depends on dataset, task and training budget; no mechanism is established.

| Dataset | Train | Unified Micro | Unified Macro | Node2Vec p,q | Node2Vec Micro | Node2Vec Macro |
|---|---|---|---|---|---|---|
| lastfm_asia | 10% | 0.8305 ± 0.0030 | 0.7398 ± 0.0051 | (0.25,0.25) | 0.8302 ± 0.0006 | 0.7372 ± 0.0076 |
| lastfm_asia | 50% | 0.8559 ± 0.0024 | 0.7817 ± 0.0007 | (0.25,0.25) | 0.8555 ± 0.0012 | 0.7788 ± 0.0016 |
| lastfm_asia | 90% | 0.8627 ± 0.0024 | 0.7973 ± 0.0155 | (0.25,0.25) | 0.8630 ± 0.0056 | 0.7950 ± 0.0152 |
| facebook | 10% | 0.8701 ± 0.0023 | 0.8588 ± 0.0025 | (4.0,0.25) | 0.8710 ± 0.0018 | 0.8602 ± 0.0020 |
| facebook | 50% | 0.8884 ± 0.0038 | 0.8785 ± 0.0047 | (4.0,0.25) | 0.8900 ± 0.0010 | 0.8806 ± 0.0008 |
| facebook | 90% | 0.8894 ± 0.0017 | 0.8792 ± 0.0022 | (4.0,0.25) | 0.8919 ± 0.0040 | 0.8817 ± 0.0040 |
| pyg_blogcatalog | 10% | 0.5832 ± 0.0033 | 0.5790 ± 0.0038 | (4.0,4.0) | 0.5863 ± 0.0040 | 0.5818 ± 0.0037 |
| pyg_blogcatalog | 50% | 0.6587 ± 0.0009 | 0.6543 ± 0.0007 | (4.0,4.0) | 0.6662 ± 0.0026 | 0.6615 ± 0.0025 |
| pyg_blogcatalog | 90% | 0.6908 ± 0.0138 | 0.6871 ± 0.0133 | (4.0,4.0) | 0.6910 ± 0.0080 | 0.6865 ± 0.0061 |

| Dataset | Model / link-selected p,q | AUC | AP |
|---|---|---|---|
| lastfm_asia | deepwalk_unified (1,1) | 0.9106 ± 0.0188 | 0.9219 ± 0.0121 |
| lastfm_asia | node2vec_final (4.0,4.0) | 0.9058 ± 0.0124 | 0.9215 ± 0.0060 |
| facebook | deepwalk_unified (1,1) | 0.9673 ± 0.0038 | 0.9711 ± 0.0031 |
| facebook | node2vec_final (4.0,4.0) | 0.9643 ± 0.0035 | 0.9709 ± 0.0024 |
| pyg_blogcatalog | deepwalk_unified (1,1) | 0.7646 ± 0.0025 | 0.7664 ± 0.0028 |
| pyg_blogcatalog | node2vec_final (4.0,4.0) | 0.7674 ± 0.0060 | 0.7722 ± 0.0046 |

### Node2Vec full 3×3 validation grids

Classification tuning: `num_walks=10, epochs=1`, validation train ratio 50%, split seeds 101/202/303; per embedding seed values are averaged over those splits. Link tuning uses `num_walks=10, epochs=1` and validation edge split seed 700. Means and sample SDs below are across three embedding seeds. Examples: on BlogCatalog, class-tuning `(p,q)=(1,1)` vs `(4,4)` differs by 0.0060 Micro-F1 and 0.0061 Macro-F1, within the combined seed SDs (about 0.0078 and 0.0079). BlogCatalog validation AUC for `(0.25,0.25)` vs `(1,1)` differs by 0.0009, within the combined SD (0.0032); `(0.25,4)` vs `(4,4)` differs by 0.0234, well beyond the combined SD (0.0030). Thus nearby points can be within seed noise while some grid extremes are not. With three seeds this remains descriptive rather than a formal significance test.

| Dataset | p | q | Validation Micro-F1 | Validation Macro-F1 | Validation AUC | Validation AP |
|---|---|---|---|---|---|---|
| lastfm_asia | 0.25 | 0.25 | 0.8642 ± 0.0017 | 0.7900 ± 0.0034 | 0.9057 ± 0.0038 | 0.9303 ± 0.0026 |
| lastfm_asia | 0.25 | 1 | 0.8618 ± 0.0022 | 0.7880 ± 0.0040 | 0.9023 ± 0.0034 | 0.9312 ± 0.0011 |
| lastfm_asia | 0.25 | 4 | 0.8578 ± 0.0014 | 0.7876 ± 0.0016 | 0.8985 ± 0.0054 | 0.9297 ± 0.0025 |
| lastfm_asia | 1 | 0.25 | 0.8615 ± 0.0007 | 0.7889 ± 0.0002 | 0.9091 ± 0.0080 | 0.9314 ± 0.0030 |
| lastfm_asia | 1 | 1 | 0.8633 ± 0.0022 | 0.7902 ± 0.0020 | 0.9040 ± 0.0025 | 0.9311 ± 0.0009 |
| lastfm_asia | 1 | 4 | 0.8634 ± 0.0009 | 0.7887 ± 0.0015 | 0.9073 ± 0.0017 | 0.9336 ± 0.0009 |
| lastfm_asia | 4 | 0.25 | 0.8611 ± 0.0011 | 0.7862 ± 0.0018 | 0.9098 ± 0.0081 | 0.9308 ± 0.0040 |
| lastfm_asia | 4 | 1 | 0.8628 ± 0.0006 | 0.7887 ± 0.0008 | 0.9057 ± 0.0034 | 0.9336 ± 0.0013 |
| lastfm_asia | 4 | 4 | 0.8639 ± 0.0003 | 0.7898 ± 0.0024 | 0.9140 ± 0.0034 | 0.9370 ± 0.0018 |
| facebook | 0.25 | 0.25 | 0.8970 ± 0.0007 | 0.8894 ± 0.0006 | 0.9705 ± 0.0018 | 0.9774 ± 0.0003 |
| facebook | 0.25 | 1 | 0.8891 ± 0.0018 | 0.8801 ± 0.0025 | 0.9697 ± 0.0003 | 0.9781 ± 0.0006 |
| facebook | 0.25 | 4 | 0.8715 ± 0.0031 | 0.8613 ± 0.0028 | 0.9695 ± 0.0018 | 0.9787 ± 0.0007 |
| facebook | 1 | 0.25 | 0.8957 ± 0.0016 | 0.8883 ± 0.0022 | 0.9722 ± 0.0021 | 0.9783 ± 0.0009 |
| facebook | 1 | 1 | 0.8952 ± 0.0011 | 0.8876 ± 0.0014 | 0.9717 ± 0.0022 | 0.9787 ± 0.0012 |
| facebook | 1 | 4 | 0.8862 ± 0.0032 | 0.8767 ± 0.0036 | 0.9720 ± 0.0014 | 0.9794 ± 0.0008 |
| facebook | 4 | 0.25 | 0.8976 ± 0.0024 | 0.8904 ± 0.0028 | 0.9730 ± 0.0030 | 0.9786 ± 0.0015 |
| facebook | 4 | 1 | 0.8956 ± 0.0016 | 0.8876 ± 0.0022 | 0.9721 ± 0.0021 | 0.9786 ± 0.0011 |
| facebook | 4 | 4 | 0.8954 ± 0.0016 | 0.8882 ± 0.0016 | 0.9740 ± 0.0008 | 0.9798 ± 0.0007 |
| pyg_blogcatalog | 0.25 | 0.25 | 0.6739 ± 0.0009 | 0.6635 ± 0.0024 | 0.8436 ± 0.0024 | 0.8385 ± 0.0021 |
| pyg_blogcatalog | 0.25 | 1 | 0.6728 ± 0.0020 | 0.6635 ± 0.0019 | 0.8382 ± 0.0031 | 0.8354 ± 0.0037 |
| pyg_blogcatalog | 0.25 | 4 | 0.6692 ± 0.0050 | 0.6608 ± 0.0049 | 0.8239 ± 0.0020 | 0.8247 ± 0.0020 |
| pyg_blogcatalog | 1 | 0.25 | 0.6741 ± 0.0015 | 0.6636 ± 0.0015 | 0.8431 ± 0.0013 | 0.8382 ± 0.0016 |
| pyg_blogcatalog | 1 | 1 | 0.6781 ± 0.0060 | 0.6687 ± 0.0057 | 0.8445 ± 0.0021 | 0.8406 ± 0.0024 |
| pyg_blogcatalog | 1 | 4 | 0.6819 ± 0.0050 | 0.6729 ± 0.0051 | 0.8453 ± 0.0010 | 0.8442 ± 0.0006 |
| pyg_blogcatalog | 4 | 0.25 | 0.6715 ± 0.0063 | 0.6613 ± 0.0065 | 0.8408 ± 0.0022 | 0.8357 ± 0.0020 |
| pyg_blogcatalog | 4 | 1 | 0.6767 ± 0.0025 | 0.6670 ± 0.0025 | 0.8463 ± 0.0023 | 0.8425 ± 0.0026 |
| pyg_blogcatalog | 4 | 4 | 0.6841 ± 0.0049 | 0.6748 ± 0.0054 | 0.8473 ± 0.0022 | 0.8462 ± 0.0019 |

### Objective-stage community detection

K-Means uses the same settings as `final_community_detection`: `k` equals the number of classes, `random_state=seed`, `n_init=10`. These scores reuse the already saved objective-stage embeddings; no embedding training was performed for this table.

| Dataset | Model | k | NMI | ARI |
|---|---|---|---|---|
| lastfm_asia | deepwalk_original | 18 | 0.6364 ± 0.0095 | 0.5672 ± 0.0158 |
| lastfm_asia | deepwalk_unified | 18 | 0.6119 ± 0.0026 | 0.5024 ± 0.0321 |
| facebook | deepwalk_original | 4 | 0.2761 ± 0.1080 | 0.2704 ± 0.1094 |
| facebook | deepwalk_unified | 4 | 0.3077 ± 0.0052 | 0.2894 ± 0.0055 |
| pyg_blogcatalog | deepwalk_original | 6 | 0.1902 ± 0.0323 | 0.0928 ± 0.0152 |
| pyg_blogcatalog | deepwalk_unified | 6 | 0.1975 ± 0.0183 | 0.1070 ± 0.0194 |

### BlogCatalog DeepWalk unified link sensitivity

All four configurations use `p=q=1`, `hs=0, negative=5`, identical split seeds 0/1/2, and embeddings retrained on each seed's graph with held-out edges removed. The 20/5 rows match the objective-stage AUC/AP because the saved config-matched embeddings were reused.

| num_walks / epochs | AUC | AP |
|---|---|---|
| 10/1 | 0.8458 ± 0.0032 | 0.8408 ± 0.0025 |
| 20/1 | 0.8204 ± 0.0028 | 0.8199 ± 0.0040 |
| 10/5 | 0.7625 ± 0.0086 | 0.7651 ± 0.0071 |
| 20/5 | 0.7646 ± 0.0025 | 0.7664 ± 0.0028 |

The 10/1 AUC is much higher than 20/5 on the same test split seeds (roughly 0.846 vs 0.765). This indicates the epoch/config change has a large effect; the validation-to-final difference is not explained by split choice alone. The original tuning grid also used a separate validation edge split (seed 700), while final evaluation used seeds 0–2 and selected `(p,q)` independently. Thus both protocol/split difficulty and the one-epoch versus five-epoch training setting contribute; these measurements do not isolate a single causal mechanism such as overfitting.

### Measured Word2Vec time — full configuration

`num_walks=20, epochs=5`; timings are from the run's recorded `word2vec` stage. Each mean and sample SD covers six fits: three full-graph objective/classification embeddings and three link-prediction embeddings retrained after edge removal. Units are seconds.

| Dataset | Model | Fits | Word2Vec seconds, mean ± SD | Observed range |
|---|---|---|---|---|
| lastfm_asia | deepwalk_original | 6 | 129.71 ± 10.88 | 119.01–143.38 |
| lastfm_asia | deepwalk_unified | 6 | 86.65 ± 8.64 | 79.80–103.94 |
| lastfm_asia | node2vec_final | 6 | 79.75 ± 5.51 | 73.97–86.35 |
| facebook | deepwalk_original | 6 | 421.85 ± 13.58 | 411.80–446.86 |
| facebook | deepwalk_unified | 6 | 300.02 ± 6.81 | 291.23–310.67 |
| facebook | node2vec_final | 6 | 288.09 ± 26.16 | 264.33–324.66 |
| pyg_blogcatalog | deepwalk_original | 6 | 85.36 ± 0.37 | 84.99–86.00 |
| pyg_blogcatalog | deepwalk_unified | 6 | 60.05 ± 0.14 | 59.83–60.21 |
| pyg_blogcatalog | node2vec_final | 6 | 59.01 ± 0.32 | 58.52–59.51 |

For the selected same-objective comparison, DeepWalk unified and final Node2Vec have similar Word2Vec times. The much slower `deepwalk_original` values use `hs=1, negative=0`, so those timings are not evidence that DeepWalk walks are intrinsically slower.

### Split/config evidence

The saved `.npz` configs for one `deepwalk_original` and one `deepwalk_unified` embedding per dataset record respectively `hs=1, negative=0` and `hs=0, negative=5`, with `window=10`, `vector_size=128`, and `workers=4` (all three datasets use `walk_length=40, num_walks=20, epochs=5`). For BlogCatalog seeds 0–2, objective-stage and final-stage held-out edge-list SHA-256 values match exactly. Node-classification tuning uses validation split seeds 101/202/303, but does not reserve those nodes away from final test splits; validation and final test node sets overlap. For the 15 validation/final split pairs, validation-held-out nodes overlapped final test nodes by 2,320–2,357 nodes at 10% train, 1,266–1,330 at 50%, and 240–271 at 90%. Validation-train nodes also overlapped those final test sets. This is not a fully disjoint node-level validation protocol.

Artifacts: `objective_community_recomputed.csv`, `pyg_blogcatalog_link_sensitivity_unified.csv`, `pyg_blogcatalog_link_sensitivity_unified_timings.csv`, and the original block/tuning/timing CSVs in this run folder.


## Superseded — historical Node2Vec results

These pre-validation results are retained only for traceability. All rows were `num_walks=20, epochs=5`, three seeds, and the old Node2Vec Word2Vec objective (`hs=0, negative=5`) with the old rejection sampler. The LastFM Asia run used `(p,q)=(4,1)`, a transition configuration shown to be biased by that sampler; Facebook used `(1,1)`, which followed the DeepWalk walk path and also differed in Word2Vec objective from the historical DeepWalk baseline. BlogCatalog's earlier `(4,4)` row predates the fixed-sampler/objective-controlled run and is not the current headline. Do not interpret these rows as a valid model comparison.

Old node classification is shown as `Micro/Macro` at 50% and 90%; link columns are `AUC/AP`; community columns are `NMI/ARI`. Values and standard deviations were read from archived CSVs under `results/musae_rejection_sampling_graphsage_20261128_2315/` and `results/n2v_rejection_sampling_10w1e_20w5e_blogcatalog_20261128_222119/`.

| Dataset | Old p,q | Old node classification | Old link prediction | Old community detection |
|---|---|---|---|---|
| lastfm_asia | (4,1) | 50% 0.8584±0.0003/0.7859±0.0005; 90% 0.8616±0.0012/0.7920±0.0032 | 0.9019±0.0078 / 0.9185±0.0059 | 0.6073±0.0090 / 0.4902±0.0256 |
| facebook | (1,1) | 50% 0.8876±0.0026/0.8779±0.0033; 90% 0.8902±0.0036/0.8805±0.0046 | 0.9676±0.0028 / 0.9712±0.0023 | 0.3085±0.0034 / 0.2902±0.0034 |
| pyg_blogcatalog | (4,4) | 50% 0.6654±0.0022/0.6608±0.0026; 90% 0.6872±0.0016/0.6817±0.0018 | 0.7674±0.0031 / 0.7726±0.0028 | 0.2210±0.0248 / 0.1175±0.0180 |

## Observed dataset statistics

Directed edges were undirected and self-loops removed. The Musae loaders map the single target label per node to integer IDs.

| Dataset variant | Nodes | Undirected edges | Classes |
|---|---:|---:|---:|
| `lastfm_asia` | 7,624 | 27,806 | 18 |
| `facebook` | 22,470 | 170,823 | 4 |
| `pyg_blogcatalog` | 5,196 | 171,743 | 6 |

## Embedding visualizations

UMAP was not installed in the environment, so the saved seed-0 embeddings were projected with t-SNE (`perplexity=30`, 1,000 iterations, fixed plotting seed). Each point is colored by its ground-truth class ID. These projections are illustrative; the plotted coordinates are not used by the evaluation metrics.

**LastFM Asia — DeepWalk, num_walks=20, epochs=5, seed 0**

![t-SNE of lastfm_asia DeepWalk seed 0](results/plots/tsne_lastfm_asia_deepwalk_num_walks20_epochs5_seed0.png)

**pyg_blogcatalog — DeepWalk, num_walks=20, epochs=5, seed 0**

![t-SNE of pyg_blogcatalog DeepWalk seed 0](results/plots/tsne_pyg_blogcatalog_deepwalk_num_walks20_epochs5_seed0.png)

## Historical node classification — Musae (Node2Vec rows superseded)

DeepWalk and Node2Vec use `num_walks=20, epochs=5`. For each ratio, the mean and standard deviation are calculated across the three embedding seeds using each seed’s 10-split mean. Parentheses show the mean within-seed split standard deviation.

| Dataset | Model | Train ratio | Micro-F1 (seed mean ± seed std; split std) | Macro-F1 (seed mean ± seed std; split std) |
|---|---|---:|---:|---:|
| `lastfm_asia` | deepwalk | 10% | 0.8341 ± 0.0009 (0.0054) | 0.7483 ± 0.0013 (0.0115) |
| `lastfm_asia` | deepwalk | 20% | 0.8442 ± 0.0011 (0.0033) | 0.7658 ± 0.0008 (0.0066) |
| `lastfm_asia` | deepwalk | 30% | 0.8529 ± 0.0009 (0.0028) | 0.7783 ± 0.0005 (0.0047) |
| `lastfm_asia` | deepwalk | 40% | 0.8583 ± 0.0010 (0.0032) | 0.7845 ± 0.0017 (0.0058) |
| `lastfm_asia` | deepwalk | 50% | 0.8632 ± 0.0017 (0.0049) | 0.7910 ± 0.0011 (0.0078) |
| `lastfm_asia` | deepwalk | 60% | 0.8657 ± 0.0014 (0.0047) | 0.7941 ± 0.0006 (0.0085) |
| `lastfm_asia` | deepwalk | 70% | 0.8695 ± 0.0015 (0.0055) | 0.7984 ± 0.0013 (0.0101) |
| `lastfm_asia` | deepwalk | 80% | 0.8707 ± 0.0005 (0.0058) | 0.7980 ± 0.0005 (0.0119) |
| `lastfm_asia` | deepwalk | 90% | 0.8707 ± 0.0018 (0.0119) | 0.8011 ± 0.0010 (0.0211) |
| `lastfm_asia` | node2vec | 10% | 0.8309 ± 0.0012 (0.0046) | 0.7341 ± 0.0016 (0.0166) |
| `lastfm_asia` | node2vec | 20% | 0.8397 ± 0.0001 (0.0024) | 0.7574 ± 0.0009 (0.0087) |
| `lastfm_asia` | node2vec | 30% | 0.8467 ± 0.0002 (0.0032) | 0.7717 ± 0.0003 (0.0045) |
| `lastfm_asia` | node2vec | 40% | 0.8529 ± 0.0002 (0.0042) | 0.7795 ± 0.0003 (0.0071) |
| `lastfm_asia` | node2vec | 50% | 0.8584 ± 0.0003 (0.0048) | 0.7859 ± 0.0005 (0.0087) |
| `lastfm_asia` | node2vec | 60% | 0.8602 ± 0.0007 (0.0044) | 0.7885 ± 0.0010 (0.0083) |
| `lastfm_asia` | node2vec | 70% | 0.8625 ± 0.0006 (0.0062) | 0.7916 ± 0.0013 (0.0098) |
| `lastfm_asia` | node2vec | 80% | 0.8633 ± 0.0010 (0.0073) | 0.7900 ± 0.0008 (0.0121) |
| `lastfm_asia` | node2vec | 90% | 0.8616 ± 0.0012 (0.0128) | 0.7920 ± 0.0032 (0.0276) |
| `facebook` | deepwalk | 10% | 0.8838 ± 0.0013 (0.0026) | 0.8733 ± 0.0018 (0.0030) |
| `facebook` | deepwalk | 20% | 0.8958 ± 0.0013 (0.0016) | 0.8867 ± 0.0017 (0.0019) |
| `facebook` | deepwalk | 30% | 0.9002 ± 0.0010 (0.0015) | 0.8914 ± 0.0012 (0.0017) |
| `facebook` | deepwalk | 40% | 0.9024 ± 0.0007 (0.0018) | 0.8938 ± 0.0009 (0.0020) |
| `facebook` | deepwalk | 50% | 0.9034 ± 0.0008 (0.0023) | 0.8950 ± 0.0010 (0.0025) |
| `facebook` | deepwalk | 60% | 0.9044 ± 0.0009 (0.0026) | 0.8962 ± 0.0011 (0.0028) |
| `facebook` | deepwalk | 70% | 0.9049 ± 0.0005 (0.0034) | 0.8968 ± 0.0006 (0.0037) |
| `facebook` | deepwalk | 80% | 0.9047 ± 0.0003 (0.0043) | 0.8968 ± 0.0003 (0.0045) |
| `facebook` | deepwalk | 90% | 0.9063 ± 0.0013 (0.0063) | 0.8980 ± 0.0014 (0.0075) |
| `facebook` | node2vec | 10% | 0.8689 ± 0.0023 (0.0024) | 0.8572 ± 0.0029 (0.0025) |
| `facebook` | node2vec | 20% | 0.8802 ± 0.0030 (0.0022) | 0.8695 ± 0.0036 (0.0023) |
| `facebook` | node2vec | 30% | 0.8850 ± 0.0028 (0.0019) | 0.8749 ± 0.0035 (0.0021) |
| `facebook` | node2vec | 40% | 0.8872 ± 0.0028 (0.0019) | 0.8774 ± 0.0034 (0.0021) |
| `facebook` | node2vec | 50% | 0.8876 ± 0.0026 (0.0024) | 0.8779 ± 0.0033 (0.0026) |
| `facebook` | node2vec | 60% | 0.8885 ± 0.0025 (0.0027) | 0.8790 ± 0.0033 (0.0029) |
| `facebook` | node2vec | 70% | 0.8888 ± 0.0028 (0.0033) | 0.8795 ± 0.0037 (0.0034) |
| `facebook` | node2vec | 80% | 0.8882 ± 0.0029 (0.0040) | 0.8791 ± 0.0036 (0.0042) |
| `facebook` | node2vec | 90% | 0.8902 ± 0.0036 (0.0073) | 0.8805 ± 0.0046 (0.0080) |

## Historical Node2Vec validation tuning (superseded)

Tuning grid `p,q ∈ {1,4}`, `num_walks=10`, `epochs=1`, validation train ratio 80%, split seed 71. The test split was not used. The selected setting is marked **selected**.

| Dataset | p | q | Validation Micro-F1 | Validation Macro-F1 |
|---|---:|---:|---:|---:|
| `lastfm_asia` | 1.0 | 1.0 | 0.8682 | 0.7920 |
| `lastfm_asia` | 1.0 | 4.0 | 0.8682 | 0.7879 |
| `lastfm_asia` | 4.0 | 1.0 | 0.8695 | 0.7852 — selected |
| `lastfm_asia` | 4.0 | 4.0 | 0.8636 | 0.7836 |
| `facebook` | 1.0 | 1.0 | 0.9025 | 0.8951 — selected |
| `facebook` | 1.0 | 4.0 | 0.8934 | 0.8850 |
| `facebook` | 4.0 | 1.0 | 0.9001 | 0.8930 |
| `facebook` | 4.0 | 4.0 | 0.8921 | 0.8841 |

## Historical link prediction (Node2Vec rows superseded)

10% of edges were held out. Each embedding was retrained from scratch on its reduced graph before evaluation; equal numbers of non-edges were sampled. Entries are mean ± standard deviation across three seeds. Configuration: `num_walks=20, epochs=5`.

| Dataset | Model | AUC | Average precision |
|---|---|---:|---:|
| `lastfm_asia` | deepwalk | 0.8907 ± 0.0015 | 0.8990 ± 0.0023 |
| `lastfm_asia` | node2vec | 0.9019 ± 0.0078 | 0.9185 ± 0.0059 |
| `facebook` | deepwalk | 0.9356 ± 0.0020 | 0.9340 ± 0.0021 |
| `facebook` | node2vec | 0.9676 ± 0.0028 | 0.9712 ± 0.0023 |

## Historical community detection (Node2Vec rows superseded)

K-Means used `k=18` for LastFM Asia and `k=4` for Facebook. Entries are mean ± standard deviation over three seeds; embedding configuration `num_walks=20, epochs=5`.

| Dataset | Model | k | NMI | ARI |
|---|---|---:|---:|---:|
| `lastfm_asia` | deepwalk | 18 | 0.6481 ± 0.0179 | 0.5983 ± 0.0634 |
| `lastfm_asia` | node2vec | 18 | 0.6073 ± 0.0090 | 0.4902 ± 0.0256 |
| `facebook` | deepwalk | 4 | 0.2775 ± 0.0693 | 0.2474 ± 0.0904 |
| `facebook` | node2vec | 4 | 0.3085 ± 0.0034 | 0.2902 ± 0.0034 |

## GraphSAGE and raw-feature references — pyg_blogcatalog

Historical embedding references in this table: DeepWalk hs=1,negative=5; old Node2Vec sampler. GraphSAGE and raw-feature LR use node features; LR reference statistics are from 10 split seeds (0–9), while GraphSAGE reports three training seeds (0–2), so their standard deviations use different sampling units.

Semi-supervised full-batch GraphSAGE trained for 5 epochs using the raw node features. Its `num_walks` is not applicable. DeepWalk and Node2Vec references use `num_walks=20, epochs=5`; embedding model entries are mean ± standard deviation across three embedding seeds (each evaluated over 10 splits). GraphSAGE entries are mean ± standard deviation across three training seeds.

| Model | Configuration | Train ratio | Micro-F1 mean ± std | Macro-F1 mean ± std |
|---|---|---:|---:|---:|
| deepwalk | num_walks=20, epochs=5 | 50% | 0.6725 ± 0.0030 | 0.6666 ± 0.0028 |
| deepwalk | num_walks=20, epochs=5 | 90% | 0.6905 ± 0.0035 | 0.6845 ± 0.0032 |
| node2vec | num_walks=20, epochs=5 | 50% | 0.6654 ± 0.0018 | 0.6608 ± 0.0021 |
| node2vec | num_walks=20, epochs=5 | 90% | 0.6872 ± 0.0013 | 0.6817 ± 0.0015 |
| graphsage_semi_supervised | epochs=5, num_walks=n/a | 50% | 0.9133 ± 0.0054 | 0.9111 ± 0.0061 |
| graphsage_semi_supervised | epochs=5, num_walks=n/a | 90% | 0.9038 ± 0.0253 | 0.9042 ± 0.0240 |
| logistic_regression_raw_features (uses node features) | epochs=5, num_walks=n/a | 50% | 0.9141 ± 0.0064 | 0.9127 ± 0.0066 |
| logistic_regression_raw_features (uses node features) | epochs=5, num_walks=n/a | 90% | 0.9310 ± 0.0094 | 0.9300 ± 0.0097 |

## Timing and memory

Historical timing table: DeepWalk hs=1,negative=5; old Node2Vec sampler.

All values below are **measured** unless explicitly marked projected. Per-stage records (151 total) are in `results/musae_rejection_sampling_graphsage_20261128_2315/musae_graphsage_stage_times_peak_rss.csv`; the timestamped log is in `results/logs/`.

| Dataset | Model / stage | Measured wall time | Peak RSS |
|---|---|---:|---:|
| `lastfm_asia` | deepwalk full-graph walks / Word2Vec, per seed | walks 2.7–3.6s; Word2Vec 198.9–239.9s | 0.81 GB |
| `lastfm_asia` | node2vec full-graph walks / Word2Vec, per seed | walks 5.0–21.9s; Word2Vec 7.4–94.5s | 0.74 GB |
| `facebook` | deepwalk full-graph walks / Word2Vec, per seed | walks 11.3–20.6s; Word2Vec 702.7–776.5s | 1.41 GB |
| `facebook` | node2vec full-graph walks / Word2Vec, per seed | walks 5.6–39.3s; Word2Vec 31.4–357.1s | 1.35 GB |
| `pyg_blogcatalog` | GraphSAGE 0.5 training / evaluation | training 246.8–319.2s; evaluation 36.8–158.1s | 5.23 GB |
| `pyg_blogcatalog` | GraphSAGE 0.9 training / evaluation | training 369.4–404.6s; evaluation 31.3–145.7s | 5.70 GB |
| `facebook` | Node2Vec 4-point tuning grid | **Projected:** 279.8s (4.66 min) from one pilot config plus four measured configs | Pilot max 0.91 GB |

Pilot details: Facebook Node2Vec with `p=1, q=4`, `num_walks=10`, `epochs=1` measured 0.342s alias-node preprocessing, 39.466s walk generation, and 29.983s Word2Vec training. Four-grid projection included one graph load plus four times those measured stages. The actual validation grid completed below the 45-minute limit. The benchmark run took about 3 hours 18 minutes end to end.

## Limitations

- Results generally use three seeds, which limits precision and generalization.
- The PyG BlogCatalog and Flickr datasets are variants and are not the original DeepWalk-paper datasets.
- GraphSAGE was evaluated only on pyg_blogcatalog and is a feature-based supervised model compared with structure-only embeddings.
- Flickr results cover DeepWalk only.
- LINE and SDNE were not evaluated.

## Reproducibility and interpretation

- Gensim Word2Vec used 4 workers on this machine; multithreaded training is not bitwise reproducible even with a fixed seed. Seeds control the run but small numerical variation is expected.
- Historical runs combined DeepWalk `hs=1` with `negative=5`. The current objective ablation records the original setting as `hs=1, negative=0` and the shared objective as `hs=0, negative=5`.
- Node2Vec uses the rejection-sampling transition implementation with the same p/q transition probabilities and no per-edge alias tables. This reduces memory compared with storing alias tables for every directed edge.
- The Musae datasets were loaded from local `data/musae/` files. PyG datasets were loaded from the existing local cache with downloads disabled.

## Artifacts

- Summary report: `results/musae_rejection_sampling_graphsage_20261128_2315/musae_graphsage_rejection_sampling_num_walks20_epochs5_summary.txt`
- Timestamped run log: `results/logs/musae_rejection_sampling_graphsage_num_walks20_epochs5_20261128_2315.log`
- Per-stage time / peak RSS CSV: `results/musae_rejection_sampling_graphsage_20261128_2315/musae_graphsage_stage_times_peak_rss.csv`
- Saved seed embeddings: `results/embeddings/`


## Reused-seed Musae node-classification references

Historical table: DeepWalk hs=1,negative=5; old Node2Vec sampler.

This supplemental evaluation reuses the saved full-config embeddings from the completed run (`num_walks=20`, `epochs=5`, `walk_length=40`, `window=10`, `dim=128`, seeds 0–2). No embeddings were retrained. Each embedding seed was reevaluated on 10 fixed splits at every train ratio. Embedding entries show mean ± std across embedding seeds; parentheses show mean within-seed split std. Baseline entries use 10 splits, so their std is split-to-split variability. Raw-feature LR **uses node features**.

Here, `facebook` is the local MUSAE **Facebook Page-Page** dataset.

| Dataset | Model / reference | Train ratio | Micro-F1 | Macro-F1 |
|---|---|---:|---:|---:|
| `lastfm_asia` | deepwalk (`num_walks=20`, `epochs=5`) | 10% | 0.8341 ± 0.0009 (split std 0.0054) | 0.7483 ± 0.0013 (split std 0.0115) |
| `lastfm_asia` | deepwalk (`num_walks=20`, `epochs=5`) | 20% | 0.8442 ± 0.0011 (split std 0.0033) | 0.7658 ± 0.0008 (split std 0.0066) |
| `lastfm_asia` | deepwalk (`num_walks=20`, `epochs=5`) | 30% | 0.8529 ± 0.0009 (split std 0.0028) | 0.7783 ± 0.0005 (split std 0.0047) |
| `lastfm_asia` | deepwalk (`num_walks=20`, `epochs=5`) | 40% | 0.8583 ± 0.0010 (split std 0.0032) | 0.7845 ± 0.0017 (split std 0.0058) |
| `lastfm_asia` | deepwalk (`num_walks=20`, `epochs=5`) | 50% | 0.8632 ± 0.0017 (split std 0.0049) | 0.7910 ± 0.0011 (split std 0.0078) |
| `lastfm_asia` | deepwalk (`num_walks=20`, `epochs=5`) | 60% | 0.8657 ± 0.0014 (split std 0.0047) | 0.7941 ± 0.0006 (split std 0.0085) |
| `lastfm_asia` | deepwalk (`num_walks=20`, `epochs=5`) | 70% | 0.8695 ± 0.0015 (split std 0.0055) | 0.7984 ± 0.0013 (split std 0.0101) |
| `lastfm_asia` | deepwalk (`num_walks=20`, `epochs=5`) | 80% | 0.8707 ± 0.0005 (split std 0.0058) | 0.7980 ± 0.0005 (split std 0.0119) |
| `lastfm_asia` | deepwalk (`num_walks=20`, `epochs=5`) | 90% | 0.8707 ± 0.0018 (split std 0.0119) | 0.8011 ± 0.0010 (split std 0.0211) |
| `lastfm_asia` | node2vec (`num_walks=20`, `epochs=5`) | 10% | 0.8309 ± 0.0012 (split std 0.0046) | 0.7341 ± 0.0016 (split std 0.0166) |
| `lastfm_asia` | node2vec (`num_walks=20`, `epochs=5`) | 20% | 0.8397 ± 0.0001 (split std 0.0024) | 0.7574 ± 0.0009 (split std 0.0087) |
| `lastfm_asia` | node2vec (`num_walks=20`, `epochs=5`) | 30% | 0.8467 ± 0.0002 (split std 0.0032) | 0.7717 ± 0.0003 (split std 0.0045) |
| `lastfm_asia` | node2vec (`num_walks=20`, `epochs=5`) | 40% | 0.8529 ± 0.0002 (split std 0.0042) | 0.7795 ± 0.0003 (split std 0.0071) |
| `lastfm_asia` | node2vec (`num_walks=20`, `epochs=5`) | 50% | 0.8584 ± 0.0003 (split std 0.0048) | 0.7859 ± 0.0005 (split std 0.0087) |
| `lastfm_asia` | node2vec (`num_walks=20`, `epochs=5`) | 60% | 0.8602 ± 0.0007 (split std 0.0044) | 0.7885 ± 0.0010 (split std 0.0083) |
| `lastfm_asia` | node2vec (`num_walks=20`, `epochs=5`) | 70% | 0.8625 ± 0.0006 (split std 0.0062) | 0.7916 ± 0.0013 (split std 0.0098) |
| `lastfm_asia` | node2vec (`num_walks=20`, `epochs=5`) | 80% | 0.8633 ± 0.0010 (split std 0.0073) | 0.7900 ± 0.0008 (split std 0.0121) |
| `lastfm_asia` | node2vec (`num_walks=20`, `epochs=5`) | 90% | 0.8616 ± 0.0012 (split std 0.0128) | 0.7920 ± 0.0032 (split std 0.0276) |
| `facebook` | deepwalk (`num_walks=20`, `epochs=5`) | 10% | 0.8838 ± 0.0013 (split std 0.0026) | 0.8733 ± 0.0018 (split std 0.0030) |
| `facebook` | deepwalk (`num_walks=20`, `epochs=5`) | 20% | 0.8958 ± 0.0013 (split std 0.0016) | 0.8867 ± 0.0017 (split std 0.0019) |
| `facebook` | deepwalk (`num_walks=20`, `epochs=5`) | 30% | 0.9002 ± 0.0010 (split std 0.0015) | 0.8914 ± 0.0012 (split std 0.0017) |
| `facebook` | deepwalk (`num_walks=20`, `epochs=5`) | 40% | 0.9024 ± 0.0007 (split std 0.0018) | 0.8938 ± 0.0009 (split std 0.0020) |
| `facebook` | deepwalk (`num_walks=20`, `epochs=5`) | 50% | 0.9034 ± 0.0008 (split std 0.0023) | 0.8950 ± 0.0010 (split std 0.0025) |
| `facebook` | deepwalk (`num_walks=20`, `epochs=5`) | 60% | 0.9044 ± 0.0009 (split std 0.0026) | 0.8962 ± 0.0011 (split std 0.0028) |
| `facebook` | deepwalk (`num_walks=20`, `epochs=5`) | 70% | 0.9049 ± 0.0005 (split std 0.0034) | 0.8968 ± 0.0006 (split std 0.0037) |
| `facebook` | deepwalk (`num_walks=20`, `epochs=5`) | 80% | 0.9047 ± 0.0003 (split std 0.0043) | 0.8968 ± 0.0003 (split std 0.0045) |
| `facebook` | deepwalk (`num_walks=20`, `epochs=5`) | 90% | 0.9063 ± 0.0013 (split std 0.0063) | 0.8980 ± 0.0014 (split std 0.0075) |
| `facebook` | node2vec (`num_walks=20`, `epochs=5`) | 10% | 0.8689 ± 0.0023 (split std 0.0024) | 0.8572 ± 0.0029 (split std 0.0025) |
| `facebook` | node2vec (`num_walks=20`, `epochs=5`) | 20% | 0.8802 ± 0.0030 (split std 0.0022) | 0.8695 ± 0.0036 (split std 0.0023) |
| `facebook` | node2vec (`num_walks=20`, `epochs=5`) | 30% | 0.8850 ± 0.0028 (split std 0.0019) | 0.8749 ± 0.0035 (split std 0.0021) |
| `facebook` | node2vec (`num_walks=20`, `epochs=5`) | 40% | 0.8872 ± 0.0028 (split std 0.0019) | 0.8774 ± 0.0034 (split std 0.0021) |
| `facebook` | node2vec (`num_walks=20`, `epochs=5`) | 50% | 0.8876 ± 0.0026 (split std 0.0024) | 0.8779 ± 0.0033 (split std 0.0026) |
| `facebook` | node2vec (`num_walks=20`, `epochs=5`) | 60% | 0.8885 ± 0.0025 (split std 0.0027) | 0.8790 ± 0.0033 (split std 0.0029) |
| `facebook` | node2vec (`num_walks=20`, `epochs=5`) | 70% | 0.8888 ± 0.0028 (split std 0.0033) | 0.8795 ± 0.0037 (split std 0.0034) |
| `facebook` | node2vec (`num_walks=20`, `epochs=5`) | 80% | 0.8882 ± 0.0029 (split std 0.0040) | 0.8791 ± 0.0036 (split std 0.0042) |
| `facebook` | node2vec (`num_walks=20`, `epochs=5`) | 90% | 0.8902 ± 0.0036 (split std 0.0073) | 0.8805 ± 0.0046 (split std 0.0080) |
| `lastfm_asia` | majority_class | 10% | 0.2022 ± 0.0111 | 0.0187 ± 0.0009 |
| `lastfm_asia` | majority_class | 20% | 0.2059 ± 0.0023 | 0.0190 ± 0.0002 |
| `lastfm_asia` | majority_class | 30% | 0.2057 ± 0.0032 | 0.0190 ± 0.0002 |
| `lastfm_asia` | majority_class | 40% | 0.2066 ± 0.0037 | 0.0190 ± 0.0003 |
| `lastfm_asia` | majority_class | 50% | 0.2062 ± 0.0044 | 0.0190 ± 0.0003 |
| `lastfm_asia` | majority_class | 60% | 0.2064 ± 0.0047 | 0.0190 ± 0.0004 |
| `lastfm_asia` | majority_class | 70% | 0.2048 ± 0.0035 | 0.0189 ± 0.0003 |
| `lastfm_asia` | majority_class | 80% | 0.2046 ± 0.0082 | 0.0189 ± 0.0006 |
| `lastfm_asia` | majority_class | 90% | 0.2050 ± 0.0140 | 0.0190 ± 0.0013 |
| `lastfm_asia` | raw_feature_logistic_regression_uses_node_features | 10% | 0.6456 ± 0.0076 | 0.3507 ± 0.0123 |
| `lastfm_asia` | raw_feature_logistic_regression_uses_node_features | 20% | 0.6933 ± 0.0060 | 0.4181 ± 0.0109 |
| `lastfm_asia` | raw_feature_logistic_regression_uses_node_features | 30% | 0.7158 ± 0.0050 | 0.4617 ± 0.0099 |
| `lastfm_asia` | raw_feature_logistic_regression_uses_node_features | 40% | 0.7299 ± 0.0047 | 0.4878 ± 0.0101 |
| `lastfm_asia` | raw_feature_logistic_regression_uses_node_features | 50% | 0.7384 ± 0.0072 | 0.5085 ± 0.0125 |
| `lastfm_asia` | raw_feature_logistic_regression_uses_node_features | 60% | 0.7478 ± 0.0063 | 0.5296 ± 0.0132 |
| `lastfm_asia` | raw_feature_logistic_regression_uses_node_features | 70% | 0.7514 ± 0.0077 | 0.5415 ± 0.0148 |
| `lastfm_asia` | raw_feature_logistic_regression_uses_node_features | 80% | 0.7569 ± 0.0115 | 0.5455 ± 0.0236 |
| `lastfm_asia` | raw_feature_logistic_regression_uses_node_features | 90% | 0.7596 ± 0.0134 | 0.5539 ± 0.0266 |
| `facebook` | majority_class | 10% | 0.2986 ± 0.0091 | 0.1150 ± 0.0027 |
| `facebook` | majority_class | 20% | 0.3063 ± 0.0009 | 0.1172 ± 0.0003 |
| `facebook` | majority_class | 30% | 0.3058 ± 0.0014 | 0.1171 ± 0.0004 |
| `facebook` | majority_class | 40% | 0.3053 ± 0.0019 | 0.1169 ± 0.0006 |
| `facebook` | majority_class | 50% | 0.3056 ± 0.0020 | 0.1170 ± 0.0006 |
| `facebook` | majority_class | 60% | 0.3045 ± 0.0014 | 0.1167 ± 0.0004 |
| `facebook` | majority_class | 70% | 0.3043 ± 0.0018 | 0.1166 ± 0.0005 |
| `facebook` | majority_class | 80% | 0.3032 ± 0.0043 | 0.1163 ± 0.0013 |
| `facebook` | majority_class | 90% | 0.3079 ± 0.0066 | 0.1177 ± 0.0019 |
| `facebook` | raw_feature_logistic_regression_uses_node_features | 10% | 0.8362 ± 0.0033 | 0.8215 ± 0.0043 |
| `facebook` | raw_feature_logistic_regression_uses_node_features | 20% | 0.8653 ± 0.0032 | 0.8547 ± 0.0035 |
| `facebook` | raw_feature_logistic_regression_uses_node_features | 30% | 0.8774 ± 0.0028 | 0.8684 ± 0.0030 |
| `facebook` | raw_feature_logistic_regression_uses_node_features | 40% | 0.8863 ± 0.0022 | 0.8784 ± 0.0024 |
| `facebook` | raw_feature_logistic_regression_uses_node_features | 50% | 0.8920 ± 0.0027 | 0.8848 ± 0.0030 |
| `facebook` | raw_feature_logistic_regression_uses_node_features | 60% | 0.8948 ± 0.0026 | 0.8881 ± 0.0028 |
| `facebook` | raw_feature_logistic_regression_uses_node_features | 70% | 0.8978 ± 0.0039 | 0.8918 ± 0.0039 |
| `facebook` | raw_feature_logistic_regression_uses_node_features | 80% | 0.9007 ± 0.0050 | 0.8949 ± 0.0057 |
| `facebook` | raw_feature_logistic_regression_uses_node_features | 90% | 0.9036 ± 0.0074 | 0.8980 ± 0.0086 |

Observed loader counts were reconfirmed by this run:

| Dataset | Nodes | Undirected edges | Classes |
|---|---:|---:|---:|
| `lastfm_asia` | 7624 | 27806 | 18 |
| `facebook` | 22470 | 170823 | 4 |

The full supplemental per-seed and summary CSVs are under `results/musae_reference_classifiers_num_walks20_epochs5_20261129_refs/`. The evaluation log is `results/logs/musae_reference_classifiers_num_walks20_epochs5_20261129_refs.log`. Facebook Node2Vec tuning reused the prior measured validation-only pilot: alias preprocessing + walks + Word2Vec took 69.8 seconds for one `(p=1,q=4)` config (`num_walks=10, epochs=1`); the four-point `p,q ∈ {1,4}` grid projected to 279.8 seconds (4.66 minutes), below the 45-minute cutoff.

## Analysis

**Headline:** the objective effect depends on dataset, task and training budget; no mechanism is established.

Computed by `scripts/analysis.py` from saved embeddings and recorded experiment CSVs. Reported standard deviations use ddof=1. Node classification uses one fixed 50% split per seed, shared across models; tables aggregate seeds 0–2. Degree bins are five equal-count test-node bins. PyG BlogCatalog is single-label; edge homophily is the fraction of edges whose endpoints have the same class.

### Per-class F1 and class-size association

Per-class F1 values (each class mean ± sample SD over three seeds) are in the linked CSV. The summary column reports the mean across classes ± sample SD of the seed-level macro F1. Spearman correlation is retained only for LastFM Asia (18 classes), with its p-value; this association is descriptive.

| Dataset | Model | Mean per-class F1 ± seed SD | Range of class means | Spearman ρ (p-value) |
|---|---|---:|---:|---:|
| lastfm_asia | deepwalk_original | 0.7831 ± 0.0040 | 0.0000–0.9428 | 0.3911 (p=0.1085; descriptive) |
| lastfm_asia | deepwalk_unified | 0.7816 ± 0.0069 | 0.0000–0.9492 | 0.3251 (p=0.1881; descriptive) |
| lastfm_asia | node2vec_final | 0.7794 ± 0.0097 | 0.0000–0.9491 | 0.3209 (p=0.1941; descriptive) |
| facebook | deepwalk_original | 0.8922 ± 0.0001 | 0.8299–0.9188 | — |
| facebook | deepwalk_unified | 0.8790 ± 0.0048 | 0.8082–0.9104 | — |
| facebook | node2vec_final | 0.8822 ± 0.0039 | 0.8174–0.9084 | — |
| pyg_blogcatalog | deepwalk_original | 0.6654 ± 0.0083 | 0.5256–0.7653 | — |
| pyg_blogcatalog | deepwalk_unified | 0.6582 ± 0.0015 | 0.5311–0.7522 | — |
| pyg_blogcatalog | node2vec_final | 0.6640 ± 0.0050 | 0.5313–0.7622 | — |

Per-class values are in `results/analysis/per_class_f1_by_class_3seeds.csv`.

### Accuracy by node-degree quantile

Accuracy is mean ± sample SD over three seeds.

| Dataset | Model | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---:|---:|---:|---:|---:|
| lastfm_asia | deepwalk_original | 0.7226 ± 0.0065 | 0.8030 ± 0.0053 | 0.8727 ± 0.0104 | 0.9335 ± 0.0077 | 0.9641 ± 0.0080 |
| lastfm_asia | deepwalk_unified | 0.7226 ± 0.0046 | 0.8104 ± 0.0156 | 0.8605 ± 0.0099 | 0.9234 ± 0.0020 | 0.9611 ± 0.0055 |
| lastfm_asia | node2vec_final | 0.7256 ± 0.0033 | 0.8052 ± 0.0133 | 0.8605 ± 0.0138 | 0.9204 ± 0.0102 | 0.9624 ± 0.0080 |
| facebook | deepwalk_original | 0.8512 ± 0.0099 | 0.8766 ± 0.0051 | 0.8988 ± 0.0100 | 0.9245 ± 0.0030 | 0.9540 ± 0.0044 |
| facebook | deepwalk_unified | 0.8481 ± 0.0119 | 0.8594 ± 0.0028 | 0.8815 ± 0.0077 | 0.9097 ± 0.0069 | 0.9470 ± 0.0047 |
| facebook | node2vec_final | 0.8531 ± 0.0036 | 0.8668 ± 0.0036 | 0.8856 ± 0.0134 | 0.9086 ± 0.0049 | 0.9432 ± 0.0022 |
| pyg_blogcatalog | deepwalk_original | 0.4058 ± 0.0100 | 0.6378 ± 0.0011 | 0.7353 ± 0.0178 | 0.7906 ± 0.0230 | 0.7893 ± 0.0231 |
| pyg_blogcatalog | deepwalk_unified | 0.4109 ± 0.0068 | 0.6340 ± 0.0258 | 0.7276 ± 0.0232 | 0.7636 ± 0.0068 | 0.7803 ± 0.0051 |
| pyg_blogcatalog | node2vec_final | 0.4244 ± 0.0291 | 0.6308 ± 0.0267 | 0.7231 ± 0.0102 | 0.7739 ± 0.0131 | 0.7932 ± 0.0164 |

### Objective effect depends on training budget

Paired differences are original minus unified. Each entry is mean ± sample SD (`ddof=1`) of the three per-seed differences. The 20/5 rows come from each dataset's existing objective-stage block CSV; 10/1 rows come from `objective_ablation_10w1e_per_seed.csv`.

| Budget (num_walks/epochs) | Dataset | Δ Micro-F1 @10% | @50% | @90% | Δ Link AUC | Δ Link AP |
|---|---|---:|---:|---:|---:|---:|
| 20/5 | lastfm_asia | +0.0032 ± 0.0009 | +0.0061 ± 0.0003 | +0.0098 ± 0.0038 | -0.0138 ± 0.0143 | -0.0165 ± 0.0066 |
| 20/5 | facebook | +0.0116 ± 0.0030 | +0.0114 ± 0.0023 | +0.0118 ± 0.0015 | -0.0286 ± 0.0031 | -0.0314 ± 0.0029 |
| 20/5 | pyg_blogcatalog | +0.0288 ± 0.0038 | +0.0129 ± 0.0023 | +0.0139 ± 0.0102 | +0.0292 ± 0.0023 | +0.0245 ± 0.0021 |
| 10/1 | lastfm_asia | -0.0110 ± 0.0026 | -0.0038 ± 0.0032 | -0.0015 ± 0.0037 | +0.0039 ± 0.0024 | -0.0087 ± 0.0027 |
| 10/1 | facebook | -0.0081 ± 0.0040 | -0.0020 ± 0.0050 | -0.0058 ± 0.0082 | -0.0118 ± 0.0013 | -0.0137 ± 0.0006 |
| 10/1 | pyg_blogcatalog | -0.0281 ± 0.0030 | -0.0211 ± 0.0037 | -0.0064 ± 0.0074 | -0.0249 ± 0.0053 | -0.0241 ± 0.0038 |

### Edge homophily

| Dataset | Same-label edges / labeled edges | Homophily |
|---|---:|---:|
| lastfm_asia | 24299/27806 | 0.8739 |
| facebook | 151233/170823 | 0.8853 |
| pyg_blogcatalog | 68882/171743 | 0.4011 |

### Validation p,q grids

Mean ± sample std (ddof=1) across embedding seeds; see the heatmaps in `results/figures/`.

**lastfm_asia — classification**

| p\q | 0.25 | 1 | 4 |
|---:|---:|---:|---:|
| 0.25 | 0.8642 ± 0.0017 | 0.8618 ± 0.0022 | 0.8578 ± 0.0014 |
| 1 | 0.8615 ± 0.0007 | 0.8633 ± 0.0022 | 0.8634 ± 0.0009 |
| 4 | 0.8611 ± 0.0011 | 0.8628 ± 0.0006 | 0.8639 ± 0.0003 |

**lastfm_asia — link**

| p\q | 0.25 | 1 | 4 |
|---:|---:|---:|---:|
| 0.25 | 0.9057 ± 0.0038 | 0.9023 ± 0.0034 | 0.8985 ± 0.0054 |
| 1 | 0.9091 ± 0.0080 | 0.9040 ± 0.0025 | 0.9073 ± 0.0017 |
| 4 | 0.9098 ± 0.0081 | 0.9057 ± 0.0034 | 0.9140 ± 0.0034 |

**facebook — classification**

| p\q | 0.25 | 1 | 4 |
|---:|---:|---:|---:|
| 0.25 | 0.8970 ± 0.0007 | 0.8891 ± 0.0018 | 0.8715 ± 0.0031 |
| 1 | 0.8957 ± 0.0016 | 0.8952 ± 0.0011 | 0.8862 ± 0.0032 |
| 4 | 0.8976 ± 0.0024 | 0.8956 ± 0.0016 | 0.8954 ± 0.0016 |

**facebook — link**

| p\q | 0.25 | 1 | 4 |
|---:|---:|---:|---:|
| 0.25 | 0.9705 ± 0.0018 | 0.9697 ± 0.0003 | 0.9695 ± 0.0018 |
| 1 | 0.9722 ± 0.0021 | 0.9717 ± 0.0022 | 0.9720 ± 0.0014 |
| 4 | 0.9730 ± 0.0030 | 0.9721 ± 0.0021 | 0.9740 ± 0.0008 |

**pyg_blogcatalog — classification**

| p\q | 0.25 | 1 | 4 |
|---:|---:|---:|---:|
| 0.25 | 0.6739 ± 0.0009 | 0.6728 ± 0.0020 | 0.6692 ± 0.0050 |
| 1 | 0.6741 ± 0.0015 | 0.6781 ± 0.0060 | 0.6819 ± 0.0050 |
| 4 | 0.6715 ± 0.0063 | 0.6767 ± 0.0025 | 0.6841 ± 0.0049 |

**pyg_blogcatalog — link**

| p\q | 0.25 | 1 | 4 |
|---:|---:|---:|---:|
| 0.25 | 0.8436 ± 0.0024 | 0.8382 ± 0.0031 | 0.8239 ± 0.0020 |
| 1 | 0.8431 ± 0.0013 | 0.8445 ± 0.0021 | 0.8453 ± 0.0010 |
| 4 | 0.8408 ± 0.0022 | 0.8463 ± 0.0023 | 0.8473 ± 0.0022 |

### BlogCatalog link sensitivity

| num_walks | epochs | AUC mean ± std |
|---:|---:|---:|
| 10 | 1 | 0.8458 ± 0.0032 |
| 10 | 5 | 0.7625 ± 0.0086 |
| 20 | 1 | 0.8204 ± 0.0028 |
| 20 | 5 | 0.7646 ± 0.0025 |

These are descriptive results. One hypothesis is that greater edge-label homophily is consistent with structure-only embeddings separating labels more effectively; this analysis does not establish that mechanism.
