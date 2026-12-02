# Graph Embeddings for Social Network Analysis

This project studies **graph embeddings for social network analysis**. It evaluates DeepWalk and Node2Vec for node classification, link prediction, and community detection, with raw-feature and GraphSAGE references on selected datasets. The repository also contains LINE, SDNE, and Struc2Vec implementations.

## Install

Use Python 3.11. From the repository root, create a virtual environment and install the package:

```powershell
py -3.11 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install --upgrade pip
& '.\.venv\Scripts\python.exe' -m pip install -e .
```

On bash, use `python3.11 -m venv .venv`, then `.venv/bin/python -m pip install -e .`. Core dependencies include SciPy and psutil for the dataset utilities and benchmark runner. Install optional PyG/GraphSAGE dependencies with `.venv/bin/python -m pip install -e ".[gnn]"` (choose a platform-compatible PyTorch build first); TensorFlow is optional and needed only for LINE/SDNE (`.[tf]`).

## Reproducing the results

`requirements-lock.txt` records pinned packages from the project's Python 3.11 `.venv` (`python -m pip freeze`). Recreate the environment from the repository root with:

```powershell
py -3.11 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
```

The editable project entry is written as `-e .` so the lock works after cloning to a different path. The captured `torch` build is CPU-specific; select a matching PyTorch build if reproducing on a different platform. `setup.py` dependency ranges are unchanged.

## Datasets

Counts below are observed after undirecting and deduplicating edges and removing self-loops. Labels are integer class IDs. The PyG BlogCatalog and Flickr variants are single-label (at most one label per node), with 6 and 9 classes respectively; therefore Micro-F1 equals accuracy for these datasets.

| Dataset variant | Nodes | Undirected edges | Classes | Source / notes |
|---|---:|---:|---:|---|
| `lastfm_asia` | 7,624 | 27,806 | 18 | [SNAP](https://snap.stanford.edu/data/feather-lastfm-social.html), [UCI](https://archive.ics.uci.edu/dataset/599/lastfm+asia+social+network); local Musae CSVs |
| `facebook` | 22,470 | 170,823 | 4 | [SNAP](https://snap.stanford.edu/data/facebook-large-page-page-network.html), [UCI](https://archive.ics.uci.edu/dataset/527/facebook+large+page+page+network); 171,002 raw edge rows included 179 self-loops removed |
| `pyg_blogcatalog` | 5,196 | 171,743 | 6 | [PyG AttributedGraphDataset](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.AttributedGraphDataset.html); local cache |
| `pyg_flickr` | 7,575 | 239,738 | 9 | [PyG AttributedGraphDataset](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.AttributedGraphDataset.html); local cache |

The two PyG datasets are variants from `AttributedGraphDataset`; they are not the original BlogCatalog/Flickr versions used in the DeepWalk paper. Benchmark loaders do not auto-download. Place the Musae CSVs under `data/musae/` and ensure the PyG cache exists under `data/pyg/` before running.

## Run scripts

Run commands from the repository root. The full benchmark is resumable; choose a unique run ID for a new run. It performs training and may take a long time.

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\run_groups23.ps1 --run-id groups23_20261130
```

Equivalent direct Python invocation:

```powershell
& '.\.venv\Scripts\python.exe' .\scripts\run_groups23.py --run-id groups23_20261130
```

The older resumable BlogCatalog/Flickr DeepWalk runner is `scripts/run_remaining.ps1` (it skips embeddings already present):

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\run_remaining.ps1
```

Recompute per-class F1, degree-bin accuracy, homophily, p,q heatmaps, sensitivity figures, and the Analysis section from saved embeddings/CSV files (no embedding training):

```powershell
& '.\.venv\Scripts\python.exe' .\scripts\analysis.py
```

It reuses existing t-SNE figures with fixed settings. Add `--force-tsne` to regenerate them. The standalone plotter uses saved embeddings and writes selected plots to `results/plots/`:

```powershell
& '.\.venv\Scripts\python.exe' .\scripts\plot_embeddings.py
```

The submission archive script packages source, docs, figures, and CSVs without datasets, virtual environments, or embeddings:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\make_submission_zip.ps1
```

## Results and implementation notes

See [RESULTS.md](./RESULTS.md) for tables, analysis, and limitations. CSVs are stored below `results/`; analysis figures are in `results/figures/` and standalone plots in `results/plots/`.

- The Node2Vec implementation uses rejection sampling with the p/q transition probabilities and avoids storing an alias table for every directed edge.
- DeepWalk objective settings matter: the original objective is `hs=1, negative=0`; the unified comparison uses `hs=0, negative=5` for both walk variants.
- Multi-worker Word2Vec is not bitwise reproducible with a fixed seed.
- Limitations: results use three seeds; the p,q grid contains only `{0.25, 1, 4}`; validation nodes can overlap final node-classification test splits; link AUC depends on training budget.

Four legacy downstream scripts are disabled and exit with a superseded-runner message; use `scripts/run_groups23.ps1` instead: `run_node2vec_lp_sensitivity.py`, `run_node2vec_rejection_downstream.py`, `run_node2vec_validation_downstream.py`, and `run_step4.py`.

## Upstream credits

This project is based on [shenweichen/GraphEmbedding](https://github.com/shenweichen/GraphEmbedding) by Weichen Shen. The upstream project provided implementations and examples for DeepWalk, LINE, Node2Vec, SDNE, and Struc2Vec. This repository retains the upstream MIT license in [LICENSE](./LICENSE). Relevant papers include [DeepWalk](http://www.perozzi.net/publications/14_kdd_deepwalk.pdf), [LINE](https://arxiv.org/pdf/1503.03578.pdf), [Node2Vec](https://www.kdd.org/kdd2016/papers/files/rfp0218-groverA.pdf), [SDNE](https://www.kdd.org/kdd2016/papers/files/rfp0191-wangAemb.pdf), and [Struc2Vec](https://arxiv.org/pdf/1704.03165.pdf).
