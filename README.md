# Filtered Recommendation Search

**BKMS2 term project · Team 2 · Amazon Reviews 2023, Video Games**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jihyo-j/BKMS2/blob/main/notebooks/BKMS2_Filtered_Recommendation_Colab.ipynb)

A recommender often has to answer queries like *"top 10 games for this user, priced between $20 and $25"*. User and item vectors come from BPR. The ranking is an inner-product search in FAISS. The filter can run **before** the search (exact prefilter), **after** it (post-filter HNSW / IVF-Flat), or **inside** it (FAISS `IDSelectorBitmap`). This project measures how speed and recall change as the filter narrows from 100% of the catalog to 1%. It then builds a planner that picks the right method for each query, first from the exact eligible share and then from PostgreSQL-style catalog statistics.

The workflow follows the course notebook *Tutorial_RecSys_VectorSearch.ipynb*: reviews → BPR vectors → exact and approximate FAISS search. It adds a global time split, price and category filters, filter-aware search, a query planner and a diagnosis of the 1% case.

## Main results

Test users (500 per seed) and three model seeds, measured on a Colab CPU runtime with one search thread. Each setting was frozen on 200 validation users before the test users were measured. **Recall@10** is overlap with the exact filtered top 10. **Pass** counts (seed × filter) cells that reach recall ≥ 0.95 with ≤ 5% of queries returning fewer than 10 items.

| Eligible share | Method | Median ms | Recall@10 | Underfill | Pass |
|---|---|---:|---:|---:|:---:|
| 100% | exact prefilter | 1.103 | 1.000 | 0.000 | 3/3 |
|  | HNSW, post-filter | 0.269 | 0.964 | 0.000 | 3/3 |
|  | HNSW, filter-aware | **0.214** | 0.964 | 0.000 | 3/3 |
|  | **planner** | **0.214** | 0.964 | 0.000 | **3/3** |
| 50% | exact prefilter | 0.424 | 1.000 | 0.000 | 9/9 |
|  | HNSW, post-filter | 0.387 | 0.989 | 0.000 | 9/9 |
|  | HNSW, filter-aware | **0.290** | 0.984 | 0.000 | 9/9 |
|  | **planner** | **0.290** | 0.984 | 0.000 | **9/9** |
| 10% | exact prefilter | **0.148** | 1.000 | 0.000 | 9/9 |
|  | HNSW, post-filter | 0.971 | 0.963 | 0.002 | 6/9 |
|  | HNSW, filter-aware | 0.523 | 0.961 | 0.000 | 6/9 |
|  | **planner** | **0.148** | 1.000 | 0.000 | **9/9** |
| 1% | exact prefilter | **0.080** | 1.000 | 0.000 | 9/9 |
|  | HNSW, post-filter | 1.766 | 0.768 | 0.383 | 1/9 |
|  | HNSW, filter-aware | 1.040 | 0.793 | 0.000 | 0/9 |
|  | IVF-Flat, filter-aware | 0.225 | 0.860 | 0.000 | 0/9 |
|  | **planner** | **0.080** | 1.000 | 0.000 | **9/9** |

- **Post-filtering breaks down as the filter narrows.** At 1%, post-filter HNSW is the slowest method, and 38% of queries return fewer than 10 items.
- **Filter-aware HNSW removes the underfill, but recall at 1% stays near 0.79.** Even efSearch = 4096 reaches only 0.875 recall at about 15 ms. The exact prefilter needs about 650 distance computations and 0.07 ms.
- **The planner passes all 39 test cells** (13 filters × 3 seeds). Validation froze the same threshold, *s_min* = 0.5, for every seed: filtered HNSW at or above it, exact prefilter below it.
- **Statistics are enough to route.** With the threshold at the midpoint of the validation gap, every estimator (histogram + most common values, histogram only, raw sample) routes every filter as the exact count does. Estimating costs about 12 µs at any catalog size. A full scan of the price column grows from 52 µs to 14.5 ms when the catalog is 100× larger.
- **Why 1% is hard:** the tenth eligible item sits around rank 1,000 in a user's full ranking. When the HNSW graph keeps only eligible items, most nodes in the 10% and 1% windows have no eligible neighbor.

The category filters (28%–55% of the catalog) behave like the 50% price windows. The planner sends them to filtered HNSW or the exact prefilter, and all 9 cells pass.

![Filter-aware search: median time and recall by eligible share](docs/figures/filter_aware.png)

<details>
<summary>More figures: statistics-based planner, 1% diagnosis</summary>

![Estimated vs. actual eligible share, and the cost of each way to get it](docs/figures/estimated_planner.png)

![Work needed for recall at 1%, and recall by depth of the tenth eligible item](docs/figures/one_percent_diagnosis.png)

</details>

Latency depends on the machine, so on another CPU the validation rule may freeze different settings. Values that do not depend on timing come out identical. A full rerun of this repository on a desktop CPU reproduced the Colab data split, the 1% efSearch sweep (recall 0.666 → 0.875), the q-error tables and the recall-by-depth bands exactly. On that faster machine, validation froze *s_min* = 0.28 instead of 0.5, and the planner again passed all 39 test cells.

## Run it

### Option A: Google Colab (no setup)

Click the badge above, choose a **CPU** runtime, and select **Runtime → Run all**. The notebook clones this repository, installs the pinned packages and runs each stage in its own cell. The last cell shows the figures and downloads `results_for_report.zip`.

### Option B: your own machine

Requires **Python ≥ 3.12**, about 2 GB of free disk space and 8 GB of RAM.

```bash
git clone https://github.com/jihyo-j/BKMS2.git
cd BKMS2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run.py all              # every stage, three seeds
python run.py all --seeds 17   # one seed, about a third of the time
```

The input data (≈ 670 MB) is downloaded from Hugging Face and checked against SHA-256 digests on the first run. Rerunning `data` skips files that are already there. `python run.py --help` lists the stages. You can run any of them on its own, in order, for example `python run.py report`.

**Run time** for three seeds, measured on a desktop CPU (single search thread):

| Stage | data | train | benchmark | filtered | planner | diagnose | report | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Minutes | ≈ 5 | ≈ 8 | 22 | 7 | 2 | 5 | < 1 | **≈ 50** |

Allow more time on Colab. Its CPU answered each query about 1.5× slower than this machine. If a long benchmark run is interrupted, `python src/benchmark.py --seed <seed> --resume` keeps every filter that already finished.

## Pipeline

| Stage | Script | What it does | Main outputs in `results/` |
|---|---|---|---|
| `test` | `tests/` | 21 unit tests on synthetic data: BPR gradient, FAISS bitmap bit order, NDCG, the planner and the diagnosis helpers | – |
| `data` | `download.py`, `prepare.py` | Download and verify the inputs, 80/10/10 global time split, price catalog, 10 price windows + 3 category filters | `data_audit.json` |
| `train` | `train.py` | 64-d BPR-MF (Numba, one thread), 30 epochs, checkpoint chosen by validation NDCG@10 | `models/`, `training_seed_*.json` |
| `benchmark` | `benchmark.py`, `verify_results.py` | Exact prefilter vs. post-filter HNSW, IVF-Flat and exact candidate-limit search; settings frozen on validation, then test; summaries re-derived from the raw records | `benchmark_seed_*.json`, `frozen_selection_seed_*.json`, `raw/` |
| `filtered` | `benchmark_filtered.py` | Filter-aware exact / HNSW / IVF-Flat search with `IDSelectorBitmap`; planner threshold *s_min* frozen on validation | `filtered_benchmark_seed_*.json` |
| `planner` | `plan_before_search.py` | `ANALYZE`-style statistics (MCV, equi-depth histogram, element frequency), q-error, routing from the estimate, planning cost | `selectivity_estimates.csv`, `estimated_planner_test.csv` |
| `diagnose` | `diagnose_one_percent.py` | Depth of the eligible top 10, efSearch sweep up to 4096 with distance counts, HNSW graph restricted to eligible items | `diagnosis_*` |
| `report` | `report.py` | Summary tables, figures and a zip of everything shareable | `*.csv`, `figures/`, `results_for_report.zip` |

## Repository layout

```
├── run.py                   one entry point for every stage
├── configs/
│   ├── experiment.json      data URLs + checksums, split, BPR, search grids, selection targets
│   ├── filtered.json        efSearch / nprobe grids for filter-aware search
│   ├── planner.json         ANALYZE statistics targets and samples
│   └── diagnosis.json       efSearch sweep for the 1% diagnosis
├── src/
│   ├── common.py            paths, configs, file helpers, metrics, the validation selection rule
│   ├── search.py            helpers shared by the three search scripts (loading, timing, records)
│   └── <one script per stage, see the table above>
├── tests/                   python -m unittest
├── notebooks/               Colab notebook that runs run.py stage by stage
└── docs/figures/            figures from the Colab run in the results above
```

`data/` and `results/` are created by the pipeline and are not tracked.

## Method details

**Data.** We use the `rating_only` benchmark file (4.56 M ratings) and the item metadata for Video Games. Duplicate (user, item) pairs keep their first occurrence. Global timestamp quantiles split events into 80% train, 10% validation and 10% test. Ratings ≥ 4 are positives. Every item the user rated earlier is excluded from their recommendations. The catalog has the 41,318 trained items with a known positive price.

**Filters.** There are 10 price windows. One covers 100% of the catalog. The others cover 50%, 10% and 1%, each centered at the 10th, 50th or 90th price percentile, and have real dollar bounds. There are also the three most common categories that cover between 0.5% and 60% of the catalog.

**Query users.** The validation and test users are fixed samples of 200 and 500. Each has at least 3 training positives and at least one positive in the split that is warm and has a known price.

**Measurement.** One search thread is used. There are 10 warm-up queries, then 3 passes over the users in random order, and each query records its median. The timer covers the search and the candidate filtering. Settings are tried in random order. Every returned list is checked to contain only eligible, unseen items.

**Selection rule.** On validation, we take the fastest setting with recall ≥ 0.95 and underfill ≤ 5%. If no setting qualifies, we take the one with the highest recall and mark it infeasible. The choices and the SHA-256 digests of the model and the config are saved before any test query runs, and `verify_results.py` checks them again.

**Scope.** The comparison is at the FAISS index level, on a static catalog. Prices and categories come from the metadata crawl and are not historical.
