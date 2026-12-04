# Intro2DS-Group3-Source
> **Course** CSC14119 — Introduction to Data Science
> **Group 3**

## Table of Contents

- [I. Pipeline Overview](#i-pipeline-overview)
- [II. Directory Structure](#ii-directory-structure)
- [III. Installation and Setup](#iii-installation-and-setup)
- [IV. Notebooks Execution](#iv-notebooks-execution)
- [V. Milestone 3 Result](#v-milestone-3-result)

## I. Pipeline Overview

### 1. Milestone 1

Collect paper metadata and versioned LaTeX sources from arXiv, then retrieve references from Semantic Scholar. The scraper keeps `.tex` and `.bib` files and saves all retrieved references locally. Milestone 1 delivers two Parquet tables.

- `papers` contains the metadata for each collected paper.
- `references` contains one row per citing paper and retrieved reference with an arXiv ID.

### 2. Milestone 2

Parse each LaTeX version into a document tree, clean the content, and standardize bibliography entries from `.bib` files and inline `\bibitem` commands. The parser deduplicates elements and bibliography entries across versions while preserving each version's parent–child relationships. It exports three Parquet tables.

- `elements` stores the cleaned document elements.
- `hierarchy` stores the parent–child edges for each version.
- `bibtex` stores the unified bibliography entries and their citation keys.

### 3. Milestone 3

Match entries from Milestone 2's `bibtex` table to arXiv IDs in Milestone 1's `references` table. Each query is a BibTeX entry identified by its citing paper's `arxiv_id` and `citation_key`. Candidates come from that same paper's reference list.

1. **Clean the inputs.** Normalize titles and author names so formatting differences have less effect on matching.
2. **Label citations.** Each entry can have one correct reference or no match. The assignment calls for at least five manually labeled publications per group member, with at least 20 labeled entries per manual publication. At least 10% of publications outside the manual pool must be labeled automatically. The automatic labeler compares normalized titles and applies a minimum similarity score and a margin over the next candidate.
3. **Build candidate pairs and features.** Each BibTeX entry can be paired with every reference in the citing paper's candidate list. A pair is positive when its candidate arXiv ID matches the ground truth. The current feature builder creates model queries from labels marked `matched` with a known reference arXiv ID. It computes similarities for titles, venues, and authors, plus year and identifier features.
4. **Split by citing publication and train.** Validation and test each use one manually labeled and one automatically labeled publication per group member. For Group 3, that means five from each source per split. The remaining publications form the training set. LambdaMART and logistic regression score and rank candidates.
5. **Evaluate the top five.** Report test MRR@5 by averaging the reciprocal rank of the first correct reference for each query. A query contributes zero when its correct reference is absent from the top five.

Milestone 3 delivers the `predictions` Parquet table. Each row records a modeled BibTeX entry's `arxiv_id`, `partition`, `citation_key`, `groundtruth_arxiv_id` when known, and up to five ranked candidate arXiv IDs in `cand_1` through `cand_5`.

## II. Directory Structure

```text
Intro2DS-Group3-Source/
├── src/
│   ├── m1/                     # Milestone 1 modules
│   ├── m2/                     # Milestone 2 modules
│   ├── m3/                     # Milestone 3 modules
│   ├── scraper.ipynb
│   ├── parser.ipynb
│   ├── labelling.ipynb
│   ├── feature.ipynb
│   ├── ranking.ipynb
│   ├── classification.ipynb
│   ├── requirements.txt
│   └── intro2ds-env.yml
├── .gitignore
└── README.md
```

## III. Installation and Setup

### 1. Local (venv or Conda)

Clone the repository and run the setup commands from its root.

```bash
git clone https://github.com/DuyNhat1705/Intro2DS-Group3-Source.git
cd Intro2DS-Group3-Source
```

**With `venv`**, create an environment using Python 3.12.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux and macOS. The requirements file includes the notebook kernel.

```bash
python -m pip install -r src/requirements.txt
```

In VS Code, open a notebook and select the `.venv` kernel. For the browser interface, also install `notebook` with `python -m pip install notebook`, then launch it from the repository root with `jupyter notebook src`.

**With Conda**, use the environment file, which includes Python 3.12, `ipykernel`, and `notebook`.

```bash
conda env create -f src/intro2ds-env.yml
conda activate intro2ds
jupyter notebook src
```

### 2. Google Colab

1. Open the notebook in Colab and choose a CPU runtime.
2. For the scraper and parser, set `BRANCH` to the repository branch that contains the module directory for that milestone. The setup cells clone the repository if needed and install the dependencies. Authorize Google Drive access when prompted.
3. For Milestone 3, make the repository checkout and the input files available in the runtime. Install `src/requirements.txt` from the checkout and set the notebook's working directory to its `src/` folder before running the cells.

## IV. Notebooks Execution

### 1. Milestone 1 — Scraping

1. Open [`scraper.ipynb`](src/scraper.ipynb). Set `RUN_RANGES` to your assigned ranges, such as `[3]`. Set `SAMPLE_N = 20` for a short trial.
2. Optionally provide `S2_API_KEY` through Colab Secrets or a local environment variable. On Colab, set `DRIVE_DATA_DIR` if the shared corpus lives outside the default Drive folder.
3. Run all cells. The scraper writes the corpus and checkpoints under `data/` and the Parquet tables under `data/tables/`. On Colab, Drive persistence uses the configured Drive location. Rerun the notebook with the same ranges to resume from saved checkpoints.

### 2. Milestone 2 — Parsing

1. Open [`parser.ipynb`](src/parser.ipynb) with the Milestone 1 corpus available. Locally it reads `data/` by default. On Colab, set `DRIVE_PROJECT_DIR` to the Drive project folder. The parser can reuse the range archives `m2_data1.tar` through `m2_data5.tar` when available.
2. Set `RUN_RANGES` for the desired scope. Use `DATA_DIR_OVERRIDE` to point to a different corpus directory and `RUN_RANGES = "local"` to process all papers there.
3. Run all cells. The parser writes `elements`, `hierarchy`, and `bibtex` shards to `statistics_data/parser/tables/<WORKER>/` by default, with separate reports and checkpoints. Leave `RESUME = True` to skip completed work with matching inputs.

### 3. Milestone 3 — Reference Matching

Prepare the per-range exports from the earlier milestones. For each range from `R1` to `R5`, place its Milestone 2 BibTeX shards in `scopus/bibtex/<range>/` and its Milestone 1 reference export at `scopus/references/<range>/references.parquet`.

1. Run [`labelling.ipynb`](src/labelling.ipynb). It loads the existing manual annotations from `src/m3/manual_r1.py` through `manual_r5.py` and samples automatic labels until each range has 500 distinct automatically labeled publications. It combines the labels in memory and exports `dataset/manual_truth.csv` and `dataset/auto_truth.csv`. Each row contains the citing `arxiv_id`, `citation_key`, candidate `ref_arxiv_id`, and a binary `label`.
2. Run [`feature.ipynb`](src/feature.ipynb). It uses the labelled candidate pairs in both CSVs and looks up BibTeX and reference metadata to compute features. It writes `pairs.parquet`, `split.json`, `train.parquet`, `valid.parquet`, and `test.parquet` under `dataset/`. The split map records which partition each citing publication belongs to.
3. Run [`ranking.ipynb`](src/ranking.ipynb) with the notebook's working directory set to `src/`. It loads the three split Parquet files, trains LambdaMART, and writes ranked predictions to `dataset/<range>/predictions.parquet`.
4. Run [`classification.ipynb`](src/classification.ipynb) to evaluate logistic regression on the same splits. It writes its predictions to `dataset/classification/<range>/predictions.parquet`.

## V. Milestone 3 Result

### 1. Labelling

The pipeline loads the team's existing manual annotations. Each range meets the target of at least 100 manually labelled queries across five citing publications. The manual dataset contains 541 queries across 25 publications.

Automatic labelling excludes the manually labelled publications. Each eligible publication has at least two distinct BibTeX entries and two distinct arXiv reference candidates. For each BibTeX entry with a title, RapidFuzz compares its lowercased, trimmed title with candidate titles from the same citing publication. A match requires at least two candidates with titles and a lead of at least 10 points over the runner-up on a 0–100 scale. A publication counts toward the quota once at least one entry matches.

The first pass samples 500 eligible publications per range without replacement using seed 42 and requires a score of at least 95. The second pass randomly processes eligible publications with no accepted match so far, using a threshold of 90 and the same 10-point margin. It stops when the range reaches 500 distinct labelled publications.

| Range | Manual publications | Manual queries | Auto publications | Auto queries |
| --- | ---: | ---: | ---: | ---: |
| R1 | 5 | 109 | 500 | 9,066 |
| R2 | 5 | 116 | 500 | 8,810 |
| R3 | 5 | 110 | 500 | 8,166 |
| R4 | 5 | 102 | 500 | 8,834 |
| R5 | 5 | 104 | 500 | 10,526 |
| **Total** | **25** | **541** | **2,500** | **45,402** |

The 2,500 automatically labelled publications cover **10.01%** of the 24,975 assigned IDs outside the manual pool, meeting the 10% minimum.

Each annotated entry forms one query, identified by `(arxiv_id, citation_key)`. The pipeline expands it into one row per reference candidate from the same citing publication. The correct `ref_arxiv_id` receives `label = 1` and the other candidates receive `label = 0`. The combined results contain **12,138 manual** and **1,505,534 automatic** candidate rows. The benchmark evaluates queries with a known matching reference.

### 2. Feature Engineering

Feature engineering computes 35 numeric features for each labelled candidate pair using metadata from the BibTeX entry and its reference candidate. Both models train on the same candidate rows and feature columns.

| Feature group | Feature number | Why it helps |
| --- | ---: | --- |
| Title | 15 | Exact match, length and word-count differences, edit distances, token overlap, containment, character n-grams, and a prefix check cover variations such as reordered words, abbreviations, and subtitles. |
| Author | 8 | First and last author matches, initials, surname overlap, count differences, and availability flags help when author lists differ in length or how names are written. |
| Venue | 3 | Venue availability and token similarity can distinguish similar titles when both records provide a venue. |
| Year | 5 | Year differences, same-year and within-one-year indicators, and a missing-year flag capture date agreement while allowing for a gap between arXiv posting and publication. |
| Identifiers | 4 | DOI comparisons and arXiv hints in metadata, DOIs, or URLs provide direct evidence when available. |

The ablation experiments retrained both models on the same training split with selected feature subsets.

| Feature subset | Features | LambdaMART test MRR@5 | Logistic regression test MRR@5 |
| --- | ---: | ---: | ---: |
| All features | 35 | 1.0000 | 1.0000 |
| Title similarity | 5 | 0.9962 | 1.0000 |
| Author overlap | 4 | 0.9509 | 0.9461 |
| Venue and year | 6 | 0.4903 | 0.4897 |

The reference exports lack venue data, so the venue and year subset relies mainly on signals such as the difference between the BibTeX publication year and the arXiv submission year.

### 3. Split Dataset

The split groups all queries and candidates by citing publication. With seed 42, it shuffles the manual and automatic pools separately, preferring publications with at least five matched entries for evaluation. Test and validation each receive five manual and five automatic publications, which meets the required allocation of one publication from each source per team member in each held-out split. The remaining publications go to training.

| Split | Manual publications | Automatic publications | Queries | Candidate pairs |
| --- | ---: | ---: | ---: | ---: |
| Train | 15 | 2,490 | 45,502 | 1,504,932 |
| Validation | 5 | 5 | 233 | 7,627 |
| Test | 5 | 5 | 208 | 5,113 |
| **Total** | **25** | **2,500** | **45,943** | **1,517,672** |

The benchmark checks found zero missing values, zero duplicate candidate keys, and no citing publications shared between splits.

### 4. Ranking

LambdaMART fits boosted regression trees using within-query candidate comparisons weighted by their effect on NDCG@5. The main configuration uses a learning rate of 0.05 and a minimum of 20 samples per leaf. Validation MRR@5 reached **0.9936** after the first tree and stayed there through iteration 16. Early stopping retained the one-tree checkpoint. At prediction time, the model sorts candidates within each query by score and keeps the top five.

The ranker placed the correct reference first for **208 of 208** test queries, giving **1.0000** for MRR@5, Hit@1, and Hit@5. The two single-feature title baselines, token-sort similarity and character 3-gram cosine similarity, also reached 1.0000 MRR@5. The author-overlap baseline scored 0.9371.

### 5. Classification

Logistic regression treats each candidate pair as a binary classification example. A `StandardScaler` fitted on the training split transforms the 35 features. The model uses L2 regularization and the `newton-cg` solver. The selected fit used `C = 0.01` with no class weighting and scored **0.9957** validation MRR@5. The classifier ranks candidates within each query by decision score.

Test MRR@5, Hit@1, and Hit@5 were all **1.0000**. The classifier placed the correct reference first for all **112 manual** and **96 automatic** test queries.

### 6. Comparison

Both full-feature models tied on the 208 test queries from ten citing publications. With five title features, logistic regression maintained its test score and LambdaMART dropped by about **0.0038 MRR@5**. LambdaMART led by **0.0048** with author overlap. Both models scored below **0.50** with venue and year. The title subset's performance is consistent with the automatic labels being derived from title similarity.

The **12 LambdaMART configurations** combined four learning rates with three minimum leaf sizes. A minimum leaf size of 5 reached **0.9971** validation MRR@5 after two trees at learning rates of 0.01, 0.05, and 0.10. At 0.20 it peaked at **0.9939** after one tree. All configurations with minimum leaf sizes of 20 or 100 peaked at **0.9936** after one tree. The reported test score uses the main configuration.

The **six logistic regression configurations** combined three values of `C` with two class weighting options and all reached **0.9957** validation MRR@5. Class balancing increased the solver iterations from 12 to 16–17. The selected unweighted fit with `C = 0.01` was the fastest at **14.6 seconds**.
