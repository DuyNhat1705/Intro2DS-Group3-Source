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

1. Run [`labelling.ipynb`](src/labelling.ipynb). Set `manual_source` to your manually labeled CSV. The default is `src/m3/manual_truth.csv`. If the file is already in `dataset/`, set `manual_source = dataset_dir / "manual_truth.csv"`. The notebook exports `dataset/manual_truth.csv` and `dataset/auto_truth.csv` and reports the number of papers labeled by range. The labels identify each citation with `arxiv_id` and `citation_key` and record `groundtruth_arxiv_id` and `label_status`.
2. Run [`feature.ipynb`](src/feature.ipynb). It uses both label CSVs and the Parquet exports to write `pairs.parquet`, `split.json`, `train.parquet`, `valid.parquet`, and `test.parquet` under `dataset/`. The split map records which partition each citing publication belongs to.
3. Run [`ranking.ipynb`](src/ranking.ipynb) with the notebook's working directory set to `src/`. It loads the three split Parquet files, trains LambdaMART, and writes ranked predictions to `dataset/<range>/predictions.parquet`.
4. Run [`classification.ipynb`](src/classification.ipynb) to evaluate logistic regression on the same splits. It writes its predictions to `dataset/classification/<range>/predictions.parquet`.

## V. Milestone 3 Result

### 1. Labelling

The manual pool contains the team's judgments for five citing publications in each range. Automatic sampling excludes those publications. The manual annotations cover 20–38 entries per publication. For a five-member group, the manual pool meets the requirements of 25 publications, at least 20 entries per publication, and at least 500 entries overall.

For automatic labelling, the sampler uses seed 42 to select publications by range. A publication needs reference candidates and at least 10 BibTeX entries. For each entry, the matcher compares its normalized title with the titles of arXiv-keyed references from the same publication using RapidFuzz. When titles are available, it accepts the highest-scoring candidate if it scores at least 0.85 and leads any runner-up by at least 0.06.

| Range | Manually labeled publications | Automatically labeled publications | Manually labeled entries | Automatically labeled entries |
| --- | ---: | ---: | ---: | ---: |
| R1 | 5 | 500 | 143 | 19,457 |
| R2 | 5 | 500 | 131 | 20,471 |
| R3 | 5 | 500 | 156 | 19,873 |
| R4 | 5 | 500 | 107 | 21,611 |
| R5 | 5 | 500 | 107 | 22,913 |
| **Total** | **25** | **2,500** | **644** | **104,325** |

The labeled entry counts include both `matched` and `no_match` judgments.

The 2,500 automatically labeled publications cover **10.01%** of the 24,975 assigned IDs outside the manual pool, meeting the assignment's 10% minimum.

Both `dataset/manual_truth.csv` and `dataset/auto_truth.csv` store one judgment per `(arxiv_id, citation_key)`. The `label_status` column records `matched` or `no_match`. For a match, `groundtruth_arxiv_id` stores the correct reference ID. Otherwise it is empty. Only `matched` entries with a known reference ID become queries in the model dataset.

### 2. Feature Engineering

Each row describes one BibTeX entry paired with one arXiv-keyed reference from its citing publication. A pair receives `label = 1` when the candidate ID equals the ground-truth ID and `label = 0` otherwise. Both models use the same 35 features per candidate pair.

| Feature group | Feature number | Why it helps |
| --- | ---: | --- |
| Title | 15 | Exact match, length and word-count differences, edit distances, token overlap, containment, character n-grams, and a prefix check cover variations such as reordered words, abbreviations, and subtitles. |
| Author | 8 | First and last author matches, initials, surname overlap, count differences, and availability flags help when author lists differ in length or how names are written. |
| Venue | 3 | Venue availability and token similarity can distinguish similar titles when both records provide a venue. |
| Year | 5 | Year differences, same-year and within-one-year indicators, and a missing-year flag capture date agreement while allowing for a gap between arXiv posting and publication. |
| Identifiers | 4 | DOI comparisons and arXiv hints in metadata, DOIs, or URLs provide direct evidence when available. |

The ablation experiments trained each model on selected features from the same groups.

| Feature subset | LambdaMART test MRR@5 | Logistic regression test MRR@5 |
| --- | ---: | ---: |
| Title similarity | 0.9896 | 0.9925 |
| Author overlap | 0.9670 | 0.9770 |
| Venue and year | 0.4447 | 0.4377 |

Title similarity was the strongest tested subset for both models. Author overlap also ranked the correct references well. Venue and year had the weakest scores. The reference exports lack venue data, which limits that subset to signals such as the difference between a BibTeX publication year and an arXiv submission year.

### 3. Split Dataset

Split by citing publication so its queries and candidates stay together. With seed 42, shuffle the manual and automatic pools separately, using papers with at least five matched entries for the evaluation pools when enough are available. Take five publications from each source for test and another five from each for validation. All remaining papers go to train. This yields the assignment's required allocation of one manual and one automatic publication per member in each held-out split.

| Split | Manual publications | Automatic publications | Queries | Candidate pairs |
| --- | ---: | ---: | ---: | ---: |
| Train | 15 | 2,490 | 47,807 | 2,096,167 |
| Validation | 5 | 5 | 195 | 4,666 |
| Test | 5 | 5 | 265 | 8,031 |
| **Total** | **25** | **2,500** | **48,267** | **2,108,864** |

`split.json` maps each citing `arxiv_id` to `train`, `valid`, or `test`. `pairs.parquet` contains all candidate rows. The three split Parquet files use the same columns, including `qid`, `arxiv_id`, `citation_key`, `ref_arxiv_id`, `label`, `partition`, `label_source`, and the 35 numeric features. `qid` groups the candidates for one BibTeX entry. The benchmark checks found zero missing values, zero duplicate candidate keys, and no citing publications shared between splits.

### 4. Ranking

LambdaMART groups candidate rows by `(arxiv_id, citation_key)` and fits boosted regression trees using within-query comparisons weighted by their effect on NDCG@5. Validation MRR@5 peaked at **1.0000** after the first tree. Early stopping finished at iteration 16 and retained that one-tree checkpoint. At prediction time, the model sorts candidates within each query by score and keeps the top five.

Test MRR@5 was **0.992453**. The model placed **263 of 265** correct references first, with the other two below rank five. Hit@1 and Hit@5 were both 0.9925. Among single-feature baselines, title token-sort reached 0.993711, character 3-gram cosine tied LambdaMART at 0.992453, and author overlap scored 0.965723.

### 5. Classification

Logistic regression treats each candidate pair as a binary classification example. A `StandardScaler` fitted on the training split transforms the 35 features. Six L2-regularized configurations were evaluated using validation MRR@5. All six reached 1.0000. The selected configuration used `C = 0.01` with no class weighting. The classifier's decision scores rank the candidates within each BibTeX query.

Test MRR@5, Hit@1, and Hit@5 were all **0.9962**, with the correct reference first for **264 of 265** queries. The manual subset scored **0.9907** MRR@5 across 108 queries, and the automatically labeled subset scored **1.0000** across 157 queries.

### 6. Comparison

On the common benchmark, the logistic regression classifier placed one more correct reference first than the LambdaMART ranker. The test MRR@5 gap was about **0.0038** across 265 queries from ten citing publications.

With just five title features, both models stayed within **0.004 MRR@5** of their full 35-feature versions on test. Logistic regression led LambdaMART by **0.0029** with the title subset and by **0.0100** with author overlap. LambdaMART led by **0.0070** with venue and year, where both scores were below **0.45**. The relative advantage therefore depends on the features available to the model.

All **12 LambdaMART configurations**, combining four learning rates and three minimum leaf sizes, reached validation MRR@5 of **1.0000** with the first tree and stopped after 16 iterations. All **six logistic regression configurations**, combining three values of `C` with two class weighting options, converged to the same validation MRR@5. Balanced class weighting increased the solver iteration count from 12 to 16–17 across the tested `C` values. The selected unweighted fit with `C = 0.01` was also the fastest recorded logistic regression fit at about **20.0 seconds**.
