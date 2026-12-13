# CineMind — Movie Recommendation & Audience Mining

AIE323 Data Mining, Project 5. A complete recommender-system study on MovieLens
`ml-latest-small` (100,836 ratings, 610 users, 9,742 films) with a seven-page
Streamlit app, a held-out evaluation, audience segmentation, and a viva pack.

Everything in this repository runs offline. No API key, no download, no network
call at runtime.

---

## Run it (one command)

**Windows**

```bat
run_app.bat
```

**macOS / Linux**

```bash
./run_app.sh
```

The script creates a virtual environment, installs `requirements.txt`, trains the
models if they are missing (about one minute), and opens the app at
<http://localhost:8501>.

**Manual route**

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
python -m src.train_all       # writes artifacts/ (about 60 s)
streamlit run app.py
```

Tested on Python 3.10 and 3.12.

---

## The seven pages

| Page | What it does |
|---|---|
| **Home dashboard** | Dataset shape, headline metrics for every model, what is currently running |
| **Movie Explorer** | Search a film, its statistics, its item-item neighbours, how the audience rated it |
| **Personalized Recommendations** | Four algorithms for an existing user, plus cold start for a brand-new visitor |
| **Audience Mining** | K-Means segments with the elbow and silhouette evidence behind `k` |
| **Model Evaluation** | Every metric, both ranking protocols, significance tests, the tuning grid |
| **Smart Assistant** | Natural-language questions answered from computed project data |
| **What-If Analysis** | Change a genre, a history, a rating or a model setting, re-run, compare |

---

## Results (held-out test block, 15,125 ratings)

| Model | RMSE | MAE | NDCG@10 | HR@10 | Coverage |
|---|---|---|---|---|---|
| Global mean (baseline) | 1.0680 | 0.8371 | 0.0498 | 0.1115 | 0.0231 |
| Popularity (baseline) | 1.0680 | 0.8371 | 0.2707 | 0.4519 | 0.0048 |
| User-based CF | 0.9720 | 0.7451 | 0.3484 | 0.5200 | 0.0308 |
| Item-based CF | **0.9464** | **0.7168** | **0.3606** | **0.5455** | 0.0481 |
| Genre content-based | 0.9582 | 0.7396 | 0.2582 | 0.4213 | 0.0141 |

Exact figures are in `reports/metrics/evaluation_metrics.json` and on the
**Model Evaluation** page. The NDCG/HR columns use the sampled protocol (one
relevant film against 99 unseen films, five draws per user); a random ranker
scores 0.10 on Hit Rate by construction.

---

## Repository layout

```
CineMind/
├── app.py                     # Home dashboard (Streamlit entry point)
├── pages/                     # The other six pages
├── src/
│   ├── config.py              # every path and constant
│   ├── data_loading.py        # schema validation
│   ├── preprocessing.py       # cleaning, chronological split, sparse matrices
│   ├── features.py            # genre space, user profiles, item priors, TF-IDF
│   ├── models/                # baseline, user_cf, item_cf, content_based, clustering
│   ├── evaluation.py          # RMSE/MAE, P@K/R@K/NDCG@K/HR@K, coverage, diversity
│   ├── train_all.py           # the whole pipeline
│   ├── eda.py                 # 15 figures with written interpretations
│   ├── service.py             # inference layer used by the app
│   ├── assistant.py           # deterministic, data-grounded assistant
│   └── whatif.py              # What-If scenarios
├── data/ml-latest-small/      # the four MovieLens CSVs
├── artifacts/                 # trained models and prepared tables
├── reports/                   # figures, metrics JSON, the PDF report
├── docs/                      # audit, viva pack, verification report
├── tests/                     # pytest suite
└── notebooks/                 # the original dataset-prep notebook, kept for the audit
```

---

## Reproduce the numbers

```bash
python -m src.train_all          # trains, tunes on validation, scores test once
python scripts_generate_eda.py   # regenerates every figure and reports/metrics/eda_stats.json
pytest -q                        # runs the test suite
```

`python -m src.train_all` is deterministic: `config.RANDOM_STATE = 42` seeds the
K-Means, the SVD and the negative sampling.

---

## Data and leakage

* Split is **per-user chronological 70/15/15**. Every user appears in all three
  blocks, so no user is cold at evaluation time.
* User means, item statistics, the popularity prior, the genre profile and the
  TF-IDF vocabulary are computed from the **training block only**.
* Tags written after a user's last training rating are excluded from item text.
* Hyper-parameters are chosen on **validation** only. The test block is scored
  once, after every choice is fixed.

Full reasoning, including what was reused from the earlier project work and what
was corrected, is in [`docs/AUDIT.md`](docs/AUDIT.md).

---

## Data licence

MovieLens ml-latest-small is published by GroupLens Research, University of
Minnesota. It may be used for research; it may not be used commercially without
permission. Cite Harper & Konstan (2015), *The MovieLens Datasets: History and
Context*, ACM TiiS 5(4). See `data/ml-latest-small/README.txt`.
