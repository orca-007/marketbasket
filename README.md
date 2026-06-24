# Cartography — Market Basket Analysis
**BAMD Project · IIM Calcutta · Group 02**

Which Indian grocery products are genuinely bought together — and how strongly — so a retailer can design cross-sell bundles, shelf adjacencies, and checkout recommendations that grow basket size and margin mix?

This repo contains two deliverables built on the same verified pipeline:

| File | What it is |
|---|---|
| `Project2_MarketBasket_Analysis.ipynb` | Colab notebook — full analysis, Q1–Q8 answered, 67 cells, zero execution errors |
| `app.py` + `pipeline.py` + `viz.py` | Streamlit dashboard — interactive, manager-facing version of the same analysis |
| `data/Groceries_dataset.csv` | The dataset (Kaggle `heeraldedhia/groceries-dataset`) |

`pipeline.py` (data/mining logic) and `viz.py` (Plotly chart builders) are **Streamlit-free** by design — the dashboard imports them directly, and the notebook embeds an identical copy of the same logic for Colab portability. The two deliverables are guaranteed to produce the same numbers because they run the same code.

## Running the notebook

Open `Project2_MarketBasket_Analysis.ipynb` in Google Colab, upload `Groceries_dataset.csv` when prompted (or mount Drive and edit `DATA_PATH`), and run all cells. The first cell installs `mlxtend`, `networkx`, and `plotly` — everything else is self-contained.

## Running the dashboard locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Make sure `data/Groceries_dataset.csv` stays at that relative path (the app reads `data/Groceries_dataset.csv`).

## Deploying to Streamlit Community Cloud (share.streamlit.io)

1. Push this whole folder to a GitHub repo (keep the `data/` folder and `.streamlit/config.toml` — both are required).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Point it at your repo, branch, and set the main file to `app.py`.
4. Deploy. `requirements.txt` will be installed automatically.

## What's inside the dashboard

- **🏠 Overview** — KPIs, top rules by lift, support-vs-confidence scatter, margin-tier mix.
- **🔍 Explore an Item** — pick any of the 167 items, get a confidence-ranked "frequently bought together" list and a local affinity network (Q3).
- **🧺 Bundle Builder** — test any 2–3 item combo on the fly (even ones that never made the mining thresholds), browse top pairs/triples, non-obvious affinities, full network graph and lift heatmap (Q1, Q2, Q4).
- **📍 Anchors & Planogram** — which products pull the most attachments and deserve prime shelf space, with suggested placements (Q5).
- **💰 Margin & Time** — small vs. large baskets, weekday vs. weekend, and illustrative margin-mix opportunities (Q6, Q7, Q8).
- **🛡️ Robustness & Notes** — support-threshold sensitivity curve, bootstrap confidence intervals on chosen rules, and the full methodology/limitations writeup.

All mining thresholds (minimum support, confidence, lift, and Apriori vs. FP-Growth) are controlled live from the sidebar — every tab recalculates immediately.

## Key methodology notes (documented, not hidden)

- **No price/margin field in the source data.** Q8's margin tiers are an illustrative, keyword-based heuristic standing in for a retailer's real cost data.
- **Small basket counts behind some "top" rules.** The Robustness tab's bootstrap check exists specifically to flag rules whose impressive lift is built on only a handful of baskets.
- **Basket key = `Member_number + Date`.** This is the best available proxy for "one shopping trip" in a dataset with no receipt ID.

See the notebook's final two sections, or the dashboard's **Robustness & Notes** tab, for the full writeup.
