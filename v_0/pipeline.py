"""
pipeline.py
-----------
Streamlit-free Market Basket Analysis pipeline for the BAMD project
"Which products are genuinely bought together?" (Groceries dataset).

This module contains ALL business logic: data loading, basket reconstruction,
frequent itemset mining, rule generation, anchor scoring, margin-tier tagging,
time/segment slicing, and bootstrap robustness checks.

It is deliberately kept Streamlit-free so that:
  1. The exact same functions can be unit-tested from the command line.
  2. The exact same functions are imported by the Colab notebook AND the
     Streamlit dashboard, guaranteeing identical numbers in both places.

No file in this module should import streamlit.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

# --------------------------------------------------------------------------
# 0. CONSTANTS
# --------------------------------------------------------------------------

RANDOM_SEED = 42
DEFAULT_MIN_SUPPORT = 0.0010     # ~15 baskets out of 14,963 — tuned in EDA (see support_sensitivity_curve)
DEFAULT_MIN_CONFIDENCE = 0.05
DEFAULT_MIN_LIFT = 1.0
WEEKEND_DAYS = {5, 6}             # Saturday, Sunday (pandas dayofweek)

# Popularity percentile above which an item is considered an "obvious",
# top-seller item for the purposes of the "non-obvious affinity" filter (Q4).
OBVIOUS_ITEM_TOP_N = 10


# --------------------------------------------------------------------------
# 1. DATA LOADING & BASKET RECONSTRUCTION
# --------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    """Load the raw line-level Groceries dataset and parse dates."""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    df["itemDescription"] = df["itemDescription"].str.strip()
    return df


def build_baskets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reconstruct shopping baskets from line-level data.

    A basket = everything a given Member_number bought on a given Date.
    This is the single most important, most error-prone transformation in
    the whole project: get the basket key wrong and every downstream rule
    is silently corrupted.

    Returns one row per basket with:
        basket_id, Member_number, Date, items (deduped list), basket_size,
        weekday (0=Mon..6=Sun), is_weekend, month, quarter, year
    """
    work = df.copy()
    work["basket_id"] = (
        work["Member_number"].astype(str) + "_" + work["Date"].dt.strftime("%Y-%m-%d")
    )

    grouped = (
        work.groupby("basket_id")
        .agg(
            Member_number=("Member_number", "first"),
            Date=("Date", "first"),
            items=("itemDescription", lambda s: sorted(set(s))),
        )
        .reset_index()
    )

    grouped["basket_size"] = grouped["items"].apply(len)
    grouped["weekday"] = grouped["Date"].dt.dayofweek
    grouped["weekday_name"] = grouped["Date"].dt.day_name()
    grouped["is_weekend"] = grouped["weekday"].isin(WEEKEND_DAYS)
    grouped["month"] = grouped["Date"].dt.month
    grouped["quarter"] = grouped["Date"].dt.quarter
    grouped["year"] = grouped["Date"].dt.year
    return grouped


def encode_baskets(baskets: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the basket->items table into a basket x item boolean matrix."""
    te = TransactionEncoder()
    te_array = te.fit_transform(baskets["items"].tolist())
    onehot = pd.DataFrame(te_array, columns=te.columns_, index=baskets["basket_id"])
    return onehot


# --------------------------------------------------------------------------
# 2. FREQUENT ITEMSET MINING & RULE GENERATION
# --------------------------------------------------------------------------

def mine_itemsets(
    onehot: pd.DataFrame,
    min_support: float = DEFAULT_MIN_SUPPORT,
    algorithm: str = "apriori",
) -> pd.DataFrame:
    """Mine frequent itemsets with either Apriori or FP-Growth (mlxtend)."""
    fn = apriori if algorithm == "apriori" else fpgrowth
    itemsets = fn(onehot, min_support=min_support, use_colnames=True)
    itemsets["length"] = itemsets["itemsets"].apply(len)
    return itemsets.sort_values("support", ascending=False).reset_index(drop=True)


def generate_rules(
    itemsets: pd.DataFrame,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_lift: float = DEFAULT_MIN_LIFT,
) -> pd.DataFrame:
    """
    Turn frequent itemsets into A -> B association rules and rank by lift.
    Only itemsets of length >= 2 can produce rules.
    """
    if (itemsets["length"] >= 2).sum() == 0:
        return pd.DataFrame(
            columns=[
                "antecedents", "consequents", "antecedent support",
                "consequent support", "support", "confidence", "lift",
                "leverage", "conviction",
            ]
        )
    rules = association_rules(
        itemsets, metric="confidence", min_threshold=min_confidence,
        num_itemsets=len(itemsets),
    )
    rules = rules[rules["lift"] >= min_lift].copy()
    rules["antecedents_str"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules["consequents_str"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
    rules = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
    return rules


def mine_rules_end_to_end(
    baskets: pd.DataFrame,
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_lift: float = DEFAULT_MIN_LIFT,
    algorithm: str = "apriori",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper: baskets -> onehot -> itemsets -> rules."""
    onehot = encode_baskets(baskets)
    itemsets = mine_itemsets(onehot, min_support=min_support, algorithm=algorithm)
    rules = generate_rules(itemsets, min_confidence=min_confidence, min_lift=min_lift)
    return onehot, itemsets, rules


# --------------------------------------------------------------------------
# 3. MARGIN TIER TAGGING (illustrative — see note below)
# --------------------------------------------------------------------------
#
# IMPORTANT METHODOLOGY NOTE (kept identical in the notebook for transparency):
# The Groceries dataset contains NO price, cost, or margin field. Q8 in the
# project plan ("which low-margin anchors pull high-margin attachments?")
# cannot be answered with real numbers from this dataset. Rather than skip
# the question or fabricate fake precision, we tag every item with an
# ILLUSTRATIVE margin tier using general, publicly-known grocery-retail
# economics (fresh/commodity staples run thin margins to drive footfall;
# alcohol, health & beauty, and specialty/organic lines carry materially
# higher margins). This is explicitly a stand-in for the retailer's own
# cost data, which would replace this lookup table in a real deployment.

_MARGIN_KEYWORDS_HIGH = [
    "wine", "beer", "brandy", "rum", "whisky", "liquor", "liqueur", "prosecco",
    "cosmetic", "make up", "hair spray", "skin care", "dental", "hygiene",
    "soap", "deodor", "rubbing alcohol", "candle", "photo/film", "pet care",
    "dog food", "cat food", "organic", "specialty", "seasonal products",
    "flower", "pot plants", "decalcifier", "light bulbs", "batteries",
]
_MARGIN_KEYWORDS_LOW = [
    "whole milk", "uht-milk", "bread", "rolls/buns", "buns", "egg",
    "vegetables", "fruit", "potato", "onion", "root vegetables", "sugar",
    "salt", "flour", "rice", "pasta", "beef", "pork", "chicken", "meat",
    "fish", "soda", "bottled water", "newspapers", "butter milk",
]


def assign_margin_tier(item: str) -> str:
    """Map a single item name to an illustrative margin tier: Low / Medium / High."""
    name = item.lower()
    for kw in _MARGIN_KEYWORDS_HIGH:
        if kw in name:
            return "High"
    for kw in _MARGIN_KEYWORDS_LOW:
        if kw in name:
            return "Low"
    return "Medium"


def build_margin_lookup(items: list[str]) -> pd.DataFrame:
    """Build a tidy item -> margin_tier lookup table for all items in the catalogue."""
    tiers = pd.DataFrame({"item": sorted(items)})
    tiers["margin_tier"] = tiers["item"].apply(assign_margin_tier)
    tier_rank = {"Low": 0, "Medium": 1, "High": 2}
    tiers["margin_rank"] = tiers["margin_tier"].map(tier_rank)
    return tiers


def margin_opportunity_rules(rules: pd.DataFrame, margin_lookup: pd.DataFrame) -> pd.DataFrame:
    """
    Q8: find rules where a Low-margin anchor (antecedent) pulls a higher-margin
    attachment (consequent). Ranked by a margin-opportunity score that rewards
    both the lift (genuine affinity) and the margin step-up.
    """
    tier_rank = dict(zip(margin_lookup["item"], margin_lookup["margin_rank"]))

    def _single_item(fs):
        return next(iter(fs)) if len(fs) == 1 else None

    out = rules.copy()
    out["antecedent_item"] = out["antecedents"].apply(_single_item)
    out["consequent_item"] = out["consequents"].apply(_single_item)
    out = out.dropna(subset=["antecedent_item", "consequent_item"])
    out["antecedent_margin_rank"] = out["antecedent_item"].map(tier_rank)
    out["consequent_margin_rank"] = out["consequent_item"].map(tier_rank)
    out["antecedent_margin_tier"] = out["antecedent_item"].map(assign_margin_tier)
    out["consequent_margin_tier"] = out["consequent_item"].map(assign_margin_tier)
    out["margin_step_up"] = out["consequent_margin_rank"] - out["antecedent_margin_rank"]

    opp = out[out["margin_step_up"] > 0].copy()
    opp["margin_opportunity_score"] = opp["lift"] * (1 + opp["margin_step_up"])
    return opp.sort_values("margin_opportunity_score", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# 4. ANCHOR / ATTACHMENT SCORING (Q5) & RECOMMENDER (Q3)
# --------------------------------------------------------------------------

def compute_anchor_scores(rules: pd.DataFrame) -> pd.DataFrame:
    """
    Q5: rank single-item "anchor" products by how many genuine attachments
    they pull, weighted by the strength (lift) and reliability (confidence)
    of those attachments.

    anchor_score = sum over outgoing rules of (lift * confidence)
    Only single-item antecedents are scored, since those map onto a single
    physical shelf/SKU decision.
    """
    single_ante = rules[rules["antecedents"].apply(len) == 1].copy()
    if single_ante.empty:
        return pd.DataFrame(
            columns=["item", "n_attachments", "avg_lift", "avg_confidence", "anchor_score"]
        )
    single_ante["item"] = single_ante["antecedents"].apply(lambda s: next(iter(s)))
    single_ante["weighted"] = single_ante["lift"] * single_ante["confidence"]

    agg = (
        single_ante.groupby("item")
        .agg(
            n_attachments=("consequents_str", "count"),
            avg_lift=("lift", "mean"),
            avg_confidence=("confidence", "mean"),
            anchor_score=("weighted", "sum"),
        )
        .reset_index()
        .sort_values("anchor_score", ascending=False)
        .reset_index(drop=True)
    )
    return agg


def recommend_for_item(rules: pd.DataFrame, item: str, top_n: int = 5) -> pd.DataFrame:
    """
    Q3: "Customer has item A in cart — what's the best B to recommend?"
    Returns the top-N consequents ranked by confidence (then lift), restricted
    to rules whose antecedent is exactly {item}.
    """
    out_cols = ["consequents_str", "support", "confidence", "lift"]
    if rules.empty:
        return pd.DataFrame(columns=out_cols)

    is_single_match = rules["antecedents"].apply(
        lambda s: len(s) == 1 and next(iter(s)) == item
    ).astype(bool)
    matches = rules[is_single_match].copy()
    if matches.empty:
        return pd.DataFrame(columns=out_cols)

    matches = matches.sort_values(["confidence", "lift"], ascending=False)
    return matches.head(top_n)[out_cols].reset_index(drop=True)


# --------------------------------------------------------------------------
# 5. NON-OBVIOUS AFFINITY FILTER (Q4)
# --------------------------------------------------------------------------

def get_top_sellers(item_freq: pd.Series, top_n: int = OBVIOUS_ITEM_TOP_N) -> set:
    return set(item_freq.sort_values(ascending=False).head(top_n).index)


def filter_non_obvious(rules: pd.DataFrame, top_sellers: set, min_lift: float = 1.5) -> pd.DataFrame:
    """
    Q4: surface affinities a merchandiser would NOT guess by eye — i.e. rules
    that (a) clear a meaningfully-above-1 lift bar, AND (b) are not just an
    obvious top-seller riding along with everything (whole milk, soda, etc).
    """
    empty_cols = list(rules.columns) + ["touches_top_seller"]
    if rules.empty:
        return pd.DataFrame(columns=empty_cols)

    def _touches_top_seller(row):
        items = set(row["antecedents"]) | set(row["consequents"])
        return len(items & top_sellers) > 0

    candidate = rules[rules["lift"] >= min_lift].copy()
    if candidate.empty:
        return pd.DataFrame(columns=empty_cols)

    candidate["touches_top_seller"] = candidate.apply(_touches_top_seller, axis=1)
    non_obvious = candidate[~candidate["touches_top_seller"]].copy()
    return non_obvious.sort_values("lift", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# 6. SEGMENTATION (Q6, Q7) — basket size, weekday/weekend, month
# --------------------------------------------------------------------------

def segment_baskets_by_size(baskets: pd.DataFrame, threshold: int = 3) -> dict[str, pd.DataFrame]:
    """Q6: split baskets into 'small/top-up' (< threshold items) vs 'large/stock-up'."""
    return {
        "small": baskets[baskets["basket_size"] < threshold].reset_index(drop=True),
        "large": baskets[baskets["basket_size"] >= threshold].reset_index(drop=True),
    }


def segment_baskets_by_daytype(baskets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Q7: split baskets into weekday vs weekend."""
    return {
        "weekday": baskets[~baskets["is_weekend"]].reset_index(drop=True),
        "weekend": baskets[baskets["is_weekend"]].reset_index(drop=True),
    }


def segment_baskets_by_quarter(baskets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Q7: split baskets into calendar quarters (proxy for seasonality)."""
    return {
        f"Q{q}": baskets[baskets["quarter"] == q].reset_index(drop=True)
        for q in sorted(baskets["quarter"].unique())
    }


def compare_rule_sets(
    rules_a: pd.DataFrame, rules_b: pd.DataFrame, label_a: str, label_b: str, top_n: int = 15
) -> pd.DataFrame:
    """
    Build a side-by-side comparison of the top-N rules (by lift) from two
    segments, showing whether each rule pair appears, and with what lift, in
    both segments. Useful for Q6/Q7 "do associations differ" questions.
    """
    out_cols = ["pair", f"lift_{label_a}", f"lift_{label_b}",
                f"confidence_{label_a}", f"confidence_{label_b}", "lift_gap"]
    if rules_a.empty and rules_b.empty:
        return pd.DataFrame(columns=out_cols)

    def _key(row):
        return frozenset(row["antecedents"]) | frozenset(row["consequents"])

    a = rules_a.copy()
    b = rules_b.copy()
    a["pair_key"] = a.apply(_key, axis=1) if not a.empty else pd.Series([], dtype=object)
    b["pair_key"] = b.apply(_key, axis=1) if not b.empty else pd.Series([], dtype=object)

    top_pairs = set(a.sort_values("lift", ascending=False).head(top_n)["pair_key"]) | set(
        b.sort_values("lift", ascending=False).head(top_n)["pair_key"]
    )

    a_lookup = a.drop_duplicates("pair_key").set_index("pair_key") if not a.empty else a
    b_lookup = b.drop_duplicates("pair_key").set_index("pair_key") if not b.empty else b

    rows = []
    for pk in top_pairs:
        label = " + ".join(sorted(pk))
        rows.append(
            {
                "pair": label,
                f"lift_{label_a}": a_lookup["lift"].get(pk, np.nan) if not a.empty else np.nan,
                f"lift_{label_b}": b_lookup["lift"].get(pk, np.nan) if not b.empty else np.nan,
                f"confidence_{label_a}": a_lookup["confidence"].get(pk, np.nan) if not a.empty else np.nan,
                f"confidence_{label_b}": b_lookup["confidence"].get(pk, np.nan) if not b.empty else np.nan,
            }
        )
    out = pd.DataFrame(rows, columns=out_cols[:-1])
    out["lift_gap"] = (out[f"lift_{label_a}"].fillna(0) - out[f"lift_{label_b}"].fillna(0)).abs()
    return out.sort_values("lift_gap", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# 7. ROBUSTNESS — bootstrap stability of top rules
# --------------------------------------------------------------------------

def bootstrap_rule_stability(
    baskets: pd.DataFrame,
    target_pairs: list[tuple[str, str]],
    min_support: float = DEFAULT_MIN_SUPPORT,
    n_boot: int = 200,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    For a short list of (item_a, item_b) pairs, resample baskets with
    replacement n_boot times and recompute lift each time. Returns the
    mean, 2.5th and 97.5th percentile lift for each pair — i.e. a bootstrap
    confidence interval that tells us whether a "top rule" is a stable
    signal or an artefact of a handful of baskets.
    """
    rng = np.random.default_rng(seed)
    n = len(baskets)
    n_total = n

    onehot = encode_baskets(baskets)
    results = {pair: [] for pair in target_pairs}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = onehot.iloc[idx]
        supports = sample.mean(axis=0)
        for a, b in target_pairs:
            if a not in supports.index or b not in supports.index:
                results[(a, b)].append(np.nan)
                continue
            sup_a, sup_b = supports[a], supports[b]
            sup_ab = (sample[a] & sample[b]).mean()
            lift = sup_ab / (sup_a * sup_b) if sup_a > 0 and sup_b > 0 else np.nan
            results[(a, b)].append(lift)

    rows = []
    for (a, b), vals in results.items():
        vals = np.array(vals, dtype=float)
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            continue
        rows.append(
            {
                "antecedent": a,
                "consequent": b,
                "boot_mean_lift": vals.mean(),
                "boot_ci_low": np.percentile(vals, 2.5),
                "boot_ci_high": np.percentile(vals, 97.5),
                "boot_std": vals.std(),
                "n_boot": len(vals),
            }
        )
    return pd.DataFrame(rows).sort_values("boot_mean_lift", ascending=False).reset_index(drop=True)


def support_sensitivity_curve(
    onehot: pd.DataFrame, support_grid: Optional[list[float]] = None, algorithm: str = "apriori"
) -> pd.DataFrame:
    """
    Robustness check: how many frequent itemsets / pairs survive as we move
    the min_support threshold? Used to justify the chosen default and to
    show users of the dashboard the coverage/specificity trade-off live.
    """
    if support_grid is None:
        support_grid = [0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02]

    rows = []
    for s in support_grid:
        itemsets = mine_itemsets(onehot, min_support=s, algorithm=algorithm)
        n_pairs = int((itemsets["length"] == 2).sum())
        n_triples = int((itemsets["length"] == 3).sum())
        rows.append(
            {
                "min_support": s,
                "min_baskets_implied": int(np.ceil(s * len(onehot))),
                "n_itemsets_total": len(itemsets),
                "n_pairs": n_pairs,
                "n_triples_plus": int((itemsets["length"] >= 3).sum()),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 8. NETWORK GRAPH HELPERS (for visualisation layer)
# --------------------------------------------------------------------------

def build_rule_edges(rules: pd.DataFrame, top_n: int = 40) -> pd.DataFrame:
    """
    Reduce a rules table to a simple weighted edge list (single-item pairs
    only) suitable for a NetworkX / Plotly network visualisation.
    """
    single = rules[
        (rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)
    ].copy()
    single["source"] = single["antecedents"].apply(lambda s: next(iter(s)))
    single["target"] = single["consequents"].apply(lambda s: next(iter(s)))
    single = single.sort_values("lift", ascending=False).head(top_n)
    return single[["source", "target", "lift", "confidence", "support"]].reset_index(drop=True)


def evaluate_itemset_combo(onehot: pd.DataFrame, items: list[str]) -> dict:
    """
    On-the-fly evaluation of an arbitrary, user-chosen 2-or-3 item combo —
    used by the dashboard's "Bundle Builder" so a manager can test ANY
    combination, not just ones that happened to survive the mining thresholds.

    Returns observed joint support, the support independence would predict,
    the resulting lift, and (for pairs) confidence in both directions.
    """
    missing = [it for it in items if it not in onehot.columns]
    if missing:
        return {"error": f"Unknown item(s): {missing}"}

    n = len(onehot)
    individual_support = {it: onehot[it].mean() for it in items}
    joint_mask = onehot[items[0]]
    for it in items[1:]:
        joint_mask = joint_mask & onehot[it]
    joint_support = joint_mask.mean()
    n_baskets_with_combo = int(joint_mask.sum())

    expected_if_independent = np.prod(list(individual_support.values()))
    lift = joint_support / expected_if_independent if expected_if_independent > 0 else np.nan

    result = {
        "items": items,
        "individual_support": individual_support,
        "joint_support": joint_support,
        "n_baskets_with_combo": n_baskets_with_combo,
        "n_total_baskets": n,
        "expected_support_if_independent": expected_if_independent,
        "lift": lift,
    }

    if len(items) == 2:
        a, b = items
        result["confidence_a_to_b"] = joint_support / individual_support[a] if individual_support[a] > 0 else np.nan
        result["confidence_b_to_a"] = joint_support / individual_support[b] if individual_support[b] > 0 else np.nan

    return result


# --------------------------------------------------------------------------
# 9. TOP-LEVEL CACHE-FRIENDLY ENTRY POINT FOR THE DASHBOARD
# --------------------------------------------------------------------------

@dataclass
class MBAResults:
    df: pd.DataFrame
    baskets: pd.DataFrame
    onehot: pd.DataFrame
    item_freq: pd.DataFrame
    itemsets: pd.DataFrame
    rules: pd.DataFrame
    margin_lookup: pd.DataFrame
    anchor_scores: pd.DataFrame
    top_sellers: set = field(default_factory=set)


def run_full_pipeline(
    csv_path: str,
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_lift: float = DEFAULT_MIN_LIFT,
    algorithm: str = "apriori",
) -> MBAResults:
    """One call that reproduces the entire notebook pipeline end to end."""
    df = load_data(csv_path)
    baskets = build_baskets(df)
    onehot = encode_baskets(baskets)
    itemsets = mine_itemsets(onehot, min_support=min_support, algorithm=algorithm)
    rules = generate_rules(itemsets, min_confidence=min_confidence, min_lift=min_lift)

    item_freq = (
        df["itemDescription"].value_counts().rename_axis("item").reset_index(name="count")
    )
    item_freq["pct_of_baskets"] = item_freq["count"] / len(baskets) * 100

    margin_lookup = build_margin_lookup(onehot.columns.tolist())
    anchor_scores = compute_anchor_scores(rules)
    top_sellers = get_top_sellers(df["itemDescription"].value_counts())

    return MBAResults(
        df=df,
        baskets=baskets,
        onehot=onehot,
        item_freq=item_freq,
        itemsets=itemsets,
        rules=rules,
        margin_lookup=margin_lookup,
        anchor_scores=anchor_scores,
        top_sellers=top_sellers,
    )


# --------------------------------------------------------------------------
# Quick self-test when run directly: `python pipeline.py`
# --------------------------------------------------------------------------
if __name__ == "__main__":
    res = run_full_pipeline("data/Groceries_dataset.csv")
    print("Baskets:", len(res.baskets))
    print("Items:", res.onehot.shape[1])
    print("Itemsets mined:", len(res.itemsets))
    print("Rules generated:", len(res.rules))
    print(res.rules.head(10)[["antecedents_str", "consequents_str", "support", "confidence", "lift"]])
    print("\nTop anchors:")
    print(res.anchor_scores.head(10))
