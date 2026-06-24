"""
app.py — Cartography: Market Basket Intelligence
--------------------------------------------------
Streamlit dashboard for the BAMD Market Basket Analysis project.

Mapping which products customers actually carry to the till together — built
for a Category & Merchandising Manager deciding store layout, cross-sell
bundles, combo pricing, and checkout recommendations.

All analytical logic lives in pipeline.py; all chart-building lives in
viz.py. This file is presentation only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import pipeline as pl
import viz as vz

# --------------------------------------------------------------------------
# PAGE CONFIG & THEME
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="Cartography — Market Basket Intelligence",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,600;0,9..144,700;1,9..144,500&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }

.stApp { background-color: #F6F2EA; }

section[data-testid="stSidebar"] {
    background-color: #16332B;
}
section[data-testid="stSidebar"] * { color: #F2EFE6 !important; }
section[data-testid="stSidebar"] hr { border-color: #2E4F42; }

h1, h2, h3 { font-family: 'Fraunces', serif !important; color: #20281F; }

.brand-title {
    font-family: 'Fraunces', serif;
    font-weight: 700;
    font-size: 2.1rem;
    color: #F2EFE6;
    margin-bottom: 0;
    letter-spacing: -0.01em;
}
.brand-tagline {
    font-family: 'Inter', sans-serif;
    font-size: 0.82rem;
    color: #9FB3A4;
    margin-top: 0.1rem;
    margin-bottom: 1.1rem;
}

.section-eyebrow {
    font-family: 'Fraunces', serif;
    font-style: italic;
    font-size: 0.78rem;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #8C6B3F;
    margin-bottom: -0.4rem;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E4DECF;
    border-radius: 6px;
    padding: 14px 18px 12px 18px;
    box-shadow: 0 1px 2px rgba(32,40,31,0.04);
}
.kpi-eyebrow {
    font-family: 'Fraunces', serif;
    font-style: italic;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #6B7A6E;
}
.kpi-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.85rem;
    font-weight: 600;
    color: #20281F;
    margin-top: 1px;
}
.kpi-sub {
    font-size: 0.74rem;
    color: #8C9A8E;
    margin-top: 6px;
    border-top: 1px dashed #C9C2B2;
    padding-top: 6px;
}

.tag-pill {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    padding: 2px 9px;
    border-radius: 999px;
    margin-right: 6px;
    margin-bottom: 4px;
}
.tag-low { background: #E9ECE9; color: #5A6B5E; }
.tag-medium { background: #DCEADF; color: #1F4D34; }
.tag-high { background: #FBE9C8; color: #8A5A0E; }

.insight-box {
    background: #FFFDF7;
    border-left: 3px solid #D9622B;
    padding: 10px 16px;
    border-radius: 0 6px 6px 0;
    font-size: 0.92rem;
    color: #3A3A32;
    margin: 8px 0 18px 0;
}

div[data-testid="stDataFrame"] { border: 1px solid #E4DECF; border-radius: 6px; }
</style>
""",
    unsafe_allow_html=True,
)


def kpi(label: str, value: str, sub: str = ""):
    st.markdown(
        f"""<div class="kpi-card">
                <div class="kpi-eyebrow">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-sub">{sub}</div>
            </div>""",
        unsafe_allow_html=True,
    )


def margin_pill(tier: str) -> str:
    cls = {"Low": "tag-low", "Medium": "tag-medium", "High": "tag-high"}.get(tier, "tag-medium")
    return f'<span class="tag-pill {cls}">{tier} margin</span>'


def insight(text: str):
    st.markdown(f'<div class="insight-box">{text}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# CACHED DATA / MINING LAYER
# --------------------------------------------------------------------------

DATA_PATH = "data/Groceries_dataset.csv"


@st.cache_data(show_spinner="Loading transactions and rebuilding baskets…")
def get_base_data(path: str):
    df = pl.load_data(path)
    baskets = pl.build_baskets(df)
    onehot = pl.encode_baskets(baskets)
    item_freq = df["itemDescription"].value_counts().rename_axis("item").reset_index(name="count")
    item_freq["pct_of_baskets"] = item_freq["count"] / len(baskets) * 100
    margin_lookup = pl.build_margin_lookup(onehot.columns.tolist())
    top_sellers = pl.get_top_sellers(df["itemDescription"].value_counts())
    return df, baskets, onehot, item_freq, margin_lookup, top_sellers


@st.cache_data(show_spinner="Mining frequent itemsets and rules…")
def get_rules(_onehot_key: str, min_support: float, min_confidence: float, min_lift: float, algorithm: str):
    itemsets = pl.mine_itemsets(ONEHOT, min_support=min_support, algorithm=algorithm)
    rules = pl.generate_rules(itemsets, min_confidence=min_confidence, min_lift=min_lift)
    anchors = pl.compute_anchor_scores(rules)
    return itemsets, rules, anchors


@st.cache_data(show_spinner=False)
def get_segment_rules(kind: str):
    """Pre-computed segment comparisons, mirroring the thresholds used in the notebook."""
    if kind == "basket_size":
        segs = pl.segment_baskets_by_size(BASKETS, threshold=3)
        oh_small, oh_large = pl.encode_baskets(segs["small"]), pl.encode_baskets(segs["large"])
        r_small = pl.generate_rules(pl.mine_itemsets(oh_small, 0.001), 0.05, 1.0)
        r_large = pl.generate_rules(pl.mine_itemsets(oh_large, 0.002), 0.05, 1.0)
        return segs, r_small, r_large
    else:
        segs = pl.segment_baskets_by_daytype(BASKETS)
        oh_wd, oh_we = pl.encode_baskets(segs["weekday"]), pl.encode_baskets(segs["weekend"])
        r_wd = pl.generate_rules(pl.mine_itemsets(oh_wd, 0.0012), 0.05, 1.0)
        r_we = pl.generate_rules(pl.mine_itemsets(oh_we, 0.0012), 0.05, 1.0)
        return segs, r_wd, r_we


@st.cache_data(show_spinner="Bootstrapping rule stability…")
def get_bootstrap(pairs: tuple, n_boot: int):
    return pl.bootstrap_rule_stability(BASKETS, list(pairs), n_boot=n_boot)


@st.cache_data(show_spinner=False)
def get_sensitivity_curve():
    return pl.support_sensitivity_curve(ONEHOT)


DF, BASKETS, ONEHOT, ITEM_FREQ, MARGIN_LOOKUP, TOP_SELLERS = get_base_data(DATA_PATH)
ITEMS_SORTED = sorted(ONEHOT.columns.tolist())
MARGIN_TIER_MAP = dict(zip(MARGIN_LOOKUP["item"], MARGIN_LOOKUP["margin_tier"]))

# --------------------------------------------------------------------------
# SIDEBAR — global mining controls
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="brand-title">🧭 Cartography</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-tagline">Mapping what your customers actually buy together</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**Mining thresholds**")
    st.caption("Loosen these to surface more patterns (some riskier); tighten them to see only the strongest, best-supported ones.")

    min_support = st.slider(
        "Minimum support", min_value=0.0005, max_value=0.02, value=pl.DEFAULT_MIN_SUPPORT,
        step=0.0005, format="%.4f",
        help="Minimum fraction of baskets a product or combination must appear in before it counts as 'frequent'.",
    )
    st.caption(f"≈ {int(np.ceil(min_support * len(BASKETS)))} of {len(BASKETS):,} baskets")

    min_confidence = st.slider(
        "Minimum confidence", min_value=0.0, max_value=0.5, value=pl.DEFAULT_MIN_CONFIDENCE, step=0.01,
        help="Minimum share of baskets containing the first item that also contain the second.",
    )
    min_lift = st.slider(
        "Minimum lift", min_value=1.0, max_value=3.0, value=pl.DEFAULT_MIN_LIFT, step=0.05,
        help="Lift > 1 means the items co-occur more than chance would predict.",
    )
    algorithm = st.radio("Mining algorithm", ["apriori", "fpgrowth"], horizontal=True,
                          help="Both are mathematically guaranteed to find identical patterns — this only changes runtime.")

    st.markdown("---")
    onehot_key = f"{ONEHOT.shape}"
    itemsets, rules, anchor_scores = get_rules(onehot_key, min_support, min_confidence, min_lift, algorithm)
    st.markdown(
        f"<span style='color:#CFE0D4;font-family:IBM Plex Mono,monospace;font-size:0.82rem;'>"
        f"{len(itemsets)} combinations found → {len(rules)} rules kept</span>",
        unsafe_allow_html=True,
    )
    st.caption("Adjust thresholds and every tab below recalculates live.")

    st.markdown("---")
    st.caption(
        "BAMD Project · IIM Calcutta · Group 02 — Market Basket Analysis on the "
        "Groceries dataset (Kaggle). Built on Apriori / FP-Growth (mlxtend)."
    )

# --------------------------------------------------------------------------
# TABS
# --------------------------------------------------------------------------

tab_overview, tab_explore, tab_bundle, tab_anchor, tab_segment, tab_robust = st.tabs(
    ["🏠 Overview", "🔍 Explore an Item", "🧺 Bundle Builder", "📍 Anchors & Planogram",
     "💰 Margin & Time", "🛡️ Robustness & Notes"]
)

# ==========================================================================
# TAB 1 — OVERVIEW
# ==========================================================================
with tab_overview:
    st.markdown(
        "### Which products are genuinely bought together — and how strongly?"
    )
    st.write(
        "A Category & Merchandising Manager's view of the basket: cross-sell bundles, "
        "shelf adjacencies, and checkout prompts that actually move basket size and margin mix."
    )

    with st.expander("ℹ️ How to read the numbers in this dashboard", expanded=False):
        st.markdown(
            """
A **rule** is simply a statement of the form *"if a basket has item A, it's likely to also have item B."* Every rule carries three numbers:

**Support** — how often an item or combination shows up, as a share of all baskets.
*"Bread appears in 11% of baskets."*

**Confidence** — given the first item is in the basket, how often the second one is too.
*"When bread is bought, beer is also bought 9% of the time."*

**Lift** — whether that pairing happens *more* than coincidence would predict.
- Lift **= 1** → no real relationship, the two items just happen to both be popular.
- Lift **> 1** → a genuine pull between the two items — the higher, the stronger.
- Lift **< 1** → the items are substitutes, or simply avoid each other.

**Lift is the number to trust most** — it's what separates a real cross-sell opportunity from two popular items bumping into each other by chance.
            """
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Baskets reconstructed", f"{len(BASKETS):,}", f"from {len(DF):,} transaction lines")
    with c2:
        kpi("Catalogue size", f"{len(ITEMS_SORTED)}", "distinct items")
    with c3:
        kpi("Rules at current settings", f"{len(rules)}", f"support≥{min_support:.4f}, conf≥{min_confidence:.2f}")
    with c4:
        top_anchor = anchor_scores.iloc[0]["item"] if not anchor_scores.empty else "—"
        kpi("Top anchor product", top_anchor.title() if isinstance(top_anchor, str) else "—",
            "highest pull-weighted score")

    st.markdown("")
    left, right = st.columns([3, 2])
    with left:
        st.markdown('<div class="section-eyebrow">genuine affinities</div>', unsafe_allow_html=True)
        st.markdown("#### Top rules by lift")
        if rules.empty:
            st.info("No rules at the current thresholds — loosen support or confidence in the sidebar.")
        else:
            st.plotly_chart(vz.fig_top_rules_bar(rules, top_n=12, metric="lift"), width='stretch')
    with right:
        st.markdown('<div class="section-eyebrow">catalogue mix</div>', unsafe_allow_html=True)
        st.markdown("#### Margin tier split")
        st.plotly_chart(vz.fig_margin_tier_donut(MARGIN_LOOKUP), width='stretch')
        st.caption("Illustrative tiers — see **Robustness & Notes** for the methodology caveat.")

    st.markdown('<div class="section-eyebrow">all discovered rules</div>', unsafe_allow_html=True)
    st.markdown("#### Support vs. confidence, sized by lift")
    st.plotly_chart(vz.fig_rules_scatter(rules), width='stretch')

    with st.expander("📋 View the full rules table"):
        if rules.empty:
            st.write("No rules at current thresholds.")
        else:
            show = rules[["antecedents_str", "consequents_str", "support", "confidence", "lift"]].rename(
                columns={"antecedents_str": "If basket has…", "consequents_str": "…also recommend",
                         "support": "Support", "confidence": "Confidence", "lift": "Lift"}
            )
            st.dataframe(show, width='stretch', hide_index=True)

# ==========================================================================
# TAB 2 — EXPLORE AN ITEM  (Q3)
# ==========================================================================
with tab_explore:
    st.markdown("### Given this item in the cart, what should we recommend?")
    st.write("Powers the checkout / app **'frequently bought together'** widget — ranked by confidence among rules that already cleared the genuineness (lift) bar in the sidebar.")

    default_idx = ITEMS_SORTED.index("sausage") if "sausage" in ITEMS_SORTED else 0
    chosen_item = st.selectbox("Item in cart", ITEMS_SORTED, index=default_idx)

    freq_row = ITEM_FREQ[ITEM_FREQ["item"] == chosen_item].iloc[0]
    tier = MARGIN_TIER_MAP.get(chosen_item, "Medium")

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("Purchase count", f"{int(freq_row['count']):,}", f"#{ITEM_FREQ.index[ITEM_FREQ['item']==chosen_item][0]+1} most popular")
    with c2:
        kpi("Share of baskets", f"{freq_row['pct_of_baskets']:.1f}%", "of all reconstructed baskets")
    with c3:
        st.markdown('<div class="kpi-card">', unsafe_allow_html=True)
        st.markdown('<div class="kpi-eyebrow">Margin tier (illustrative)</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="margin-top:8px;">{margin_pill(tier)}</div>', unsafe_allow_html=True)
        st.markdown('<div class="kpi-sub">Keyword heuristic — not real cost data</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    recs = pl.recommend_for_item(rules, chosen_item, top_n=8)
    left, right = st.columns([2, 3])
    with left:
        st.markdown("#### Recommended attachments")
        if recs.empty:
            st.info(f"No rules with **{chosen_item}** as a single-item antecedent at current thresholds. Try lowering minimum support or confidence in the sidebar.")
        else:
            show = recs.rename(columns={"consequents_str": "Recommend", "support": "Support",
                                         "confidence": "Confidence", "lift": "Lift"})
            st.dataframe(show, width='stretch', hide_index=True)
    with right:
        st.markdown("#### Neighbourhood network")
        edges_all = pl.build_rule_edges(rules, top_n=200)
        local_edges = edges_all[(edges_all["source"] == chosen_item) | (edges_all["target"] == chosen_item)]
        if local_edges.empty:
            st.info("No single-item rules touch this product at current thresholds.")
        else:
            st.plotly_chart(
                vz.build_network_figure(local_edges, MARGIN_LOOKUP, anchor_scores),
                width='stretch',
            )

# ==========================================================================
# TAB 3 — BUNDLE BUILDER  (Q1 / Q2 / Q4)
# ==========================================================================
with tab_bundle:
    st.markdown("### Test any bundle — or browse what the data already found")
    st.write("Pick 2–3 items to see if a manager's hunch about a bundle holds up statistically, even if it didn't survive the mining thresholds on its own.")

    chosen_combo = st.multiselect(
        "Choose 2–3 items to evaluate as a bundle",
        ITEMS_SORTED, default=["whole milk", "yogurt"], max_selections=3,
    )

    if len(chosen_combo) >= 2:
        result = pl.evaluate_itemset_combo(ONEHOT, chosen_combo)
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi("Baskets with this exact combo", f"{result['n_baskets_with_combo']:,}",
                f"of {result['n_total_baskets']:,} total baskets")
        with c2:
            kpi("Observed joint support", f"{result['joint_support']:.4f}",
                f"expected if independent: {result['expected_support_if_independent']:.4f}")
        with c3:
            lift_val = result["lift"]
            verdict = "genuine positive affinity" if lift_val > 1.1 else (
                "near-independent / substitute" if lift_val < 0.9 else "essentially independent")
            kpi("Lift", f"{lift_val:.2f}", verdict)

        if len(chosen_combo) == 2 and result["n_baskets_with_combo"] > 0:
            a, b = chosen_combo
            st.caption(
                f"Confidence({a} → {b}) = {result['confidence_a_to_b']:.3f}  ·  "
                f"Confidence({b} → {a}) = {result['confidence_b_to_a']:.3f}"
            )
        if result["n_baskets_with_combo"] == 0:
            insight(f"These {len(chosen_combo)} items have **never** co-occurred in any reconstructed basket in this dataset. "
                    "That's a real finding too — not every plausible-sounding bundle has support in the data.")
        elif lift_val >= 1.3:
            insight(f"Lift of {lift_val:.2f} suggests a genuine affinity worth testing as a bundle, even if it didn't clear the sidebar's mining thresholds on its own.")
    else:
        st.info("Select at least 2 items above to evaluate them as a bundle.")

    st.markdown("---")
    st.markdown('<div class="section-eyebrow">raw co-occurrence</div>', unsafe_allow_html=True)
    st.markdown("#### Top pairs & triples by support")
    c1, c2 = st.columns(2)
    with c1:
        pairs = itemsets[itemsets["length"] == 2].sort_values("support", ascending=False).head(10).copy()
        pairs["Items"] = pairs["itemsets"].apply(lambda s: " + ".join(sorted(s)))
        st.markdown("**Pairs**")
        st.dataframe(pairs[["Items", "support"]].rename(columns={"support": "Support"}),
                     width='stretch', hide_index=True)
    with c2:
        triples = itemsets[itemsets["length"] >= 3].sort_values("support", ascending=False).head(10).copy()
        st.markdown("**Triples+**")
        if triples.empty:
            st.write("None survive the current support threshold — lower it in the sidebar to see triples.")
        else:
            triples["Items"] = triples["itemsets"].apply(lambda s: " + ".join(sorted(s)))
            st.dataframe(triples[["Items", "support"]].rename(columns={"support": "Support"}),
                         width='stretch', hide_index=True)

    st.markdown('<div class="section-eyebrow">surprises</div>', unsafe_allow_html=True)
    st.markdown("#### Non-obvious affinities")
    st.caption("Rules that don't involve any of the top-10 best-selling items — patterns a merchandiser scanning the planogram by eye would likely miss.")
    non_obv_lift = st.slider("Minimum lift for 'non-obvious' filter", 1.0, 2.5, 1.3, 0.05, key="nonobv_lift")
    non_obvious = pl.filter_non_obvious(rules, TOP_SELLERS, min_lift=non_obv_lift)
    if non_obvious.empty:
        st.info("No non-obvious rules survive this combination of thresholds.")
    else:
        show = non_obvious[["antecedents_str", "consequents_str", "support", "confidence", "lift"]].rename(
            columns={"antecedents_str": "Antecedent", "consequents_str": "Consequent",
                     "support": "Support", "confidence": "Confidence", "lift": "Lift"}
        )
        st.dataframe(show, width='stretch', hide_index=True)

    st.markdown('<div class="section-eyebrow">full network</div>', unsafe_allow_html=True)
    st.markdown("#### Product-affinity network & lift heatmap")
    c1, c2 = st.columns([3, 2])
    with c1:
        edges = pl.build_rule_edges(rules, top_n=40)
        st.plotly_chart(vz.build_network_figure(edges, MARGIN_LOOKUP, anchor_scores), width='stretch')
    with c2:
        top15 = ITEM_FREQ.head(15)["item"].tolist()
        rules_full = pl.generate_rules(itemsets, min_confidence=0.0, min_lift=0.0)
        lift_matrix = pd.DataFrame(index=top15, columns=top15, dtype=float)
        for a in top15:
            for b in top15:
                if a == b:
                    lift_matrix.loc[a, b] = np.nan
                    continue
                r = rules_full[(rules_full["antecedents"] == frozenset({a})) & (rules_full["consequents"] == frozenset({b}))]
                lift_matrix.loc[a, b] = r["lift"].iloc[0] if len(r) else np.nan
        import plotly.graph_objects as go
        fig = go.Figure(go.Heatmap(z=lift_matrix.values, x=top15, y=top15,
                                    colorscale=[[0, vz.SAGE], [0.5, "#F4EFE3"], [1, vz.ACCENT]],
                                    zmid=1.0, hovertemplate="%{y} → %{x}<br>Lift: %{z:.2f}<extra></extra>"))
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(vz._style(fig, "Top 15 items — pairwise lift", height=520), width='stretch')

# ==========================================================================
# TAB 4 — ANCHORS & PLANOGRAM  (Q5)
# ==========================================================================
with tab_anchor:
    st.markdown("### Which products should earn prime shelf space?")
    st.write(
        "**Anchor score** = sum over a product's outgoing rules of *(lift × confidence)* — "
        "rewarding products that pull many attachments, strongly and reliably. This is a "
        "different ranking from simple popularity, and that's exactly the point."
    )

    top_n_anchor = st.slider("How many anchors to show", 5, 30, 15, key="anchor_topn")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(vz.fig_anchor_bar(anchor_scores, top_n=top_n_anchor), width='stretch')
    with c2:
        if anchor_scores.empty:
            st.info("No anchors at current thresholds.")
        else:
            top5 = anchor_scores.head(5)
            for _, row in top5.iterrows():
                tier = MARGIN_TIER_MAP.get(row["item"], "Medium")
                st.markdown(
                    f"**{row['item'].title()}** {margin_pill(tier)}<br>"
                    f"<span style='font-family:IBM Plex Mono,monospace;font-size:0.85rem;color:#5A6B5E;'>"
                    f"{int(row['n_attachments'])} attachments · avg lift {row['avg_lift']:.2f} · "
                    f"avg confidence {row['avg_confidence']:.2f}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown("<hr style='border-top:1px dashed #C9C2B2;margin:6px 0;'>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Suggested planogram actions")
    if not anchor_scores.empty:
        for _, row in anchor_scores.head(5).iterrows():
            recs_for_anchor = pl.recommend_for_item(rules, row["item"], top_n=3)
            attach_list = ", ".join(recs_for_anchor["consequents_str"].tolist()) if not recs_for_anchor.empty else "—"
            insight(
                f"<b>{row['item'].title()}</b> → place at eye-level / end-cap proximity to "
                f"<b>{attach_list}</b>. Anchor score {row['anchor_score']:.2f}, pulling "
                f"{int(row['n_attachments'])} downstream attachment(s)."
            )

# ==========================================================================
# TAB 5 — MARGIN & TIME SEGMENTS  (Q6 / Q7 / Q8)
# ==========================================================================
with tab_segment:
    st.markdown("### Does the bundle strategy change by trip type, day, or margin?")

    st.markdown('<div class="section-eyebrow">basket size</div>', unsafe_allow_html=True)
    st.markdown("#### Small top-up baskets vs. large stock-up baskets")
    segs_size, r_small, r_large = get_segment_rules("basket_size")
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("Small baskets (<3 items)", f"{len(segs_size['small']):,}", f"{len(r_small)} rules mined")
    with c2:
        kpi("Large baskets (3+ items)", f"{len(segs_size['large']):,}", f"{len(r_large)} rules mined")
    with c3:
        kpi("Rule-richness ratio", f"{(len(r_large) / max(len(r_small), 1)):.0f}×",
            "large-basket rules per small-basket rule")
    cmp_size = pl.compare_rule_sets(r_small, r_large, "small", "large", top_n=12)
    st.plotly_chart(vz.fig_segment_comparison(cmp_size, "small", "large"), width='stretch')
    insight("Small, 2-item top-up baskets carry almost no repeatable multi-item structure — nearly all "
            "actionable cross-sell signal lives in 3+-item stock-up trips. Target bundle promos there.")

    st.markdown("---")
    st.markdown('<div class="section-eyebrow">time of purchase</div>', unsafe_allow_html=True)
    st.markdown("#### Weekday vs. weekend")
    segs_day, r_wd, r_we = get_segment_rules("daytype")
    c1, c2 = st.columns(2)
    with c1:
        kpi("Weekday baskets", f"{len(segs_day['weekday']):,}", f"{len(r_wd)} rules mined")
    with c2:
        kpi("Weekend baskets", f"{len(segs_day['weekend']):,}", f"{len(r_we)} rules mined")
    cmp_day = pl.compare_rule_sets(r_wd, r_we, "weekday", "weekend", top_n=12)
    st.plotly_chart(vz.fig_segment_comparison(cmp_day, "weekday", "weekend"), width='stretch')
    insight(f"Weekend trips generate roughly {(len(r_we)/max(len(r_wd),1)):.1f}× the rule count of weekday trips "
            "despite fewer baskets overall — consistent with a 'weekend stock-up' pattern. Time bundle promotions accordingly.")

    st.markdown("---")
    st.markdown('<div class="section-eyebrow">margin mix</div>', unsafe_allow_html=True)
    st.markdown("#### Low-margin anchors pulling higher-margin attachments")
    st.caption(
        "⚠️ The dataset has no real price/cost field. Margin tiers below are an **illustrative**, "
        "keyword-based stand-in for the retailer's own cost data — see Robustness & Notes."
    )
    opp = pl.margin_opportunity_rules(rules, MARGIN_LOOKUP)
    if opp.empty:
        st.info("No margin-step-up rules at current thresholds.")
    else:
        st.plotly_chart(vz.fig_margin_opportunity(opp, top_n=12), width='stretch')
        with st.expander("📋 View margin-opportunity rules table"):
            show = opp[["antecedent_item", "consequent_item", "antecedent_margin_tier",
                        "consequent_margin_tier", "lift", "margin_opportunity_score"]].rename(
                columns={"antecedent_item": "Anchor (low/med margin)", "consequent_item": "Attachment (higher margin)",
                         "antecedent_margin_tier": "Anchor tier", "consequent_margin_tier": "Attachment tier",
                         "lift": "Lift", "margin_opportunity_score": "Opportunity score"}
            )
            st.dataframe(show, width='stretch', hide_index=True)

# ==========================================================================
# TAB 6 — ROBUSTNESS & NOTES
# ==========================================================================
with tab_robust:
    st.markdown("### Is the top rule list stable, or noise?")
    st.write(
        "A rule built on 15–25 baskets out of ~15,000 can look spectacular on lift purely by chance. "
        "We bootstrap-resample baskets and recompute lift each time to get a confidence interval, not "
        "just a single point estimate."
    )

    st.markdown('<div class="section-eyebrow">coverage vs. specificity</div>', unsafe_allow_html=True)
    st.markdown("#### Support-threshold sensitivity")
    curve = get_sensitivity_curve()
    st.plotly_chart(vz.fig_support_sensitivity(curve), width='stretch')
    st.caption(
        f"At your current minimum support ({min_support:.4f}), expect roughly "
        f"{int(np.interp(min_support, curve['min_support'], curve['n_pairs']))} pairs to be mineable "
        "before any confidence/lift filtering."
    )

    st.markdown("---")
    st.markdown('<div class="section-eyebrow">stability check</div>', unsafe_allow_html=True)
    st.markdown("#### Bootstrap confidence intervals on chosen pairs")
    default_pairs = [("whole milk", "yogurt"), ("citrus fruit", "specialty chocolate"), ("napkins", "pastry")]
    default_pairs = [p for p in default_pairs if p[0] in ITEMS_SORTED and p[1] in ITEMS_SORTED]

    col_a, col_b = st.columns(2)
    with col_a:
        pair_a1 = st.selectbox("Pair 1 — item A", ITEMS_SORTED, index=ITEMS_SORTED.index("whole milk") if "whole milk" in ITEMS_SORTED else 0, key="ba1")
    with col_b:
        pair_a2 = st.selectbox("Pair 1 — item B", ITEMS_SORTED, index=ITEMS_SORTED.index("yogurt") if "yogurt" in ITEMS_SORTED else 1, key="ba2")
    n_boot = st.select_slider("Bootstrap resamples", options=[50, 100, 150, 200, 300], value=150)

    pairs_to_test = tuple(sorted(set(default_pairs + [(pair_a1, pair_a2)])))
    if st.button("Run bootstrap stability check"):
        boot = get_bootstrap(pairs_to_test, n_boot)
        st.plotly_chart(vz.fig_bootstrap_ci(boot), width='stretch')
        st.dataframe(boot, width='stretch', hide_index=True)
        insight(
            "Pairs whose confidence interval comes close to (or crosses) lift = 1 are impressive "
            "point estimates built on a small handful of baskets — worth a small pilot, not an "
            "immediate chain-wide rollout. Tighter intervals further from 1 are the trustworthy bets."
        )
    else:
        st.caption("Click the button above to run (kept manual since it's the slowest computation in the app).")

    st.markdown("---")
    st.markdown("#### Methodology notes & limitations")
    st.markdown(
        """
- **No price/margin field.** The margin tiers used in this dashboard are an illustrative, keyword-based heuristic standing in for the retailer's real cost data. Any production use must replace this lookup with actual P&L figures.
- **Small absolute baskets per rule.** Some "top" rules are built on as few as ~15–25 baskets out of ~15,000. The bootstrap check above exists specifically to catch over-confident point estimates.
- **22-month window.** The dataset spans Jan-2014 to Oct-2015 only — quarterly seasonality read-outs should be treated as a weak signal, not a confirmed seasonal pattern.
- **Basket key assumption.** Baskets are reconstructed from `Member_number + Date`; a member shopping twice on the same calendar day would be (incorrectly) merged into one basket. There's no strong evidence this is common here, but it's a structural assumption worth stating plainly.
- **Apriori vs. FP-Growth.** Both are mathematically guaranteed to find identical frequent itemsets for the same support threshold — the sidebar toggle only changes runtime, never which rules are found.
- **A rejected approach, kept for transparency:** a shrinkage-toward-the-mean adjustment to lift estimates was tested and rejected because it suppressed real signal along with noise — documented here rather than silently dropped.
        """
    )
    st.caption(
        "Every number in this dashboard is computed live from `Groceries_dataset.csv` using the "
        "Apriori/FP-Growth pipeline described above — nothing here is pre-computed or hardcoded."
    )
